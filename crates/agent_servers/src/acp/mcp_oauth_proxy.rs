use anyhow::{Context as _, Result, anyhow};
use collections::{HashMap, HashSet};
use futures::{AsyncReadExt as _, AsyncWriteExt as _, FutureExt as _, select_biased};
use gpui::{App, Entity, EntityId, Global};
use http_client::{AsyncBody, HttpClient, Request, Url, http};
use parking_lot::{Mutex, RwLock};
use project::context_server_store::{
    ContextServerId, ContextServerStore, OAuthTokenProvider, SharedOAuthProviderLookup,
    SharedOAuthProvidersByUrl, SharedOAuthTokenProviders,
};
use rand::RngCore as _;
use smol::net::{TcpListener, TcpStream};
use std::net::{Ipv4Addr, TcpListener as StdTcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use util::ResultExt as _;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 128;
const STREAM_CHUNK_BYTES: usize = 8192;
const DEFAULT_AUTH_WAIT_TIMEOUT: Duration = Duration::from_secs(90);

struct ProxyRoute {
    server_id: ContextServerId,
    upstream_url: Url,
    static_headers: HashMap<String, String>,
    proxy_secret: String,
    shared_providers: SharedOAuthTokenProviders,
    url_providers: SharedOAuthProvidersByUrl,
    http_client: Arc<dyn HttpClient>,
}

struct RegisteredRoute {
    route_id: String,
    proxy_secret: String,
}

/// Per-`App` loopback HTTP reverse proxy for OAuth-authenticated HTTP MCP servers
/// forwarded to local external ACP agents.
///
/// External ACP agents only receive `mcp_servers` once at session start/load and
/// cannot refresh Zed-managed OAuth bearer tokens when short-lived access tokens
/// expire during multi-hour sessions. Routing local ACP HTTP MCP traffic through
/// this loopback proxy lets Zed attach the current OAuth bearer token on every
/// request, proactively refresh expired tokens, reactively refresh + retry on
/// HTTP `401 Unauthorized`, and pick up interactive re-authentications live.
pub(super) struct McpOAuthProxy {
    port: u16,
    routes: Arc<RwLock<HashMap<String, Arc<ProxyRoute>>>>,
    route_index: Mutex<HashMap<(EntityId, ContextServerId), RegisteredRoute>>,
    observed_stores: Mutex<HashSet<EntityId>>,
    #[cfg(test)]
    active_connections: Arc<AtomicUsize>,
    #[cfg(test)]
    auth_wait_timeout_ms: Arc<AtomicU64>,
    shutdown_tx: Option<async_channel::Sender<()>>,
}

impl Global for McpOAuthProxy {}

impl Drop for McpOAuthProxy {
    fn drop(&mut self) {
        self.shutdown_tx.take();
    }
}

impl McpOAuthProxy {
    pub(super) fn register_for_app(
        cx: &mut App,
        context_server_store: &Entity<ContextServerStore>,
        server_id: ContextServerId,
        upstream_url: Url,
        static_headers: HashMap<String, String>,
    ) -> Result<(Url, String)> {
        if !cx.has_global::<Self>() {
            let proxy = Self::spawn()?;
            cx.set_global(proxy);
        }
        let store_entity_id = context_server_store.entity_id();
        let (shared_providers, url_providers) = {
            let store = context_server_store.read(cx);
            (
                store.shared_oauth_providers(),
                store.shared_oauth_providers_by_url(),
            )
        };
        let http_client = cx.http_client();
        let registered = cx.global::<Self>().register_route(
            store_entity_id,
            shared_providers,
            url_providers,
            server_id,
            upstream_url,
            static_headers,
            http_client,
        )?;

        let should_observe_store = cx
            .global::<Self>()
            .observed_stores
            .lock()
            .insert(store_entity_id);
        if should_observe_store {
            cx.observe_release(context_server_store, move |_store, cx| {
                if let Some(proxy) = cx.try_global::<Self>() {
                    proxy.remove_routes_for_store(store_entity_id);
                }
            })
            .detach();
        }

        Ok(registered)
    }

    fn spawn() -> Result<Self> {
        let std_listener = StdTcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .context("failed to bind loopback MCP OAuth proxy listener")?;
        std_listener
            .set_nonblocking(true)
            .context("failed to set loopback MCP OAuth proxy listener nonblocking")?;
        let port = std_listener
            .local_addr()
            .context("failed to inspect loopback MCP OAuth proxy address")?
            .port();

        let routes: Arc<RwLock<HashMap<String, Arc<ProxyRoute>>>> =
            Arc::new(RwLock::new(HashMap::default()));
        let active_connections = Arc::new(AtomicUsize::new(0));
        let auth_wait_timeout_ms =
            Arc::new(AtomicU64::new(DEFAULT_AUTH_WAIT_TIMEOUT.as_millis() as u64));
        let (shutdown_tx, shutdown_rx) = async_channel::bounded::<()>(1);

        let routes_for_worker = routes.clone();
        #[cfg(test)]
        let active_connections_for_struct = active_connections.clone();
        let active_connections_for_worker = active_connections;
        #[cfg(test)]
        let auth_wait_timeout_ms_for_struct = auth_wait_timeout_ms.clone();
        let auth_wait_timeout_ms_for_worker = auth_wait_timeout_ms;
        thread::Builder::new()
            .name("mcp-oauth-proxy".to_string())
            .spawn(move || {
                let executor = Arc::new(smol::Executor::new());
                let executor_for_loop = executor.clone();
                smol::block_on(executor.run(async move {
                    let listener = match TcpListener::try_from(std_listener) {
                        Ok(listener) => listener,
                        Err(error) => {
                            log::error!(
                                "Failed to convert loopback MCP OAuth proxy listener: {error}"
                            );
                            return;
                        }
                    };
                    loop {
                        let accepted = select_biased! {
                            _ = shutdown_rx.recv().fuse() => break,
                            accepted = listener.accept().fuse() => accepted,
                        };
                        match accepted {
                            Ok((stream, _peer_address)) => {
                                let previous =
                                    active_connections_for_worker.fetch_add(1, Ordering::AcqRel);
                                if previous >= MAX_CONCURRENT_CONNECTIONS {
                                    active_connections_for_worker.fetch_sub(1, Ordering::AcqRel);
                                    log::warn!(
                                        "Loopback MCP OAuth proxy reached connection limit ({MAX_CONCURRENT_CONNECTIONS})"
                                    );
                                    drop(stream);
                                    continue;
                                }
                                let routes = routes_for_worker.clone();
                                let counter = active_connections_for_worker.clone();
                                let auth_wait_timeout_ms = auth_wait_timeout_ms_for_worker.clone();
                                let shutdown_rx = shutdown_rx.clone();
                                executor_for_loop
                                    .spawn(async move {
                                        let _guard = ConnectionCounterGuard(counter);
                                        if let Err(error) = handle_connection(
                                            stream,
                                            routes,
                                            auth_wait_timeout_ms,
                                            shutdown_rx,
                                        )
                                        .await
                                        {
                                            log::debug!(
                                                "Loopback MCP OAuth proxy connection ended: {error:#}"
                                            );
                                        }
                                    })
                                    .detach();
                            }
                            Err(error) => {
                                log::warn!("Loopback MCP OAuth proxy accept error: {error}");
                            }
                        }
                    }
                }));
            })
            .context("failed to spawn loopback MCP OAuth proxy thread")?;

        Ok(Self {
            port,
            routes,
            route_index: Mutex::new(HashMap::default()),
            observed_stores: Mutex::new(HashSet::default()),
            #[cfg(test)]
            active_connections: active_connections_for_struct,
            #[cfg(test)]
            auth_wait_timeout_ms: auth_wait_timeout_ms_for_struct,
            shutdown_tx: Some(shutdown_tx),
        })
    }

    fn register_route(
        &self,
        store_entity_id: EntityId,
        shared_providers: SharedOAuthTokenProviders,
        url_providers: SharedOAuthProvidersByUrl,
        server_id: ContextServerId,
        upstream_url: Url,
        static_headers: HashMap<String, String>,
        http_client: Arc<dyn HttpClient>,
    ) -> Result<(Url, String)> {
        let index_key = (store_entity_id, server_id.clone());
        let (route_id, proxy_secret) = {
            let mut route_index = self.route_index.lock();
            // Reuse the existing route_id and proxy_secret so already-running ACP
            // sessions keep working seamlessly when the server's config changes.
            let registered = route_index
                .entry(index_key)
                .or_insert_with(|| RegisteredRoute {
                    route_id: random_hex_token(16),
                    proxy_secret: random_hex_token(32),
                });
            let route_id = registered.route_id.clone();
            let proxy_secret = registered.proxy_secret.clone();
            let route = Arc::new(ProxyRoute {
                server_id,
                upstream_url,
                static_headers,
                proxy_secret: proxy_secret.clone(),
                shared_providers,
                url_providers,
                http_client,
            });
            self.routes.write().insert(route_id.clone(), route);
            (route_id, proxy_secret)
        };

        let proxy_url = Url::parse(&format!("http://127.0.0.1:{}/mcp/{route_id}", self.port))
            .context("failed to format loopback MCP OAuth proxy URL")?;
        Ok((proxy_url, proxy_secret))
    }

    fn remove_routes_for_store(&self, store_entity_id: EntityId) {
        self.observed_stores.lock().remove(&store_entity_id);
        let mut route_index = self.route_index.lock();
        let mut removed_route_ids = Vec::new();
        route_index.retain(|(entity_id, _), registered| {
            if *entity_id == store_entity_id {
                removed_route_ids.push(registered.route_id.clone());
                false
            } else {
                true
            }
        });
        if !removed_route_ids.is_empty() {
            let mut routes = self.routes.write();
            for route_id in removed_route_ids {
                routes.remove(&route_id);
            }
        }
    }

    #[cfg(test)]
    fn active_connections(&self) -> usize {
        self.active_connections.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn set_auth_wait_timeout(&self, timeout: Duration) {
        self.auth_wait_timeout_ms
            .store(timeout.as_millis() as u64, Ordering::Release);
    }
}

struct ConnectionCounterGuard(Arc<AtomicUsize>);

impl Drop for ConnectionCounterGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn random_hex_token(num_bytes: usize) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = vec![0u8; num_bytes];
    rand::rng().fill_bytes(&mut bytes);
    let mut encoded = String::with_capacity(num_bytes * 2);
    for byte in bytes {
        encoded.push(HEX_DIGITS[(byte >> 4) as usize] as char);
        encoded.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
    }
    encoded
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&left_byte, &right_byte) in left.iter().zip(right.iter()) {
        diff |= left_byte ^ right_byte;
    }
    diff == 0
}

fn verify_bearer_secret(headers: &[(String, String)], expected_secret: &str) -> bool {
    let Some((_, value)) = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
    else {
        return false;
    };
    let trimmed = value.trim();
    if trimmed.len() < 7 {
        return false;
    }
    let (scheme, rest) = trimmed.split_at(7);
    if !scheme.eq_ignore_ascii_case("bearer ") {
        return false;
    }
    constant_time_eq(rest.trim().as_bytes(), expected_secret.as_bytes())
}

fn is_hop_by_hop_header(name: &str, connection_tokens: &HashSet<String>) -> bool {
    name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("proxy-authenticate")
        || name.eq_ignore_ascii_case("proxy-authorization")
        || name.eq_ignore_ascii_case("te")
        || name.eq_ignore_ascii_case("trailer")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("upgrade")
        || connection_tokens.contains(&name.to_ascii_lowercase())
}

fn parse_connection_tokens(headers: &[(String, String)]) -> HashSet<String> {
    let mut tokens = HashSet::default();
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("connection") {
            for token in value.split(',') {
                let normalized = token.trim().to_ascii_lowercase();
                if !normalized.is_empty() {
                    tokens.insert(normalized);
                }
            }
        }
    }
    tokens
}

fn parse_response_connection_tokens(headers: &http::HeaderMap) -> HashSet<String> {
    let mut tokens = HashSet::default();
    for value in headers.get_all(http::header::CONNECTION) {
        if let Ok(text) = value.to_str() {
            for token in text.split(',') {
                let normalized = token.trim().to_ascii_lowercase();
                if !normalized.is_empty() {
                    tokens.insert(normalized);
                }
            }
        }
    }
    tokens
}

fn build_upstream_url(base_url: &Url, extra_subpath: &str, request_query: Option<&str>) -> Url {
    let mut url = base_url.clone();
    if !extra_subpath.is_empty() {
        let base_path = url.path().trim_end_matches('/');
        let extra = extra_subpath.trim_start_matches('/');
        let combined = if extra.is_empty() {
            if base_path.is_empty() {
                "/".to_string()
            } else {
                base_path.to_string()
            }
        } else {
            format!("{base_path}/{extra}")
        };
        url.set_path(&combined);
    }
    if let Some(query) = request_query {
        if !query.is_empty() {
            match url.query() {
                Some(existing) if !existing.is_empty() => {
                    let merged = format!("{existing}&{query}");
                    url.set_query(Some(&merged));
                }
                _ => url.set_query(Some(query)),
            }
        }
    }
    url
}

fn build_upstream_request(
    method: &str,
    upstream_url: &Url,
    static_headers: &HashMap<String, String>,
    client_headers: &[(String, String)],
    connection_tokens: &HashSet<String>,
    bearer_token: Option<&str>,
    body: Vec<u8>,
) -> Result<Request<AsyncBody>> {
    let http_method = http::Method::from_bytes(method.as_bytes())
        .with_context(|| format!("invalid HTTP method: {method}"))?;
    let mut builder = Request::builder()
        .method(http_method)
        .uri(upstream_url.as_str());

    let client_header_names: HashSet<String> = client_headers
        .iter()
        .map(|(name, _)| name.to_ascii_lowercase())
        .collect();

    for (name, value) in static_headers {
        if name.eq_ignore_ascii_case("authorization")
            || name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("content-length")
            || is_hop_by_hop_header(name, connection_tokens)
            || client_header_names.contains(&name.to_ascii_lowercase())
        {
            continue;
        }
        builder = builder.header(name.as_str(), value.as_str());
    }

    for (name, value) in client_headers {
        if name.eq_ignore_ascii_case("authorization")
            || name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("expect")
            || is_hop_by_hop_header(name, connection_tokens)
        {
            continue;
        }
        builder = builder.header(name.as_str(), value.as_str());
    }

    if let Some(token) = bearer_token {
        builder = builder.header("Authorization", format!("Bearer {token}"));
    }

    let async_body = if body.is_empty() {
        AsyncBody::empty()
    } else {
        AsyncBody::from(body)
    };
    builder
        .body(async_body)
        .context("failed to build upstream MCP HTTP request")
}

struct ParsedRequestHead {
    method: String,
    target: String,
    http_minor_version: u8,
    headers: Vec<(String, String)>,
}

enum ReadHeadOutcome {
    Eof,
    HeaderTooLarge,
    BadRequest,
    Parsed(ParsedRequestHead),
}

async fn read_request_head(
    stream: &mut TcpStream,
    read_buffer: &mut Vec<u8>,
) -> Result<ReadHeadOutcome> {
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = find_header_end(read_buffer) {
            break position;
        }
        if read_buffer.len() > MAX_HEADER_BYTES {
            return Ok(ReadHeadOutcome::HeaderTooLarge);
        }
        let bytes_read = stream.read(&mut chunk).await?;
        if bytes_read == 0 {
            return Ok(if read_buffer.is_empty() {
                ReadHeadOutcome::Eof
            } else {
                ReadHeadOutcome::BadRequest
            });
        }
        read_buffer.extend_from_slice(&chunk[..bytes_read]);
    };

    if header_end > MAX_HEADER_BYTES {
        return Ok(ReadHeadOutcome::HeaderTooLarge);
    }

    let mut raw_headers = [httparse::EMPTY_HEADER; 128];
    let mut parsed_request = httparse::Request::new(&mut raw_headers);
    let parsed_status = match parsed_request.parse(&read_buffer[..header_end]) {
        Ok(status) => status,
        Err(_) => return Ok(ReadHeadOutcome::BadRequest),
    };
    let consumed = match parsed_status {
        httparse::Status::Complete(consumed) => consumed,
        httparse::Status::Partial => return Ok(ReadHeadOutcome::BadRequest),
    };

    let (Some(method), Some(target), Some(version)) = (
        parsed_request.method,
        parsed_request.path,
        parsed_request.version,
    ) else {
        return Ok(ReadHeadOutcome::BadRequest);
    };

    let mut headers = Vec::with_capacity(parsed_request.headers.len());
    for header in parsed_request.headers {
        let Ok(value) = std::str::from_utf8(header.value) else {
            return Ok(ReadHeadOutcome::BadRequest);
        };
        headers.push((header.name.to_string(), value.trim().to_string()));
    }

    let result = ParsedRequestHead {
        method: method.to_string(),
        target: target.to_string(),
        http_minor_version: version,
        headers,
    };
    read_buffer.drain(..consumed);
    Ok(ReadHeadOutcome::Parsed(result))
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
}

async fn read_crlf_line(stream: &mut TcpStream, read_buffer: &mut Vec<u8>) -> Result<String> {
    let mut chunk = [0u8; 4096];
    let line_end = loop {
        if let Some(position) = read_buffer.windows(2).position(|window| window == b"\r\n") {
            break position;
        }
        if read_buffer.len() > MAX_HEADER_BYTES {
            return Err(anyhow!("chunked header line exceeded limit"));
        }
        let bytes_read = stream.read(&mut chunk).await?;
        if bytes_read == 0 {
            return Err(anyhow!("unexpected EOF while reading chunked request"));
        }
        read_buffer.extend_from_slice(&chunk[..bytes_read]);
    };
    let line_bytes: Vec<u8> = read_buffer.drain(..line_end + 2).collect();
    let line = std::str::from_utf8(&line_bytes[..line_end])
        .context("invalid UTF-8 in chunked request line")?;
    Ok(line.to_string())
}

async fn read_exact_buffered(
    stream: &mut TcpStream,
    read_buffer: &mut Vec<u8>,
    length: usize,
) -> Result<Vec<u8>> {
    let mut chunk = [0u8; 8192];
    while read_buffer.len() < length {
        let bytes_read = stream.read(&mut chunk).await?;
        if bytes_read == 0 {
            return Err(anyhow!("unexpected EOF while reading HTTP request body"));
        }
        read_buffer.extend_from_slice(&chunk[..bytes_read]);
    }
    Ok(read_buffer.drain(..length).collect())
}

enum BodyReadError {
    BadRequest,
    PayloadTooLarge,
    Io(anyhow::Error),
}

async fn read_chunked_body(
    stream: &mut TcpStream,
    read_buffer: &mut Vec<u8>,
) -> std::result::Result<Vec<u8>, BodyReadError> {
    let mut body = Vec::new();
    loop {
        let size_line = read_crlf_line(stream, read_buffer)
            .await
            .map_err(BodyReadError::Io)?;
        let size_token = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size =
            usize::from_str_radix(size_token, 16).map_err(|_| BodyReadError::BadRequest)?;
        if chunk_size == 0 {
            // Drain optional trailing headers until empty CRLF line.
            loop {
                let trailer_line = read_crlf_line(stream, read_buffer)
                    .await
                    .map_err(BodyReadError::Io)?;
                if trailer_line.is_empty() {
                    break;
                }
            }
            return Ok(body);
        }
        if body.len().saturating_add(chunk_size) > MAX_REQUEST_BODY_BYTES {
            return Err(BodyReadError::PayloadTooLarge);
        }
        let chunk_and_crlf = read_exact_buffered(stream, read_buffer, chunk_size + 2)
            .await
            .map_err(BodyReadError::Io)?;
        if &chunk_and_crlf[chunk_size..] != b"\r\n" {
            return Err(BodyReadError::BadRequest);
        }
        body.extend_from_slice(&chunk_and_crlf[..chunk_size]);
    }
}

async fn read_request_body(
    stream: &mut TcpStream,
    read_buffer: &mut Vec<u8>,
    headers: &[(String, String)],
) -> std::result::Result<Vec<u8>, BodyReadError> {
    let is_chunked = headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("transfer-encoding")
            && value
                .split(',')
                .any(|encoding| encoding.trim().eq_ignore_ascii_case("chunked"))
    });
    if is_chunked {
        return read_chunked_body(stream, read_buffer).await;
    }

    let mut content_length: Option<usize> = None;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-length") {
            let parsed = value
                .trim()
                .parse::<usize>()
                .map_err(|_| BodyReadError::BadRequest)?;
            if let Some(existing) = content_length {
                if existing != parsed {
                    return Err(BodyReadError::BadRequest);
                }
            } else {
                content_length = Some(parsed);
            }
        }
    }

    let Some(length) = content_length else {
        return Ok(Vec::new());
    };
    if length > MAX_REQUEST_BODY_BYTES {
        return Err(BodyReadError::PayloadTooLarge);
    }
    if length == 0 {
        return Ok(Vec::new());
    }
    read_exact_buffered(stream, read_buffer, length)
        .await
        .map_err(BodyReadError::Io)
}

async fn write_simple_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    message: &str,
    close_connection: bool,
) -> Result<()> {
    let connection_value = if close_connection {
        "close"
    } else {
        "keep-alive"
    };
    let response_head = format!(
        "HTTP/1.1 {status_code} {reason}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: {connection_value}\r\n\r\n",
        message.len()
    );
    stream.write_all(response_head.as_bytes()).await?;
    if !message.is_empty() {
        stream.write_all(message.as_bytes()).await?;
    }
    stream.flush().await?;
    Ok(())
}

enum ProviderWaitOutcome {
    Ready(Arc<dyn OAuthTokenProvider>),
    Unavailable { timed_out: bool },
    ClientDisconnected,
}

enum After401TokenOutcome {
    Refreshed(String),
    Unavailable,
    ClientDisconnected,
}

async fn wait_for_route_provider(
    route: &ProxyRoute,
    skip_provider: Option<&Arc<dyn OAuthTokenProvider>>,
    stream_reader: &mut TcpStream,
    read_buffer: &mut Vec<u8>,
    client_wants_close: bool,
    timeout: Duration,
    shutdown_rx: &async_channel::Receiver<()>,
) -> ProviderWaitOutcome {
    let deadline = Instant::now() + timeout;
    let mut logged_waiting = false;
    let mut peer_probe_buffer = [0u8; 4096];
    let mut discarded_peer_bytes = 0usize;

    loop {
        let local_lookup = match route.shared_providers.lookup_or_subscribe(&route.server_id) {
            SharedOAuthProviderLookup::Ready(provider)
                if skip_provider.is_some_and(|skip| Arc::ptr_eq(&provider, skip)) =>
            {
                SharedOAuthProviderLookup::Unavailable
            }
            other => other,
        };

        let rx = match local_lookup {
            SharedOAuthProviderLookup::Ready(provider) => {
                return ProviderWaitOutcome::Ready(provider);
            }
            SharedOAuthProviderLookup::Authenticating(rx) => rx,
            SharedOAuthProviderLookup::Unavailable => {
                match route.url_providers.lookup_or_subscribe(&route.upstream_url) {
                    SharedOAuthProviderLookup::Ready(provider)
                        if skip_provider.is_some_and(|skip| Arc::ptr_eq(&provider, skip)) =>
                    {
                        return ProviderWaitOutcome::Unavailable { timed_out: false };
                    }
                    SharedOAuthProviderLookup::Ready(provider) => {
                        return ProviderWaitOutcome::Ready(provider);
                    }
                    SharedOAuthProviderLookup::Authenticating(rx) => rx,
                    SharedOAuthProviderLookup::Unavailable => {
                        return ProviderWaitOutcome::Unavailable { timed_out: false };
                    }
                }
            }
        };

        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return ProviderWaitOutcome::Unavailable { timed_out: true };
        };

        if !logged_waiting {
            logged_waiting = true;
            log::info!(
                "MCP OAuth proxy waiting up to {}s for in-progress OAuth authentication for '{}'",
                timeout.as_secs(),
                route.server_id
            );
        }

        let mut state_changed = std::pin::pin!(rx.recv().fuse());
        #[allow(
            clippy::disallowed_methods,
            reason = "runs on the dedicated mcp-oauth-proxy smol::Executor thread outside GPUI's scheduler"
        )]
        let mut timer = std::pin::pin!(smol::Timer::after(remaining).fuse());
        loop {
            let can_poll_peer = if client_wants_close {
                discarded_peer_bytes < MAX_HEADER_BYTES
            } else {
                read_buffer.len() < MAX_HEADER_BYTES
            };
            if !can_poll_peer {
                select_biased! {
                    _ = shutdown_rx.recv().fuse() => {
                        return ProviderWaitOutcome::Unavailable { timed_out: false };
                    }
                    _ = state_changed => break,
                    _ = timer => return ProviderWaitOutcome::Unavailable { timed_out: true },
                }
            }
            select_biased! {
                _ = shutdown_rx.recv().fuse() => {
                    return ProviderWaitOutcome::Unavailable { timed_out: false };
                }
                _ = state_changed => break,
                _ = timer => return ProviderWaitOutcome::Unavailable { timed_out: true },
                peer_read = stream_reader.read(&mut peer_probe_buffer).fuse() => {
                    match peer_read {
                        Ok(0) | Err(_) => return ProviderWaitOutcome::ClientDisconnected,
                        Ok(bytes_from_peer) => {
                            if client_wants_close {
                                discarded_peer_bytes =
                                    discarded_peer_bytes.saturating_add(bytes_from_peer);
                            } else {
                                read_buffer.extend_from_slice(
                                    &peer_probe_buffer[..bytes_from_peer],
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

async fn resolve_proactive_token(
    provider: &Arc<dyn OAuthTokenProvider>,
    server_id: &ContextServerId,
) -> Option<String> {
    if let Some(token) = provider.access_token() {
        return Some(token);
    }
    match provider.try_refresh_for_token(None).await {
        Ok(true) => provider.access_token(),
        Ok(false) => None,
        Err(error) => {
            log::warn!(
                "MCP OAuth proxy proactive refresh failed for '{}': {error:#}",
                server_id
            );
            None
        }
    }
}

async fn resolve_refreshed_token_after_401(
    route: &ProxyRoute,
    previous_provider: &Arc<dyn OAuthTokenProvider>,
    failed_token: Option<&str>,
    stream_reader: &mut TcpStream,
    read_buffer: &mut Vec<u8>,
    client_wants_close: bool,
    auth_wait_timeout: Duration,
    shutdown_rx: &async_channel::Receiver<()>,
) -> After401TokenOutcome {
    match route.shared_providers.lookup_or_subscribe(&route.server_id) {
        SharedOAuthProviderLookup::Ready(latest_provider)
            if !Arc::ptr_eq(&latest_provider, previous_provider) =>
        {
            if let Some(token) = resolve_proactive_token(&latest_provider, &route.server_id).await {
                return After401TokenOutcome::Refreshed(token);
            }
        }
        SharedOAuthProviderLookup::Ready(same_provider) => {
            // When `failed_token` is `None`, proactive refresh on `same_provider` already ran and
            // failed before sending the unauthenticated request; retrying it immediately would
            // double refresh calls and log duplicate failures.
            if failed_token.is_some() {
                match same_provider.try_refresh_for_token(failed_token).await {
                    Ok(true) => {
                        if let Some(token) = same_provider.access_token() {
                            return After401TokenOutcome::Refreshed(token);
                        }
                    }
                    Ok(false) => {}
                    Err(error) => {
                        log::warn!(
                            "MCP OAuth proxy 401 token refresh failed for '{}': {error:#}",
                            route.server_id
                        );
                    }
                }
            }
        }
        SharedOAuthProviderLookup::Authenticating(_) | SharedOAuthProviderLookup::Unavailable => {}
    }

    match wait_for_route_provider(
        route,
        Some(previous_provider),
        stream_reader,
        read_buffer,
        client_wants_close,
        auth_wait_timeout,
        shutdown_rx,
    )
    .await
    {
        ProviderWaitOutcome::Ready(replacement_provider) => {
            match resolve_proactive_token(&replacement_provider, &route.server_id).await {
                Some(token) => After401TokenOutcome::Refreshed(token),
                None => After401TokenOutcome::Unavailable,
            }
        }
        ProviderWaitOutcome::ClientDisconnected => After401TokenOutcome::ClientDisconnected,
        ProviderWaitOutcome::Unavailable { .. } => After401TokenOutcome::Unavailable,
    }
}

enum StreamReadOutcome {
    UpstreamChunk(std::io::Result<usize>),
    ClientDisconnected,
}

async fn handle_connection(
    stream: TcpStream,
    routes: Arc<RwLock<HashMap<String, Arc<ProxyRoute>>>>,
    auth_wait_timeout_ms: Arc<AtomicU64>,
    shutdown_rx: async_channel::Receiver<()>,
) -> Result<()> {
    stream.set_nodelay(true).log_err();
    let mut stream_reader = stream.clone();
    let mut stream_writer = stream;
    let mut read_buffer = Vec::new();

    loop {
        let head = match read_request_head(&mut stream_reader, &mut read_buffer).await? {
            ReadHeadOutcome::Eof => break,
            ReadHeadOutcome::HeaderTooLarge => {
                write_simple_response(
                    &mut stream_writer,
                    431,
                    "Request Header Fields Too Large",
                    "Request headers too large",
                    true,
                )
                .await?;
                break;
            }
            ReadHeadOutcome::BadRequest => {
                write_simple_response(
                    &mut stream_writer,
                    400,
                    "Bad Request",
                    "Malformed HTTP request",
                    true,
                )
                .await?;
                break;
            }
            ReadHeadOutcome::Parsed(parsed) => parsed,
        };

        let connection_tokens = parse_connection_tokens(&head.headers);
        let client_wants_close = if head.http_minor_version == 0 {
            !connection_tokens.contains("keep-alive")
        } else {
            connection_tokens.contains("close")
        };

        let expects_continue = head.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("expect") && value.eq_ignore_ascii_case("100-continue")
        });
        if expects_continue {
            stream_writer
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .await?;
            stream_writer.flush().await?;
        }

        let body =
            match read_request_body(&mut stream_reader, &mut read_buffer, &head.headers).await {
                Ok(body) => body,
                Err(BodyReadError::BadRequest) => {
                    write_simple_response(
                        &mut stream_writer,
                        400,
                        "Bad Request",
                        "Malformed HTTP request body",
                        true,
                    )
                    .await?;
                    break;
                }
                Err(BodyReadError::PayloadTooLarge) => {
                    write_simple_response(
                        &mut stream_writer,
                        413,
                        "Payload Too Large",
                        "HTTP request body exceeds proxy limit",
                        true,
                    )
                    .await?;
                    break;
                }
                Err(BodyReadError::Io(error)) => return Err(error),
            };

        if head.method.eq_ignore_ascii_case("OPTIONS") {
            write_simple_response(
                &mut stream_writer,
                403,
                "Forbidden",
                "Forbidden",
                client_wants_close,
            )
            .await?;
            if client_wants_close {
                break;
            }
            continue;
        }

        let (request_path, request_query) = match head.target.split_once('?') {
            Some((path, query)) => (path, Some(query)),
            None => (head.target.as_str(), None),
        };

        let Some(route_rest) = request_path.strip_prefix("/mcp/") else {
            write_simple_response(
                &mut stream_writer,
                404,
                "Not Found",
                "Unknown MCP OAuth proxy route",
                client_wants_close,
            )
            .await?;
            if client_wants_close {
                break;
            }
            continue;
        };

        let (route_id, extra_subpath) = match route_rest.find('/') {
            Some(slash_index) => (&route_rest[..slash_index], &route_rest[slash_index..]),
            None => (route_rest, ""),
        };

        let route = routes.read().get(route_id).cloned();
        let Some(route) = route else {
            write_simple_response(
                &mut stream_writer,
                404,
                "Not Found",
                "Unknown MCP OAuth proxy route",
                client_wants_close,
            )
            .await?;
            if client_wants_close {
                break;
            }
            continue;
        };

        if !verify_bearer_secret(&head.headers, &route.proxy_secret) {
            log::warn!(
                "MCP OAuth proxy rejected request for '{}' due to invalid proxy bearer secret",
                route.server_id
            );
            write_simple_response(
                &mut stream_writer,
                401,
                "Unauthorized",
                "Unauthorized",
                client_wants_close,
            )
            .await?;
            if client_wants_close {
                break;
            }
            continue;
        }

        let auth_wait_timeout = Duration::from_millis(auth_wait_timeout_ms.load(Ordering::Acquire));
        let mut active_provider = match wait_for_route_provider(
            &route,
            None,
            &mut stream_reader,
            &mut read_buffer,
            client_wants_close,
            auth_wait_timeout,
            &shutdown_rx,
        )
        .await
        {
            ProviderWaitOutcome::Ready(provider) => provider,
            ProviderWaitOutcome::ClientDisconnected => break,
            ProviderWaitOutcome::Unavailable { timed_out } => {
                if timed_out {
                    log::warn!(
                        "MCP OAuth proxy timed out waiting for OAuth authentication for '{}'; returning 401",
                        route.server_id
                    );
                } else {
                    log::warn!(
                        "MCP OAuth proxy has no active OAuth provider for '{}'; returning 401",
                        route.server_id
                    );
                }
                write_simple_response(
                    &mut stream_writer,
                    401,
                    "Unauthorized",
                    "MCP server OAuth session unavailable; sign in again in Zed",
                    client_wants_close,
                )
                .await?;
                if client_wants_close {
                    break;
                }
                continue;
            }
        };

        let upstream_url = build_upstream_url(&route.upstream_url, extra_subpath, request_query);
        let mut initial_token = resolve_proactive_token(&active_provider, &route.server_id).await;
        if initial_token.is_none() {
            match wait_for_route_provider(
                &route,
                Some(&active_provider),
                &mut stream_reader,
                &mut read_buffer,
                client_wants_close,
                auth_wait_timeout,
                &shutdown_rx,
            )
            .await
            {
                ProviderWaitOutcome::Ready(replacement_provider) => {
                    if let Some(token) =
                        resolve_proactive_token(&replacement_provider, &route.server_id).await
                    {
                        active_provider = replacement_provider;
                        initial_token = Some(token);
                    }
                }
                ProviderWaitOutcome::ClientDisconnected => break,
                ProviderWaitOutcome::Unavailable { .. } => {}
            }
        }

        let initial_request = build_upstream_request(
            &head.method,
            &upstream_url,
            &route.static_headers,
            &head.headers,
            &connection_tokens,
            initial_token.as_deref(),
            body.clone(),
        )?;

        let mut upstream_response = match route.http_client.send(initial_request).await {
            Ok(response) => response,
            Err(error) => {
                log::warn!(
                    "Loopback MCP OAuth proxy upstream request failed for '{}': {error:#}",
                    route.server_id
                );
                write_simple_response(
                    &mut stream_writer,
                    502,
                    "Bad Gateway",
                    "Upstream MCP server request failed",
                    client_wants_close,
                )
                .await?;
                if client_wants_close {
                    break;
                }
                continue;
            }
        };

        if upstream_response.status().as_u16() == 401 {
            match resolve_refreshed_token_after_401(
                &route,
                &active_provider,
                initial_token.as_deref(),
                &mut stream_reader,
                &mut read_buffer,
                client_wants_close,
                auth_wait_timeout,
                &shutdown_rx,
            )
            .await
            {
                After401TokenOutcome::Refreshed(refreshed_token) => {
                    log::info!(
                        "MCP OAuth proxy refreshed bearer token for '{}' after 401; retrying request",
                        route.server_id
                    );
                    let retry_request = build_upstream_request(
                        &head.method,
                        &upstream_url,
                        &route.static_headers,
                        &head.headers,
                        &connection_tokens,
                        Some(&refreshed_token),
                        body,
                    )?;
                    match route.http_client.send(retry_request).await {
                        Ok(retry_response) => {
                            if retry_response.status().as_u16() == 401 {
                                log::warn!(
                                    "MCP OAuth proxy upstream still returned 401 for '{}' after refreshing bearer token",
                                    route.server_id
                                );
                            }
                            upstream_response = retry_response;
                        }
                        Err(error) => {
                            log::warn!(
                                "Loopback MCP OAuth proxy upstream retry failed for '{}': {error:#}",
                                route.server_id
                            );
                            write_simple_response(
                                &mut stream_writer,
                                502,
                                "Bad Gateway",
                                "Upstream MCP server request failed after OAuth refresh",
                                client_wants_close,
                            )
                            .await?;
                            if client_wants_close {
                                break;
                            }
                            continue;
                        }
                    }
                }
                After401TokenOutcome::ClientDisconnected => break,
                After401TokenOutcome::Unavailable => {
                    log::warn!(
                        "MCP OAuth proxy could not refresh bearer token for '{}' after upstream 401; forwarding 401",
                        route.server_id
                    );
                }
            }
        }

        let status = upstream_response.status();
        let status_code = status.as_u16();
        let reason = status.canonical_reason().unwrap_or("");
        let response_connection_tokens =
            parse_response_connection_tokens(upstream_response.headers());

        let no_body = head.method.eq_ignore_ascii_case("HEAD")
            || matches!(status_code, 100..=199 | 204 | 304);
        let known_zero_length = upstream_response
            .headers()
            .get(http::header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.trim() == "0");

        let use_chunked = !no_body && !known_zero_length && head.http_minor_version >= 1;
        let force_close = client_wants_close || (!no_body && !known_zero_length && !use_chunked);

        let mut header_bytes = format!("HTTP/1.1 {status_code} {reason}\r\n").into_bytes();
        for (name, value) in upstream_response.headers() {
            let name_str = name.as_str();
            if is_hop_by_hop_header(name_str, &response_connection_tokens)
                || name_str.eq_ignore_ascii_case("content-length")
            {
                continue;
            }
            if let Ok(value_str) = value.to_str() {
                header_bytes.extend_from_slice(name_str.as_bytes());
                header_bytes.extend_from_slice(b": ");
                header_bytes.extend_from_slice(value_str.as_bytes());
                header_bytes.extend_from_slice(b"\r\n");
            }
        }
        if !no_body {
            if known_zero_length {
                header_bytes.extend_from_slice(b"Content-Length: 0\r\n");
            } else if use_chunked {
                header_bytes.extend_from_slice(b"Transfer-Encoding: chunked\r\n");
            }
        }
        if force_close {
            header_bytes.extend_from_slice(b"Connection: close\r\n\r\n");
        } else {
            header_bytes.extend_from_slice(b"Connection: keep-alive\r\n\r\n");
        }

        stream_writer.write_all(&header_bytes).await?;
        stream_writer.flush().await?;

        let mut client_disconnected = false;
        if !no_body && !known_zero_length {
            let mut chunk_buffer = [0u8; STREAM_CHUNK_BYTES];
            let mut peer_probe_buffer = [0u8; 4096];
            let mut discarded_peer_bytes = 0usize;
            let body_reader = upstream_response.body_mut();
            loop {
                let outcome = {
                    let mut body_read = std::pin::pin!(body_reader.read(&mut chunk_buffer).fuse());
                    loop {
                        // Watch the client read half while upstream is idle so disconnected SSE
                        // clients promptly drop the upstream stream and release the connection slot.
                        let can_poll_peer = if force_close {
                            discarded_peer_bytes < MAX_HEADER_BYTES
                        } else {
                            read_buffer.len() < MAX_HEADER_BYTES
                        };
                        if !can_poll_peer {
                            break StreamReadOutcome::UpstreamChunk(body_read.await);
                        }
                        select_biased! {
                            result = body_read => break StreamReadOutcome::UpstreamChunk(result),
                            peer_read = stream_reader.read(&mut peer_probe_buffer).fuse() => {
                                match peer_read {
                                    Ok(0) | Err(_) => break StreamReadOutcome::ClientDisconnected,
                                    Ok(bytes_from_peer) => {
                                        if force_close {
                                            discarded_peer_bytes = discarded_peer_bytes
                                                .saturating_add(bytes_from_peer);
                                        } else {
                                            read_buffer.extend_from_slice(
                                                &peer_probe_buffer[..bytes_from_peer],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                };

                let bytes_read = match outcome {
                    StreamReadOutcome::ClientDisconnected => {
                        client_disconnected = true;
                        break;
                    }
                    StreamReadOutcome::UpstreamChunk(result) => result?,
                };

                if bytes_read == 0 {
                    if use_chunked {
                        stream_writer.write_all(b"0\r\n\r\n").await?;
                        stream_writer.flush().await?;
                    }
                    break;
                }
                if use_chunked {
                    let prefix = format!("{bytes_read:x}\r\n");
                    stream_writer.write_all(prefix.as_bytes()).await?;
                    stream_writer.write_all(&chunk_buffer[..bytes_read]).await?;
                    stream_writer.write_all(b"\r\n").await?;
                } else {
                    stream_writer.write_all(&chunk_buffer[..bytes_read]).await?;
                }
                stream_writer.flush().await?;
            }
        }

        if client_disconnected || force_close {
            break;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use gpui::TestAppContext;
    use http_client::{FakeHttpClient, Response};
    use project::Project;
    use project::context_server_store::ContextServerStatus;
    use std::io::{Read as _, Write as _};
    use std::net::TcpStream as StdTcpStream;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::{Duration, Instant};

    struct RotatingTestOAuthProvider {
        token: Mutex<Option<String>>,
        next_tokens: Mutex<Vec<String>>,
        refresh_calls: AtomicUsize,
    }

    impl RotatingTestOAuthProvider {
        fn new(initial: Option<&str>, next_tokens: Vec<&str>) -> Self {
            Self {
                token: Mutex::new(initial.map(String::from)),
                next_tokens: Mutex::new(next_tokens.into_iter().rev().map(String::from).collect()),
                refresh_calls: AtomicUsize::new(0),
            }
        }

        fn expire_current(&self) {
            *self.token.lock() = None;
        }

        fn refresh_count(&self) -> usize {
            self.refresh_calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl OAuthTokenProvider for RotatingTestOAuthProvider {
        fn access_token(&self) -> Option<String> {
            self.token.lock().clone()
        }

        async fn try_refresh(&self) -> Result<bool> {
            self.refresh_calls.fetch_add(1, Ordering::SeqCst);
            let next = self.next_tokens.lock().pop();
            if let Some(next_token) = next {
                *self.token.lock() = Some(next_token);
                Ok(true)
            } else {
                Ok(false)
            }
        }

        async fn try_refresh_for_token(&self, failed_token: Option<&str>) -> Result<bool> {
            let current = self.token.lock().clone();
            if let Some(current_token) = current {
                let already_rotated = match failed_token {
                    Some(failed) => current_token != failed,
                    None => true,
                };
                if already_rotated {
                    return Ok(true);
                }
            }
            self.try_refresh().await
        }
    }

    fn send_raw_http_request(
        port: u16,
        raw_request: &[u8],
    ) -> (u16, HashMap<String, String>, String) {
        let mut stream =
            StdTcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect to loopback proxy");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");
        stream
            .write_all(raw_request)
            .expect("write raw HTTP request");
        stream.flush().expect("flush request");

        let mut response_bytes = Vec::new();
        stream
            .read_to_end(&mut response_bytes)
            .expect("read proxy response");
        parse_http_response(&response_bytes)
    }

    fn parse_http_response(raw: &[u8]) -> (u16, HashMap<String, String>, String) {
        let header_end = find_header_end(raw).expect("response must have header delimiter");
        let header_text = std::str::from_utf8(&raw[..header_end - 4]).expect("UTF-8 headers");
        let mut lines = header_text.split("\r\n");
        let status_line = lines.next().expect("status line");
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status code");
        let mut headers = HashMap::default();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
            }
        }
        let body_bytes = &raw[header_end..];
        let decoded_body = if headers
            .get("transfer-encoding")
            .is_some_and(|value| value.eq_ignore_ascii_case("chunked"))
        {
            decode_chunked_bytes(body_bytes)
        } else {
            body_bytes.to_vec()
        };
        (
            status_code,
            headers,
            String::from_utf8(decoded_body).expect("UTF-8 body"),
        )
    }

    fn decode_chunked_bytes(mut remaining: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        loop {
            let line_end = remaining
                .windows(2)
                .position(|window| window == b"\r\n")
                .expect("chunk size CRLF");
            let size_hex = std::str::from_utf8(&remaining[..line_end]).expect("chunk size UTF-8");
            let chunk_size = usize::from_str_radix(size_hex.trim(), 16).expect("valid hex size");
            remaining = &remaining[line_end + 2..];
            if chunk_size == 0 {
                break;
            }
            output.extend_from_slice(&remaining[..chunk_size]);
            remaining = &remaining[chunk_size + 2..];
        }
        output
    }

    #[gpui::test]
    async fn test_proxy_proactively_refreshes_expired_token_and_retries_401(
        cx: &mut TestAppContext,
    ) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let seen_requests: Arc<Mutex<Vec<(String, Option<String>, Option<String>, String)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let seen_for_http = seen_requests.clone();

        let fake_http = FakeHttpClient::create(move |mut request| {
            let seen = seen_for_http.clone();
            async move {
                let uri = request.uri().to_string();
                let auth = request
                    .headers()
                    .get("authorization")
                    .and_then(|value| value.to_str().ok())
                    .map(String::from);
                let session_id = request
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|value| value.to_str().ok())
                    .map(String::from);
                let mut body = String::new();
                request.body_mut().read_to_string(&mut body).await?;
                seen.lock()
                    .push((uri, auth.clone(), session_id, body.clone()));

                match auth.as_deref() {
                    Some("Bearer token-v1") => Ok(Response::builder()
                        .status(200)
                        .header("Content-Type", "application/json")
                        .header("Mcp-Session-Id", "cf-session-1")
                        .body(AsyncBody::from(format!(r#"{{"ok":true,"echo":{body}}}"#)))
                        .unwrap()),
                    Some("Bearer token-v2") => {
                        // Simulate early revocation so proxy must refresh to token-v3 and retry!
                        Ok(Response::builder()
                            .status(401)
                            .header("WWW-Authenticate", "Bearer error=\"invalid_token\"")
                            .body(AsyncBody::from("Unauthorized"))
                            .unwrap())
                    }
                    Some("Bearer token-v3") => Ok(Response::builder()
                        .status(200)
                        .header("Content-Type", "application/json")
                        .body(AsyncBody::from(format!(
                            r#"{{"recovered":true,"echo":{body}}}"#
                        )))
                        .unwrap()),
                    other => Ok(Response::builder()
                        .status(401)
                        .body(AsyncBody::from(format!("Unexpected auth: {other:?}")))
                        .unwrap()),
                }
            }
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project = Project::test(fs, [], cx).await;
        let context_server_store =
            project.read_with(cx, |project, _| project.context_server_store());

        let provider = Arc::new(RotatingTestOAuthProvider::new(
            Some("token-v1"),
            vec!["token-v2", "token-v3"],
        ));
        let provider_handle: Arc<dyn OAuthTokenProvider> = provider.clone();
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.cloudflare.com/mcp",
                HashMap::from_iter([("X-Static-Config".to_string(), "kept".to_string())]),
                Some(provider_handle),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (proxy_url, proxy_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("cloudflare")),
                Url::parse("https://mcp.cloudflare.com/mcp").unwrap(),
                HashMap::from_iter([("X-Static-Config".to_string(), "kept".to_string())]),
            )
            .expect("register loopback proxy route")
        });
        let port = proxy_url.port().expect("loopback port");
        let path = proxy_url.path();

        // 1. Reject missing or wrong local proxy bearer token without calling upstream.
        let (unauth_status, _, _) = send_raw_http_request(
            port,
            format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer wrong-secret\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            )
            .as_bytes(),
        );
        assert_eq!(unauth_status, 401);
        assert!(seen_requests.lock().is_empty());

        // 2. Reject CORS preflight OPTIONS with 403 and zero CORS headers.
        let (options_status, options_headers, _) = send_raw_http_request(
            port,
            format!(
                "OPTIONS {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        );
        assert_eq!(options_status, 403);
        assert!(!options_headers.contains_key("access-control-allow-origin"));

        // 3. Initial request succeeds with token-v1 and preserves headers.
        let body_one = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
        let (status_one, headers_one, resp_one) = send_raw_http_request(
            port,
            format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_one}",
                body_one.len()
            )
            .as_bytes(),
        );
        assert_eq!(status_one, 200);
        assert_eq!(
            headers_one.get("mcp-session-id").map(String::as_str),
            Some("cf-session-1")
        );
        assert!(resp_one.contains(r#""ok":true"#));
        assert_eq!(provider.refresh_count(), 0);

        // 4. Simulate 1h expiry of token-v1, then reactive 401 on token-v2 -> automatic retry with token-v3!
        //    Also send body using Transfer-Encoding: chunked to verify chunked request decoding.
        provider.expire_current();
        let body_two = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
        let chunked_request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nMcp-Session-Id: cf-session-1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{body_two}\r\n0\r\n\r\n",
            body_two.len()
        );
        let (status_two, _, resp_two) = send_raw_http_request(port, chunked_request.as_bytes());
        assert_eq!(status_two, 200);
        assert!(resp_two.contains(r#""recovered":true"#));
        assert!(resp_two.contains(r#""method":"tools/list""#));
        assert_eq!(provider.refresh_count(), 2);

        let recorded = seen_requests.lock().clone();
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[0].1.as_deref(), Some("Bearer token-v1"));
        assert_eq!(recorded[1].1.as_deref(), Some("Bearer token-v2"));
        assert_eq!(recorded[1].2.as_deref(), Some("cf-session-1"));
        assert_eq!(recorded[1].3, body_two);
        assert_eq!(recorded[2].1.as_deref(), Some("Bearer token-v3"));
        assert_eq!(recorded[2].2.as_deref(), Some("cf-session-1"));
        assert_eq!(recorded[2].3, body_two);

        // 5. Simulate live re-authentication in Zed replacing the server's provider:
        //    existing proxy URL automatically uses the new provider on the next request!
        let reauthed_provider: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("token-v1"), vec![]));
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.cloudflare.com/mcp",
                HashMap::default(),
                Some(reauthed_provider),
                ContextServerStatus::Running,
                cx,
            );
        });
        let body_three = r#"{"jsonrpc":"2.0","id":3,"method":"ping"}"#;
        let (status_three, _, resp_three) = send_raw_http_request(
            port,
            format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_three}",
                body_three.len()
            )
            .as_bytes(),
        );
        assert_eq!(status_three, 200);
        assert!(resp_three.contains(r#""ok":true"#));
    }

    #[gpui::test]
    async fn test_proxy_streams_sse_and_reuses_keep_alive_connection(cx: &mut TestAppContext) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let fake_http = FakeHttpClient::create(|request| async move {
            let accept = request
                .headers()
                .get("accept")
                .and_then(|value| value.to_str().ok())
                .unwrap_or("");
            if accept.contains("text/event-stream") {
                Ok(Response::builder()
                    .status(200)
                    .header("Content-Type", "text/event-stream")
                    .body(AsyncBody::from(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1}\n\n",
                    ))
                    .unwrap())
            } else {
                Ok(Response::builder()
                    .status(202)
                    .header("Content-Length", "0")
                    .body(AsyncBody::empty())
                    .unwrap())
            }
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project = Project::test(fs, [], cx).await;
        let context_server_store =
            project.read_with(cx, |project, _| project.context_server_store());

        let provider: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("sse-token"), vec![]));
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "stream-mcp",
                "https://mcp.stream.example/mcp",
                HashMap::default(),
                Some(provider),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (proxy_url, proxy_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("stream-mcp")),
                Url::parse("https://mcp.stream.example/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register stream proxy route")
        });
        let port = proxy_url.port().expect("loopback port");
        let path = proxy_url.path();

        // Send TWO requests over the SAME HTTP/1.1 keep-alive TCP stream:
        // 1) 202 Accepted notification (Content-Length: 0)
        // 2) 200 OK SSE response (Transfer-Encoding: chunked) with Connection: close
        let mut stream =
            StdTcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect keep-alive stream");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");
        let req1 = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Length: 2\r\n\r\n{{}}"
        );
        let req2 = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req1.as_bytes()).unwrap();
        stream.write_all(req2.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8(raw).expect("UTF-8 HTTP stream");
        assert!(text.starts_with("HTTP/1.1 202 Accepted\r\n"), "got: {text}");
        assert!(text.contains("Content-Length: 0\r\n"), "got: {text}");
        assert!(text.contains("HTTP/1.1 200 OK\r\n"), "got: {text}");
        assert!(
            text.contains("content-type: text/event-stream\r\n")
                || text.contains("Content-Type: text/event-stream\r\n"),
            "got: {text}"
        );
        assert!(
            text.contains("event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1}\n\n"),
            "got: {text}"
        );
    }

    struct IdleSseBodyState {
        initial_chunk: Vec<u8>,
        wakers: Vec<std::task::Waker>,
    }

    struct IdleSseBody {
        state: Mutex<IdleSseBodyState>,
        dropped: Arc<AtomicBool>,
    }

    impl IdleSseBody {
        fn new(initial_chunk: &[u8], dropped: Arc<AtomicBool>) -> Self {
            Self {
                state: Mutex::new(IdleSseBodyState {
                    initial_chunk: initial_chunk.to_vec(),
                    wakers: Vec::new(),
                }),
                dropped,
            }
        }
    }

    impl Drop for IdleSseBody {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl futures::AsyncRead for IdleSseBody {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
            buffer: &mut [u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            let mut state = self.state.lock();
            if !state.initial_chunk.is_empty() {
                let copy_length = state.initial_chunk.len().min(buffer.len());
                buffer[..copy_length].copy_from_slice(&state.initial_chunk[..copy_length]);
                state.initial_chunk.drain(..copy_length);
                return std::task::Poll::Ready(Ok(copy_length));
            }
            state.wakers.push(cx.waker().clone());
            std::task::Poll::Pending
        }
    }

    #[gpui::test]
    async fn test_proxy_re_registration_updates_route_in_place_without_404(
        cx: &mut TestAppContext,
    ) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let seen_requests: Arc<Mutex<Vec<(String, Option<String>, Option<String>)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let seen_for_http = seen_requests.clone();

        let fake_http = FakeHttpClient::create(move |request| {
            let seen = seen_for_http.clone();
            async move {
                let uri = request.uri().to_string();
                let config_version = request
                    .headers()
                    .get("x-config-version")
                    .and_then(|value| value.to_str().ok())
                    .map(String::from);
                let extra_header = request
                    .headers()
                    .get("x-extra-header")
                    .and_then(|value| value.to_str().ok())
                    .map(String::from);
                seen.lock()
                    .push((uri.clone(), config_version, extra_header));

                Ok(Response::builder()
                    .status(200)
                    .header("Content-Type", "application/json")
                    .body(AsyncBody::from(format!(r#"{{"uri":"{uri}"}}"#)))
                    .unwrap())
            }
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project = Project::test(fs, [], cx).await;
        let context_server_store =
            project.read_with(cx, |project, _| project.context_server_store());

        let provider: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("oauth-token"), vec![]));
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp-v1.example/mcp",
                HashMap::from_iter([("X-Config-Version".to_string(), "v1".to_string())]),
                Some(provider),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (initial_url, initial_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("cloudflare")),
                Url::parse("https://mcp-v1.example/mcp").unwrap(),
                HashMap::from_iter([("X-Config-Version".to_string(), "v1".to_string())]),
            )
            .expect("register initial route")
        });

        let port = initial_url.port().expect("loopback port");
        let path = initial_url.path().to_string();

        let (status_before, _, body_before) = send_raw_http_request(
            port,
            format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {initial_secret}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            )
            .as_bytes(),
        );
        assert_eq!(status_before, 200);
        assert!(body_before.contains("https://mcp-v1.example/mcp"));

        let (updated_url, updated_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("cloudflare")),
                Url::parse("https://mcp-v2.example/v2/mcp").unwrap(),
                HashMap::from_iter([
                    ("X-Config-Version".to_string(), "v2".to_string()),
                    ("X-Extra-Header".to_string(), "added".to_string()),
                ]),
            )
            .expect("re-register route with updated config")
        });

        assert_eq!(updated_url, initial_url);
        assert_eq!(updated_secret, initial_secret);

        let (status_after, _, body_after) = send_raw_http_request(
            port,
            format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {initial_secret}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            )
            .as_bytes(),
        );
        assert_eq!(status_after, 200);
        assert!(body_after.contains("https://mcp-v2.example/v2/mcp"));

        let recorded = seen_requests.lock().clone();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, "https://mcp-v1.example/mcp");
        assert_eq!(recorded[0].1.as_deref(), Some("v1"));
        assert_eq!(recorded[0].2, None);
        assert_eq!(recorded[1].0, "https://mcp-v2.example/v2/mcp");
        assert_eq!(recorded[1].1.as_deref(), Some("v2"));
        assert_eq!(recorded[1].2.as_deref(), Some("added"));

        cx.read(|cx| {
            let proxy = cx.global::<McpOAuthProxy>();
            assert_eq!(proxy.routes.read().len(), 1);
            assert_eq!(proxy.route_index.lock().len(), 1);
        });
    }

    #[gpui::test]
    async fn test_proxy_cleans_up_idle_sse_stream_on_client_disconnect(cx: &mut TestAppContext) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let sse_body_dropped = Arc::new(AtomicBool::new(false));
        let sse_body_dropped_for_http = sse_body_dropped.clone();

        let fake_http = FakeHttpClient::create(move |request| {
            let dropped = sse_body_dropped_for_http.clone();
            async move {
                let accept = request
                    .headers()
                    .get("accept")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("");
                if accept.contains("text/event-stream") {
                    Ok(Response::builder()
                        .status(200)
                        .header("Content-Type", "text/event-stream")
                        .body(AsyncBody::from_reader(IdleSseBody::new(
                            b"event: ready\ndata: ok\n\n",
                            dropped,
                        )))
                        .unwrap())
                } else {
                    Ok(Response::builder()
                        .status(200)
                        .header("Content-Type", "application/json")
                        .body(AsyncBody::from(r#"{"pong":true}"#))
                        .unwrap())
                }
            }
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project = Project::test(fs, [], cx).await;
        let context_server_store =
            project.read_with(cx, |project, _| project.context_server_store());

        let provider: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("sse-token"), vec![]));
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "sse-server",
                "https://mcp.sse.example/mcp",
                HashMap::default(),
                Some(provider),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (proxy_url, proxy_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("sse-server")),
                Url::parse("https://mcp.sse.example/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register SSE proxy route")
        });
        let port = proxy_url.port().expect("loopback port");
        let path = proxy_url.path().to_string();

        let mut sse_stream =
            StdTcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect SSE stream");
        sse_stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        sse_stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");
        let sse_request = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nAccept: text/event-stream\r\n\r\n"
        );
        sse_stream
            .write_all(sse_request.as_bytes())
            .expect("write SSE request");
        sse_stream.flush().expect("flush SSE request");

        let mut received = String::new();
        let mut read_chunk = [0u8; 1024];
        while !received.contains("event: ready\ndata: ok\n\n") {
            let bytes_read = sse_stream
                .read(&mut read_chunk)
                .expect("read initial SSE chunk");
            assert!(bytes_read > 0, "unexpected EOF before initial SSE event");
            received.push_str(std::str::from_utf8(&read_chunk[..bytes_read]).expect("UTF-8 SSE"));
        }

        let active_while_connected =
            cx.read(|cx| cx.global::<McpOAuthProxy>().active_connections());
        assert_eq!(active_while_connected, 1);
        assert!(!sse_body_dropped.load(Ordering::SeqCst));

        // Disconnect the client while upstream remains idle forever.
        drop(sse_stream);

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let active = cx.read(|cx| cx.global::<McpOAuthProxy>().active_connections());
            if active == 0 && sse_body_dropped.load(Ordering::SeqCst) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "idle SSE connection did not clean up promptly (active={active}, body_dropped={})",
                sse_body_dropped.load(Ordering::SeqCst)
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        // Verify pipelined keep-alive with non-empty chunked responses still works cleanly.
        let mut keep_alive_stream =
            StdTcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect keep-alive stream");
        keep_alive_stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        keep_alive_stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");
        let first_request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Length: 2\r\n\r\n{{}}"
        );
        let second_request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );
        keep_alive_stream
            .write_all(first_request.as_bytes())
            .expect("write first pipelined request");
        keep_alive_stream
            .write_all(second_request.as_bytes())
            .expect("write second pipelined request");
        keep_alive_stream.flush().expect("flush pipelined requests");
        let mut combined_response = Vec::new();
        keep_alive_stream
            .read_to_end(&mut combined_response)
            .expect("read pipelined responses");
        let combined_text =
            String::from_utf8(combined_response).expect("UTF-8 pipelined responses");
        assert_eq!(
            combined_text.matches(r#"{"pong":true}"#).count(),
            2,
            "got: {combined_text}"
        );
    }

    #[gpui::test]
    async fn test_proxy_prunes_routes_when_context_server_store_drops(cx: &mut TestAppContext) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let fake_http = FakeHttpClient::create(|_request| async move {
            Ok(Response::builder()
                .status(200)
                .header("Content-Type", "application/json")
                .body(AsyncBody::from(r#"{"ok":true}"#))
                .unwrap())
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs_a = fs::FakeFs::new(cx.executor());
        let project_a = Project::test(fs_a, [], cx).await;
        let store_a = project_a.read_with(cx, |project, _| project.context_server_store());
        let store_a_id = store_a.entity_id();

        let fs_b = fs::FakeFs::new(cx.executor());
        let project_b = Project::test(fs_b, [], cx).await;
        let store_b = project_b.read_with(cx, |project, _| project.context_server_store());
        let store_b_id = store_b.entity_id();

        let provider_a1: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("token-a1"), vec![]));
        let provider_a2: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("token-a2"), vec![]));
        store_a.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "server-a1",
                "https://a1.example/mcp",
                HashMap::default(),
                Some(provider_a1),
                ContextServerStatus::Running,
                cx,
            );
            store.test_insert_http_server_with_provider(
                "server-a2",
                "https://a2.example/mcp",
                HashMap::default(),
                Some(provider_a2),
                ContextServerStatus::Running,
                cx,
            );
        });

        let provider_b1: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("token-b1"), vec![]));
        store_b.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "server-b1",
                "https://b1.example/mcp",
                HashMap::default(),
                Some(provider_b1),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (url_a1, secret_a1) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &store_a,
                ContextServerId(Arc::from("server-a1")),
                Url::parse("https://a1.example/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register server-a1")
        });
        let (url_a2, secret_a2) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &store_a,
                ContextServerId(Arc::from("server-a2")),
                Url::parse("https://a2.example/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register server-a2")
        });
        let (url_b1, secret_b1) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &store_b,
                ContextServerId(Arc::from("server-b1")),
                Url::parse("https://b1.example/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register server-b1")
        });

        let port = url_a1.port().expect("loopback port");
        let send_check = |url: &Url, secret: &str| {
            let path = url.path();
            send_raw_http_request(
                port,
                format!(
                    "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {secret}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                )
                .as_bytes(),
            )
            .0
        };

        assert_eq!(send_check(&url_a1, &secret_a1), 200);
        assert_eq!(send_check(&url_a2, &secret_a2), 200);
        assert_eq!(send_check(&url_b1, &secret_b1), 200);

        cx.read(|cx| {
            let proxy = cx.global::<McpOAuthProxy>();
            assert_eq!(proxy.routes.read().len(), 3);
            assert_eq!(proxy.route_index.lock().len(), 3);
            assert_eq!(proxy.observed_stores.lock().len(), 2);
            assert!(proxy.observed_stores.lock().contains(&store_a_id));
            assert!(proxy.observed_stores.lock().contains(&store_b_id));
        });

        drop(store_a);
        drop(project_a);
        cx.update(|_| {});
        cx.run_until_parked();

        assert_eq!(send_check(&url_a1, &secret_a1), 404);
        assert_eq!(send_check(&url_a2, &secret_a2), 404);
        assert_eq!(send_check(&url_b1, &secret_b1), 200);

        cx.read(|cx| {
            let proxy = cx.global::<McpOAuthProxy>();
            assert_eq!(proxy.routes.read().len(), 1);
            assert_eq!(proxy.route_index.lock().len(), 1);
            assert!(!proxy.observed_stores.lock().contains(&store_a_id));
            assert!(proxy.observed_stores.lock().contains(&store_b_id));
        });

        drop(store_b);
        drop(project_b);
        cx.update(|_| {});
        cx.run_until_parked();

        assert_eq!(send_check(&url_b1, &secret_b1), 404);
        cx.read(|cx| {
            let proxy = cx.global::<McpOAuthProxy>();
            assert!(proxy.routes.read().is_empty());
            assert!(proxy.route_index.lock().is_empty());
            assert!(proxy.observed_stores.lock().is_empty());
        });
    }

    #[gpui::test]
    async fn test_proxy_waits_for_in_progress_reauth_and_fails_fast_on_cancel(
        cx: &mut TestAppContext,
    ) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let fake_http = FakeHttpClient::create(|request| async move {
            let auth = request
                .headers()
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                .map(String::from);
            if auth.as_deref() == Some("Bearer fresh-token-v2") {
                Ok(Response::builder()
                    .status(200)
                    .body(AsyncBody::from(r#"{"reauthed":true}"#))
                    .unwrap())
            } else {
                Ok(Response::builder()
                    .status(401)
                    .body(AsyncBody::from("Unauthorized"))
                    .unwrap())
            }
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project = Project::test(fs, [], cx).await;
        let context_server_store =
            project.read_with(cx, |project, _| project.context_server_store());

        let initial_provider: Arc<dyn OAuthTokenProvider> =
            Arc::new(RotatingTestOAuthProvider::new(Some("old-token"), vec![]));
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.reauth-wait.example/mcp",
                HashMap::default(),
                Some(initial_provider),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (proxy_url, proxy_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("cloudflare")),
                Url::parse("https://mcp.reauth-wait.example/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register loopback proxy route")
        });
        let port = proxy_url.port().expect("loopback port");
        let path = proxy_url.path().to_string();

        // 1. Entering Stopped (e.g. after logout) immediately stops serving the old token.
        context_server_store.update(cx, |store, cx| {
            store
                .stop_server(&ContextServerId(Arc::from("cloudflare")), cx)
                .expect("stop_server succeeds");
        });
        let raw_request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );
        let (stopped_status, _, _) = send_raw_http_request(port, raw_request.as_bytes());
        assert_eq!(stopped_status, 401);

        // 2. While Authenticating, an incoming request parks until the browser OAuth flow
        //    finishes and then succeeds transparently with the fresh provider.
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.reauth-wait.example/mcp",
                HashMap::default(),
                None,
                ContextServerStatus::Authenticating,
                cx,
            );
        });

        let request_for_thread = raw_request.clone();
        let in_flight =
            thread::spawn(move || send_raw_http_request(port, request_for_thread.as_bytes()));

        // Wait briefly for the proxy thread to accept and park the connection.
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < wait_deadline {
            let active = cx.read(|cx| cx.global::<McpOAuthProxy>().active_connections());
            if active >= 1 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !in_flight.is_finished(),
            "request should wait while OAuth authentication is in progress"
        );

        let fresh_provider: Arc<dyn OAuthTokenProvider> = Arc::new(RotatingTestOAuthProvider::new(
            Some("fresh-token-v2"),
            vec![],
        ));
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.reauth-wait.example/mcp",
                HashMap::default(),
                Some(fresh_provider),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (reauthed_status, _, reauthed_body) = in_flight
            .join()
            .expect("in-flight request thread completes");
        assert_eq!(reauthed_status, 200);
        assert!(reauthed_body.contains(r#""reauthed":true"#));

        // 3. If Authenticating fails or is cancelled (transitioning to AuthRequired),
        //    parked requests wake and return 401 immediately without waiting for the timeout.
        cx.read(|cx| {
            cx.global::<McpOAuthProxy>()
                .set_auth_wait_timeout(Duration::from_secs(30));
        });
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.reauth-wait.example/mcp",
                HashMap::default(),
                None,
                ContextServerStatus::Authenticating,
                cx,
            );
        });

        let cancel_started = Instant::now();
        let request_for_cancel = raw_request;
        let cancel_flight =
            thread::spawn(move || send_raw_http_request(port, request_for_cancel.as_bytes()));

        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < wait_deadline {
            let active = cx.read(|cx| cx.global::<McpOAuthProxy>().active_connections());
            if active >= 1 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.reauth-wait.example/mcp",
                HashMap::default(),
                None,
                ContextServerStatus::AuthRequired,
                cx,
            );
        });

        let (cancel_status, _, _) = cancel_flight.join().expect("cancel request completes");
        assert_eq!(cancel_status, 401);
        assert!(
            cancel_started.elapsed() < Duration::from_secs(5),
            "expected prompt 401 on auth cancel instead of waiting for 30s timeout"
        );
    }

    #[gpui::test]
    async fn test_proxy_recovers_via_cross_window_url_oauth_sync(cx: &mut TestAppContext) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let seen_auth = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let seen_auth_for_client = seen_auth.clone();
        let fake_http = FakeHttpClient::create(move |request| {
            let seen_auth = seen_auth_for_client.clone();
            async move {
                let auth = request
                    .headers()
                    .get("authorization")
                    .and_then(|value| value.to_str().ok())
                    .map(String::from);
                seen_auth.lock().push(auth.clone());
                match auth.as_deref() {
                    Some("Bearer token-window-a") => Ok(Response::builder()
                        .status(200)
                        .body(AsyncBody::from(r#"{"window":"a1"}"#))
                        .unwrap()),
                    Some("Bearer token-window-a-v2") => Ok(Response::builder()
                        .status(200)
                        .body(AsyncBody::from(r#"{"window":"a2"}"#))
                        .unwrap()),
                    _ => Ok(Response::builder()
                        .status(401)
                        .body(AsyncBody::from("Unauthorized"))
                        .unwrap()),
                }
            }
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project_a = Project::test(fs.clone(), [], cx).await;
        let project_b = Project::test(fs, [], cx).await;
        let store_a = project_a.read_with(cx, |project, _| project.context_server_store());
        let store_b = project_b.read_with(cx, |project, _| project.context_server_store());

        // Window B holds a revoked token while Window A has already re-authenticated
        // the same canonical MCP URL.
        let stale_provider_b: Arc<dyn OAuthTokenProvider> = Arc::new(
            RotatingTestOAuthProvider::new(Some("token-stale-b"), vec![]),
        );
        store_b.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.shared-window.example/mcp/",
                HashMap::default(),
                Some(stale_provider_b),
                ContextServerStatus::Running,
                cx,
            );
        });

        let fresh_provider_a: Arc<dyn OAuthTokenProvider> = Arc::new(
            RotatingTestOAuthProvider::new(Some("token-window-a"), vec![]),
        );
        store_a.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.shared-window.example/mcp",
                HashMap::default(),
                Some(fresh_provider_a),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (proxy_url_b, proxy_secret_b) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &store_b,
                ContextServerId(Arc::from("cloudflare")),
                Url::parse("https://mcp.shared-window.example/mcp/").unwrap(),
                HashMap::default(),
            )
            .expect("register proxy for store B")
        });
        let port = proxy_url_b.port().expect("loopback port");
        let path = proxy_url_b.path().to_string();
        let raw_request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret_b}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );

        let (status_one, _, body_one) = send_raw_http_request(port, raw_request.as_bytes());
        assert_eq!(status_one, 200);
        assert!(body_one.contains(r#""window":"a1""#));
        assert_eq!(
            seen_auth.lock().clone(),
            vec![
                Some("Bearer token-stale-b".to_string()),
                Some("Bearer token-window-a".to_string()),
            ]
        );

        // Next: Window B transitions to AuthRequired while Window A starts interactive
        // OAuth (Authenticating) -> Window B's proxy waits for Window A and succeeds.
        store_b.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.shared-window.example/mcp/",
                HashMap::default(),
                None,
                ContextServerStatus::AuthRequired,
                cx,
            );
        });
        store_a.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.shared-window.example/mcp",
                HashMap::default(),
                None,
                ContextServerStatus::Authenticating,
                cx,
            );
        });

        let request_for_thread = raw_request;
        let in_flight =
            thread::spawn(move || send_raw_http_request(port, request_for_thread.as_bytes()));

        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < wait_deadline {
            let active = cx.read(|cx| cx.global::<McpOAuthProxy>().active_connections());
            if active >= 1 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !in_flight.is_finished(),
            "Window B proxy should wait while Window A is authenticating the same URL"
        );

        let fresh_provider_a2: Arc<dyn OAuthTokenProvider> = Arc::new(
            RotatingTestOAuthProvider::new(Some("token-window-a-v2"), vec![]),
        );
        store_a.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "cloudflare",
                "https://mcp.shared-window.example/mcp",
                HashMap::default(),
                Some(fresh_provider_a2),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (status_two, _, body_two) = in_flight.join().expect("cross-window wait completes");
        assert_eq!(status_two, 200);
        assert!(body_two.contains(r#""window":"a2""#));
    }

    #[gpui::test]
    async fn test_proxy_does_not_double_refresh_when_proactive_refresh_fails(
        cx: &mut TestAppContext,
    ) {
        cx.update(|cx| {
            let store = settings::SettingsStore::test(cx);
            cx.set_global(store);
        });

        let fake_http = FakeHttpClient::create(|_request| async move {
            Ok(Response::builder()
                .status(401)
                .body(AsyncBody::from("Unauthorized"))
                .unwrap())
        });
        cx.update(|cx| cx.set_http_client(fake_http));

        let fs = fs::FakeFs::new(cx.executor());
        let project = Project::test(fs, [], cx).await;
        let context_server_store =
            project.read_with(cx, |project, _| project.context_server_store());

        // Expired token (`None`) and no refresh tokens remaining -> proactive refresh returns Ok(false).
        let provider = Arc::new(RotatingTestOAuthProvider::new(None, vec![]));
        let provider_handle: Arc<dyn OAuthTokenProvider> = provider.clone();
        context_server_store.update(cx, |store, cx| {
            store.test_insert_http_server_with_provider(
                "example-mcp",
                "https://mcp.example.com/mcp",
                HashMap::default(),
                Some(provider_handle),
                ContextServerStatus::Running,
                cx,
            );
        });

        let (proxy_url, proxy_secret) = cx.update(|cx| {
            McpOAuthProxy::register_for_app(
                cx,
                &context_server_store,
                ContextServerId(Arc::from("example-mcp")),
                Url::parse("https://mcp.example.com/mcp").unwrap(),
                HashMap::default(),
            )
            .expect("register loopback proxy route")
        });
        let port = proxy_url.port().expect("loopback port");
        let path = proxy_url.path().to_string();
        let raw_request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {proxy_secret}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );

        let (status, _, _) = send_raw_http_request(port, raw_request.as_bytes());
        assert_eq!(status, 401);
        assert_eq!(
            provider.refresh_count(),
            1,
            "failed proactive refresh must not be repeated immediately after unauthenticated 401"
        );
    }
}
