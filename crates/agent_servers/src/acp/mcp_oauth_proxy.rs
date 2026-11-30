use anyhow::{Context as _, Result, anyhow};
use collections::{HashMap, HashSet};
use futures::{AsyncReadExt as _, AsyncWriteExt as _, FutureExt as _, select_biased};
use gpui::{App, EntityId, Global};
use http_client::{AsyncBody, HttpClient, Request, Url, http};
use parking_lot::{Mutex, RwLock};
use project::context_server_store::{
    ContextServerId, OAuthTokenProvider, SharedOAuthTokenProviders,
};
use rand::RngCore as _;
use smol::net::{TcpListener, TcpStream};
use std::net::{Ipv4Addr, TcpListener as StdTcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use util::ResultExt as _;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 128;
const STREAM_CHUNK_BYTES: usize = 8192;

struct ProxyRoute {
    server_id: ContextServerId,
    upstream_url: Url,
    static_headers: HashMap<String, String>,
    proxy_secret: String,
    shared_providers: SharedOAuthTokenProviders,
    http_client: Arc<dyn HttpClient>,
}

struct RegisteredRoute {
    route_id: String,
    proxy_secret: String,
    upstream_url: Url,
    static_headers: HashMap<String, String>,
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
        store_entity_id: EntityId,
        shared_providers: SharedOAuthTokenProviders,
        server_id: ContextServerId,
        upstream_url: Url,
        static_headers: HashMap<String, String>,
    ) -> Result<(Url, String)> {
        if !cx.has_global::<Self>() {
            let proxy = Self::spawn()?;
            cx.set_global(proxy);
        }
        let http_client = cx.http_client();
        cx.global::<Self>().register_route(
            store_entity_id,
            shared_providers,
            server_id,
            upstream_url,
            static_headers,
            http_client,
        )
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
        let (shutdown_tx, shutdown_rx) = async_channel::bounded::<()>(1);

        let routes_for_worker = routes.clone();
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
                    let active_connections = Arc::new(AtomicUsize::new(0));
                    loop {
                        let accepted = select_biased! {
                            _ = shutdown_rx.recv().fuse() => break,
                            accepted = listener.accept().fuse() => accepted,
                        };
                        match accepted {
                            Ok((stream, _peer_address)) => {
                                let previous = active_connections.fetch_add(1, Ordering::AcqRel);
                                if previous >= MAX_CONCURRENT_CONNECTIONS {
                                    active_connections.fetch_sub(1, Ordering::AcqRel);
                                    log::warn!(
                                        "Loopback MCP OAuth proxy reached connection limit ({MAX_CONCURRENT_CONNECTIONS})"
                                    );
                                    drop(stream);
                                    continue;
                                }
                                let routes = routes_for_worker.clone();
                                let counter = active_connections.clone();
                                executor_for_loop
                                    .spawn(async move {
                                        let _guard = ConnectionCounterGuard(counter);
                                        if let Err(error) = handle_connection(stream, routes).await {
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
            shutdown_tx: Some(shutdown_tx),
        })
    }

    fn register_route(
        &self,
        store_entity_id: EntityId,
        shared_providers: SharedOAuthTokenProviders,
        server_id: ContextServerId,
        upstream_url: Url,
        static_headers: HashMap<String, String>,
        http_client: Arc<dyn HttpClient>,
    ) -> Result<(Url, String)> {
        let index_key = (store_entity_id, server_id.clone());
        let mut route_index = self.route_index.lock();

        if let Some(existing) = route_index.get(&index_key)
            && existing.upstream_url == upstream_url
            && existing.static_headers == static_headers
        {
            let route_id = existing.route_id.clone();
            let proxy_secret = existing.proxy_secret.clone();
            let updated_route = Arc::new(ProxyRoute {
                server_id,
                upstream_url,
                static_headers,
                proxy_secret: proxy_secret.clone(),
                shared_providers,
                http_client,
            });
            self.routes.write().insert(route_id.clone(), updated_route);
            let proxy_url = Url::parse(&format!("http://127.0.0.1:{}/mcp/{route_id}", self.port))
                .context("failed to format loopback MCP OAuth proxy URL")?;
            return Ok((proxy_url, proxy_secret));
        }

        let route_id = random_hex_token(16);
        let proxy_secret = random_hex_token(32);
        let route = Arc::new(ProxyRoute {
            server_id,
            upstream_url: upstream_url.clone(),
            static_headers: static_headers.clone(),
            proxy_secret: proxy_secret.clone(),
            shared_providers,
            http_client,
        });

        let previous = route_index.insert(
            index_key,
            RegisteredRoute {
                route_id: route_id.clone(),
                proxy_secret: proxy_secret.clone(),
                upstream_url,
                static_headers,
            },
        );
        {
            let mut routes = self.routes.write();
            if let Some(previous_route) = previous {
                routes.remove(&previous_route.route_id);
            }
            routes.insert(route_id.clone(), route);
        }

        let proxy_url = Url::parse(&format!("http://127.0.0.1:{}/mcp/{route_id}", self.port))
            .context("failed to format loopback MCP OAuth proxy URL")?;
        Ok((proxy_url, proxy_secret))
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
) -> Option<String> {
    let latest_provider = route
        .shared_providers
        .get(&route.server_id)
        .unwrap_or_else(|| previous_provider.clone());

    if !Arc::ptr_eq(&latest_provider, previous_provider) {
        return resolve_proactive_token(&latest_provider, &route.server_id).await;
    }

    match latest_provider.try_refresh_for_token(failed_token).await {
        Ok(true) => latest_provider.access_token(),
        Ok(false) => None,
        Err(error) => {
            log::warn!(
                "MCP OAuth proxy 401 token refresh failed for '{}': {error:#}",
                route.server_id
            );
            None
        }
    }
}

async fn handle_connection(
    mut stream: TcpStream,
    routes: Arc<RwLock<HashMap<String, Arc<ProxyRoute>>>>,
) -> Result<()> {
    stream.set_nodelay(true).log_err();
    let mut read_buffer = Vec::new();

    loop {
        let head = match read_request_head(&mut stream, &mut read_buffer).await? {
            ReadHeadOutcome::Eof => break,
            ReadHeadOutcome::HeaderTooLarge => {
                write_simple_response(
                    &mut stream,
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
                    &mut stream,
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
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
            stream.flush().await?;
        }

        let body = match read_request_body(&mut stream, &mut read_buffer, &head.headers).await {
            Ok(body) => body,
            Err(BodyReadError::BadRequest) => {
                write_simple_response(
                    &mut stream,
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
                    &mut stream,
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
                &mut stream,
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
                &mut stream,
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
                &mut stream,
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
            write_simple_response(
                &mut stream,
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

        let Some(provider) = route.shared_providers.get(&route.server_id) else {
            write_simple_response(
                &mut stream,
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
        };

        let upstream_url = build_upstream_url(&route.upstream_url, extra_subpath, request_query);
        let initial_token = resolve_proactive_token(&provider, &route.server_id).await;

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
                    &mut stream,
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
            if let Some(refreshed_token) =
                resolve_refreshed_token_after_401(&route, &provider, initial_token.as_deref()).await
            {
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
                        upstream_response = retry_response;
                    }
                    Err(error) => {
                        log::warn!(
                            "Loopback MCP OAuth proxy upstream retry failed for '{}': {error:#}",
                            route.server_id
                        );
                        write_simple_response(
                            &mut stream,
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

        stream.write_all(&header_bytes).await?;
        stream.flush().await?;

        if !no_body && !known_zero_length {
            let mut chunk_buffer = [0u8; STREAM_CHUNK_BYTES];
            let body_reader = upstream_response.body_mut();
            loop {
                let bytes_read = body_reader.read(&mut chunk_buffer).await?;
                if bytes_read == 0 {
                    if use_chunked {
                        stream.write_all(b"0\r\n\r\n").await?;
                        stream.flush().await?;
                    }
                    break;
                }
                if use_chunked {
                    let prefix = format!("{bytes_read:x}\r\n");
                    stream.write_all(prefix.as_bytes()).await?;
                    stream.write_all(&chunk_buffer[..bytes_read]).await?;
                    stream.write_all(b"\r\n").await?;
                } else {
                    stream.write_all(&chunk_buffer[..bytes_read]).await?;
                }
                stream.flush().await?;
            }
        }

        if force_close {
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
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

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
            let shared_providers = context_server_store.read(cx).shared_oauth_providers();
            McpOAuthProxy::register_for_app(
                cx,
                context_server_store.entity_id(),
                shared_providers,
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
            let shared_providers = context_server_store.read(cx).shared_oauth_providers();
            McpOAuthProxy::register_for_app(
                cx,
                context_server_store.entity_id(),
                shared_providers,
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
}
