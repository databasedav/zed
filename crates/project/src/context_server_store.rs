pub mod extension;
pub mod registry;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context as _, Result};
use collections::{HashMap, HashSet};
pub use context_server::ContextServerId;
use context_server::client::StdinPrefix;
pub use context_server::oauth::OAuthTokenProvider;
use context_server::oauth::{self, McpOAuthTokenProvider, OAuthDiscovery, OAuthSession};
use context_server::transport::HttpTransport;
use context_server::{ContextServer, ContextServerCommand};
use credentials_provider::CredentialsProvider;
use futures::future::Either;
use futures::{FutureExt as _, StreamExt as _, future::join_all};
use gpui::{
    App, AsyncApp, Context, Entity, EventEmitter, Global, Subscription, Task, TaskExt, WeakEntity,
    actions,
};
use http_client::HttpClient;
use itertools::Itertools;
use rand::Rng as _;
use registry::ContextServerDescriptorRegistry;
use remote::{RemoteClient, command::RemoteCommand};
use rpc::{AnyProtoClient, TypedEnvelope, proto};
use settings::{Settings as _, SettingsLocation, SettingsStore, WorktreeId};
use util::{ResultExt as _, rel_path::RelPath};

use crate::{
    DisableAiSettings, Project,
    project_settings::{ContextServerSettings, OAuthClientSettings, ProjectSettings},
    worktree_store::{WorktreeStore, WorktreeStoreEvent},
};

/// Maximum timeout for context server requests
/// Prevents extremely large timeout values from tying up resources indefinitely.
const MAX_TIMEOUT_SECS: u64 = 600; // 10 minutes

pub fn init(cx: &mut App) {
    extension::init(cx);
}

actions!(
    context_server,
    [
        /// Restarts the context server.
        Restart
    ]
);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ContextServerStatus {
    Starting,
    Running,
    Stopped,
    Error(Arc<str>),
    /// The server returned 401 and OAuth authorization is needed. The UI
    /// should show an "Authenticate" button.
    AuthRequired,
    /// The server has a pre-registered OAuth client_id, but a client_secret
    /// is needed and not available in settings or the keychain.
    ClientSecretRequired {
        error: Option<Arc<str>>,
    },
    /// The OAuth browser flow is in progress — the user has been redirected
    /// to the authorization server and we're waiting for the callback.
    Authenticating,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextServerOAuthToken {
    /// No OAuth token provider or stored OAuth session exists for this server.
    NotConfigured,
    /// A valid OAuth bearer access token ready to attach as an `Authorization` header.
    Bearer(String),
    /// The server uses OAuth, but its token is expired and could not be refreshed.
    Unavailable,
}

/// Result of looking up an OAuth token provider from a shared thread-safe map.
pub enum SharedOAuthProviderLookup {
    /// An active OAuth token provider is ready for immediate use.
    Ready(Arc<dyn OAuthTokenProvider>),
    /// Interactive OAuth authentication is currently in progress. Wait on the
    /// receiver for the state to transition to `Ready` or `Unavailable`.
    Authenticating(async_channel::Receiver<()>),
    /// No active OAuth token provider exists and no authentication is running.
    Unavailable,
}

enum SharedOAuthEntry {
    Provider(Arc<dyn OAuthTokenProvider>),
    Authenticating(HashSet<u64>),
}

struct SharedOAuthMapState<K> {
    entries: HashMap<K, SharedOAuthEntry>,
    waiters: HashMap<K, Vec<async_channel::Sender<()>>>,
}

impl<K> Default for SharedOAuthMapState<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            waiters: HashMap::default(),
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone> SharedOAuthMapState<K> {
    fn get(&self, key: &K) -> Option<Arc<dyn OAuthTokenProvider>> {
        match self.entries.get(key) {
            Some(SharedOAuthEntry::Provider(provider)) => Some(provider.clone()),
            _ => None,
        }
    }

    fn lookup_or_subscribe(&mut self, key: &K) -> SharedOAuthProviderLookup {
        match self.entries.get(key) {
            Some(SharedOAuthEntry::Provider(provider)) => {
                SharedOAuthProviderLookup::Ready(provider.clone())
            }
            Some(SharedOAuthEntry::Authenticating(_)) => {
                let (sender, receiver) = async_channel::bounded(1);
                let waiters = self.waiters.entry(key.clone()).or_default();
                waiters.retain(|existing| !existing.is_closed());
                waiters.push(sender);
                SharedOAuthProviderLookup::Authenticating(receiver)
            }
            None => SharedOAuthProviderLookup::Unavailable,
        }
    }

    fn insert(&mut self, key: K, provider: Arc<dyn OAuthTokenProvider>) {
        self.entries
            .insert(key.clone(), SharedOAuthEntry::Provider(provider));
        // Dropping senders wakes all parked receivers without needing to send a payload.
        self.waiters.remove(&key);
    }

    fn get_or_insert(
        &mut self,
        key: K,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Arc<dyn OAuthTokenProvider> {
        match self.entries.get(&key) {
            Some(SharedOAuthEntry::Provider(existing)) => existing.clone(),
            Some(SharedOAuthEntry::Authenticating(_)) => provider,
            None => {
                self.entries
                    .insert(key.clone(), SharedOAuthEntry::Provider(provider.clone()));
                self.waiters.remove(&key);
                provider
            }
        }
    }

    fn is_authenticating(&self, key: &K) -> bool {
        matches!(
            self.entries.get(key),
            Some(SharedOAuthEntry::Authenticating(_))
        )
    }

    fn register_cached_provider(
        &mut self,
        key: K,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Option<Arc<dyn OAuthTokenProvider>> {
        match self.entries.get(&key) {
            Some(SharedOAuthEntry::Provider(existing)) => Some(existing.clone()),
            Some(SharedOAuthEntry::Authenticating(_)) => None,
            None => {
                self.entries
                    .insert(key.clone(), SharedOAuthEntry::Provider(provider.clone()));
                self.waiters.remove(&key);
                Some(provider)
            }
        }
    }

    fn insert_if_missing_or_owner_authenticating(
        &mut self,
        key: K,
        owner: u64,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Arc<dyn OAuthTokenProvider> {
        match self.entries.get(&key) {
            Some(SharedOAuthEntry::Provider(existing)) => existing.clone(),
            Some(SharedOAuthEntry::Authenticating(owners)) if !owners.contains(&owner) => provider,
            Some(SharedOAuthEntry::Authenticating(_)) | None => {
                self.entries
                    .insert(key.clone(), SharedOAuthEntry::Provider(provider.clone()));
                self.waiters.remove(&key);
                provider
            }
        }
    }

    fn set_authenticating(&mut self, key: K, owner: u64) {
        match self.entries.get_mut(&key) {
            Some(SharedOAuthEntry::Authenticating(owners)) => {
                owners.insert(owner);
            }
            _ => {
                let mut owners = HashSet::default();
                owners.insert(owner);
                self.entries
                    .insert(key, SharedOAuthEntry::Authenticating(owners));
            }
        }
    }

    fn clear_authenticating(&mut self, key: &K, owner: u64) {
        let should_remove = match self.entries.get_mut(key) {
            Some(SharedOAuthEntry::Authenticating(owners)) => {
                owners.remove(&owner);
                owners.is_empty()
            }
            _ => false,
        };
        if should_remove {
            self.entries.remove(key);
            self.waiters.remove(key);
        }
    }

    fn remove(&mut self, key: &K) -> Option<Arc<dyn OAuthTokenProvider>> {
        let removed = self.entries.remove(key);
        self.waiters.remove(key);
        match removed {
            Some(SharedOAuthEntry::Provider(provider)) => Some(provider),
            _ => None,
        }
    }

    fn remove_provider(&mut self, key: &K, provider: &Arc<dyn OAuthTokenProvider>) {
        let should_remove = matches!(
            self.entries.get(key),
            Some(SharedOAuthEntry::Provider(existing)) if Arc::ptr_eq(existing, provider)
        );
        if should_remove {
            self.entries.remove(key);
            self.waiters.remove(key);
        }
    }

    fn clear_all(&mut self) {
        self.entries.clear();
        self.waiters.clear();
    }

    fn clear_all_authenticating_for_owner(&mut self, owner: u64) {
        let mut keys_to_remove = Vec::new();
        for (key, entry) in &mut self.entries {
            if let SharedOAuthEntry::Authenticating(owners) = entry {
                owners.remove(&owner);
                if owners.is_empty() {
                    keys_to_remove.push(key.clone());
                }
            }
        }
        for key in keys_to_remove {
            self.entries.remove(&key);
            self.waiters.remove(&key);
        }
    }
}

/// Thread-safe handle to the active OAuth token providers managed by a
/// [`ContextServerStore`]. Shared with local ACP loopback proxies so long-lived
/// ACP sessions always read the latest provider (including after token refresh
/// or interactive re-authentication) without blocking on the UI thread.
#[derive(Clone, Default)]
pub struct SharedOAuthTokenProviders(
    Arc<parking_lot::RwLock<SharedOAuthMapState<ContextServerId>>>,
);

impl SharedOAuthTokenProviders {
    const LOCAL_OWNER: u64 = 0;

    pub fn get(&self, id: &ContextServerId) -> Option<Arc<dyn OAuthTokenProvider>> {
        self.0.read().get(id)
    }

    pub fn lookup_or_subscribe(&self, id: &ContextServerId) -> SharedOAuthProviderLookup {
        self.0.write().lookup_or_subscribe(id)
    }

    fn insert(&self, id: ContextServerId, provider: Arc<dyn OAuthTokenProvider>) {
        self.0.write().insert(id, provider);
    }

    fn get_or_insert(
        &self,
        id: ContextServerId,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Arc<dyn OAuthTokenProvider> {
        self.0.write().get_or_insert(id, provider)
    }

    fn set_authenticating(&self, id: ContextServerId) {
        self.0.write().set_authenticating(id, Self::LOCAL_OWNER);
    }

    fn clear_authenticating(&self, id: &ContextServerId) {
        self.0.write().clear_authenticating(id, Self::LOCAL_OWNER);
    }

    fn remove(&self, id: &ContextServerId) -> Option<Arc<dyn OAuthTokenProvider>> {
        self.0.write().remove(id)
    }

    fn clear_all(&self) {
        self.0.write().clear_all();
    }
}

/// App-wide thread-safe index of active OAuth token providers and in-progress
/// authentication flows keyed by canonical MCP server URL.
///
/// Multiple Zed windows each own a separate [`ContextServerStore`], whereas OAuth
/// sessions in the keychain are shared per canonical server URL. Sharing active
/// providers and `Authenticating` state by URL lets an interactive login in one
/// window unblock and refresh long-lived ACP proxy routes in every other window.
#[derive(Clone, Default)]
pub struct SharedOAuthProvidersByUrl(Arc<parking_lot::RwLock<SharedOAuthMapState<String>>>);

impl Global for SharedOAuthProvidersByUrl {}

impl SharedOAuthProvidersByUrl {
    pub fn get(&self, url: &url::Url) -> Option<Arc<dyn OAuthTokenProvider>> {
        let key = oauth::canonical_server_uri(url);
        self.0.read().get(&key)
    }

    pub fn lookup_or_subscribe(&self, url: &url::Url) -> SharedOAuthProviderLookup {
        let key = oauth::canonical_server_uri(url);
        self.0.write().lookup_or_subscribe(&key)
    }

    fn insert(&self, url: &url::Url, provider: Arc<dyn OAuthTokenProvider>) {
        let key = oauth::canonical_server_uri(url);
        self.0.write().insert(key, provider);
    }

    fn get_or_insert(
        &self,
        url: &url::Url,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Arc<dyn OAuthTokenProvider> {
        let key = oauth::canonical_server_uri(url);
        self.0.write().get_or_insert(key, provider)
    }

    fn is_authenticating(&self, url: &url::Url) -> bool {
        let key = oauth::canonical_server_uri(url);
        self.0.read().is_authenticating(&key)
    }

    fn register_cached_provider(
        &self,
        url: &url::Url,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Option<Arc<dyn OAuthTokenProvider>> {
        let key = oauth::canonical_server_uri(url);
        self.0.write().register_cached_provider(key, provider)
    }

    fn insert_if_missing_or_owner_authenticating(
        &self,
        url: &url::Url,
        owner: u64,
        provider: Arc<dyn OAuthTokenProvider>,
    ) -> Arc<dyn OAuthTokenProvider> {
        let key = oauth::canonical_server_uri(url);
        self.0
            .write()
            .insert_if_missing_or_owner_authenticating(key, owner, provider)
    }

    fn set_authenticating(&self, url: &url::Url, owner: u64) {
        let key = oauth::canonical_server_uri(url);
        self.0.write().set_authenticating(key, owner);
    }

    fn clear_authenticating(&self, url: &url::Url, owner: u64) {
        let key = oauth::canonical_server_uri(url);
        self.0.write().clear_authenticating(&key, owner);
    }

    fn remove_provider(&self, url: &url::Url, provider: &Arc<dyn OAuthTokenProvider>) {
        let key = oauth::canonical_server_uri(url);
        self.0.write().remove_provider(&key, provider);
    }

    fn remove_on_logout(&self, url: &url::Url) {
        let key = oauth::canonical_server_uri(url);
        self.0.write().remove(&key);
    }

    fn clear_all_authenticating_for_owner(&self, owner: u64) {
        self.0.write().clear_all_authenticating_for_owner(owner);
    }
}

static NEXT_OAUTH_OWNER_ID: AtomicU64 = AtomicU64::new(1);

pub enum ContextServerOAuthProvider {
    /// No OAuth token provider or stored OAuth session exists for this server.
    NotConfigured,
    /// A live or keychain-restored OAuth token provider with a currently valid
    /// access token ready for immediate use and future automatic refreshes.
    Ready {
        provider: Arc<dyn OAuthTokenProvider>,
        access_token: String,
    },
    /// The server uses OAuth, but its token is expired and could not be refreshed.
    Unavailable,
}

#[cfg(feature = "test-support")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestHttpServerOAuth {
    None,
    Valid(String),
    Expired,
}

impl ContextServerStatus {
    fn from_state(state: &ContextServerState) -> Self {
        match state {
            ContextServerState::Starting { .. } => ContextServerStatus::Starting,
            ContextServerState::Running { .. } => ContextServerStatus::Running,
            ContextServerState::Stopped { .. } => ContextServerStatus::Stopped,
            ContextServerState::Error { error, .. } => ContextServerStatus::Error(error.clone()),
            ContextServerState::AuthRequired { .. } => ContextServerStatus::AuthRequired,
            ContextServerState::ClientSecretRequired { error, .. } => {
                ContextServerStatus::ClientSecretRequired {
                    error: error.clone(),
                }
            }
            ContextServerState::Authenticating { .. } => ContextServerStatus::Authenticating,
        }
    }
}

enum ContextServerState {
    Starting {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        _task: Task<()>,
    },
    Running {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        /// Initiates the OAuth flow if the transport shuts down on an
        /// authentication challenge; cancelled by any state transition.
        _transport_watch: Task<()>,
    },
    Stopped {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
    },
    Error {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        error: Arc<str>,
    },
    /// The server requires OAuth authorization before it can be used. The
    /// `OAuthDiscovery` holds everything needed to start the browser flow.
    AuthRequired {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        discovery: Arc<OAuthDiscovery>,
    },
    /// A pre-registered client_id is configured but no client_secret was found
    /// in settings or the keychain.
    ClientSecretRequired {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        discovery: Arc<OAuthDiscovery>,
        error: Option<Arc<str>>,
    },
    /// The OAuth browser flow is in progress. The user has been redirected
    /// to the authorization server and we're waiting for the callback.
    Authenticating {
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        _task: Task<()>,
    },
}

impl ContextServerState {
    pub fn server(&self) -> Arc<ContextServer> {
        match self {
            ContextServerState::Starting { server, .. }
            | ContextServerState::Running { server, .. }
            | ContextServerState::Stopped { server, .. }
            | ContextServerState::Error { server, .. }
            | ContextServerState::AuthRequired { server, .. }
            | ContextServerState::ClientSecretRequired { server, .. }
            | ContextServerState::Authenticating { server, .. } => server.clone(),
        }
    }

    pub fn configuration(&self) -> Arc<ContextServerConfiguration> {
        match self {
            ContextServerState::Starting { configuration, .. }
            | ContextServerState::Running { configuration, .. }
            | ContextServerState::Stopped { configuration, .. }
            | ContextServerState::Error { configuration, .. }
            | ContextServerState::AuthRequired { configuration, .. }
            | ContextServerState::ClientSecretRequired { configuration, .. }
            | ContextServerState::Authenticating { configuration, .. } => configuration.clone(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ContextServerConfiguration {
    Custom {
        command: ContextServerCommand,
        remote: bool,
        launcher: Option<RemoteStdioLauncher>,
    },
    Extension {
        command: ContextServerCommand,
        settings: serde_json::Value,
        remote: bool,
    },
    Http {
        url: url::Url,
        headers: HashMap<String, String>,
        timeout: Option<u64>,
        oauth: Option<OAuthClientSettings>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteStdioLauncher {
    pub command: ContextServerCommand,
    pub stdin_prefix: StdinPrefix,
}

impl ContextServerConfiguration {
    pub fn command(&self) -> Option<&ContextServerCommand> {
        match self {
            ContextServerConfiguration::Custom { command, .. } => Some(command),
            ContextServerConfiguration::Extension { command, .. } => Some(command),
            ContextServerConfiguration::Http { .. } => None,
        }
    }

    pub fn has_static_auth_header(&self) -> bool {
        match self {
            ContextServerConfiguration::Http { headers, .. } => headers
                .keys()
                .any(|k| k.eq_ignore_ascii_case("authorization")),
            _ => false,
        }
    }

    pub fn remote(&self) -> bool {
        match self {
            ContextServerConfiguration::Custom { remote, .. } => *remote,
            ContextServerConfiguration::Extension { remote, .. } => *remote,
            ContextServerConfiguration::Http { .. } => false,
        }
    }

    pub async fn from_settings(
        settings: ContextServerSettings,
        id: ContextServerId,
        registry: Entity<ContextServerDescriptorRegistry>,
        worktree_store: Entity<WorktreeStore>,
        cx: &AsyncApp,
    ) -> Option<Self> {
        const EXTENSION_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);

        match settings {
            ContextServerSettings::Stdio {
                enabled: _,
                lazy: _,
                command,
                remote,
            } => Some(ContextServerConfiguration::Custom {
                command,
                remote,
                launcher: None,
            }),
            ContextServerSettings::Extension {
                enabled: _,
                lazy: _,
                settings,
                remote,
            } => {
                let descriptor =
                    cx.update(|cx| registry.read(cx).context_server_descriptor(&id.0))?;

                let command_future = descriptor.command(worktree_store, cx);
                let timeout_future = cx.background_executor().timer(EXTENSION_COMMAND_TIMEOUT);

                match futures::future::select(command_future, timeout_future).await {
                    Either::Left((Ok(command), _)) => Some(ContextServerConfiguration::Extension {
                        command,
                        settings,
                        remote,
                    }),
                    Either::Left((Err(e), _)) => {
                        log::error!(
                            "Failed to create context server configuration from settings: {e:#}"
                        );
                        None
                    }
                    Either::Right(_) => {
                        log::error!(
                            "Timed out resolving command for extension context server {id}"
                        );
                        None
                    }
                }
            }
            ContextServerSettings::Http {
                enabled: _,
                lazy: _,
                url,
                headers: auth,
                timeout,
                oauth,
            } => {
                let url = url::Url::parse(&url).log_err()?;
                Some(ContextServerConfiguration::Http {
                    url,
                    headers: auth,
                    timeout,
                    oauth,
                })
            }
        }
    }
}

pub type ContextServerFactory =
    Box<dyn Fn(ContextServerId, Arc<ContextServerConfiguration>) -> Arc<ContextServer>>;

enum ContextServerStoreState {
    Local {
        downstream_client: Option<(u64, AnyProtoClient)>,
        is_headless: bool,
    },
    Remote {
        project_id: u64,
        upstream_client: Entity<RemoteClient>,
    },
}

#[derive(Clone, PartialEq)]
struct ContextServerSettingsEntry {
    worktree_id: Option<WorktreeId>,
    settings: ContextServerSettings,
}

pub struct ContextServerStore {
    state: ContextServerStoreState,
    context_server_settings: HashMap<Arc<str>, ContextServerSettingsEntry>,
    servers: HashMap<ContextServerId, ContextServerState>,
    shared_oauth_providers: SharedOAuthTokenProviders,
    shared_oauth_providers_by_url: SharedOAuthProvidersByUrl,
    oauth_owner_id: u64,
    server_ids: Vec<ContextServerId>,
    worktree_store: Entity<WorktreeStore>,
    project: Option<WeakEntity<Project>>,
    registry: Entity<ContextServerDescriptorRegistry>,
    update_servers_task: Option<Task<Result<()>>>,
    context_server_factory: Option<ContextServerFactory>,
    /// The working directory each server was last started with. The working
    /// directory of a stdio server depends on the resolved project root, which
    /// can only become available after the server has already started (e.g. a
    /// worktree is added moments after launch). Tracking it lets
    /// `maintain_servers` restart a server when its working directory changes,
    /// since the working directory is not part of `ContextServerConfiguration`.
    server_working_directories: HashMap<ContextServerId, Option<Arc<Path>>>,
    needs_server_update: bool,
    ai_disabled: bool,
    _subscriptions: Vec<Subscription>,
}

pub struct ServerStatusChangedEvent {
    pub server_id: ContextServerId,
    pub status: ContextServerStatus,
}

impl EventEmitter<ServerStatusChangedEvent> for ContextServerStore {}

impl Drop for ContextServerStore {
    fn drop(&mut self) {
        self.shared_oauth_providers.clear_all();
        self.shared_oauth_providers_by_url
            .clear_all_authenticating_for_owner(self.oauth_owner_id);
    }
}

impl ContextServerStore {
    pub fn local(
        worktree_store: Entity<WorktreeStore>,
        weak_project: Option<WeakEntity<Project>>,
        headless: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        Self::new_internal(
            !headless,
            None,
            ContextServerDescriptorRegistry::default_global(cx),
            worktree_store,
            weak_project,
            ContextServerStoreState::Local {
                downstream_client: None,
                is_headless: headless,
            },
            cx,
        )
    }

    pub fn remote(
        project_id: u64,
        upstream_client: Entity<RemoteClient>,
        worktree_store: Entity<WorktreeStore>,
        weak_project: Option<WeakEntity<Project>>,
        cx: &mut Context<Self>,
    ) -> Self {
        Self::new_internal(
            true,
            None,
            ContextServerDescriptorRegistry::default_global(cx),
            worktree_store,
            weak_project,
            ContextServerStoreState::Remote {
                project_id,
                upstream_client,
            },
            cx,
        )
    }

    pub fn init_headless(session: &AnyProtoClient) {
        session.add_entity_request_handler(Self::handle_get_context_server_command);
    }

    pub fn shared(&mut self, project_id: u64, client: AnyProtoClient) {
        if let ContextServerStoreState::Local {
            downstream_client, ..
        } = &mut self.state
        {
            *downstream_client = Some((project_id, client));
        }
    }

    pub fn is_remote_project(&self) -> bool {
        matches!(self.state, ContextServerStoreState::Remote { .. })
    }

    /// Returns all configured context server ids, excluding the ones that are disabled
    pub fn configured_server_ids(&self) -> Vec<ContextServerId> {
        self.context_server_settings
            .iter()
            .filter(|(_, entry)| entry.settings.enabled())
            .map(|(id, _)| ContextServerId(id.clone()))
            .collect()
    }

    #[cfg(feature = "test-support")]
    pub fn test(
        registry: Entity<ContextServerDescriptorRegistry>,
        worktree_store: Entity<WorktreeStore>,
        weak_project: Option<WeakEntity<Project>>,
        cx: &mut Context<Self>,
    ) -> Self {
        Self::new_internal(
            false,
            None,
            registry,
            worktree_store,
            weak_project,
            ContextServerStoreState::Local {
                downstream_client: None,
                is_headless: false,
            },
            cx,
        )
    }

    #[cfg(feature = "test-support")]
    pub fn set_context_server_factory(&mut self, factory: ContextServerFactory) {
        self.context_server_factory = Some(factory);
    }

    #[cfg(feature = "test-support")]
    pub fn registry(&self) -> &Entity<ContextServerDescriptorRegistry> {
        &self.registry
    }

    #[cfg(feature = "test-support")]
    pub fn test_start_server(&mut self, server: Arc<ContextServer>, cx: &mut Context<Self>) {
        let configuration = Arc::new(ContextServerConfiguration::Custom {
            command: ContextServerCommand {
                path: "test".into(),
                args: vec![],
                env: None,
                timeout: None,
            },
            remote: false,
            launcher: None,
        });
        self.run_server(server, configuration, cx);
    }

    #[cfg(feature = "test-support")]
    pub fn test_insert_http_server(
        &mut self,
        id: &str,
        url: &str,
        headers: HashMap<String, String>,
        oauth: TestHttpServerOAuth,
        status: ContextServerStatus,
        cx: &mut Context<Self>,
    ) {
        let id = ContextServerId(Arc::from(id));
        let url = url::Url::parse(url).expect("valid test MCP HTTP URL");
        let token_provider: Option<Arc<dyn oauth::OAuthTokenProvider>> = match oauth {
            TestHttpServerOAuth::None => None,
            TestHttpServerOAuth::Valid(access_token) => {
                let session = OAuthSession {
                    token_endpoint: url.clone(),
                    resource: url.clone(),
                    client_registration: oauth::OAuthClientRegistration {
                        client_id: "test-client".to_string(),
                        client_secret: None,
                    },
                    tokens: oauth::OAuthTokens {
                        access_token,
                        refresh_token: None,
                        expires_at: None,
                    },
                };
                Some(Arc::new(McpOAuthTokenProvider::new(
                    session,
                    cx.http_client(),
                    None,
                )))
            }
            TestHttpServerOAuth::Expired => {
                let session = OAuthSession {
                    token_endpoint: url.clone(),
                    resource: url.clone(),
                    client_registration: oauth::OAuthClientRegistration {
                        client_id: "test-client".to_string(),
                        client_secret: None,
                    },
                    tokens: oauth::OAuthTokens {
                        access_token: "expired-token".to_string(),
                        refresh_token: None,
                        expires_at: Some(std::time::UNIX_EPOCH),
                    },
                };
                Some(Arc::new(McpOAuthTokenProvider::new(
                    session,
                    cx.http_client(),
                    None,
                )))
            }
        };
        self.test_insert_http_server_with_provider(
            id.0.as_ref(),
            url.as_str(),
            headers,
            token_provider,
            status,
            cx,
        );
    }

    #[cfg(feature = "test-support")]
    pub fn test_insert_http_server_with_provider(
        &mut self,
        id: &str,
        url: &str,
        headers: HashMap<String, String>,
        token_provider: Option<Arc<dyn oauth::OAuthTokenProvider>>,
        status: ContextServerStatus,
        cx: &mut Context<Self>,
    ) {
        let id = ContextServerId(Arc::from(id));
        let url = url::Url::parse(url).expect("valid test MCP HTTP URL");
        let transport = HttpTransport::new_with_token_provider(
            cx.http_client(),
            url.to_string(),
            headers.clone(),
            cx.background_executor().clone(),
            token_provider,
        );
        let server = Arc::new(ContextServer::new(id.clone(), Arc::new(transport)));
        let configuration = Arc::new(ContextServerConfiguration::Http {
            url: url.clone(),
            headers: headers.clone(),
            timeout: None,
            oauth: None,
        });
        let discovery = || {
            Arc::new(OAuthDiscovery {
                resource_metadata: oauth::ProtectedResourceMetadata {
                    resource: url.clone(),
                    authorization_servers: vec![url.clone()],
                    scopes_supported: None,
                },
                auth_server_metadata: oauth::AuthServerMetadata {
                    issuer: url.clone(),
                    authorization_endpoint: url.clone(),
                    token_endpoint: url.clone(),
                    registration_endpoint: None,
                    scopes_supported: None,
                    grant_types_supported: None,
                    code_challenge_methods_supported: None,
                    client_id_metadata_document_supported: false,
                },
                scopes: Vec::new(),
            })
        };
        let state = match status {
            ContextServerStatus::Starting => ContextServerState::Starting {
                server,
                configuration,
                _task: Task::ready(()),
            },
            ContextServerStatus::Running => ContextServerState::Running {
                server,
                configuration,
                _transport_watch: Task::ready(()),
            },
            ContextServerStatus::Stopped => ContextServerState::Stopped {
                server,
                configuration,
            },
            ContextServerStatus::Error(error) => ContextServerState::Error {
                server,
                configuration,
                error,
            },
            ContextServerStatus::AuthRequired => ContextServerState::AuthRequired {
                server,
                configuration,
                discovery: discovery(),
            },
            ContextServerStatus::ClientSecretRequired { error } => {
                ContextServerState::ClientSecretRequired {
                    server,
                    configuration,
                    discovery: discovery(),
                    error,
                }
            }
            ContextServerStatus::Authenticating => ContextServerState::Authenticating {
                server,
                configuration,
                _task: Task::ready(()),
            },
        };
        self.context_server_settings.insert(
            id.0.clone(),
            ContextServerSettingsEntry {
                worktree_id: None,
                settings: ContextServerSettings::Http {
                    enabled: true,
                    lazy: None,
                    url: url.to_string(),
                    headers,
                    timeout: None,
                    oauth: None,
                },
            },
        );
        if !self.server_ids.contains(&id) {
            self.server_ids.push(id.clone());
        }
        if matches!(
            ContextServerStatus::from_state(&state),
            ContextServerStatus::Starting | ContextServerStatus::Running
        ) && !state.configuration().has_static_auth_header()
            && let Some(provider) = state.server().oauth_token_provider()
        {
            self.shared_oauth_providers_by_url.insert(&url, provider);
        }
        self.sync_shared_oauth_provider(&id, &state);
        self.servers.insert(id, state);
    }

    #[cfg(feature = "test-support")]
    pub async fn test_store_oauth_session(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        session: &OAuthSession,
        cx: &AsyncApp,
    ) -> Result<()> {
        Self::store_session(credentials_provider, server_url, session, cx).await
    }

    #[cfg(feature = "test-support")]
    pub async fn test_load_oauth_session(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        cx: &AsyncApp,
    ) -> Result<Option<OAuthSession>> {
        Self::load_session(credentials_provider, server_url, cx).await
    }

    fn new_internal(
        maintain_server_loop: bool,
        context_server_factory: Option<ContextServerFactory>,
        registry: Entity<ContextServerDescriptorRegistry>,
        worktree_store: Entity<WorktreeStore>,
        weak_project: Option<WeakEntity<Project>>,
        state: ContextServerStoreState,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut subscriptions = vec![cx.observe_global::<SettingsStore>(move |this, cx| {
            let ai_disabled = DisableAiSettings::get_global(cx).disable_ai;
            let ai_was_disabled = this.ai_disabled;
            this.ai_disabled = ai_disabled;

            let settings = Self::resolve_all_context_server_settings(&this.worktree_store, cx);
            let settings_changed = this.context_server_settings != settings;

            if settings_changed {
                this.context_server_settings = settings;
            }

            // When AI is disabled, stop all running servers
            if ai_disabled {
                let server_ids: Vec<_> = this.servers.keys().cloned().collect();
                for id in server_ids {
                    this.stop_server(&id, cx).log_err();
                }
                return;
            }

            // Trigger updates if AI was re-enabled or settings changed
            if maintain_server_loop && (ai_was_disabled || settings_changed) {
                this.available_context_servers_changed(cx);
            }
        })];

        if maintain_server_loop {
            subscriptions.push(cx.observe(&registry, |this, _registry, cx| {
                if !DisableAiSettings::get_global(cx).disable_ai {
                    this.available_context_servers_changed(cx);
                }
            }));
            subscriptions.push(cx.subscribe(&worktree_store, |this, _store, event, cx| {
                if matches!(
                    event,
                    WorktreeStoreEvent::WorktreeAdded(_)
                        | WorktreeStoreEvent::WorktreeRemoved(_, _)
                ) && !DisableAiSettings::get_global(cx).disable_ai
                {
                    this.context_server_settings =
                        Self::resolve_all_context_server_settings(&this.worktree_store, cx);
                    this.available_context_servers_changed(cx);
                }
            }));
        }

        let ai_disabled = DisableAiSettings::get_global(cx).disable_ai;
        let shared_oauth_providers_by_url =
            cx.default_global::<SharedOAuthProvidersByUrl>().clone();
        let oauth_owner_id = NEXT_OAUTH_OWNER_ID.fetch_add(1, Ordering::Relaxed);
        let mut this = Self {
            state,
            _subscriptions: subscriptions,
            context_server_settings: Self::resolve_all_context_server_settings(&worktree_store, cx),
            worktree_store,
            project: weak_project,
            registry,
            needs_server_update: false,
            ai_disabled,
            servers: HashMap::default(),
            shared_oauth_providers: SharedOAuthTokenProviders::default(),
            shared_oauth_providers_by_url,
            oauth_owner_id,
            server_ids: Default::default(),
            update_servers_task: None,
            context_server_factory,
            server_working_directories: HashMap::default(),
        };
        if maintain_server_loop && !DisableAiSettings::get_global(cx).disable_ai {
            this.available_context_servers_changed(cx);
        }
        this
    }

    pub fn get_server(&self, id: &ContextServerId) -> Option<Arc<ContextServer>> {
        self.servers.get(id).map(|state| state.server())
    }

    pub fn get_running_server(&self, id: &ContextServerId) -> Option<Arc<ContextServer>> {
        if let Some(ContextServerState::Running { server, .. }) = self.servers.get(id) {
            Some(server.clone())
        } else {
            None
        }
    }

    pub fn status_for_server(&self, id: &ContextServerId) -> Option<ContextServerStatus> {
        self.servers.get(id).map(ContextServerStatus::from_state)
    }

    pub fn configuration_for_server(
        &self,
        id: &ContextServerId,
    ) -> Option<Arc<ContextServerConfiguration>> {
        self.servers.get(id).map(|state| state.configuration())
    }

    pub fn cached_oauth_bearer_token_for_server(&self, id: &ContextServerId) -> Option<String> {
        self.oauth_token_provider_for_server(id)?.access_token()
    }

    pub fn oauth_token_provider_for_server(
        &self,
        id: &ContextServerId,
    ) -> Option<Arc<dyn OAuthTokenProvider>> {
        match self.servers.get(id) {
            Some(
                ContextServerState::Stopped { .. }
                | ContextServerState::AuthRequired { .. }
                | ContextServerState::ClientSecretRequired { .. }
                | ContextServerState::Authenticating { .. },
            ) => None,
            Some(state) => state
                .server()
                .oauth_token_provider()
                .or_else(|| self.shared_oauth_providers.get(id)),
            None => self.shared_oauth_providers.get(id),
        }
    }

    pub fn shared_oauth_providers(&self) -> SharedOAuthTokenProviders {
        self.shared_oauth_providers.clone()
    }

    pub fn shared_oauth_providers_by_url(&self) -> SharedOAuthProvidersByUrl {
        self.shared_oauth_providers_by_url.clone()
    }

    pub fn server_has_auth_challenge(&self, id: &ContextServerId) -> bool {
        self.get_server(id)
            .is_some_and(|server| server.auth_challenge().is_some())
    }

    pub async fn oauth_token_for_server(
        store: Entity<Self>,
        id: ContextServerId,
        cx: &mut AsyncApp,
    ) -> ContextServerOAuthToken {
        match Self::resolve_oauth_token_provider(store, id, cx).await {
            ContextServerOAuthProvider::Ready { access_token, .. } => {
                ContextServerOAuthToken::Bearer(access_token)
            }
            ContextServerOAuthProvider::Unavailable => ContextServerOAuthToken::Unavailable,
            ContextServerOAuthProvider::NotConfigured => ContextServerOAuthToken::NotConfigured,
        }
    }

    pub async fn resolve_oauth_token_provider(
        store: Entity<Self>,
        id: ContextServerId,
        cx: &mut AsyncApp,
    ) -> ContextServerOAuthProvider {
        let (live_provider, is_authenticating, shared_providers, url_providers, server_url) = store
            .read_with(cx, |store, _| {
                let is_authenticating = matches!(
                    store.servers.get(&id),
                    Some(ContextServerState::Authenticating { .. })
                );
                let live_provider = store.oauth_token_provider_for_server(&id);
                let shared_providers = store.shared_oauth_providers.clone();
                let url_providers = store.shared_oauth_providers_by_url.clone();
                let server_url =
                    store
                        .configuration_for_server(&id)
                        .and_then(|config| match config.as_ref() {
                            ContextServerConfiguration::Http { url, .. }
                                if !config.has_static_auth_header() =>
                            {
                                Some(url.clone())
                            }
                            _ => None,
                        });
                (
                    live_provider,
                    is_authenticating,
                    shared_providers,
                    url_providers,
                    server_url,
                )
            });

        if is_authenticating
            || server_url
                .as_ref()
                .is_some_and(|url| url_providers.is_authenticating(url))
        {
            return ContextServerOAuthProvider::Unavailable;
        }

        if let Some(provider) = live_provider {
            let provider = if let Some(server_url) = server_url.as_ref() {
                url_providers.get_or_insert(server_url, provider)
            } else {
                provider
            };
            shared_providers.insert(id.clone(), provider.clone());
            if let Some(access_token) = provider.access_token() {
                return ContextServerOAuthProvider::Ready {
                    provider,
                    access_token,
                };
            }
            return match provider.try_refresh_for_token(None).await {
                Ok(true) => provider
                    .access_token()
                    .map(|access_token| ContextServerOAuthProvider::Ready {
                        provider,
                        access_token,
                    })
                    .unwrap_or(ContextServerOAuthProvider::Unavailable),
                Ok(false) => ContextServerOAuthProvider::Unavailable,
                Err(error) => {
                    log::warn!("{id} OAuth token refresh failed: {error}");
                    ContextServerOAuthProvider::Unavailable
                }
            };
        }

        let Some(server_url) = server_url else {
            return ContextServerOAuthProvider::NotConfigured;
        };
        let provider = if let Some(existing) = url_providers.get(&server_url) {
            shared_providers.get_or_insert(id.clone(), existing)
        } else {
            let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
            let session = match Self::load_session(&credentials_provider, &server_url, cx).await {
                Ok(Some(session)) => session,
                Ok(None) => return ContextServerOAuthProvider::NotConfigured,
                Err(error) => {
                    log::warn!("{id} failed to load cached OAuth session: {error}");
                    return ContextServerOAuthProvider::NotConfigured;
                }
            };

            let http_client = cx.update(|cx| cx.http_client());
            let created = Self::create_oauth_token_provider(
                &id,
                &server_url,
                session,
                http_client,
                credentials_provider,
                cx,
            );
            let Some(url_provider) = url_providers.register_cached_provider(&server_url, created)
            else {
                return ContextServerOAuthProvider::Unavailable;
            };
            shared_providers.get_or_insert(id.clone(), url_provider)
        };
        if let Some(access_token) = provider.access_token() {
            return ContextServerOAuthProvider::Ready {
                provider,
                access_token,
            };
        }
        match provider.try_refresh_for_token(None).await {
            Ok(true) => provider
                .access_token()
                .map(|access_token| ContextServerOAuthProvider::Ready {
                    provider,
                    access_token,
                })
                .unwrap_or(ContextServerOAuthProvider::Unavailable),
            Ok(false) => ContextServerOAuthProvider::Unavailable,
            Err(error) => {
                log::warn!("{id} cached OAuth session refresh failed: {error}");
                ContextServerOAuthProvider::Unavailable
            }
        }
    }

    /// Returns the configured settings for a server, if it is present in the user
    /// or project settings. This is available regardless of whether the server is
    /// currently running, unlike [`Self::configuration_for_server`].
    pub fn settings_for_server(&self, id: &ContextServerId) -> Option<&ContextServerSettings> {
        self.context_server_settings
            .get(&id.0)
            .map(|entry| &entry.settings)
    }

    /// Returns whether a server is provided by an extension (as opposed to a
    /// custom Stdio/HTTP server configured directly in settings).
    ///
    /// This is derived from the configured settings rather than the runtime
    /// configuration, so it stays correct even when a custom server is disabled
    /// or has not been started yet (in which case it has no runtime state).
    pub fn is_extension_provided(&self, id: &ContextServerId, cx: &App) -> bool {
        match self.settings_for_server(id) {
            Some(ContextServerSettings::Stdio { .. } | ContextServerSettings::Http { .. }) => false,
            Some(ContextServerSettings::Extension { .. }) => true,
            // No custom settings entry: the server can only originate from an
            // extension descriptor in the registry.
            None => self
                .registry
                .read(cx)
                .context_server_descriptor(&id.0)
                .is_some(),
        }
    }

    /// Returns whether a server is enabled.
    /// Servers with no settings entry only originate from an extension
    /// descriptor in the registry, and those are enabled by default
    /// ([`ContextServerSettings::default_extension`]).
    pub fn is_server_enabled(&self, id: &ContextServerId, cx: &App) -> bool {
        match self.settings_for_server(id) {
            Some(settings) => settings.enabled(),
            None => self
                .registry
                .read(cx)
                .context_server_descriptor(&id.0)
                .is_some(),
        }
    }

    /// Returns a sorted slice of available unique context server IDs. Within the
    /// slice, context servers which have `mcp-server-` as a prefix in their ID will
    /// appear after servers that do not have this prefix in their ID.
    pub fn server_ids(&self) -> &[ContextServerId] {
        self.server_ids.as_slice()
    }

    fn populate_server_ids(&mut self, cx: &App) {
        self.server_ids = self
            .servers
            .keys()
            .cloned()
            .chain(
                self.registry
                    .read(cx)
                    .context_server_descriptors()
                    .into_iter()
                    .map(|(id, _)| ContextServerId(id)),
            )
            .chain(
                self.context_server_settings
                    .keys()
                    .map(|id| ContextServerId(id.clone())),
            )
            .unique()
            .sorted_unstable_by(
                // Sort context servers: ones without mcp-server- prefix first, then prefixed ones
                |a, b| {
                    const MCP_PREFIX: &str = "mcp-server-";
                    match (a.0.strip_prefix(MCP_PREFIX), b.0.strip_prefix(MCP_PREFIX)) {
                        // If one has mcp-server- prefix and other doesn't, non-mcp comes first
                        (Some(_), None) => std::cmp::Ordering::Greater,
                        (None, Some(_)) => std::cmp::Ordering::Less,
                        // If both have same prefix status, sort by appropriate key
                        (Some(a), Some(b)) => a.cmp(b),
                        (None, None) => a.0.cmp(&b.0),
                    }
                },
            )
            .collect();
    }

    pub fn running_servers(&self) -> Vec<Arc<ContextServer>> {
        self.servers
            .values()
            .filter_map(|state| {
                if let ContextServerState::Running { server, .. } = state {
                    Some(server.clone())
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn start_server(&mut self, server: Arc<ContextServer>, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let this = this.upgrade().context("Context server store dropped")?;
            let id = server.id();
            let settings_entry = this
                .update(cx, |this, _| {
                    this.context_server_settings.get(&id.0).cloned()
                })
                .context("Failed to get context server settings")?;

            if !settings_entry.settings.enabled() {
                return anyhow::Ok(());
            }

            let (registry, worktree_store) = this.update(cx, |this, _| {
                (this.registry.clone(), this.worktree_store.clone())
            });
            let configuration = ContextServerConfiguration::from_settings(
                settings_entry.settings,
                id.clone(),
                registry,
                worktree_store,
                cx,
            )
            .await
            .context("Failed to create context server configuration")?;

            this.update(cx, |this, cx| {
                this.run_server(server, Arc::new(configuration), cx)
            });
            Ok(())
        })
        .detach_and_log_err(cx);
    }

    pub fn stop_server(&mut self, id: &ContextServerId, cx: &mut Context<Self>) -> Result<()> {
        self.stop_server_inner(id, true, cx)
    }

    fn stop_server_inner(
        &mut self,
        id: &ContextServerId,
        clear_shared_oauth_provider: bool,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        if matches!(
            self.servers.get(id),
            Some(ContextServerState::Stopped { .. })
        ) {
            return Ok(());
        }

        let state = self
            .servers
            .remove(id)
            .context("Context server not found")?;

        let server = state.server();
        let configuration = state.configuration();
        let result = server.stop();
        drop(state);

        let stopped_state = ContextServerState::Stopped {
            configuration,
            server,
        };
        if clear_shared_oauth_provider {
            self.update_server_state(id.clone(), stopped_state, cx);
        } else {
            // Preserve any in-progress Authenticating entry while `run_server`
            // immediately transitions into `Starting`, so parked proxy requests
            // wake once directly onto the new provider instead of observing `None`.
            let status = ContextServerStatus::from_state(&stopped_state);
            self.servers.insert(id.clone(), stopped_state);
            cx.emit(ServerStatusChangedEvent {
                server_id: id.clone(),
                status,
            });
            cx.notify();
        }

        result
    }

    fn run_server(
        &mut self,
        server: Arc<ContextServer>,
        configuration: Arc<ContextServerConfiguration>,
        cx: &mut Context<Self>,
    ) {
        let id = server.id();
        if matches!(
            self.servers.get(&id),
            Some(
                ContextServerState::Starting { .. }
                    | ContextServerState::Running { .. }
                    | ContextServerState::Authenticating { .. },
            )
        ) {
            self.stop_server_inner(&id, false, cx).log_err();
        }
        let task = cx.spawn({
            let id = server.id();
            let server = server.clone();
            let configuration = configuration.clone();

            async move |this, cx| {
                let new_state = match server.clone().start(cx).await {
                    Ok(_) => {
                        debug_assert!(server.client().is_some());
                        let _transport_watch =
                            Self::watch_transport_shutdown(this.clone(), server.clone(), cx);
                        ContextServerState::Running {
                            server,
                            configuration,
                            _transport_watch,
                        }
                    }
                    Err(err) => resolve_start_failure(&id, err, server, configuration, cx).await,
                };
                this.update(cx, |this, cx| {
                    this.update_server_state(id.clone(), new_state, cx)
                })
                .log_err();
            }
        });

        self.update_server_state(
            id.clone(),
            ContextServerState::Starting {
                configuration,
                _task: task,
                server,
            },
            cx,
        );
    }

    /// Watches a running server's transport and initiates the OAuth flow if it
    /// shuts down on an authentication challenge.
    ///
    /// MCP servers may accept `initialize` unauthenticated and only send a 401
    /// with a `WWW-Authenticate` challenge on a later request or notification.
    /// The HTTP transport records the challenge, and the failed send tears
    /// down the client's output loop. Observing that shutdown — rather than
    /// relying on some request to carry a typed error back to a caller — is
    /// what lets any post-initialize 401 move the server into `AuthRequired`
    /// instead of leaving it `Running` with a dead client.
    fn watch_transport_shutdown(
        this: WeakEntity<Self>,
        server: Arc<ContextServer>,
        cx: &mut AsyncApp,
    ) -> Task<()> {
        let Some(shutdown) = server
            .client()
            .and_then(|client| client.wait_for_shutdown())
        else {
            return Task::ready(());
        };
        cx.spawn(async move |cx| {
            let Some(www_authenticate) = shutdown.await else {
                // Non-auth transport deaths leave the server state untouched,
                // as they did before this watch existed.
                return;
            };
            this.update(cx, |this, cx| {
                this.handle_auth_challenge(server, www_authenticate, cx);
            })
            .log_err();
        })
    }

    fn handle_auth_challenge(
        &mut self,
        server: Arc<ContextServer>,
        www_authenticate: oauth::WwwAuthenticate,
        cx: &mut Context<Self>,
    ) {
        let id = server.id();

        // Act only if this exact server is still the one we consider running.
        // If the state has changed since the challenge was recorded, whoever
        // changed it owns the lifecycle now.
        let Some(ContextServerState::Running {
            server: running_server,
            configuration,
            ..
        }) = self.servers.get(&id)
        else {
            return;
        };
        if !Arc::ptr_eq(running_server, &server) {
            return;
        }
        let configuration = configuration.clone();

        log::info!("{id} received 401 after initialization; initiating OAuth authorization");

        // The 401 already tore down the client's output loop. Stop the dead
        // client, then resolve auth using the captured `WWW-Authenticate` — do
        // not restart via `run_server`, as a fresh `initialize` would succeed
        // and lose the challenge.
        server.stop().log_err();

        let task = cx.spawn({
            let id = id.clone();
            let server = server.clone();
            let configuration = configuration.clone();
            async move |this, cx| {
                let new_state =
                    resolve_auth_required(&id, &www_authenticate, server, configuration, cx).await;
                this.update(cx, |this, cx| {
                    this.update_server_state(id.clone(), new_state, cx)
                })
                .log_err();
            }
        });

        self.update_server_state(
            id,
            ContextServerState::Starting {
                configuration,
                _task: task,
                server,
            },
            cx,
        );
    }

    fn remove_server(&mut self, id: &ContextServerId, cx: &mut Context<Self>) -> Result<()> {
        let state = self
            .servers
            .remove(id)
            .context("Context server not found")?;
        let removed_provider = self.shared_oauth_providers.remove(id);
        self.server_working_directories.remove(id);

        if let ContextServerConfiguration::Http { url, .. } = state.configuration().as_ref() {
            if !state.configuration().has_static_auth_header() {
                self.shared_oauth_providers_by_url
                    .clear_authenticating(url, self.oauth_owner_id);
                if let Some(provider) =
                    removed_provider.or_else(|| state.server().oauth_token_provider())
                {
                    self.shared_oauth_providers_by_url
                        .remove_provider(url, &provider);
                }
            }
            let server_url = url.clone();
            let id = id.clone();
            cx.spawn(async move |_this, cx| {
                let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
                if let Err(err) = Self::clear_session(&credentials_provider, &server_url, &cx).await
                {
                    log::warn!("{} failed to clear OAuth session on removal: {}", id, err);
                }
            })
            .detach();
        }

        drop(state);
        cx.emit(ServerStatusChangedEvent {
            server_id: id.clone(),
            status: ContextServerStatus::Stopped,
        });
        cx.notify();
        Ok(())
    }

    /// The project root a locally-spawned stdio server should use as its working
    /// directory: the active project directory, falling back to the first visible
    /// worktree. Resolves to `None` before any worktree is available.
    fn resolve_root_path(&self, cx: &App) -> Option<Arc<Path>> {
        self.project
            .as_ref()
            .and_then(|project| {
                project
                    .read_with(cx, |project, cx| project.active_project_directory(cx))
                    .ok()
                    .flatten()
            })
            .or_else(|| {
                self.worktree_store.read_with(cx, |store, cx| {
                    store.visible_worktrees(cx).fold(None, |acc, item| {
                        if acc.is_none() {
                            item.read(cx).root_dir()
                        } else {
                            acc
                        }
                    })
                })
            })
    }

    pub async fn create_context_server(
        this: WeakEntity<Self>,
        id: ContextServerId,
        configuration: Arc<ContextServerConfiguration>,
        cx: &mut AsyncApp,
    ) -> Result<(Arc<ContextServer>, Arc<ContextServerConfiguration>)> {
        let remote = configuration.remote();
        let needs_remote_command = match configuration.as_ref() {
            ContextServerConfiguration::Custom { .. }
            | ContextServerConfiguration::Extension { .. } => remote,
            ContextServerConfiguration::Http { .. } => false,
        };

        let (remote_state, is_remote_project) = this.update(cx, |this, _| {
            let remote_state = match &this.state {
                ContextServerStoreState::Remote {
                    project_id,
                    upstream_client,
                } if needs_remote_command => Some((*project_id, upstream_client.clone())),
                _ => None,
            };
            (remote_state, this.is_remote_project())
        })?;

        let root_path: Option<Arc<Path>> =
            this.update(cx, |this, cx| this.resolve_root_path(cx))?;

        let configuration = if let Some((project_id, upstream_client)) = remote_state {
            let root_dir = root_path.as_ref().map(|p| p.display().to_string());

            let response = upstream_client
                .update(cx, |client, _| {
                    client
                        .proto_client()
                        .request(proto::GetContextServerCommand {
                            project_id,
                            server_id: id.0.to_string(),
                            root_dir: root_dir.clone(),
                        })
                })
                .await?;

            let command = ContextServerCommand {
                path: PathBuf::from(&response.path),
                args: response.args.clone(),
                env: Some(response.env.clone().into_iter().collect()),
                timeout: None,
            };

            let (launcher_command, stdin_prefix) = upstream_client.update(cx, |client, _| {
                client.build_stdio_command(RemoteCommand {
                    program: response.path,
                    args: response.args,
                    env: response.env.into_iter().collect(),
                    working_dir: root_dir,
                })
            })?;

            Arc::new(ContextServerConfiguration::Custom {
                command,
                remote,
                launcher: Some(RemoteStdioLauncher {
                    command: ContextServerCommand {
                        path: launcher_command.program.into(),
                        args: launcher_command.args,
                        env: Some(launcher_command.env.into_iter().collect()),
                        timeout: None,
                    },
                    stdin_prefix: StdinPrefix(stdin_prefix),
                }),
            })
        } else {
            configuration
        };

        if let Some(server) = this.update(cx, |this, _| {
            this.context_server_factory
                .as_ref()
                .map(|factory| factory(id.clone(), configuration.clone()))
        })? {
            return Ok((server, configuration));
        }

        let cached_token_provider: Option<Arc<dyn oauth::OAuthTokenProvider>> =
            if let ContextServerConfiguration::Http { url, .. } = configuration.as_ref() {
                if configuration.has_static_auth_header() {
                    None
                } else {
                    let url_providers =
                        this.read_with(cx, |this, _| this.shared_oauth_providers_by_url.clone())?;
                    if let Some(existing) = url_providers.get(url) {
                        log::info!("{} reusing shared OAuth token provider", id);
                        Some(existing)
                    } else if url_providers.is_authenticating(url) {
                        // Avoid resurrecting a stale keychain session while another workspace is
                        // actively running interactive OAuth for this URL.
                        None
                    } else {
                        let credentials_provider =
                            cx.update(|cx| zed_credentials_provider::global(cx));
                        let http_client = cx.update(|cx| cx.http_client());

                        match Self::load_session(&credentials_provider, url, &cx).await {
                            Ok(Some(session)) => {
                                log::info!("{} loaded cached OAuth session from keychain", id);
                                let created = Self::create_oauth_token_provider(
                                    &id,
                                    url,
                                    session,
                                    http_client,
                                    credentials_provider,
                                    cx,
                                );
                                // Deduplicate concurrently loaded providers so multiple workspaces
                                // share one refresh lock and never race single-use rotating
                                // refresh tokens against each other.
                                url_providers.register_cached_provider(url, created)
                            }
                            Ok(None) => None,
                            Err(err) => {
                                log::warn!("{} failed to load cached OAuth session: {}", id, err);
                                None
                            }
                        }
                    }
                }
            } else {
                None
            };

        let server: Arc<ContextServer> = this.update(cx, |this, cx| {
            let global_timeout = this.timeout_for_server(&id, cx);

            match configuration.as_ref() {
                ContextServerConfiguration::Http {
                    url,
                    headers,
                    timeout,
                    oauth: _,
                } => {
                    let transport = HttpTransport::new_with_token_provider(
                        cx.http_client(),
                        url.to_string(),
                        headers.clone(),
                        cx.background_executor().clone(),
                        cached_token_provider.clone(),
                    );
                    anyhow::Ok(Arc::new(ContextServer::new_with_timeout(
                        id,
                        Arc::new(transport),
                        Some(Duration::from_secs(
                            timeout.unwrap_or(global_timeout).min(MAX_TIMEOUT_SECS),
                        )),
                    )))
                }
                _ => {
                    let (mut command, stdin_prefix) = match configuration.as_ref() {
                        ContextServerConfiguration::Custom {
                            launcher: Some(launcher),
                            ..
                        } => (
                            launcher.command.clone(),
                            Some(launcher.stdin_prefix.clone()),
                        ),
                        _ => (
                            configuration
                                .command()
                                .context("Missing command configuration for stdio context server")?
                                .clone(),
                            None,
                        ),
                    };
                    command.timeout = Some(
                        command
                            .timeout
                            .unwrap_or(global_timeout)
                            .min(MAX_TIMEOUT_SECS),
                    );

                    // Don't pass remote paths as working directory for locally-spawned processes
                    let working_directory = if is_remote_project { None } else { root_path };
                    anyhow::Ok(Arc::new(ContextServer::stdio(
                        id,
                        command,
                        working_directory,
                        stdin_prefix,
                    )))
                }
            }
        })??;

        Ok((server, configuration))
    }

    async fn handle_get_context_server_command(
        this: Entity<Self>,
        envelope: TypedEnvelope<proto::GetContextServerCommand>,
        mut cx: AsyncApp,
    ) -> Result<proto::ContextServerCommand> {
        let server_id = ContextServerId(envelope.payload.server_id.into());

        let (settings_entry, registry, worktree_store) =
            this.update(&mut cx, |this, inner_cx| {
                let ContextServerStoreState::Local {
                    is_headless: true, ..
                } = &this.state
                else {
                    anyhow::bail!(
                        "unexpected GetContextServerCommand request in a non-local project"
                    );
                };

                let settings = this
                    .context_server_settings
                    .get(&server_id.0)
                    .cloned()
                    .or_else(|| {
                        this.registry
                            .read(inner_cx)
                            .context_server_descriptor(&server_id.0)
                            .map(|_| ContextServerSettingsEntry {
                                worktree_id: None,
                                settings: ContextServerSettings::default_extension(),
                            })
                    })
                    .with_context(|| format!("context server `{}` not found", server_id))?;

                anyhow::Ok((settings, this.registry.clone(), this.worktree_store.clone()))
            })?;

        let configuration = ContextServerConfiguration::from_settings(
            settings_entry.settings,
            server_id.clone(),
            registry,
            worktree_store,
            &cx,
        )
        .await
        .with_context(|| format!("failed to build configuration for `{}`", server_id))?;

        let command = configuration
            .command()
            .context("context server has no command (HTTP servers don't need RPC)")?;

        Ok(proto::ContextServerCommand {
            path: command.path.display().to_string(),
            args: command.args.clone(),
            env: command
                .env
                .clone()
                .map(|env| env.into_iter().collect())
                .unwrap_or_default(),
        })
    }

    /// Merges context server settings from all visible worktrees so that servers defined
    /// in any project folder in a multi-root workspace are picked up. With no visible
    /// worktrees, falls back to user settings.
    fn resolve_all_context_server_settings(
        worktree_store: &Entity<WorktreeStore>,
        cx: &App,
    ) -> HashMap<Arc<str>, ContextServerSettingsEntry> {
        let mut merged = HashMap::default();
        let mut visible_worktrees = worktree_store.read(cx).visible_worktrees(cx).peekable();
        if visible_worktrees.peek().is_none() {
            // Without this, user servers are missing until the first worktree is added,
            // and never appear in a window that has no folder.
            for (id, settings) in &ProjectSettings::get(None, cx).context_servers {
                merged.insert(
                    id.clone(),
                    ContextServerSettingsEntry {
                        worktree_id: None,
                        settings: settings.clone(),
                    },
                );
            }
            return merged;
        }
        for worktree in visible_worktrees {
            let worktree_id = worktree.read(cx).id();
            let location = settings::SettingsLocation {
                worktree_id,
                path: RelPath::empty(),
            };
            for (id, settings) in &ProjectSettings::get(Some(location), cx).context_servers {
                merged
                    .entry(id.clone())
                    .or_insert_with(|| ContextServerSettingsEntry {
                        worktree_id: Some(worktree_id),
                        settings: settings.clone(),
                    });
            }
        }
        merged
    }

    fn create_oauth_token_provider(
        id: &ContextServerId,
        server_url: &url::Url,
        session: OAuthSession,
        http_client: Arc<dyn HttpClient>,
        credentials_provider: Arc<dyn CredentialsProvider>,
        cx: &mut AsyncApp,
    ) -> Arc<dyn oauth::OAuthTokenProvider> {
        let (token_refresh_tx, mut token_refresh_rx) = futures::channel::mpsc::unbounded();
        let id = id.clone();
        let server_url = server_url.clone();

        cx.spawn(async move |cx| {
            while let Some(refreshed_session) = token_refresh_rx.next().await {
                if let Err(err) =
                    Self::store_session(&credentials_provider, &server_url, &refreshed_session, &cx)
                        .await
                {
                    log::warn!("{} failed to persist refreshed OAuth session: {}", id, err);
                }
            }
            log::debug!("{} OAuth session persistence task ended", id);
        })
        .detach();

        Arc::new(McpOAuthTokenProvider::new(
            session,
            http_client,
            Some(token_refresh_tx),
        ))
    }

    fn timeout_for_server(&self, id: &ContextServerId, cx: &App) -> u64 {
        let worktree_id = self
            .context_server_settings
            .get(&id.0)
            .as_ref()
            .and_then(|entry| entry.worktree_id);

        ProjectSettings::get(
            worktree_id.map(|id| SettingsLocation {
                worktree_id: id,
                path: &RelPath::empty(),
            }),
            cx,
        )
        .context_server_timeout
    }

    /// Initiate the OAuth browser flow for a server in the `AuthRequired` state.
    ///
    /// This starts a loopback HTTP callback server on an ephemeral port, builds
    /// the authorization URL, opens the user's browser, waits for the callback,
    /// exchanges the code for tokens, persists them in the keychain, and restarts
    /// the server with the new token provider.
    pub fn authenticate_server(
        &mut self,
        id: &ContextServerId,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        let state = self.servers.get(id).context("Context server not found")?;
        let global_timeout = self.timeout_for_server(id, cx);

        let (discovery, server, configuration) = match state {
            ContextServerState::AuthRequired {
                discovery,
                server,
                configuration,
            } => (discovery.clone(), server.clone(), configuration.clone()),
            _ => anyhow::bail!("Server is not in AuthRequired state"),
        };

        let needs_keychain_check = match configuration.as_ref() {
            ContextServerConfiguration::Http {
                url,
                oauth: Some(oauth_settings),
                ..
            } if oauth_settings.client_secret.is_none() => Some(url.clone()),
            _ => None,
        };

        let id = id.clone();

        let task = cx.spawn({
            let id = id.clone();
            let server = server.clone();
            let configuration = configuration.clone();
            async move |this, cx| {
                if let Some(server_url) = needs_keychain_check {
                    let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
                    let has_keychain_secret =
                        Self::load_client_secret(&credentials_provider, &server_url, cx)
                            .await
                            .ok()
                            .flatten()
                            .is_some();

                    if !has_keychain_secret {
                        this.update(cx, |this, cx| {
                            this.update_server_state(
                                id.clone(),
                                ContextServerState::ClientSecretRequired {
                                    server,
                                    configuration,
                                    discovery,
                                    error: None,
                                },
                                cx,
                            );
                        })
                        .log_err();
                        return;
                    }
                }

                let result = Self::run_oauth_flow(
                    this.clone(),
                    id.clone(),
                    discovery.clone(),
                    configuration.clone(),
                    global_timeout,
                    cx,
                )
                .await;

                if let Err(err) = &result {
                    log::error!("{} OAuth authentication failed: {:?}", id, err);
                    this.update(cx, |this, cx| {
                        this.update_server_state(
                            id.clone(),
                            ContextServerState::Error {
                                server,
                                configuration,
                                error: format!("{err:#}").into(),
                            },
                            cx,
                        )
                    })
                    .log_err();
                }
            }
        });

        self.update_server_state(
            id,
            ContextServerState::Authenticating {
                server,
                configuration,
                _task: task,
            },
            cx,
        );

        Ok(())
    }

    /// Store the client secret and proceed with authentication.
    pub fn submit_client_secret(
        &mut self,
        id: &ContextServerId,
        secret: String,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        let state = self.servers.get(id).context("Context server not found")?;
        let global_timeout = self.timeout_for_server(id, cx);

        let (server, configuration, discovery) = match state {
            ContextServerState::ClientSecretRequired {
                server,
                configuration,
                discovery,
                ..
            } => (server.clone(), configuration.clone(), discovery.clone()),
            _ => anyhow::bail!("Server is not in ClientSecretRequired state"),
        };

        let server_url = match configuration.as_ref() {
            ContextServerConfiguration::Http { url, .. } => url.clone(),
            _ => anyhow::bail!("OAuth only supported for HTTP servers"),
        };

        let id = id.clone();

        let task = cx.spawn({
            let id = id.clone();
            let server = server.clone();
            let configuration = configuration.clone();
            async move |this, cx| {
                // Store the secret if non-empty (empty means public client / skip).
                if !secret.is_empty() {
                    let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
                    if let Err(err) =
                        Self::store_client_secret(&credentials_provider, &server_url, &secret, cx)
                            .await
                    {
                        log::error!(
                            "{} failed to store client secret in keychain: {:?}",
                            id,
                            err
                        );
                    }
                }

                let result = Self::run_oauth_flow(
                    this.clone(),
                    id.clone(),
                    discovery.clone(),
                    configuration.clone(),
                    global_timeout,
                    cx,
                )
                .await;

                if let Err(err) = &result {
                    log::error!("{} OAuth authentication failed: {:?}", id, err);

                    let is_bad_client_credentials = err
                        .downcast_ref::<oauth::OAuthTokenError>()
                        .is_some_and(|e| e.error == "unauthorized_client");

                    if is_bad_client_credentials {
                        // Clear the bad secret from the keychain so the user
                        // gets a fresh prompt.
                        let credentials_provider =
                            cx.update(|cx| zed_credentials_provider::global(cx));
                        Self::clear_client_secret(&credentials_provider, &server_url, cx)
                            .await
                            .log_err();

                        this.update(cx, |this, cx| {
                            this.update_server_state(
                                id.clone(),
                                ContextServerState::ClientSecretRequired {
                                    server,
                                    configuration,
                                    discovery,
                                    error: Some(format!("{err:#}").into()),
                                },
                                cx,
                            );
                        })
                        .log_err();
                    } else {
                        this.update(cx, |this, cx| {
                            this.update_server_state(
                                id.clone(),
                                ContextServerState::Error {
                                    server,
                                    configuration,
                                    error: format!("{err:#}").into(),
                                },
                                cx,
                            )
                        })
                        .log_err();
                    }
                }
            }
        });

        self.update_server_state(
            id,
            ContextServerState::Authenticating {
                server,
                configuration,
                _task: task,
            },
            cx,
        );

        Ok(())
    }

    async fn run_oauth_flow(
        this: WeakEntity<Self>,
        id: ContextServerId,
        discovery: Arc<OAuthDiscovery>,
        configuration: Arc<ContextServerConfiguration>,
        global_timeout: u64,
        cx: &mut AsyncApp,
    ) -> Result<()> {
        let resource = oauth::canonical_server_uri(&discovery.resource_metadata.resource);
        let pkce = oauth::generate_pkce_challenge();

        let mut state_bytes = [0u8; 32];
        rand::rng().fill(&mut state_bytes);
        let state_param: String = state_bytes.iter().map(|b| format!("{:02x}", b)).collect();

        // Start a loopback HTTP server on an ephemeral port. The redirect URI
        // includes this port so the browser sends the callback directly to our
        // process.
        let (redirect_uri, callback_rx) =
            oauth::start_callback_server().context("Failed to start OAuth callback server")?;

        let http_client = cx.update(|cx| cx.http_client());
        let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
        let server_url = match configuration.as_ref() {
            ContextServerConfiguration::Http { url, .. } => url.clone(),
            _ => anyhow::bail!("OAuth authentication only supported for HTTP servers"),
        };

        let client_registration = match configuration.as_ref() {
            ContextServerConfiguration::Http {
                url,
                oauth: Some(oauth_settings),
                ..
            } => {
                // Pre-registered client. Resolve the secret from settings, then keychain.
                let client_secret = if oauth_settings.client_secret.is_some() {
                    oauth_settings.client_secret.clone()
                } else {
                    Self::load_client_secret(&credentials_provider, url, cx)
                        .await
                        .ok()
                        .flatten()
                };
                oauth::OAuthClientRegistration {
                    client_id: oauth_settings.client_id.clone(),
                    client_secret,
                }
            }
            _ => oauth::resolve_client_registration(&http_client, &discovery, &redirect_uri)
                .await
                .context("Failed to resolve OAuth client registration")?,
        };

        let auth_url = oauth::build_authorization_url(
            &discovery.auth_server_metadata,
            &client_registration.client_id,
            &redirect_uri,
            &discovery.scopes,
            &resource,
            &pkce,
            &state_param,
        );

        cx.update(|cx| cx.open_url(auth_url.as_str()));

        let callback = callback_rx
            .await
            .context("OAuth callback server received an invalid request")?;

        if callback.state != state_param {
            anyhow::bail!("OAuth state parameter mismatch (possible CSRF)");
        }

        let tokens = oauth::exchange_code(
            &http_client,
            &discovery.auth_server_metadata,
            &callback.code,
            &client_registration.client_id,
            &redirect_uri,
            &pkce.verifier,
            &resource,
            client_registration.client_secret.as_deref(),
        )
        .await
        .context("Failed to exchange authorization code for tokens")?;

        let session = OAuthSession {
            token_endpoint: discovery.auth_server_metadata.token_endpoint.clone(),
            resource: discovery.resource_metadata.resource.clone(),
            client_registration,
            tokens,
        };

        Self::store_session(&credentials_provider, &server_url, &session, cx)
            .await
            .context("Failed to persist OAuth session in keychain")?;

        let token_provider = Self::create_oauth_token_provider(
            &id,
            &server_url,
            session,
            http_client.clone(),
            credentials_provider,
            cx,
        );

        let new_server = this.update(cx, |_this, cx| match configuration.as_ref() {
            ContextServerConfiguration::Http {
                url,
                headers,
                timeout,
                oauth: _,
            } => {
                let transport = HttpTransport::new_with_token_provider(
                    http_client.clone(),
                    url.to_string(),
                    headers.clone(),
                    cx.background_executor().clone(),
                    Some(token_provider.clone()),
                );
                Ok(Arc::new(ContextServer::new_with_timeout(
                    id.clone(),
                    Arc::new(transport),
                    Some(Duration::from_secs(
                        timeout.unwrap_or(global_timeout).min(MAX_TIMEOUT_SECS),
                    )),
                )))
            }
            _ => anyhow::bail!("OAuth authentication only supported for HTTP servers"),
        })??;

        this.update(cx, |this, cx| {
            this.shared_oauth_providers
                .insert(id.clone(), token_provider.clone());
            this.shared_oauth_providers_by_url
                .insert(&server_url, token_provider.clone());
            this.run_server(new_server, configuration, cx);
        })?;

        Ok(())
    }

    /// Store the full OAuth session in the system keychain, keyed by the
    /// server's canonical URI.
    async fn store_session(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        session: &OAuthSession,
        cx: &AsyncApp,
    ) -> Result<()> {
        let key = Self::keychain_key(server_url);
        let json = serde_json::to_string(session)?;
        credentials_provider
            .write_credentials(&key, "mcp-oauth", json.as_bytes(), cx)
            .await
    }

    /// Load the full OAuth session from the system keychain for the given
    /// server URL.
    async fn load_session(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        cx: &AsyncApp,
    ) -> Result<Option<OAuthSession>> {
        let key = Self::keychain_key(server_url);
        match credentials_provider.read_credentials(&key, cx).await? {
            Some((_username, password_bytes)) => {
                let session: OAuthSession = serde_json::from_slice(&password_bytes)?;
                Ok(Some(session))
            }
            None => Ok(None),
        }
    }

    /// Clear the stored OAuth session from the system keychain.
    async fn clear_session(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        cx: &AsyncApp,
    ) -> Result<()> {
        let key = Self::keychain_key(server_url);
        credentials_provider.delete_credentials(&key, cx).await
    }

    fn keychain_key(server_url: &url::Url) -> String {
        format!("mcp-oauth:{}", oauth::canonical_server_uri(server_url))
    }

    fn client_secret_keychain_key(server_url: &url::Url) -> String {
        format!(
            "mcp-oauth-client-secret:{}",
            oauth::canonical_server_uri(server_url)
        )
    }

    async fn load_client_secret(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        cx: &AsyncApp,
    ) -> Result<Option<String>> {
        let key = Self::client_secret_keychain_key(server_url);
        match credentials_provider.read_credentials(&key, cx).await? {
            Some((_username, secret_bytes)) => Ok(Some(String::from_utf8(secret_bytes)?)),
            None => Ok(None),
        }
    }

    pub async fn store_client_secret(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        secret: &str,
        cx: &AsyncApp,
    ) -> Result<()> {
        let key = Self::client_secret_keychain_key(server_url);
        credentials_provider
            .write_credentials(&key, "mcp-oauth-client-secret", secret.as_bytes(), cx)
            .await
    }

    async fn clear_client_secret(
        credentials_provider: &Arc<dyn CredentialsProvider>,
        server_url: &url::Url,
        cx: &AsyncApp,
    ) -> Result<()> {
        let key = Self::client_secret_keychain_key(server_url);
        credentials_provider.delete_credentials(&key, cx).await
    }

    /// Log out of an OAuth-authenticated MCP server: clear the stored OAuth
    /// session from the keychain and stop the server.
    pub fn logout_server(&mut self, id: &ContextServerId, cx: &mut Context<Self>) -> Result<()> {
        let state = self.servers.get(id).context("Context server not found")?;
        let configuration = state.configuration();

        let server_url = match configuration.as_ref() {
            ContextServerConfiguration::Http { url, .. } => url.clone(),
            _ => anyhow::bail!("logout only applies to HTTP servers with OAuth"),
        };

        let id = id.clone();
        self.shared_oauth_providers.remove(&id);
        self.shared_oauth_providers_by_url
            .remove_on_logout(&server_url);
        self.stop_server(&id, cx)?;

        cx.spawn(async move |this, cx| {
            let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
            if let Err(err) = Self::clear_session(&credentials_provider, &server_url, &cx).await {
                log::error!("{} failed to clear OAuth session: {}", id, err);
            }
            // Also clear any client secret so the user gets a fresh prompt on
            // the next authentication attempt.
            Self::clear_client_secret(&credentials_provider, &server_url, &cx)
                .await
                .log_err();
            // Trigger server recreation so the next start uses a fresh
            // transport without the old (now-invalidated) token provider.
            this.update(cx, |this, cx| {
                this.available_context_servers_changed(cx);
            })
            .log_err();
        })
        .detach();

        Ok(())
    }

    fn sync_shared_oauth_provider(&self, id: &ContextServerId, state: &ContextServerState) {
        let status = ContextServerStatus::from_state(state);
        let configuration = state.configuration();
        let http_oauth_url = match configuration.as_ref() {
            ContextServerConfiguration::Http { url, .. }
                if !configuration.has_static_auth_header() =>
            {
                Some(url)
            }
            _ => None,
        };
        match status {
            ContextServerStatus::Authenticating => {
                self.shared_oauth_providers.set_authenticating(id.clone());
                if let Some(url) = http_oauth_url {
                    self.shared_oauth_providers_by_url
                        .set_authenticating(url, self.oauth_owner_id);
                }
            }
            ContextServerStatus::AuthRequired
            | ContextServerStatus::ClientSecretRequired { .. } => {
                let previous_provider = self.shared_oauth_providers.remove(id);
                if let Some(url) = http_oauth_url {
                    self.shared_oauth_providers_by_url
                        .clear_authenticating(url, self.oauth_owner_id);
                    if let Some(provider) =
                        previous_provider.or_else(|| state.server().oauth_token_provider())
                    {
                        self.shared_oauth_providers_by_url
                            .remove_provider(url, &provider);
                    }
                }
            }
            ContextServerStatus::Stopped => {
                self.shared_oauth_providers.remove(id);
                if let Some(url) = http_oauth_url {
                    self.shared_oauth_providers_by_url
                        .clear_authenticating(url, self.oauth_owner_id);
                }
            }
            ContextServerStatus::Starting | ContextServerStatus::Running => {
                if let Some(provider) = state.server().oauth_token_provider() {
                    let canonical = if let Some(url) = http_oauth_url {
                        self.shared_oauth_providers_by_url
                            .insert_if_missing_or_owner_authenticating(
                                url,
                                self.oauth_owner_id,
                                provider,
                            )
                    } else {
                        provider
                    };
                    self.shared_oauth_providers.insert(id.clone(), canonical);
                } else if state.configuration().has_static_auth_header() {
                    self.shared_oauth_providers.remove(id);
                } else {
                    self.shared_oauth_providers.clear_authenticating(id);
                    if let Some(url) = http_oauth_url {
                        self.shared_oauth_providers_by_url
                            .clear_authenticating(url, self.oauth_owner_id);
                    }
                }
            }
            ContextServerStatus::Error(_) => {
                if let Some(provider) = state.server().oauth_token_provider() {
                    let canonical = if let Some(url) = http_oauth_url {
                        self.shared_oauth_providers_by_url
                            .insert_if_missing_or_owner_authenticating(
                                url,
                                self.oauth_owner_id,
                                provider,
                            )
                    } else {
                        provider
                    };
                    self.shared_oauth_providers.insert(id.clone(), canonical);
                } else {
                    self.shared_oauth_providers.remove(id);
                    if let Some(url) = http_oauth_url {
                        self.shared_oauth_providers_by_url
                            .clear_authenticating(url, self.oauth_owner_id);
                    }
                }
            }
        }
    }

    fn update_server_state(
        &mut self,
        id: ContextServerId,
        state: ContextServerState,
        cx: &mut Context<Self>,
    ) {
        let status = ContextServerStatus::from_state(&state);
        self.sync_shared_oauth_provider(&id, &state);
        self.servers.insert(id.clone(), state);
        cx.emit(ServerStatusChangedEvent {
            server_id: id,
            status,
        });
        cx.notify();
    }

    fn available_context_servers_changed(&mut self, cx: &mut Context<Self>) {
        if self.update_servers_task.is_some() {
            self.needs_server_update = true;
        } else {
            self.needs_server_update = false;
            self.update_servers_task = Some(cx.spawn(async move |this, cx| {
                if let Err(err) = Self::maintain_servers(this.clone(), cx).await {
                    log::error!("Error maintaining context servers: {}", err);
                }

                this.update(cx, |this, cx| {
                    this.populate_server_ids(cx);
                    cx.notify();
                    this.update_servers_task.take();
                    if this.needs_server_update {
                        this.available_context_servers_changed(cx);
                    }
                })?;

                Ok(())
            }));
        }
    }

    async fn maintain_servers(this: WeakEntity<Self>, cx: &mut AsyncApp) -> Result<()> {
        // Don't start context servers if AI is disabled
        let ai_disabled = this.update(cx, |_, cx| DisableAiSettings::get_global(cx).disable_ai)?;
        if ai_disabled {
            // Stop all running servers when AI is disabled
            this.update(cx, |this, cx| {
                let server_ids: Vec<_> = this.servers.keys().cloned().collect();
                for id in server_ids {
                    let _ = this.stop_server(&id, cx);
                }
            })?;
            return Ok(());
        }

        let (mut configured_servers, registry, worktree_store) = this.update(cx, |this, _| {
            (
                this.context_server_settings.clone(),
                this.registry.clone(),
                this.worktree_store.clone(),
            )
        })?;

        for (id, _) in registry.read_with(cx, |registry, _| registry.context_server_descriptors()) {
            configured_servers
                .entry(id)
                .or_insert(ContextServerSettingsEntry {
                    worktree_id: None,
                    settings: ContextServerSettings::default_extension(),
                });
        }

        let (enabled_servers, disabled_servers): (HashMap<_, _>, HashMap<_, _>) =
            configured_servers
                .into_iter()
                .partition(|(_, entry)| entry.settings.enabled());

        let configured_servers =
            join_all(enabled_servers.into_iter().map(|(id, settings_entry)| {
                let id = ContextServerId(id);
                ContextServerConfiguration::from_settings(
                    settings_entry.settings,
                    id.clone(),
                    registry.clone(),
                    worktree_store.clone(),
                    cx,
                )
                .map(move |config| (id, config))
            }))
            .await
            .into_iter()
            .filter_map(|(id, config)| config.map(|config| (id, config)))
            .collect::<HashMap<_, _>>();

        let mut servers_to_start = Vec::new();
        let mut servers_to_remove = HashSet::default();
        let mut servers_to_stop = HashSet::default();

        this.update(cx, |this, cx| {
            for server_id in this.servers.keys() {
                // All servers that are not in desired_servers should be removed from the store.
                // This can happen if the user removed a server from the context server settings.
                if !configured_servers.contains_key(server_id) {
                    if disabled_servers.contains_key(&server_id.0) {
                        servers_to_stop.insert(server_id.clone());
                    } else {
                        servers_to_remove.insert(server_id.clone());
                    }
                }
            }

            let is_remote_project = this.is_remote_project();
            let root_path = this.resolve_root_path(cx);

            for (id, config) in configured_servers {
                let state = this.servers.get(&id);
                let is_stopped = matches!(state, Some(ContextServerState::Stopped { .. }));
                let existing_config = state.as_ref().map(|state| state.configuration());
                let working_directory =
                    working_directory_for(&config, root_path.clone(), is_remote_project);
                // A running server that was started before the project root became
                // available keeps its stale working directory, since the working
                // directory is not part of `ContextServerConfiguration`. Restart it
                // when the resolved working directory no longer matches.
                let working_directory_changed = state.is_some()
                    && !is_stopped
                    && this.server_working_directories.get(&id) != Some(&working_directory);
                if existing_config.as_deref() != Some(&config)
                    || is_stopped
                    || working_directory_changed
                {
                    let config = Arc::new(config);
                    servers_to_start.push((id.clone(), config, working_directory));
                    if this.servers.contains_key(&id) {
                        servers_to_stop.insert(id);
                    }
                }
            }

            anyhow::Ok(())
        })??;

        this.update(cx, |this, inner_cx| {
            for id in servers_to_stop {
                this.stop_server(&id, inner_cx)?;
            }
            for id in servers_to_remove {
                this.remove_server(&id, inner_cx)?;
            }
            anyhow::Ok(())
        })??;

        for (id, config, working_directory) in servers_to_start {
            match Self::create_context_server(this.clone(), id.clone(), config, cx).await {
                Ok((server, config)) => {
                    this.update(cx, |this, cx| {
                        this.server_working_directories
                            .insert(id.clone(), working_directory);
                        this.run_server(server, config, cx);
                    })?;
                }
                Err(err) => {
                    log::error!("{id} context server failed to create: {err:#}");
                    this.update(cx, |_this, cx| {
                        cx.emit(ServerStatusChangedEvent {
                            server_id: id,
                            status: ContextServerStatus::Error(err.to_string().into()),
                        });
                        cx.notify();
                    })?;
                }
            }
        }

        Ok(())
    }
}

/// The working directory a server will be spawned with, mirroring the choice
/// made in [`ContextServerStore::create_context_server`]: only locally-spawned
/// stdio servers use the project root; HTTP and remote servers use none.
fn working_directory_for(
    configuration: &ContextServerConfiguration,
    root_path: Option<Arc<Path>>,
    is_remote_project: bool,
) -> Option<Arc<Path>> {
    match configuration {
        ContextServerConfiguration::Http { .. } => None,
        _ if is_remote_project => None,
        _ => root_path,
    }
}

/// Determines the appropriate server state after a start attempt fails.
///
/// When the error is an HTTP 401 with no static auth header configured,
/// attempts OAuth discovery so the UI can offer an authentication flow.
async fn resolve_start_failure(
    id: &ContextServerId,
    err: anyhow::Error,
    server: Arc<ContextServer>,
    configuration: Arc<ContextServerConfiguration>,
    cx: &AsyncApp,
) -> ContextServerState {
    // Read the challenge from the transport rather than downcasting `err`: it
    // is recorded before the failed send's error propagates, so a 401 is
    // recognized even when another error (e.g. the request timeout) wins the
    // race to become the reported startup failure.
    let www_authenticate = server.auth_challenge();

    // When the error is NOT a 401 but there is a cached OAuth session in the
    // keychain, the session is likely stale/expired and caused the failure
    // (e.g. timeout because the server rejected the token silently). Clear it
    // so the next start attempt can get a clean 401 and trigger the auth flow.
    // If there is no such session this is an ordinary startup error.
    if www_authenticate.is_none() {
        let server_url = match configuration.as_ref() {
            ContextServerConfiguration::Http { url, .. }
                if !configuration.has_static_auth_header() =>
            {
                url.clone()
            }
            _ => {
                log::error!("{id} context server failed to start: {err}");
                return ContextServerState::Error {
                    configuration,
                    server,
                    error: err.to_string().into(),
                };
            }
        };

        let credentials_provider = cx.update(|cx| zed_credentials_provider::global(cx));
        match ContextServerStore::load_session(&credentials_provider, &server_url, cx).await {
            Ok(Some(_)) => {
                log::info!("{id} start failed with a cached OAuth session present; clearing it");
                ContextServerStore::clear_session(&credentials_provider, &server_url, cx)
                    .await
                    .log_err();
            }
            _ => {
                log::error!("{id} context server failed to start: {err}");
                return ContextServerState::Error {
                    configuration,
                    server,
                    error: err.to_string().into(),
                };
            }
        }
    }

    let default_www_authenticate = oauth::WwwAuthenticate {
        resource_metadata: None,
        scope: None,
        error: None,
        error_description: None,
    };
    let www_authenticate = www_authenticate
        .as_ref()
        .unwrap_or(&default_www_authenticate);

    resolve_auth_required(id, www_authenticate, server, configuration, cx).await
}

/// Runs OAuth discovery for a server that returned a 401 and produces the
/// appropriate state (`AuthRequired`, `ClientSecretRequired`, or `Error`).
///
/// Shared by the startup path ([`resolve_start_failure`]) and the
/// post-initialize path ([`ContextServerStore::handle_auth_challenge`]) so
/// that a 401 at any point — not only during `initialize` — can initiate the
/// OAuth flow.
async fn resolve_auth_required(
    id: &ContextServerId,
    www_authenticate: &oauth::WwwAuthenticate,
    server: Arc<ContextServer>,
    configuration: Arc<ContextServerConfiguration>,
    cx: &AsyncApp,
) -> ContextServerState {
    if configuration.has_static_auth_header() {
        log::warn!("{id} received 401 with a static Authorization header configured");
        return ContextServerState::Error {
            configuration,
            server,
            error: "Server returned 401 Unauthorized. Check your configured Authorization header."
                .into(),
        };
    }

    let server_url = match configuration.as_ref() {
        ContextServerConfiguration::Http { url, .. } => url.clone(),
        _ => {
            log::error!("{id} got OAuth 401 on a non-HTTP transport");
            return ContextServerState::Error {
                configuration,
                server,
                error: "Server returned 401 Unauthorized on a non-HTTP transport".into(),
            };
        }
    };

    let http_client = cx.update(|cx| cx.http_client());

    match context_server::oauth::discover(&http_client, &server_url, www_authenticate).await {
        Ok(discovery) => {
            use context_server::oauth::{
                ClientRegistrationStrategy, determine_registration_strategy,
            };

            let has_preregistered_client_id = matches!(
                configuration.as_ref(),
                ContextServerConfiguration::Http { oauth: Some(_), .. }
            );

            let strategy = determine_registration_strategy(&discovery.auth_server_metadata);

            if matches!(strategy, ClientRegistrationStrategy::Unavailable)
                && !has_preregistered_client_id
            {
                log::error!(
                    "{id} authorization server supports neither CIMD nor DCR, \
                     and no pre-registered client_id is configured"
                );
                return ContextServerState::Error {
                    configuration,
                    server,
                    error: "Authorization server supports neither CIMD nor DCR. \
                            Configure a pre-registered client_id in your settings \
                            under the \"oauth\" key."
                        .into(),
                };
            }

            log::info!(
                "{id} requires OAuth authorization (auth server: {})",
                discovery.auth_server_metadata.issuer,
            );
            ContextServerState::AuthRequired {
                server,
                configuration,
                discovery: Arc::new(discovery),
            }
        }
        Err(discovery_err) => {
            log::error!("{id} OAuth discovery failed: {discovery_err}");
            ContextServerState::Error {
                configuration,
                server,
                error: format!("OAuth discovery failed: {discovery_err}").into(),
            }
        }
    }
}
