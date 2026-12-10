use crate::{AgentToolOutput, AnyAgentTool, ToolCallEventStream, ToolInput};
use agent_client_protocol::v2::schema as acp;
use anyhow::Result;
use collections::{BTreeMap, HashMap};
use context_server::{ContextServerId, client::NotificationSubscription};
use futures::FutureExt as _;
use gpui::{App, AppContext, AsyncApp, Context, Entity, EventEmitter, SharedString, Task};
use language_model::{LanguageModelImage, LanguageModelImageExt, LanguageModelToolResultContent};
use project::context_server_store::{ContextServerStatus, ContextServerStore};
use std::sync::Arc;
use util::{ResultExt, markdown::MarkdownEscaped};

/// Maximum number of characters to show from a tool argument in the
/// collapsed tool-call header. Longer values are truncated with an ellipsis.
const MAX_INLINE_ARG_LEN: usize = 120;

/// Generates a tool ID for an MCP tool that can be used in settings.
///
/// The format is `mcp:<server_id>:<tool_name>` to avoid collisions with built-in tools.
pub fn mcp_tool_id(server_id: &str, tool_name: &str) -> String {
    format!("mcp:{}:{}", server_id, tool_name)
}

pub struct ContextServerPrompt {
    pub server_id: ContextServerId,
    pub prompt: context_server::types::Prompt,
}

pub enum ContextServerRegistryEvent {
    ToolsChanged,
    PromptsChanged,
}

impl EventEmitter<ContextServerRegistryEvent> for ContextServerRegistry {}

pub struct ContextServerRegistry {
    server_store: Entity<ContextServerStore>,
    registered_servers: HashMap<ContextServerId, RegisteredContextServer>,
    _subscription: gpui::Subscription,
}

struct RegisteredContextServer {
    tools: BTreeMap<SharedString, Arc<dyn AnyAgentTool>>,
    prompts: BTreeMap<SharedString, ContextServerPrompt>,
    load_tools: Task<Result<()>>,
    load_prompts: Task<Result<()>>,
    _tools_updated_subscription: Option<NotificationSubscription>,
}

impl ContextServerRegistry {
    pub fn new(server_store: Entity<ContextServerStore>, cx: &mut Context<Self>) -> Self {
        let mut this = Self {
            server_store: server_store.clone(),
            registered_servers: HashMap::default(),
            _subscription: cx.subscribe(&server_store, Self::handle_context_server_store_event),
        };
        for server in server_store.read(cx).running_servers() {
            this.reload_tools_for_server(server.id(), cx);
            this.reload_prompts_for_server(server.id(), cx);
        }
        this
    }

    pub fn servers(
        &self,
    ) -> impl Iterator<
        Item = (
            &ContextServerId,
            &BTreeMap<SharedString, Arc<dyn AnyAgentTool>>,
        ),
    > {
        self.registered_servers
            .iter()
            .map(|(id, server)| (id, &server.tools))
    }

    pub fn prompts(&self) -> impl Iterator<Item = &ContextServerPrompt> {
        self.registered_servers
            .values()
            .flat_map(|server| server.prompts.values())
    }

    pub fn find_prompt(
        &self,
        server_id: Option<&ContextServerId>,
        name: &str,
    ) -> Option<&ContextServerPrompt> {
        if let Some(server_id) = server_id {
            self.registered_servers
                .get(server_id)
                .and_then(|server| server.prompts.get(name))
        } else {
            self.registered_servers
                .values()
                .find_map(|server| server.prompts.get(name))
        }
    }

    pub fn server_store(&self) -> &Entity<ContextServerStore> {
        &self.server_store
    }

    fn get_or_register_server(
        &mut self,
        server_id: &ContextServerId,
        cx: &mut Context<Self>,
    ) -> &mut RegisteredContextServer {
        self.registered_servers
            .entry(server_id.clone())
            .or_insert_with(|| Self::init_registered_server(server_id, &self.server_store, cx))
    }

    fn init_registered_server(
        server_id: &ContextServerId,
        server_store: &Entity<ContextServerStore>,
        cx: &mut Context<Self>,
    ) -> RegisteredContextServer {
        let tools_updated_subscription = server_store
            .read(cx)
            .get_running_server(server_id)
            .and_then(|server| {
                let client = server.client()?;

                if !client.capable(context_server::protocol::ServerCapability::Tools) {
                    return None;
                }

                let server_id = server.id();
                let this = cx.entity().downgrade();

                Some(client.on_notification(
                    "notifications/tools/list_changed",
                    Box::new(move |_params, cx: AsyncApp| {
                        let server_id = server_id.clone();
                        let this = this.clone();
                        cx.spawn(async move |cx| {
                            this.update(cx, |this, cx| {
                                log::info!(
                                    "Received tools/list_changed notification for server {}",
                                    server_id
                                );
                                this.reload_tools_for_server(server_id, cx);
                            })
                        })
                        .detach();
                    }),
                ))
            });

        RegisteredContextServer {
            tools: BTreeMap::default(),
            prompts: BTreeMap::default(),
            load_tools: Task::ready(Ok(())),
            load_prompts: Task::ready(Ok(())),
            _tools_updated_subscription: tools_updated_subscription,
        }
    }

    fn reload_tools_for_server(&mut self, server_id: ContextServerId, cx: &mut Context<Self>) {
        let Some(server) = self.server_store.read(cx).get_running_server(&server_id) else {
            return;
        };
        let Some(client) = server.client() else {
            return;
        };

        if !client.capable(context_server::protocol::ServerCapability::Tools) {
            return;
        }

        let registered_server = self.get_or_register_server(&server_id, cx);
        registered_server.load_tools = cx.spawn(async move |this, cx| {
            let response = client
                .request::<context_server::types::requests::ListTools>(())
                .await;

            this.update(cx, |this, cx| {
                let Some(registered_server) = this.registered_servers.get_mut(&server_id) else {
                    return;
                };

                registered_server.tools.clear();
                if let Some(response) = response.log_err() {
                    for tool in response.tools {
                        let tool = Arc::new(ContextServerTool::new(
                            this.server_store.clone(),
                            server.id(),
                            tool,
                        ));
                        registered_server.tools.insert(tool.name(), tool);
                    }
                    cx.emit(ContextServerRegistryEvent::ToolsChanged);
                    cx.notify();
                }
            })
        });
    }

    fn reload_prompts_for_server(&mut self, server_id: ContextServerId, cx: &mut Context<Self>) {
        let Some(server) = self.server_store.read(cx).get_running_server(&server_id) else {
            return;
        };
        let Some(client) = server.client() else {
            return;
        };
        if !client.capable(context_server::protocol::ServerCapability::Prompts) {
            return;
        }

        let registered_server = self.get_or_register_server(&server_id, cx);

        registered_server.load_prompts = cx.spawn(async move |this, cx| {
            let response = client
                .request::<context_server::types::requests::PromptsList>(())
                .await;

            this.update(cx, |this, cx| {
                let Some(registered_server) = this.registered_servers.get_mut(&server_id) else {
                    return;
                };

                registered_server.prompts.clear();
                if let Some(response) = response.log_err() {
                    for prompt in response.prompts {
                        let name: SharedString = prompt.name.clone().into();
                        registered_server.prompts.insert(
                            name,
                            ContextServerPrompt {
                                server_id: server_id.clone(),
                                prompt,
                            },
                        );
                    }
                    cx.emit(ContextServerRegistryEvent::PromptsChanged);
                    cx.notify();
                }
            })
        });
    }

    fn handle_context_server_store_event(
        &mut self,
        _: Entity<ContextServerStore>,
        event: &project::context_server_store::ServerStatusChangedEvent,
        cx: &mut Context<Self>,
    ) {
        let project::context_server_store::ServerStatusChangedEvent { server_id, status } = event;

        match status {
            ContextServerStatus::Starting | ContextServerStatus::Authenticating => {}
            ContextServerStatus::Running => {
                self.reload_tools_for_server(server_id.clone(), cx);
                self.reload_prompts_for_server(server_id.clone(), cx);
            }
            ContextServerStatus::Stopped
            | ContextServerStatus::Error(_)
            | ContextServerStatus::AuthRequired
            | ContextServerStatus::ClientSecretRequired { .. } => {
                if let Some(registered_server) = self.registered_servers.remove(server_id) {
                    if !registered_server.tools.is_empty() {
                        cx.emit(ContextServerRegistryEvent::ToolsChanged);
                    }
                    if !registered_server.prompts.is_empty() {
                        cx.emit(ContextServerRegistryEvent::PromptsChanged);
                    }
                }
                cx.notify();
            }
        };
    }
}

struct ContextServerTool {
    store: Entity<ContextServerStore>,
    server_id: ContextServerId,
    tool: context_server::types::Tool,
}

impl ContextServerTool {
    fn new(
        store: Entity<ContextServerStore>,
        server_id: ContextServerId,
        tool: context_server::types::Tool,
    ) -> Self {
        Self {
            store,
            server_id,
            tool,
        }
    }
}

impl AnyAgentTool for ContextServerTool {
    fn name(&self) -> SharedString {
        self.tool.name.clone().into()
    }

    fn description(&self) -> SharedString {
        self.tool.description.clone().unwrap_or_default().into()
    }

    fn kind(&self) -> acp::ToolKind {
        acp::ToolKind::Other
    }

    fn initial_title(&self, input: serde_json::Value, _cx: &mut App) -> SharedString {
        format_mcp_initial_title(&self.tool.name, &input).into()
    }

    fn input_schema(&self) -> serde_json::Value {
        let mut schema = self.tool.input_schema.clone();
        schema = match schema {
            serde_json::Value::Null => {
                serde_json::json!({ "type": "object", "properties": {} })
            }
            serde_json::Value::Object(map) if map.is_empty() => {
                serde_json::json!({ "type": "object", "properties": {} })
            }
            _ => schema,
        };
        language_model::tool_schema::normalize_tool_schema(&mut schema);
        schema
    }

    fn run(
        self: Arc<Self>,
        input: ToolInput<serde_json::Value>,
        event_stream: ToolCallEventStream,
        cx: &mut App,
    ) -> Task<Result<AgentToolOutput, AgentToolOutput>> {
        let Some(server) = self.store.read(cx).get_running_server(&self.server_id) else {
            return Task::ready(Err(anyhow::anyhow!("Context server not found").into()));
        };
        let tool_name = self.tool.name.clone();
        let tool_id = mcp_tool_id(&self.server_id.0, &self.tool.name);
        let display_name = self.tool.name.clone();
        let initial_title = self.initial_title(serde_json::Value::Null, cx);
        let authorize =
            event_stream.authorize_third_party_tool(initial_title, tool_id, display_name, cx);

        cx.spawn(async move |cx| {
            let input = input
                .recv()
                .await
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;

            authorize
                .await
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;

            let Some(protocol) = server.client() else {
                return Err(anyhow::anyhow!("Context server not initialized").into());
            };

            let arguments = if let serde_json::Value::Object(map) = input {
                Some(map.into_iter().collect())
            } else {
                None
            };

            log::trace!(
                "Running tool: {} with arguments: {:?}",
                tool_name,
                arguments
            );

            let request = protocol.request::<context_server::types::requests::CallTool>(
                context_server::types::CallToolParams {
                    name: tool_name,
                    arguments,
                    meta: None,
                },
            );

            let response = futures::select! {
                response = request.fuse() => response?,
                _ = event_stream.cancelled_by_user().fuse() => {
                    return Err(anyhow::anyhow!("MCP tool cancelled by user").into());
                }
            };

            if response.is_error == Some(true) {
                let error_message: String =
                    response.content.iter().filter_map(|c| c.text()).collect();
                return Err(anyhow::anyhow!(error_message).into());
            }

            let mut llm_output = Vec::new();
            let mut tool_call_content = Vec::new();
            let mut concatenated_text = String::new();
            for content in response.content {
                match content {
                    context_server::types::ToolResponseContent::Text { text } => {
                        concatenated_text.push_str(&text);
                        tool_call_content.push(acp::ToolCallContent::from(
                            acp::ContentBlock::Text(acp::TextContent::new(text.clone())),
                        ));
                        llm_output.push(LanguageModelToolResultContent::Text(text.into()));
                    }
                    context_server::types::ToolResponseContent::Image { data, mime_type } => {
                        tool_call_content.push(acp::ToolCallContent::from(
                            acp::ContentBlock::Image(acp::ImageContent::new(
                                data.clone(),
                                mime_type.clone(),
                            )),
                        ));
                        let language_model_image = cx
                            .background_spawn({
                                let mime_type = mime_type.clone();
                                async move {
                                    LanguageModelImage::from_base64_image(&data, &mime_type)
                                }
                            })
                            .await;
                        match language_model_image {
                            Ok(Some(image)) => {
                                llm_output.push(LanguageModelToolResultContent::Image(image));
                            }
                            Ok(None) => {
                                log::warn!(
                                    "Skipping MCP tool response image with MIME type `{}` because it cannot be converted for language model input",
                                    mime_type
                                );
                            }
                            Err(error) => {
                                log::warn!(
                                    "Failed to convert MCP tool response image with MIME type `{}` for language model input: {:#}",
                                    mime_type,
                                    error
                                );
                            }
                        }
                    }
                    context_server::types::ToolResponseContent::Audio { .. } => {
                        log::warn!("Ignoring audio content from tool response");
                    }
                    context_server::types::ToolResponseContent::Resource { .. } => {
                        log::warn!("Ignoring resource content from tool response");
                    }
                    context_server::types::ToolResponseContent::ResourceLink { .. } => {
                        log::warn!("Ignoring resource link content from tool response");
                    }
                }
            }
            if !tool_call_content.is_empty() {
                event_stream
                    .update_fields(|update| update.content(tool_call_content));
            }
            let raw_output = serde_json::Value::String(concatenated_text);
            Ok(AgentToolOutput {
                raw_output,
                llm_output,
                status: None,
            })
        })
    }

    fn replay(
        &self,
        _input: serde_json::Value,
        _output: serde_json::Value,
        _event_stream: ToolCallEventStream,
        _cx: &mut App,
    ) -> Result<()> {
        Ok(())
    }
}

pub type LazyMcpToolCatalog = BTreeMap<SharedString, BTreeMap<SharedString, Arc<dyn AnyAgentTool>>>;

pub struct McpListToolsTool {
    servers: Arc<LazyMcpToolCatalog>,
}

impl McpListToolsTool {
    pub const NAME: &'static str = "mcp_list_tools";

    pub fn new(servers: Arc<LazyMcpToolCatalog>) -> Self {
        Self { servers }
    }
}

impl AnyAgentTool for McpListToolsTool {
    fn name(&self) -> SharedString {
        Self::NAME.into()
    }

    fn description(&self) -> SharedString {
        let server_list = self
            .servers
            .keys()
            .map(SharedString::as_ref)
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "List on-demand MCP servers or inspect tools and JSON input schemas for a specific server before calling `mcp_call_tool`. Available on-demand MCP servers: {server_list}. Call with no arguments to list servers, or pass `server` (and optional `query` / `include_schema`) to inspect tools."
        )
        .into()
    }

    fn kind(&self) -> acp::ToolKind {
        acp::ToolKind::Read
    }

    fn initial_title(&self, input: serde_json::Value, _cx: &mut App) -> SharedString {
        let server = input
            .as_object()
            .and_then(|obj| {
                obj.get("server")
                    .or_else(|| obj.get("server_name"))
                    .or_else(|| obj.get("ServerName"))
            })
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let query = input
            .as_object()
            .and_then(|obj| obj.get("query"))
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty());
        match (server, query) {
            (Some(server), Some(query)) => format!(
                "List MCP tools for `{}` matching {}",
                server,
                MarkdownEscaped(&truncate_chars(query, 60))
            )
            .into(),
            (Some(server), None) => format!("List MCP tools for `{}`", server).into(),
            (None, Some(query)) => format!(
                "Search MCP tools matching {}",
                MarkdownEscaped(&truncate_chars(query, 60))
            )
            .into(),
            (None, None) => "List on-demand MCP servers".into(),
        }
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "server": {
                    "type": "string",
                    "description": "Optional MCP server name to inspect. Omit to list all available on-demand MCP servers."
                },
                "query": {
                    "type": "string",
                    "description": "Optional case-insensitive substring filter matching tool names or descriptions."
                },
                "include_schema": {
                    "type": "boolean",
                    "description": "Whether to include full JSON input schemas for matched tools. Defaults to true when 6 or fewer tools match, or false for larger listings."
                }
            }
        })
    }

    fn run(
        self: Arc<Self>,
        input: ToolInput<serde_json::Value>,
        event_stream: ToolCallEventStream,
        cx: &mut App,
    ) -> Task<Result<AgentToolOutput, AgentToolOutput>> {
        let servers = self.servers.clone();
        cx.spawn(async move |_cx| {
            let input = input
                .recv()
                .await
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;

            let object = input.as_object();
            let server_arg = object
                .and_then(|obj| {
                    obj.get("server")
                        .or_else(|| obj.get("server_name"))
                        .or_else(|| obj.get("ServerName"))
                })
                .and_then(|value| value.as_str())
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let query_arg = object
                .and_then(|obj| obj.get("query"))
                .and_then(|value| value.as_str())
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let include_schema_override = object
                .and_then(|obj| obj.get("include_schema"))
                .and_then(|value| value.as_bool());

            let output_text =
                format_lazy_mcp_listing(&servers, server_arg, query_arg, include_schema_override)?;

            event_stream.update_fields(|update| {
                update.content(vec![acp::ToolCallContent::from(acp::ContentBlock::Text(
                    acp::TextContent::new(output_text.clone()),
                ))])
            });

            Ok(AgentToolOutput {
                raw_output: serde_json::Value::String(output_text.clone()),
                llm_output: vec![LanguageModelToolResultContent::Text(output_text.into())],
                status: None,
            })
        })
    }

    fn replay(
        &self,
        _input: serde_json::Value,
        _output: serde_json::Value,
        _event_stream: ToolCallEventStream,
        _cx: &mut App,
    ) -> Result<()> {
        Ok(())
    }
}

pub struct McpCallTool {
    servers: Arc<LazyMcpToolCatalog>,
}

impl McpCallTool {
    pub const NAME: &'static str = "mcp_call_tool";

    pub fn new(servers: Arc<LazyMcpToolCatalog>) -> Self {
        Self { servers }
    }
}

impl AnyAgentTool for McpCallTool {
    fn name(&self) -> SharedString {
        Self::NAME.into()
    }

    fn description(&self) -> SharedString {
        "Invoke a tool on an on-demand MCP server. Call `mcp_list_tools` first to inspect the exact tool name and JSON input schema."
            .into()
    }

    fn kind(&self) -> acp::ToolKind {
        acp::ToolKind::Other
    }

    fn initial_title(&self, input: serde_json::Value, _cx: &mut App) -> SharedString {
        let object = input.as_object();
        let server = object
            .and_then(|obj| {
                obj.get("server")
                    .or_else(|| obj.get("server_name"))
                    .or_else(|| obj.get("ServerName"))
            })
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let tool = object
            .and_then(|obj| {
                obj.get("tool")
                    .or_else(|| obj.get("tool_name"))
                    .or_else(|| obj.get("ToolName"))
            })
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty());
        match (server, tool) {
            (Some(server), Some(tool)) => format!("Run MCP tool `{server}:{tool}`").into(),
            (None, Some(tool)) => format!("Run MCP tool `{tool}`").into(),
            _ => "Run MCP tool".into(),
        }
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "required": ["server", "tool"],
            "properties": {
                "server": {
                    "type": "string",
                    "description": "MCP server name (from `mcp_list_tools`)."
                },
                "tool": {
                    "type": "string",
                    "description": "Exact MCP tool name on that server."
                },
                "arguments": {
                    "type": "object",
                    "description": "JSON object of arguments matching the tool's input schema."
                }
            }
        })
    }

    fn run(
        self: Arc<Self>,
        input: ToolInput<serde_json::Value>,
        event_stream: ToolCallEventStream,
        cx: &mut App,
    ) -> Task<Result<AgentToolOutput, AgentToolOutput>> {
        let servers = self.servers.clone();
        cx.spawn(async move |cx| {
            let raw_input = input
                .recv()
                .await
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            let object = raw_input
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("mcp_call_tool expects a JSON object input"))?;

            let server_name = object
                .get("server")
                .or_else(|| object.get("server_name"))
                .or_else(|| object.get("ServerName"))
                .and_then(|value| value.as_str())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Missing required `server` argument"))?;

            let tool_name = object
                .get("tool")
                .or_else(|| object.get("tool_name"))
                .or_else(|| object.get("ToolName"))
                .and_then(|value| value.as_str())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Missing required `tool` argument"))?;

            let Some((canonical_server, server_tools)) =
                resolve_lazy_server(&servers, server_name)
            else {
                let available = servers
                    .keys()
                    .map(SharedString::as_ref)
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(anyhow::anyhow!(
                    "Unknown on-demand MCP server `{server_name}`. Available servers: {available}"
                )
                .into());
            };

            let Some((canonical_tool, target_tool)) = resolve_lazy_tool(server_tools, tool_name)
            else {
                return Err(anyhow::anyhow!(
                    "Unknown tool `{tool_name}` on MCP server `{canonical_server}`. Call `mcp_list_tools` with `server: \"{canonical_server}\"` to inspect available tools."
                )
                .into());
            };

            let arguments = match object
                .get("arguments")
                .or_else(|| object.get("Arguments"))
                .cloned()
            {
                None | Some(serde_json::Value::Null) => serde_json::json!({}),
                Some(serde_json::Value::Object(map)) => serde_json::Value::Object(map),
                Some(serde_json::Value::String(raw_json)) => {
                    let parsed: serde_json::Value = serde_json::from_str(&raw_json)
                        .map_err(|error| anyhow::anyhow!("Invalid JSON in `arguments`: {error}"))?;
                    if !parsed.is_object() {
                        return Err(
                            anyhow::anyhow!("`arguments` must be a JSON object").into()
                        );
                    }
                    parsed
                }
                Some(_) => {
                    return Err(anyhow::anyhow!("`arguments` must be a JSON object").into());
                }
            };

            event_stream.update_fields(|update| {
                update.title(format!("Run MCP tool `{canonical_server}:{canonical_tool}`"))
            });

            let target_tool = target_tool.clone();
            let task = cx.update(|cx| {
                target_tool.run(ToolInput::ready(arguments), event_stream, cx)
            });
            task.await
        })
    }

    fn replay(
        &self,
        _input: serde_json::Value,
        _output: serde_json::Value,
        _event_stream: ToolCallEventStream,
        _cx: &mut App,
    ) -> Result<()> {
        Ok(())
    }
}

fn resolve_lazy_server<'a>(
    servers: &'a LazyMcpToolCatalog,
    requested: &str,
) -> Option<(
    &'a SharedString,
    &'a BTreeMap<SharedString, Arc<dyn AnyAgentTool>>,
)> {
    servers.get_key_value(requested).or_else(|| {
        servers
            .iter()
            .find(|(name, _)| name.as_ref().eq_ignore_ascii_case(requested))
    })
}

fn resolve_lazy_tool<'a>(
    server_tools: &'a BTreeMap<SharedString, Arc<dyn AnyAgentTool>>,
    requested: &str,
) -> Option<(&'a SharedString, &'a Arc<dyn AnyAgentTool>)> {
    server_tools.get_key_value(requested).or_else(|| {
        server_tools
            .iter()
            .find(|(name, _)| name.as_ref().eq_ignore_ascii_case(requested))
    })
}

fn format_lazy_mcp_listing(
    servers: &LazyMcpToolCatalog,
    server: Option<&str>,
    query: Option<&str>,
    include_schema_override: Option<bool>,
) -> Result<String> {
    let query_lower = query.map(|q| q.to_ascii_lowercase());

    if let Some(requested_server) = server {
        let Some((canonical_server, server_tools)) = resolve_lazy_server(servers, requested_server)
        else {
            let available = servers
                .keys()
                .map(SharedString::as_ref)
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "Unknown on-demand MCP server `{requested_server}`. Available servers: {available}"
            );
        };

        let matched: Vec<(&SharedString, &Arc<dyn AnyAgentTool>)> = server_tools
            .iter()
            .filter(|(name, tool)| {
                let Some(ref query_lower) = query_lower else {
                    return true;
                };
                name.to_ascii_lowercase().contains(query_lower)
                    || tool
                        .description()
                        .to_ascii_lowercase()
                        .contains(query_lower)
            })
            .collect();

        if matched.is_empty() {
            return Ok(format!(
                "Server `{canonical_server}` has 0 matching tools (out of {} total).",
                server_tools.len()
            ));
        }

        let include_schema = include_schema_override.unwrap_or(matched.len() <= 6);
        let mut lines = vec![format!(
            "MCP server `{canonical_server}` — {} matching tool(s) (of {} total):",
            matched.len(),
            server_tools.len()
        )];
        for (tool_name, tool) in matched {
            let description = tool.description();
            let first_line = description.lines().next().unwrap_or("").trim();
            if first_line.is_empty() {
                lines.push(format!("- `{tool_name}`"));
            } else {
                lines.push(format!(
                    "- `{tool_name}`: {}",
                    truncate_chars(first_line, 200)
                ));
            }
            if include_schema {
                let schema_json = serde_json::to_string(&tool.input_schema())
                    .unwrap_or_else(|_| "{}".to_string());
                lines.push(format!("  inputSchema: {schema_json}"));
            }
        }
        if !include_schema {
            lines.push(
                "Tip: pass `query` (<= 6 matches) or `include_schema: true` to inspect JSON input schemas."
                    .to_string(),
            );
        }
        return Ok(lines.join("\n"));
    }

    if let Some(ref query_lower) = query_lower {
        let mut matches = Vec::new();
        for (server_name, server_tools) in servers {
            for (tool_name, tool) in server_tools {
                if tool_name.to_ascii_lowercase().contains(query_lower)
                    || tool
                        .description()
                        .to_ascii_lowercase()
                        .contains(query_lower)
                {
                    matches.push((server_name, tool_name, tool));
                }
            }
        }
        if matches.is_empty() {
            return Ok(format!(
                "No tools matched query `{}` across {} on-demand MCP server(s).",
                query.unwrap_or_default(),
                servers.len()
            ));
        }
        let include_schema = include_schema_override.unwrap_or(matches.len() <= 6);
        let mut lines = vec![format!(
            "Matched {} tool(s) across on-demand MCP servers:",
            matches.len()
        )];
        for (server_name, tool_name, tool) in matches {
            let description = tool.description();
            let first_line = description.lines().next().unwrap_or("").trim();
            if first_line.is_empty() {
                lines.push(format!("- `{server_name}` / `{tool_name}`"));
            } else {
                lines.push(format!(
                    "- `{server_name}` / `{tool_name}`: {}",
                    truncate_chars(first_line, 180)
                ));
            }
            if include_schema {
                let schema_json = serde_json::to_string(&tool.input_schema())
                    .unwrap_or_else(|_| "{}".to_string());
                lines.push(format!("  inputSchema: {schema_json}"));
            }
        }
        return Ok(lines.join("\n"));
    }

    let mut lines = vec![format!(
        "Available on-demand MCP servers ({}):",
        servers.len()
    )];
    for (server_name, server_tools) in servers {
        lines.push(format!(
            "- `{server_name}` ({} tool(s))",
            server_tools.len()
        ));
    }
    lines.push(
        "Call `mcp_list_tools` with `server: \"<name>\"` (and optional `query`) to inspect tools and schemas, then invoke via `mcp_call_tool`."
            .to_string(),
    );
    Ok(lines.join("\n"))
}

/// Builds the header label shown for an MCP tool call. When the input is an
/// object with a single string-valued field, the value is inlined next to the
/// tool name so the primary argument (e.g. a URL, path, or query) is visible
/// without expanding the input block — matching the UX of built-in tools like
/// `Fetch`. All other shapes fall back to the tool name alone.
fn format_mcp_initial_title(tool_name: &str, input: &serde_json::Value) -> String {
    if let Some(value) = single_string_arg(input) {
        let preview = truncate_chars(value, MAX_INLINE_ARG_LEN);
        format!("Run MCP tool `{}` {}", tool_name, MarkdownEscaped(&preview))
    } else {
        format!("Run MCP tool `{}`", tool_name)
    }
}

fn single_string_arg(input: &serde_json::Value) -> Option<&str> {
    let obj = input.as_object()?;
    if obj.len() != 1 {
        return None;
    }
    obj.values().next()?.as_str()
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

pub fn get_prompt(
    server_store: &Entity<ContextServerStore>,
    server_id: &ContextServerId,
    prompt_name: &str,
    arguments: HashMap<String, String>,
    cx: &mut AsyncApp,
) -> Task<Result<context_server::types::PromptsGetResponse>> {
    let server = cx.update(|cx| server_store.read(cx).get_running_server(server_id));
    let Some(server) = server else {
        return Task::ready(Err(anyhow::anyhow!("Context server not found")));
    };

    let Some(protocol) = server.client() else {
        return Task::ready(Err(anyhow::anyhow!("Context server not initialized")));
    };

    let prompt_name = prompt_name.to_string();

    cx.background_spawn(async move {
        let response = protocol
            .request::<context_server::types::requests::PromptsGet>(
                context_server::types::PromptsGetParams {
                    name: prompt_name,
                    arguments: (!arguments.is_empty()).then(|| arguments),
                    meta: None,
                },
            )
            .await?;

        Ok(response)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_tool_id_format() {
        assert_eq!(
            mcp_tool_id("filesystem", "read_file"),
            "mcp:filesystem:read_file"
        );
        assert_eq!(
            mcp_tool_id("github", "create_issue"),
            "mcp:github:create_issue"
        );
        assert_eq!(
            mcp_tool_id("my-custom-server", "do_something"),
            "mcp:my-custom-server:do_something"
        );
        // Underscores in names
        assert_eq!(mcp_tool_id("my_server", "my_tool"), "mcp:my_server:my_tool");
    }

    // Note: Tests for MCP tool ID collision with built-in tools and permission
    // decisions are in crates/agent/src/tool_permissions.rs to avoid duplication.

    #[test]
    fn test_format_mcp_initial_title_inlines_single_string_arg() {
        let input = serde_json::json!({ "url": "https://example.com/page" });
        assert_eq!(
            format_mcp_initial_title("open_url_in_browser", &input),
            "Run MCP tool `open_url_in_browser` https://example.com/page"
        );
    }

    #[test]
    fn test_format_mcp_initial_title_no_args() {
        let input = serde_json::json!({});
        assert_eq!(
            format_mcp_initial_title("cleanup", &input),
            "Run MCP tool `cleanup`"
        );
    }

    #[test]
    fn test_format_mcp_initial_title_null_input() {
        assert_eq!(
            format_mcp_initial_title("cleanup", &serde_json::Value::Null),
            "Run MCP tool `cleanup`"
        );
    }

    #[test]
    fn test_format_mcp_initial_title_multiple_fields_falls_back() {
        let input = serde_json::json!({ "x": "a", "y": "b" });
        assert_eq!(
            format_mcp_initial_title("do_thing", &input),
            "Run MCP tool `do_thing`"
        );
    }

    #[test]
    fn test_format_mcp_initial_title_non_string_field_falls_back() {
        let input = serde_json::json!({ "count": 42 });
        assert_eq!(
            format_mcp_initial_title("tick", &input),
            "Run MCP tool `tick`"
        );
    }

    #[test]
    fn test_format_mcp_initial_title_truncates_long_values() {
        let long = "x".repeat(MAX_INLINE_ARG_LEN + 50);
        let input = serde_json::json!({ "q": long });
        let title = format_mcp_initial_title("search", &input);
        assert!(
            title.ends_with('…'),
            "expected truncation ellipsis, got: {title}"
        );
        // Prefix + backticked name + space + MAX chars + ellipsis — no full 170-char value.
        assert!(title.chars().count() < MAX_INLINE_ARG_LEN + 50);
    }

    #[test]
    fn test_format_mcp_initial_title_escapes_markdown_in_value() {
        let input = serde_json::json!({ "q": "**bold** _italic_" });
        let title = format_mcp_initial_title("search", &input);
        // Asterisks and underscores must be escaped so the header renders literally.
        assert!(title.contains("\\*"), "expected \\*, got: {title}");
        assert!(title.contains("\\_"), "expected \\_, got: {title}");
    }

    #[test]
    fn test_truncate_chars_boundary() {
        assert_eq!(truncate_chars("abc", 3), "abc");
        assert_eq!(truncate_chars("abcd", 3), "abc…");
    }

    #[test]
    fn test_truncate_chars_handles_multibyte() {
        // "café" is 4 chars but 5 bytes — byte-based truncation would panic.
        assert_eq!(truncate_chars("café", 4), "café");
        assert_eq!(truncate_chars("café", 3), "caf…");
    }

    #[test]
    fn test_single_string_arg_ignores_empty_string() {
        // An empty string is still a string — we inline it rather than fall back,
        // which lets callers tell "the server sent an empty arg" apart from
        // "no args at all".
        let input = serde_json::json!({ "q": "" });
        assert_eq!(single_string_arg(&input), Some(""));
    }
}
