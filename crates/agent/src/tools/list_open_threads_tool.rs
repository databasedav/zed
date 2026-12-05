use agent_client_protocol::v2::schema as acp;
use gpui::{App, SharedString, Task};
use language_model::LanguageModelToolResultContent;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::sync::Arc;

use crate::{AgentTool, ThreadEnvironment, ToolCallEventStream, ToolInput};

/// Inspect all open Zed windows, workspaces, and live agent threads across
/// every agent backend (Zed Native Agent and external ACP agents).
///
/// Returns each thread's live operational state:
/// - `status` (`idle`, `generating`, `unconfirmed`, `connecting`, or `closed`)
/// - `needs_attention` (pending tool confirmations or user questions)
/// - running background tasks/timers, running subagents, queued messages, and unreviewed file edits
/// - workspace paths, git branches, last message preview, and a clickable `zed:///agent/thread/...` link
///
/// Use this as a live control-plane radar before summarizing active work for the user
/// or before calling `message_thread` to coordinate with another thread.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ListOpenThreadsToolInput {
    /// Also include recent non-archived threads from Zed's thread metadata store
    /// that are not currently live in memory (marked `is_open: false`, `status: "closed"`).
    /// Defaults to `false`.
    #[serde(default)]
    pub include_recent_closed: bool,
    /// Optional case-insensitive substring filter matching workspace folder paths or git branches.
    #[serde(default)]
    pub workspace_query: Option<String>,
    /// Optional filter matching agent ID (e.g. `"zed"` or an external ACP agent ID).
    #[serde(default)]
    pub agent_id: Option<String>,
    /// When `true`, returns only threads that are actively generating, waiting on user
    /// confirmation/questions, have active background tasks/subagents, have queued messages,
    /// or have unreviewed file edits. Defaults to `false`.
    #[serde(default)]
    pub only_active_or_attention: bool,
    /// Maximum number of threads to return (1..=200, default 50).
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenWorkspaceSummary {
    pub workspace_paths: Vec<String>,
    pub git_branches: Vec<String>,
    pub is_active_workspace: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenWindowSummary {
    pub window_index: usize,
    pub is_active_window: bool,
    pub workspaces: Vec<OpenWorkspaceSummary>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenThreadSummary {
    pub thread_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    pub title: String,
    pub agent_id: String,
    pub agent_label: String,
    pub is_self: bool,
    pub is_open: bool,
    pub is_active_in_panel: bool,
    pub is_active_window: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_index: Option<usize>,
    pub workspace_paths: Vec<String>,
    pub git_branches: Vec<String>,
    pub status: String,
    pub needs_attention: bool,
    pub pending_confirmations: usize,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub pending_confirmation_titles: Vec<String>,
    pub pending_elicitations: usize,
    pub active_background_tasks: usize,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub background_task_labels: Vec<String>,
    pub running_subagents: usize,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub running_subagent_titles: Vec<String>,
    pub queued_messages: usize,
    pub unreviewed_edited_files: usize,
    pub message_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_message_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
    pub link: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ListOpenThreadsToolOutput {
    Ok {
        #[serde(skip_serializing_if = "Option::is_none")]
        current_thread_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        current_session_id: Option<String>,
        open_thread_count: usize,
        attention_count: usize,
        total_matched: usize,
        windows: Vec<OpenWindowSummary>,
        threads: Vec<OpenThreadSummary>,
    },
    Error {
        error: String,
    },
}

impl From<ListOpenThreadsToolOutput> for LanguageModelToolResultContent {
    fn from(output: ListOpenThreadsToolOutput) -> Self {
        let json = serde_json::to_string_pretty(&output).unwrap_or_else(|error| {
            format!("Failed to serialize list_open_threads output: {error}")
        });
        Self::Text(json.into())
    }
}

pub struct ListOpenThreadsTool {
    environment: Rc<dyn ThreadEnvironment>,
}

impl ListOpenThreadsTool {
    pub fn new(environment: Rc<dyn ThreadEnvironment>) -> Self {
        Self { environment }
    }
}

impl AgentTool for ListOpenThreadsTool {
    type Input = ListOpenThreadsToolInput;
    type Output = ListOpenThreadsToolOutput;

    const NAME: &'static str = "list_open_threads";

    fn kind() -> acp::ToolKind {
        acp::ToolKind::Read
    }

    fn initial_title(
        &self,
        input: Result<Self::Input, serde_json::Value>,
        _cx: &mut App,
    ) -> SharedString {
        match input {
            Ok(i) if i.only_active_or_attention => "List active/attention threads".into(),
            Ok(i) if i.include_recent_closed => "List open and recent threads".into(),
            Ok(i) if i.workspace_query.is_some() => format!(
                "List open threads ({})",
                i.workspace_query.as_deref().unwrap_or_default()
            )
            .into(),
            _ => "List open threads".into(),
        }
    }

    fn run(
        self: Arc<Self>,
        input: ToolInput<Self::Input>,
        _event_stream: ToolCallEventStream,
        cx: &mut App,
    ) -> Task<Result<Self::Output, Self::Output>> {
        cx.spawn(async move |cx| {
            let input = input
                .recv()
                .await
                .map_err(|error| ListOpenThreadsToolOutput::Error {
                    error: format!("Failed to receive tool input: {error}"),
                })?;

            let task = cx.update(|cx| self.environment.list_open_threads(input, cx));
            match task.await {
                Ok(output) => Ok(output),
                Err(error) => Err(ListOpenThreadsToolOutput::Error {
                    error: error.to_string(),
                }),
            }
        })
    }
}
