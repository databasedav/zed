use std::rc::Rc;

use acp_thread::AcpThread;
use agent_client_protocol::v2::schema as acp_v2;
use anyhow::Result;
use gpui::{App, Entity, Global, Task};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeSubagentModelInfo {
    pub id: String,
    pub name: String,
    pub provider_id: String,
    pub provider_name: String,
    pub is_default: bool,
    pub supports_thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_efforts: Vec<String>,
    #[serde(default)]
    pub supports_fast_mode: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_speed: Option<String>,
}

pub struct NativeSubagentSpawnRequest {
    pub parent_acp_thread: Entity<AcpThread>,
    pub tool_call_id: String,
    pub label: String,
    pub message: String,
    pub session_id: Option<acp_v2::SessionId>,
    pub model: Option<String>,
    pub effort: Option<String>,
    pub speed: Option<String>,
    pub interrupt: bool,
    pub on_finished: Box<dyn FnOnce(NativeSubagentFinishedEvent) + 'static>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeSubagentSpawnResponse {
    pub session_id: acp_v2::SessionId,
    pub status: String,
    pub model_id: String,
    pub model_name: String,
    pub thinking_effort: Option<String>,
    pub speed: Option<String>,
    pub message_start_index: usize,
    pub interrupt: bool,
    pub pending_steers: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeSubagentFinishedEvent {
    pub parent_session_id: acp_v2::SessionId,
    pub session_id: acp_v2::SessionId,
    pub tool_call_id: String,
    pub label: String,
    pub status: String,
    pub output: String,
    pub message_end_index: Option<usize>,
    pub model_name: String,
    pub thinking_effort: Option<String>,
    pub speed: Option<String>,
    pub canceled_by_parent_stop: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeSubagentQueryRequest {
    #[serde(default)]
    pub session_id: Option<acp_v2::SessionId>,
    #[serde(default)]
    pub entry_kinds: Option<Vec<String>>,
    #[serde(default)]
    pub tool_names: Option<Vec<String>>,
    #[serde(default)]
    pub statuses: Option<Vec<String>>,
    #[serde(default)]
    pub path_glob: Option<String>,
    #[serde(default)]
    pub search_regex: Option<String>,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default)]
    pub from_entry: Option<usize>,
    #[serde(default)]
    pub to_entry: Option<usize>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub tail: Option<bool>,
    #[serde(default)]
    pub include_file_changes: bool,
    #[serde(default)]
    pub include_diffs: bool,
    #[serde(default)]
    pub max_content_chars: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeThreadHistoryQueryRequest {
    #[serde(default)]
    pub thread_id: Option<acp_v2::SessionId>,
    #[serde(default)]
    pub list_threads: bool,
    #[serde(default)]
    pub thread_query: Option<String>,
    #[serde(default)]
    pub workspace_only: bool,
    #[serde(default)]
    pub include_subagents: bool,
    #[serde(default)]
    pub before_latest_compaction: bool,
    #[serde(default)]
    pub entry_kinds: Option<Vec<String>>,
    #[serde(default)]
    pub tool_names: Option<Vec<String>>,
    #[serde(default)]
    pub search_regex: Option<String>,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default)]
    pub from_index: Option<usize>,
    #[serde(default)]
    pub to_index: Option<usize>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub tail: Option<bool>,
    #[serde(default)]
    pub max_content_chars: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeListOpenThreadsRequest {
    #[serde(default)]
    pub include_recent_closed: bool,
    #[serde(default)]
    pub workspace_query: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub only_active_or_attention: bool,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeMessageThreadRequest {
    pub target_thread_id: String,
    pub message: String,
    #[serde(default)]
    pub delivery_mode: Option<String>,
    #[serde(default)]
    pub expect_reply: bool,
    #[serde(default)]
    pub open_if_closed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeAvailableAgentInfo {
    pub id: String,
    pub name: String,
    pub is_native: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeCreateThreadRequest {
    pub title: String,
    pub prompt: String,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub workspace_query: Option<String>,
    #[serde(default)]
    pub use_new_worktree: bool,
    #[serde(default)]
    pub worktree_name: Option<String>,
    #[serde(default)]
    pub base_ref: Option<String>,
    #[serde(default)]
    pub activate: bool,
    #[serde(default)]
    pub as_subagent: bool,
    #[serde(default)]
    pub parent_thread_id: Option<String>,
    #[serde(default)]
    pub report_back: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeRenameThreadRequest {
    pub target_thread_id: String,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeReparentThreadRequest {
    pub target_thread_id: String,
    #[serde(default)]
    pub parent_thread_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeManageThreadQueueRequest {
    pub target_thread_id: String,
    pub action: String,
    #[serde(default)]
    pub entry_id: Option<usize>,
    #[serde(default)]
    pub steer: Option<bool>,
    #[serde(default)]
    pub text: Option<String>,
}

/// Bridge installed by `agent_ui` so external ACP connections can delegate subagents
/// and thread-history queries to Zed's native `NativeAgent`.
pub trait NativeSubagentBridge: 'static {
    fn list_models(&self, cx: &mut App) -> Vec<NativeSubagentModelInfo>;

    fn list_available_agents(&self, _cx: &mut App) -> Vec<NativeAvailableAgentInfo> {
        Vec::new()
    }

    fn spawn_or_follow_up(
        &self,
        request: NativeSubagentSpawnRequest,
        cx: &mut App,
    ) -> Task<Result<NativeSubagentSpawnResponse>>;

    fn query(
        &self,
        parent_acp_thread: Entity<AcpThread>,
        request: NativeSubagentQueryRequest,
        cx: &mut App,
    ) -> Task<Result<String>>;

    fn query_thread_history(
        &self,
        parent_acp_thread: Entity<AcpThread>,
        request: NativeThreadHistoryQueryRequest,
        cx: &mut App,
    ) -> Task<Result<String>>;

    fn list_open_threads(
        &self,
        _caller_acp_thread: Option<Entity<AcpThread>>,
        _request: NativeListOpenThreadsRequest,
        _cx: &mut App,
    ) -> Task<Result<String>> {
        Task::ready(Err(anyhow::anyhow!(
            "Listing open threads is not supported by this bridge"
        )))
    }

    fn message_thread(
        &self,
        _caller_acp_thread: Entity<AcpThread>,
        _request: NativeMessageThreadRequest,
        _cx: &mut App,
    ) -> Task<Result<String>> {
        Task::ready(Err(anyhow::anyhow!(
            "Cross-thread messaging is not supported by this bridge"
        )))
    }

    fn create_thread(
        &self,
        _caller_acp_thread: Option<Entity<AcpThread>>,
        _request: NativeCreateThreadRequest,
        _cx: &mut App,
    ) -> Task<Result<String>> {
        Task::ready(Err(anyhow::anyhow!(
            "Creating new threads is not supported by this bridge"
        )))
    }

    fn rename_thread(
        &self,
        _caller_acp_thread: Option<Entity<AcpThread>>,
        _request: NativeRenameThreadRequest,
        _cx: &mut App,
    ) -> Task<Result<String>> {
        Task::ready(Err(anyhow::anyhow!(
            "Renaming threads is not supported by this bridge"
        )))
    }

    fn reparent_thread(
        &self,
        _caller_acp_thread: Option<Entity<AcpThread>>,
        _request: NativeReparentThreadRequest,
        _cx: &mut App,
    ) -> Task<Result<String>> {
        Task::ready(Err(anyhow::anyhow!(
            "Reparenting threads is not supported by this bridge"
        )))
    }

    fn manage_thread_queue(
        &self,
        _caller_acp_thread: Option<Entity<AcpThread>>,
        _request: NativeManageThreadQueueRequest,
        _cx: &mut App,
    ) -> Task<Result<String>> {
        Task::ready(Err(anyhow::anyhow!(
            "Managing thread queues is not supported by this bridge"
        )))
    }

    fn cancel(
        &self,
        parent_acp_thread: Entity<AcpThread>,
        session_id: acp_v2::SessionId,
        canceled_by_parent_stop: bool,
        cx: &mut App,
    ) -> Task<Result<bool>>;
}

pub struct GlobalNativeSubagentBridge(pub Rc<dyn NativeSubagentBridge>);

impl Global for GlobalNativeSubagentBridge {}
