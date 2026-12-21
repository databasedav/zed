use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use acp_thread::{AcpThread, AcpThreadEvent, ThreadStatus};
use agent::{
    AvailableAgent, AvailableAgents, CrossThreadDeliveryMode, DEFAULT_MAX_CROSS_THREAD_HOPS,
    ListOpenThreadsToolInput, ListOpenThreadsToolOutput, ManageThreadQueueToolInput,
    ManageThreadQueueToolOutput, MessageThreadToolInput, MessageThreadToolOutput,
    OpenThreadSummary, OpenWindowSummary, OpenWorkspaceSummary, RenameThreadToolInput,
    RenameThreadToolOutput, ReparentThreadToolInput, ReparentThreadToolOutput, SiblingThreadInfo,
    SiblingThreadRequest, ThreadControlPlaneHost,
};
use agent_client_protocol::v2::schema as acp_v2;
use anyhow::{Context as _, Result, anyhow};
use chrono::{DateTime, Utc};
use gpui::{AnyWindowHandle, App, Entity, SharedString, Task, WeakEntity, Window, WindowHandle};
use url::Url;
use util::ResultExt as _;
use workspace::{MultiWorkspace, PathList, Workspace};

use crate::agent_panel::{AgentPanel, CreateThreadOptions};
use crate::conversation_view::{ConversationView, RootThreadUpdated, StateChange, ThreadView};
use crate::thread_metadata_store::{ThreadId, ThreadMetadata, ThreadMetadataStore};
use crate::{Agent, AgentInitialContent, AgentThreadSource, DEFAULT_THREAD_TITLE};

const DEFAULT_LIST_LIMIT: usize = 50;
const MAX_LIST_LIMIT: usize = 200;
const LAST_MESSAGE_PREVIEW_CHARS: usize = 240;
const MAX_CROSS_THREAD_REPLY_CHARS: usize = 16_000;
const OPEN_IF_CLOSED_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const OPEN_IF_CLOSED_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Clone, Debug)]
pub(crate) struct CrossThreadReplyTarget {
    pub sender_thread_id: Option<ThreadId>,
    pub sender_session_id: Option<acp_v2::SessionId>,
    pub target_thread_id: String,
    pub target_title: String,
    pub target_agent_id: String,
    pub target_workspace: String,
    pub is_subagent_report_back: bool,
}

impl CrossThreadReplyTarget {
    fn reply_hop_for(&self, target_hop: u8) -> u8 {
        if self.is_subagent_report_back {
            // Direct subagent report-back returns to the parent's prior hop depth so
            // sequential sibling subagents do not exhaust `DEFAULT_MAX_CROSS_THREAD_HOPS`,
            // while recursive subagent nesting still caps at depth `DEFAULT_MAX_CROSS_THREAD_HOPS`.
            target_hop.saturating_sub(1)
        } else {
            target_hop.saturating_add(1)
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QueuedCrossThreadDelivery {
    pub hop: u8,
    pub max_hops: u8,
    pub sender_thread_id: String,
    pub sender_title: String,
    pub sender_agent_id: String,
    pub sender_workspace: String,
    pub is_reply: bool,
    pub expect_reply: bool,
    pub body: String,
    pub reply_to: Option<CrossThreadReplyTarget>,
}

impl QueuedCrossThreadDelivery {
    pub(crate) fn format_envelope(&self) -> String {
        if self.is_reply {
            format!(
                "<thread_reply from_thread_id=\"{}\" from_title=\"{}\" from_agent=\"{}\" from_workspace=\"{}\" hop=\"{}\" max_hops=\"{}\">\n{}\n</thread_reply>",
                escape_xml_attr(&self.sender_thread_id),
                escape_xml_attr(&self.sender_title),
                escape_xml_attr(&self.sender_agent_id),
                escape_xml_attr(&self.sender_workspace),
                self.hop,
                self.max_hops,
                self.body.trim(),
            )
        } else {
            format_cross_thread_message_envelope(
                &self.sender_thread_id,
                &self.sender_title,
                &self.sender_agent_id,
                &self.sender_workspace,
                self.hop,
                self.max_hops,
                self.expect_reply,
                &self.body,
            )
        }
    }
}

enum CrossThreadTurnOutcome {
    Stopped {
        stop_reason: Option<acp_v2::StopReason>,
    },
    ConnectionLost,
    Error(String),
}

pub(crate) struct CrossThreadReplyWatcher {
    tx: Rc<RefCell<Option<futures::channel::oneshot::Sender<CrossThreadTurnOutcome>>>>,
}

impl CrossThreadReplyWatcher {
    pub(crate) fn notify_send_error(&self, error: &anyhow::Error) {
        if let Some(tx) = self.tx.borrow_mut().take() {
            if tx
                .send(CrossThreadTurnOutcome::Error(error.to_string()))
                .is_err()
            {
                log::debug!("cross-thread reply receiver dropped before send error notification");
            }
        }
    }
}

pub(crate) struct AgentUiThreadControlPlaneHost;

impl ThreadControlPlaneHost for AgentUiThreadControlPlaneHost {
    fn list_open_threads(
        &self,
        caller_session_id: Option<acp_v2::SessionId>,
        input: ListOpenThreadsToolInput,
        cx: &mut App,
    ) -> Task<Result<ListOpenThreadsToolOutput>> {
        list_open_threads(caller_session_id, input, cx)
    }

    fn message_thread(
        &self,
        caller_session_id: Option<acp_v2::SessionId>,
        input: MessageThreadToolInput,
        cx: &mut App,
    ) -> Task<Result<MessageThreadToolOutput>> {
        message_thread(caller_session_id, input, cx)
    }

    fn rename_thread(
        &self,
        caller_session_id: Option<acp_v2::SessionId>,
        input: RenameThreadToolInput,
        cx: &mut App,
    ) -> Task<Result<RenameThreadToolOutput>> {
        rename_thread(caller_session_id, input, cx)
    }

    fn reparent_thread(
        &self,
        caller_session_id: Option<acp_v2::SessionId>,
        input: ReparentThreadToolInput,
        cx: &mut App,
    ) -> Task<Result<ReparentThreadToolOutput>> {
        reparent_thread(caller_session_id, input, cx)
    }

    fn manage_thread_queue(
        &self,
        caller_session_id: Option<acp_v2::SessionId>,
        input: ManageThreadQueueToolInput,
        cx: &mut App,
    ) -> Task<Result<ManageThreadQueueToolOutput>> {
        manage_thread_queue(caller_session_id, input, cx)
    }

    fn create_thread(
        &self,
        caller_session_id: Option<acp_v2::SessionId>,
        request: SiblingThreadRequest,
        cx: &mut App,
    ) -> Task<Result<SiblingThreadInfo>> {
        create_thread(caller_session_id, None, request, cx)
    }

    fn list_available_agents(&self, cx: &mut App) -> Result<AvailableAgents> {
        Ok(list_available_agents(cx))
    }
}

struct OpenWorkspaceTarget {
    window_index: usize,
    is_active_window: bool,
    is_active_workspace: bool,
    window_handle: WindowHandle<MultiWorkspace>,
    workspace: Entity<Workspace>,
    panel: Entity<AgentPanel>,
    workspace_paths: Vec<String>,
    workspace_path_bufs: Vec<PathBuf>,
}

struct OpenThreadLocation {
    window_handle: WindowHandle<MultiWorkspace>,
    workspace: Entity<Workspace>,
    panel: Entity<AgentPanel>,
    conversation_view: Entity<ConversationView>,
    target_thread_view: Option<Entity<ThreadView>>,
    host_thread_id: ThreadId,
    thread_id: Option<ThreadId>,
    is_hosted_child: bool,
    session_id: Option<acp_v2::SessionId>,
    child_session_ids: Vec<acp_v2::SessionId>,
    title: String,
    workspace_paths: Vec<String>,
}

impl OpenThreadLocation {
    fn matches_identifier(&self, identifier: &str) -> bool {
        let trimmed = identifier.trim();
        if trimmed.is_empty() {
            return false;
        }
        if self
            .thread_id
            .is_some_and(|thread_id| thread_id.to_key_string().eq_ignore_ascii_case(trimmed))
        {
            return true;
        }
        self.session_id
            .as_ref()
            .is_some_and(|session_id| session_id.0.as_ref() == trimmed)
    }

    fn matches_caller_session(&self, caller_session_id: &acp_v2::SessionId) -> bool {
        if self.matches_identifier(caller_session_id.0.as_ref()) {
            return true;
        }
        self.child_session_ids
            .iter()
            .any(|child| child == caller_session_id)
    }
}

fn find_caller_location<'a>(
    locations: &'a [OpenThreadLocation],
    caller_session_id: &acp_v2::SessionId,
) -> Option<&'a OpenThreadLocation> {
    locations
        .iter()
        .find(|location| location.matches_identifier(caller_session_id.0.as_ref()))
        .or_else(|| {
            locations
                .iter()
                .find(|location| location.matches_caller_session(caller_session_id))
        })
}

struct OpenThreadRecord {
    window_index: usize,
    is_active_window: bool,
    is_active_in_panel: bool,
    window_handle: WindowHandle<MultiWorkspace>,
    conversation_view: Entity<ConversationView>,
    target_thread_view: Option<Entity<ThreadView>>,
    host_thread_id: ThreadId,
    thread_id: Option<ThreadId>,
    is_hosted_child: bool,
    session_id: Option<acp_v2::SessionId>,
    parent_session_id: Option<acp_v2::SessionId>,
    child_session_ids: Vec<acp_v2::SessionId>,
    counted_subagent_ids: HashSet<String>,
    title: String,
    agent_id: String,
    agent_label: String,
    workspace_paths: Vec<String>,
    git_branches: Vec<String>,
    status: String,
    needs_attention: bool,
    pending_confirmations: usize,
    pending_confirmation_titles: Vec<String>,
    pending_elicitations: usize,
    active_background_tasks: usize,
    background_task_labels: Vec<String>,
    running_subagents: usize,
    running_subagent_titles: Vec<String>,
    queued_messages: usize,
    unreviewed_edited_files: usize,
    message_count: usize,
    last_message_preview: Option<String>,
    updated_at_utc: Option<DateTime<Utc>>,
    updated_at_instant: Option<Instant>,
    cross_thread_hop: u8,
}

impl OpenThreadRecord {
    fn canonical_id(&self) -> String {
        self.thread_id
            .map(|id| id.to_key_string())
            .or_else(|| self.session_id.as_ref().map(|sid| sid.0.to_string()))
            .unwrap_or_else(|| self.host_thread_id.to_key_string())
    }

    fn matches_identifier(&self, identifier: &str) -> bool {
        let trimmed = identifier.trim();
        if trimmed.is_empty() {
            return false;
        }
        if self
            .thread_id
            .is_some_and(|thread_id| thread_id.to_key_string().eq_ignore_ascii_case(trimmed))
        {
            return true;
        }
        if self
            .session_id
            .as_ref()
            .is_some_and(|session_id| session_id.0.as_ref() == trimmed)
        {
            return true;
        }
        false
    }

    fn matches_caller_session(&self, caller_session_id: &acp_v2::SessionId) -> bool {
        if self.matches_identifier(caller_session_id.0.as_ref()) {
            return true;
        }
        self.child_session_ids
            .iter()
            .any(|child| child == caller_session_id)
    }

    fn workspace_display(&self) -> String {
        if self.workspace_paths.is_empty() {
            "none".to_string()
        } else {
            self.workspace_paths.join(", ")
        }
    }

    fn to_summary(&self, is_self: bool) -> OpenThreadSummary {
        let thread_id_str = self.canonical_id();
        OpenThreadSummary {
            thread_id: thread_id_str.clone(),
            session_id: self.session_id.as_ref().map(|id| id.0.to_string()),
            parent_session_id: self.parent_session_id.as_ref().map(|id| id.0.to_string()),
            title: self.title.clone(),
            agent_id: self.agent_id.clone(),
            agent_label: self.agent_label.clone(),
            is_self,
            is_open: true,
            is_active_in_panel: self.is_active_in_panel,
            is_active_window: self.is_active_window,
            window_index: Some(self.window_index),
            workspace_paths: self.workspace_paths.clone(),
            git_branches: self.git_branches.clone(),
            status: self.status.clone(),
            needs_attention: self.needs_attention,
            pending_confirmations: self.pending_confirmations,
            pending_confirmation_titles: self.pending_confirmation_titles.clone(),
            pending_elicitations: self.pending_elicitations,
            active_background_tasks: self.active_background_tasks,
            background_task_labels: self.background_task_labels.clone(),
            running_subagents: self.running_subagents,
            running_subagent_titles: self.running_subagent_titles.clone(),
            queued_messages: self.queued_messages,
            unreviewed_edited_files: self.unreviewed_edited_files,
            message_count: self.message_count,
            last_message_preview: self.last_message_preview.clone(),
            updated_at: self.updated_at_utc.map(|dt| dt.to_rfc3339()),
            link: format_thread_link(&thread_id_str, &self.title),
        }
    }
}

fn find_caller_record<'a>(
    records: &'a [OpenThreadRecord],
    caller_session_id: &acp_v2::SessionId,
) -> Option<&'a OpenThreadRecord> {
    records
        .iter()
        .find(|record| record.matches_identifier(caller_session_id.0.as_ref()))
        .or_else(|| {
            records
                .iter()
                .find(|record| record.matches_caller_session(caller_session_id))
        })
}

pub(crate) fn format_thread_link(thread_id: &str, title: &str) -> String {
    let Ok(mut url) = Url::parse("zed:///") else {
        return format!("zed:///agent/thread/{thread_id}");
    };
    url.set_path(&format!("/agent/thread/{thread_id}"));
    let label = if title.trim().is_empty() {
        DEFAULT_THREAD_TITLE
    } else {
        title.trim()
    };
    url.query_pairs_mut().append_pair("name", label);
    url.to_string()
}

/// Parses clickable thread URLs across Zed and ACP conversation conventions:
/// - `zed:///agent/thread/<id>?name=<title>`
/// - `zed:///agent/thread/<id>`
/// - `conversation://<id>` (or `conversation:///<id>`)
pub(crate) fn parse_thread_link_url(raw_url: &str) -> Option<(String, Option<String>)> {
    let url = Url::parse(raw_url.trim()).ok()?;
    match url.scheme() {
        "zed" => {
            let id = url.path().strip_prefix("/agent/thread/")?.trim_matches('/');
            if id.is_empty() {
                return None;
            }
            let name = url
                .query_pairs()
                .find(|(key, _)| key == "name")
                .map(|(_, value)| value.into_owned())
                .filter(|name| !name.is_empty());
            Some((id.to_string(), name))
        }
        "conversation" => {
            let id = url
                .host_str()
                .filter(|host| !host.is_empty())
                .unwrap_or_else(|| url.path().trim_matches('/'));
            if id.is_empty() {
                return None;
            }
            let name = url
                .query_pairs()
                .find(|(key, _)| key == "name")
                .map(|(_, value)| value.into_owned())
                .filter(|name| !name.is_empty());
            Some((id.to_string(), name))
        }
        _ => None,
    }
}

/// Lightweight open-thread snapshot that intentionally never calls
/// `Entity<ThreadView>::read(cx)`. Safe to call from `ThreadView::render`,
/// `ThreadView` click/toggle listeners, and any other context where a
/// `ThreadView` entity may currently be mutably leased.
fn snapshot_open_thread_locations(cx: &App) -> (Vec<OpenWorkspaceTarget>, Vec<OpenThreadLocation>) {
    let active_window: Option<AnyWindowHandle> = cx.active_window();
    let metadata_store = ThreadMetadataStore::try_global(cx);
    let mut workspace_targets = Vec::new();
    let mut thread_locations = Vec::new();
    let mut seen_conversation_entities = HashSet::new();
    let mut window_index = 0usize;

    for any_window in cx.windows() {
        let Some(window_handle) = any_window.downcast::<MultiWorkspace>() else {
            continue;
        };
        let Ok(multi_workspace) = window_handle.read(cx) else {
            continue;
        };

        let current_window_index = window_index;
        window_index += 1;
        let is_active_window = active_window == Some(any_window);
        let active_workspace_id = multi_workspace.workspace().entity_id();
        let workspaces: Vec<Entity<Workspace>> = multi_workspace.workspaces().cloned().collect();

        for workspace in workspaces {
            let is_active_workspace = workspace.entity_id() == active_workspace_id;
            let project = workspace.read(cx).project().clone();
            let workspace_path_bufs: Vec<PathBuf> = project
                .read(cx)
                .visible_worktrees(cx)
                .map(|worktree| worktree.read(cx).abs_path().to_path_buf())
                .collect();
            let workspace_paths: Vec<String> = workspace_path_bufs
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect();

            let Some(panel) = workspace.read(cx).panel::<AgentPanel>(cx) else {
                continue;
            };

            workspace_targets.push(OpenWorkspaceTarget {
                window_index: current_window_index,
                is_active_window,
                is_active_workspace,
                window_handle,
                workspace: workspace.clone(),
                panel: panel.clone(),
                workspace_paths: workspace_paths.clone(),
                workspace_path_bufs,
            });

            let conversation_views = panel.read(cx).conversation_views();
            for conversation_view in conversation_views {
                if !seen_conversation_entities.insert(conversation_view.entity_id()) {
                    continue;
                }

                let cv = conversation_view.read(cx);
                let host_thread_id = cv.thread_id;
                let root_thread_view = cv.root_thread_view();
                let root_thread = cv.root_thread(cx);
                let session_id = root_thread
                    .as_ref()
                    .map(|thread| thread.read(cx).session_id().clone())
                    .or_else(|| cv.root_session_id.clone());

                let mut child_session_ids = Vec::new();
                let mut hosted_children = Vec::new();
                if let Some(connected) = cv.as_connected() {
                    let conversation = connected.conversation.read(cx);
                    for (sid, child_tv) in &connected.threads {
                        if session_id.as_ref() != Some(sid) {
                            child_session_ids.push(sid.clone());
                            let child_meta = metadata_store
                                .as_ref()
                                .and_then(|store| store.read(cx).entry_by_session(sid).cloned());
                            let child_title = child_meta
                                .as_ref()
                                .and_then(|meta| meta.title())
                                .map(|title| title.to_string())
                                .filter(|title| !title.trim().is_empty())
                                .or_else(|| {
                                    conversation
                                        .thread(sid)
                                        .and_then(|thread| thread.read(cx).title())
                                        .map(|title| title.to_string())
                                        .filter(|title| !title.trim().is_empty())
                                })
                                .unwrap_or_else(|| "Subagent".to_string());
                            hosted_children.push((
                                sid.clone(),
                                child_tv.clone(),
                                child_meta.map(|meta| meta.thread_id),
                                child_title,
                            ));
                        }
                    }
                }

                let metadata_entry = metadata_store
                    .as_ref()
                    .and_then(|store| store.read(cx).entry(host_thread_id).cloned());

                let title = metadata_entry
                    .as_ref()
                    .and_then(|meta| meta.title())
                    .map(|title| title.to_string())
                    .filter(|title| !title.trim().is_empty())
                    .unwrap_or_else(|| cv.title(cx).to_string());

                thread_locations.push(OpenThreadLocation {
                    window_handle,
                    workspace: workspace.clone(),
                    panel: panel.clone(),
                    conversation_view: conversation_view.clone(),
                    target_thread_view: root_thread_view,
                    host_thread_id,
                    thread_id: Some(host_thread_id),
                    is_hosted_child: false,
                    session_id,
                    child_session_ids,
                    title,
                    workspace_paths: workspace_paths.clone(),
                });

                for (child_sid, child_tv, child_thread_id, child_title) in hosted_children {
                    thread_locations.push(OpenThreadLocation {
                        window_handle,
                        workspace: workspace.clone(),
                        panel: panel.clone(),
                        conversation_view: conversation_view.clone(),
                        target_thread_view: Some(child_tv),
                        host_thread_id,
                        thread_id: child_thread_id,
                        is_hosted_child: true,
                        session_id: Some(child_sid),
                        child_session_ids: Vec::new(),
                        title: child_title,
                        workspace_paths: workspace_paths.clone(),
                    });
                }
            }
        }
    }

    (workspace_targets, thread_locations)
}

struct ThreadViewRuntimeMetrics {
    status: String,
    needs_attention: bool,
    pending_confirmations: usize,
    pending_confirmation_titles: Vec<String>,
    pending_elicitations: usize,
    active_background_tasks: usize,
    background_task_labels: Vec<String>,
    running_subagents: usize,
    running_subagent_titles: Vec<String>,
    counted_subagent_ids: HashSet<String>,
    queued_messages: usize,
    unreviewed_edited_files: usize,
    message_count: usize,
    last_message_preview: Option<String>,
    cross_thread_hop: u8,
}

fn extract_thread_view_metrics(
    cv: &ConversationView,
    thread_view: &Entity<ThreadView>,
    acp_thread: &Entity<AcpThread>,
    is_root: bool,
    cx: &App,
) -> ThreadViewRuntimeMetrics {
    let tv = thread_view.read(cx);
    let thread = acp_thread.read(cx);

    let status = if is_root && cv.is_session_load_in_progress(cx) {
        "connecting".to_string()
    } else if tv.is_effectively_generating(cx) {
        "generating".to_string()
    } else {
        match thread.status() {
            ThreadStatus::Generating => "generating".to_string(),
            ThreadStatus::Idle => "idle".to_string(),
            ThreadStatus::Unconfirmed => "unconfirmed".to_string(),
        }
    };

    let mut confirmation_titles = thread.pending_confirmation_titles(cx);
    let mut elicitations = thread.pending_elicitation_count();
    let mut waiting_on_subagent = false;

    let mut seen_subagent_ids: HashSet<String> = HashSet::new();
    let mut running_subagent_titles = Vec::new();

    for subagent in thread.subagents() {
        let sub = subagent.read(cx);
        let sub_sid = sub.session_id().0.to_string();
        seen_subagent_ids.insert(sub_sid.clone());
        if sub.status() == ThreadStatus::Generating {
            let label = sub
                .title()
                .map(|title| title.to_string())
                .filter(|title| !title.trim().is_empty())
                .unwrap_or(sub_sid);
            running_subagent_titles.push(label);
        }
        let sub_confirmations = sub.pending_confirmation_titles(cx);
        if !sub_confirmations.is_empty() || sub.is_waiting_for_confirmation() {
            waiting_on_subagent = true;
        }
        confirmation_titles.extend(sub_confirmations);
        elicitations += sub.pending_elicitation_count();
    }

    for entry in thread.entries() {
        if let acp_thread::AgentThreadEntry::ToolCall(tool_call) = entry
            && tool_call.is_subagent()
            && tool_call.status().is_active()
        {
            if let Some(info) = &tool_call.subagent_session_info {
                if info.is_steer {
                    continue;
                }
                let sid = info.session_id.0.to_string();
                if !seen_subagent_ids.insert(sid) {
                    continue;
                }
            }
            let label = tool_call.label.read(cx).source().trim().to_string();
            running_subagent_titles.push(if label.is_empty() {
                "Subagent".to_string()
            } else {
                label
            });
        }
    }

    let background_task_labels = thread.active_background_task_labels(cx);
    let pending_confirmations = confirmation_titles.len();
    let needs_attention = pending_confirmations > 0
        || elicitations > 0
        || thread.is_waiting_for_confirmation()
        || waiting_on_subagent;
    let queued_messages = tv.queued_message_count();
    let unreviewed_edited_files = thread.action_log().read(cx).changed_buffers(cx).count();
    let message_count = thread.entries().len();
    let last_message_preview = thread.last_message_preview(LAST_MESSAGE_PREVIEW_CHARS, cx);
    let cross_thread_hop = thread.cross_thread_hop();

    ThreadViewRuntimeMetrics {
        status,
        needs_attention,
        pending_confirmations,
        pending_confirmation_titles: confirmation_titles,
        pending_elicitations: elicitations,
        active_background_tasks: background_task_labels.len(),
        background_task_labels,
        running_subagents: running_subagent_titles.len(),
        running_subagent_titles,
        counted_subagent_ids: seen_subagent_ids,
        queued_messages,
        unreviewed_edited_files,
        message_count,
        last_message_preview,
        cross_thread_hop,
    }
}

fn snapshot_open_state(
    cx: &App,
) -> (
    Vec<OpenWindowSummary>,
    Vec<OpenWorkspaceTarget>,
    Vec<OpenThreadRecord>,
) {
    let active_window: Option<AnyWindowHandle> = cx.active_window();
    let metadata_store = ThreadMetadataStore::try_global(cx);
    let mut windows = Vec::new();
    let mut workspace_targets = Vec::new();
    let mut thread_records = Vec::new();
    let mut seen_conversation_entities = HashSet::new();

    for any_window in cx.windows() {
        let Some(window_handle) = any_window.downcast::<MultiWorkspace>() else {
            continue;
        };
        let Ok(multi_workspace) = window_handle.read(cx) else {
            continue;
        };

        let window_index = windows.len();
        let is_active_window = active_window == Some(any_window);
        let active_workspace_id = multi_workspace.workspace().entity_id();
        let workspaces: Vec<Entity<Workspace>> = multi_workspace.workspaces().cloned().collect();
        let mut window_workspaces = Vec::with_capacity(workspaces.len());

        for workspace in workspaces {
            let is_active_workspace = workspace.entity_id() == active_workspace_id;
            let project = workspace.read(cx).project().clone();
            let workspace_path_bufs: Vec<PathBuf> = project
                .read(cx)
                .visible_worktrees(cx)
                .map(|worktree| worktree.read(cx).abs_path().to_path_buf())
                .collect();
            let workspace_paths: Vec<String> = workspace_path_bufs
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect();

            let mut git_branches = Vec::new();
            let mut seen_branches = HashSet::new();
            for repo in project.read(cx).repositories(cx).values() {
                if let Some(branch) = repo.read(cx).snapshot().branch.as_ref() {
                    let name = branch.name().to_string();
                    if seen_branches.insert(name.clone()) {
                        git_branches.push(name);
                    }
                }
            }
            git_branches.sort();

            window_workspaces.push(OpenWorkspaceSummary {
                workspace_paths: workspace_paths.clone(),
                git_branches: git_branches.clone(),
                is_active_workspace,
            });

            let Some(panel) = workspace.read(cx).panel::<AgentPanel>(cx) else {
                continue;
            };

            workspace_targets.push(OpenWorkspaceTarget {
                window_index,
                is_active_window,
                is_active_workspace,
                window_handle,
                workspace,
                panel: panel.clone(),
                workspace_paths: workspace_paths.clone(),
                workspace_path_bufs,
            });

            let panel_ref = panel.read(cx);
            let active_conversation_id = panel_ref
                .active_conversation_view()
                .map(|view| view.entity_id());
            let conversation_views = panel_ref.conversation_views();

            for conversation_view in conversation_views {
                if !seen_conversation_entities.insert(conversation_view.entity_id()) {
                    continue;
                }

                let is_active_conversation = is_active_workspace
                    && active_conversation_id == Some(conversation_view.entity_id());
                let cv = conversation_view.read(cx);
                let host_thread_id = cv.thread_id;
                let agent = cv.agent_key().clone();
                let agent_id = agent.id().0.to_string();
                let agent_label = agent.label().to_string();
                let root_thread_view = cv.root_thread_view();
                let root_thread = cv.root_thread(cx);
                let session_id = root_thread
                    .as_ref()
                    .map(|thread| thread.read(cx).session_id().clone())
                    .or_else(|| cv.root_session_id.clone());
                let active_thread_sid = cv
                    .active_thread()
                    .map(|tv| tv.read(cx).thread.read(cx).session_id().clone());
                let is_active_in_panel = is_active_conversation
                    && (active_thread_sid.is_none() || active_thread_sid == session_id);

                let mut child_session_ids = Vec::new();
                let mut hosted_children: Vec<(acp_v2::SessionId, Entity<ThreadView>)> = Vec::new();
                if let Some(connected) = cv.as_connected() {
                    for (sid, child_tv) in &connected.threads {
                        if session_id.as_ref() != Some(sid) {
                            child_session_ids.push(sid.clone());
                            hosted_children.push((sid.clone(), child_tv.clone()));
                        }
                    }
                }

                let metadata_entry = metadata_store
                    .as_ref()
                    .and_then(|store| store.read(cx).entry(host_thread_id).cloned());
                let parent_session_id = metadata_entry
                    .as_ref()
                    .and_then(|meta| meta.parent_session_id.clone())
                    .or_else(|| {
                        root_thread
                            .as_ref()
                            .and_then(|thread| thread.read(cx).parent_session_id().cloned())
                    });

                let title = metadata_entry
                    .as_ref()
                    .and_then(|meta| meta.title())
                    .map(|title| title.to_string())
                    .filter(|title| !title.trim().is_empty())
                    .unwrap_or_else(|| cv.title(cx).to_string());

                let updated_at_utc = metadata_entry.as_ref().map(|meta| meta.updated_at);
                let updated_at_instant = cv.updated_at(cx);

                let metrics = if let (Some(thread_view), Some(acp_thread)) =
                    (&root_thread_view, &root_thread)
                {
                    extract_thread_view_metrics(cv, thread_view, acp_thread, true, cx)
                } else {
                    let status = if cv.is_loading() {
                        "connecting".to_string()
                    } else {
                        "idle".to_string()
                    };
                    ThreadViewRuntimeMetrics {
                        status,
                        needs_attention: false,
                        pending_confirmations: 0,
                        pending_confirmation_titles: Vec::new(),
                        pending_elicitations: 0,
                        active_background_tasks: 0,
                        background_task_labels: Vec::new(),
                        running_subagents: 0,
                        running_subagent_titles: Vec::new(),
                        counted_subagent_ids: HashSet::new(),
                        queued_messages: 0,
                        unreviewed_edited_files: 0,
                        message_count: 0,
                        last_message_preview: None,
                        cross_thread_hop: 0,
                    }
                };

                thread_records.push(OpenThreadRecord {
                    window_index,
                    is_active_window,
                    is_active_in_panel,
                    window_handle,
                    conversation_view: conversation_view.clone(),
                    target_thread_view: root_thread_view,
                    host_thread_id,
                    thread_id: Some(host_thread_id),
                    is_hosted_child: false,
                    session_id: session_id.clone(),
                    parent_session_id,
                    child_session_ids,
                    counted_subagent_ids: metrics.counted_subagent_ids,
                    title,
                    agent_id,
                    agent_label,
                    workspace_paths: workspace_paths.clone(),
                    git_branches: git_branches.clone(),
                    status: metrics.status,
                    needs_attention: metrics.needs_attention,
                    pending_confirmations: metrics.pending_confirmations,
                    pending_confirmation_titles: metrics.pending_confirmation_titles,
                    pending_elicitations: metrics.pending_elicitations,
                    active_background_tasks: metrics.active_background_tasks,
                    background_task_labels: metrics.background_task_labels,
                    running_subagents: metrics.running_subagents,
                    running_subagent_titles: metrics.running_subagent_titles,
                    queued_messages: metrics.queued_messages,
                    unreviewed_edited_files: metrics.unreviewed_edited_files,
                    message_count: metrics.message_count,
                    last_message_preview: metrics.last_message_preview,
                    updated_at_utc,
                    updated_at_instant,
                    cross_thread_hop: metrics.cross_thread_hop,
                });

                for (child_sid, child_tv) in hosted_children {
                    let child_acp_thread = child_tv.read(cx).thread.clone();
                    let child_meta = metadata_store
                        .as_ref()
                        .and_then(|store| store.read(cx).entry_by_session(&child_sid).cloned());
                    let child_parent_session_id = match child_meta.as_ref() {
                        Some(meta) => meta.parent_session_id.clone(),
                        None => child_acp_thread
                            .read(cx)
                            .parent_session_id()
                            .cloned()
                            .or_else(|| session_id.clone()),
                    };
                    let child_agent_id_val = child_acp_thread.read(cx).connection().agent_id();
                    let child_agent = Agent::from(child_agent_id_val.clone());
                    let child_title = child_meta
                        .as_ref()
                        .and_then(|meta| meta.title())
                        .map(|title| title.to_string())
                        .filter(|title| !title.trim().is_empty())
                        .or_else(|| {
                            child_acp_thread
                                .read(cx)
                                .title()
                                .map(|title| title.to_string())
                                .filter(|title| !title.trim().is_empty())
                        })
                        .unwrap_or_else(|| "Subagent".to_string());
                    let child_metrics =
                        extract_thread_view_metrics(cv, &child_tv, &child_acp_thread, false, cx);

                    thread_records.push(OpenThreadRecord {
                        window_index,
                        is_active_window,
                        is_active_in_panel: is_active_conversation
                            && active_thread_sid.as_ref() == Some(&child_sid),
                        window_handle,
                        conversation_view: conversation_view.clone(),
                        target_thread_view: Some(child_tv),
                        host_thread_id,
                        thread_id: child_meta.as_ref().map(|meta| meta.thread_id),
                        is_hosted_child: true,
                        session_id: Some(child_sid),
                        parent_session_id: child_parent_session_id,
                        child_session_ids: Vec::new(),
                        counted_subagent_ids: child_metrics.counted_subagent_ids,
                        title: child_title,
                        agent_id: child_agent_id_val.0.to_string(),
                        agent_label: child_agent.label().to_string(),
                        workspace_paths: workspace_paths.clone(),
                        git_branches: git_branches.clone(),
                        status: child_metrics.status,
                        needs_attention: child_metrics.needs_attention,
                        pending_confirmations: child_metrics.pending_confirmations,
                        pending_confirmation_titles: child_metrics.pending_confirmation_titles,
                        pending_elicitations: child_metrics.pending_elicitations,
                        active_background_tasks: child_metrics.active_background_tasks,
                        background_task_labels: child_metrics.background_task_labels,
                        running_subagents: child_metrics.running_subagents,
                        running_subagent_titles: child_metrics.running_subagent_titles,
                        queued_messages: child_metrics.queued_messages,
                        unreviewed_edited_files: child_metrics.unreviewed_edited_files,
                        message_count: child_metrics.message_count,
                        last_message_preview: child_metrics.last_message_preview,
                        updated_at_utc: child_meta
                            .as_ref()
                            .map(|meta| meta.updated_at)
                            .or(updated_at_utc),
                        updated_at_instant,
                        cross_thread_hop: child_metrics.cross_thread_hop,
                    });
                }
            }
        }

        windows.push(OpenWindowSummary {
            window_index,
            is_active_window,
            workspaces: window_workspaces,
        });
    }

    // Deduplicate hosted child entries when the same session already exists as its
    // own top-level `ConversationView` (e.g. `create_thread(as_subagent=true)` also
    // mounted in its parent's subagent view), preserving active-in-panel state.
    let mut active_hosted_sessions: HashSet<acp_v2::SessionId> = HashSet::new();
    let mut top_level_sessions: HashSet<acp_v2::SessionId> = HashSet::new();
    for record in &thread_records {
        if let Some(sid) = record.session_id.as_ref() {
            if record.is_hosted_child {
                if record.is_active_in_panel {
                    active_hosted_sessions.insert(sid.clone());
                }
            } else {
                top_level_sessions.insert(sid.clone());
            }
        }
    }
    thread_records.retain(|record| {
        !record.is_hosted_child
            || record
                .session_id
                .as_ref()
                .is_none_or(|sid| !top_level_sessions.contains(sid))
    });
    for record in &mut thread_records {
        if !record.is_hosted_child
            && record
                .session_id
                .as_ref()
                .is_some_and(|sid| active_hosted_sessions.contains(sid))
        {
            record.is_active_in_panel = true;
        }
    }

    // Roll up running standalone/cross-harness parented child threads into their
    // parent thread's `running_subagents` count without double-counting hosted
    // subagents already captured from `AcpThread::subagents()`.
    let mut active_children_by_parent: HashMap<String, Vec<(String, String)>> = HashMap::new();
    for record in &thread_records {
        if let Some(parent_sid) = record.parent_session_id.as_ref()
            && (record.status == "generating" || record.status == "connecting")
        {
            let child_key = record
                .session_id
                .as_ref()
                .map(|sid| sid.0.to_string())
                .unwrap_or_else(|| record.canonical_id());
            active_children_by_parent
                .entry(parent_sid.0.to_string())
                .or_default()
                .push((child_key, record.title.clone()));
        }
    }
    for record in &mut thread_records {
        let Some(sid) = record.session_id.as_ref() else {
            continue;
        };
        if let Some(children) = active_children_by_parent.get(sid.0.as_ref()) {
            for (child_key, child_title) in children {
                if record.counted_subagent_ids.insert(child_key.clone()) {
                    record.running_subagent_titles.push(child_title.clone());
                    record.running_subagents = record.running_subagent_titles.len();
                }
            }
        }
    }

    (windows, workspace_targets, thread_records)
}

fn is_summary_active_or_attention(summary: &OpenThreadSummary) -> bool {
    summary.status == "generating"
        || summary.status == "connecting"
        || summary.needs_attention
        || summary.active_background_tasks > 0
        || summary.running_subagents > 0
        || summary.queued_messages > 0
        || summary.unreviewed_edited_files > 0
}

fn matches_filters(summary: &OpenThreadSummary, input: &ListOpenThreadsToolInput) -> bool {
    if let Some(workspace_query) = input.workspace_query.as_deref().map(str::trim)
        && !workspace_query.is_empty()
    {
        let needle = workspace_query.to_lowercase();
        let path_match = summary
            .workspace_paths
            .iter()
            .any(|path| path.to_lowercase().contains(&needle));
        let branch_match = summary
            .git_branches
            .iter()
            .any(|branch| branch.to_lowercase().contains(&needle));
        if !path_match && !branch_match {
            return false;
        }
    }

    if let Some(agent_filter) = input.agent_id.as_deref().map(str::trim)
        && !agent_filter.is_empty()
    {
        let needle = agent_filter.to_lowercase();
        let id_match = summary.agent_id.to_lowercase().contains(&needle);
        let label_match = summary.agent_label.to_lowercase().contains(&needle);
        if !id_match && !label_match {
            return false;
        }
    }

    !input.only_active_or_attention || is_summary_active_or_attention(summary)
}

pub(crate) fn list_open_threads(
    caller_session_id: Option<acp_v2::SessionId>,
    input: ListOpenThreadsToolInput,
    cx: &mut App,
) -> Task<Result<ListOpenThreadsToolOutput>> {
    let (windows, _workspace_targets, open_records) = snapshot_open_state(cx);

    let caller_canonical_id = caller_session_id
        .as_ref()
        .and_then(|caller_sid| find_caller_record(&open_records, caller_sid))
        .map(|record| record.canonical_id());

    let open_thread_count = open_records.len();
    let attention_count = open_records
        .iter()
        .filter(|record| record.needs_attention)
        .count();

    let mut seen_thread_ids: HashSet<ThreadId> = HashSet::new();
    let mut seen_session_ids: HashSet<acp_v2::SessionId> = HashSet::new();
    let mut entries: Vec<(OpenThreadSummary, i64, Option<Instant>)> = Vec::new();

    for record in &open_records {
        if let Some(thread_id) = record.thread_id {
            seen_thread_ids.insert(thread_id);
        }
        if let Some(session_id) = record.session_id.as_ref() {
            seen_session_ids.insert(session_id.clone());
        }
        let is_self = caller_canonical_id.as_deref() == Some(record.canonical_id().as_str());
        let summary = record.to_summary(is_self);
        if matches_filters(&summary, &input) {
            let sort_ts = record
                .updated_at_utc
                .map(|dt| dt.timestamp_millis())
                .unwrap_or(0);
            entries.push((summary, sort_ts, record.updated_at_instant));
        }
    }

    if input.include_recent_closed
        && let Some(store) = ThreadMetadataStore::try_global(cx)
    {
        let mut closed_entries: Vec<ThreadMetadata> = store
            .read(cx)
            .entries()
            .filter(|meta| {
                !meta.archived
                    && !meta.is_draft()
                    && !seen_thread_ids.contains(&meta.thread_id)
                    && meta
                        .session_id
                        .as_ref()
                        .is_none_or(|sid| !seen_session_ids.contains(sid))
            })
            .cloned()
            .collect();
        closed_entries.sort_by_key(|entry| std::cmp::Reverse(entry.updated_at));

        for meta in closed_entries {
            let thread_id_str = meta.thread_id.to_key_string();
            let title = meta.display_title().to_string();
            let agent = Agent::from(meta.agent_id.clone());
            let workspace_paths: Vec<String> = meta
                .folder_paths()
                .paths()
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect();
            let summary = OpenThreadSummary {
                thread_id: thread_id_str.clone(),
                session_id: meta.session_id.as_ref().map(|sid| sid.0.to_string()),
                parent_session_id: meta.parent_session_id.as_ref().map(|sid| sid.0.to_string()),
                title: title.clone(),
                agent_id: meta.agent_id.0.to_string(),
                agent_label: agent.label().to_string(),
                is_self: false,
                is_open: false,
                is_active_in_panel: false,
                is_active_window: false,
                window_index: None,
                workspace_paths,
                git_branches: Vec::new(),
                status: "closed".to_string(),
                needs_attention: false,
                pending_confirmations: 0,
                pending_confirmation_titles: Vec::new(),
                pending_elicitations: 0,
                active_background_tasks: 0,
                background_task_labels: Vec::new(),
                running_subagents: 0,
                running_subagent_titles: Vec::new(),
                queued_messages: 0,
                unreviewed_edited_files: 0,
                message_count: 0,
                last_message_preview: None,
                updated_at: Some(meta.updated_at.to_rfc3339()),
                link: format_thread_link(&thread_id_str, &title),
            };
            if matches_filters(&summary, &input) {
                entries.push((summary, meta.updated_at.timestamp_millis(), None));
            }
        }
    }

    entries.sort_by(|(a, a_ts, a_inst), (b, b_ts, b_inst)| {
        b.needs_attention
            .cmp(&a.needs_attention)
            .then_with(|| is_summary_active_or_attention(b).cmp(&is_summary_active_or_attention(a)))
            .then_with(|| b.is_open.cmp(&a.is_open))
            .then_with(|| b.is_active_in_panel.cmp(&a.is_active_in_panel))
            .then_with(|| b.is_active_window.cmp(&a.is_active_window))
            .then_with(|| b_ts.cmp(a_ts))
            .then_with(|| b_inst.cmp(a_inst))
            .then_with(|| a.thread_id.cmp(&b.thread_id))
    });

    let total_matched = entries.len();
    let limit = input
        .limit
        .unwrap_or(DEFAULT_LIST_LIMIT)
        .clamp(1, MAX_LIST_LIMIT);
    let threads: Vec<OpenThreadSummary> = entries
        .into_iter()
        .take(limit)
        .map(|(summary, _, _)| summary)
        .collect();

    Task::ready(Ok(ListOpenThreadsToolOutput::Ok {
        current_thread_id: caller_canonical_id,
        current_session_id: caller_session_id.map(|sid| sid.0.to_string()),
        open_thread_count,
        attention_count,
        total_matched,
        windows,
        threads,
    }))
}

pub(crate) fn list_available_agents(cx: &App) -> AvailableAgents {
    list_available_agents_with_fallback(None, cx)
}

pub(crate) fn list_available_agents_with_fallback(
    fallback_panel: Option<&Entity<AgentPanel>>,
    cx: &App,
) -> AvailableAgents {
    let mut agents = vec![agent::available_native_agent(cx)];
    let mut seen_ids: HashSet<String> = HashSet::new();
    seen_ids.insert(agent::ZED_AGENT_ID.to_string());

    let (workspace_targets, _open_locations) = snapshot_open_thread_locations(cx);
    let mut panels: Vec<Entity<AgentPanel>> = workspace_targets
        .into_iter()
        .map(|target| target.panel)
        .collect();
    if let Some(panel) = fallback_panel {
        if !panels
            .iter()
            .any(|existing| existing.entity_id() == panel.entity_id())
        {
            panels.push(panel.clone());
        }
    }

    for panel in panels {
        let agent_server_store = panel
            .read(cx)
            .project()
            .read(cx)
            .agent_server_store()
            .clone();
        let store = agent_server_store.read(cx);
        for agent_id in store.external_agents() {
            let id_str = agent_id.0.to_string();
            if !seen_ids.insert(id_str.clone()) {
                continue;
            }
            let display = store
                .agent_display_name(agent_id)
                .unwrap_or_else(|| agent_id.0.clone());
            agents.push(AvailableAgent {
                id: id_str,
                name: display,
                is_native: false,
                models: Vec::new(),
            });
        }
    }

    AvailableAgents { agents }
}

fn workspace_paths_for_workspace(workspace: &Entity<Workspace>, cx: &App) -> Vec<String> {
    workspace
        .read(cx)
        .project()
        .read(cx)
        .visible_worktrees(cx)
        .map(|worktree| worktree.read(cx).abs_path().to_string_lossy().into_owned())
        .collect()
}

fn resolve_agent_choice(
    raw_agent_id: Option<&str>,
    panel: &Entity<AgentPanel>,
    cx: &App,
) -> Result<Option<Agent>> {
    let Some(raw_id) = raw_agent_id.map(str::trim).filter(|id| !id.is_empty()) else {
        return Ok(None);
    };

    if raw_id.eq_ignore_ascii_case(agent::ZED_AGENT_ID.as_ref())
        || raw_id.eq_ignore_ascii_case("zed")
        || raw_id.eq_ignore_ascii_case("zed_native")
        || raw_id.eq_ignore_ascii_case("zed agent")
    {
        return Ok(Some(Agent::NativeAgent));
    }

    #[cfg(any(test, feature = "test-support"))]
    if raw_id.eq_ignore_ascii_case("stub") || raw_id.eq_ignore_ascii_case("stub agent") {
        return Ok(Some(Agent::Stub));
    }

    let agent_server_store = panel
        .read(cx)
        .project()
        .read(cx)
        .agent_server_store()
        .clone();
    let store = agent_server_store.read(cx);

    let mut exact_match: Option<project::AgentId> = None;
    let mut ci_id_match: Option<project::AgentId> = None;
    let mut display_matches: Vec<project::AgentId> = Vec::new();
    let mut available_ids: Vec<String> = vec![agent::ZED_AGENT_ID.to_string()];

    for known_id in store.external_agents() {
        available_ids.push(known_id.0.to_string());
        if known_id.0.as_ref() == raw_id {
            exact_match = Some(known_id.clone());
            break;
        }
        if ci_id_match.is_none() && known_id.0.as_ref().eq_ignore_ascii_case(raw_id) {
            ci_id_match = Some(known_id.clone());
        }
        if let Some(display) = store.agent_display_name(known_id)
            && display.as_ref().eq_ignore_ascii_case(raw_id)
        {
            display_matches.push(known_id.clone());
        }
    }

    if let Some(id) = exact_match.or(ci_id_match) {
        return Ok(Some(Agent::Custom { id }));
    }
    if display_matches.len() == 1 {
        if let Some(id) = display_matches.into_iter().next() {
            return Ok(Some(Agent::Custom { id }));
        }
    }

    available_ids.sort();
    available_ids.dedup();
    Err(anyhow!(
        "Unknown agent id {raw_id:?}. Available agents: {}. Call `list_agents_and_models` \
         to see the agents available for `create_thread`.",
        available_ids.join(", ")
    ))
}

fn agent_display_label(agent: &Agent, panel: &Entity<AgentPanel>, cx: &App) -> String {
    match agent {
        Agent::NativeAgent => "Zed Agent".to_string(),
        Agent::Custom { id } => panel
            .read(cx)
            .project()
            .read(cx)
            .agent_server_store()
            .read(cx)
            .agent_display_name(id)
            .map(|name| name.to_string())
            .unwrap_or_else(|| agent.label().to_string()),
        #[cfg(any(test, feature = "test-support"))]
        Agent::Stub => agent.label().to_string(),
    }
}

pub(crate) fn create_thread(
    caller_session_id: Option<acp_v2::SessionId>,
    default_panel: Option<(WeakEntity<AgentPanel>, AnyWindowHandle)>,
    request: SiblingThreadRequest,
    cx: &mut App,
) -> Task<Result<SiblingThreadInfo>> {
    if request.prompt.trim().is_empty() {
        return Task::ready(Err(anyhow!("prompt must not be empty")));
    }

    let (workspace_targets, open_records) = snapshot_open_thread_locations(cx);

    let resolved_target: Result<(
        AnyWindowHandle,
        Option<Entity<Workspace>>,
        Entity<AgentPanel>,
        Vec<String>,
    )> = if let Some(workspace_query) = request
        .workspace_query
        .as_deref()
        .map(str::trim)
        .filter(|query| !query.is_empty())
    {
        let needle = workspace_query.to_lowercase();
        let matched = workspace_targets
            .iter()
            .filter(|target| {
                target
                    .workspace_paths
                    .iter()
                    .any(|path| path.to_lowercase().contains(&needle))
            })
            .max_by_key(|target| {
                let exact_leaf = target.workspace_paths.iter().any(|path| {
                    path.trim_end_matches('/')
                        .rsplit('/')
                        .next()
                        .is_some_and(|leaf| leaf.eq_ignore_ascii_case(workspace_query))
                });
                (
                    usize::from(exact_leaf),
                    usize::from(target.is_active_window),
                    usize::from(target.is_active_workspace),
                    std::cmp::Reverse(target.window_index),
                )
            });

        if let Some(target) = matched {
            Ok((
                target.window_handle.into(),
                Some(target.workspace.clone()),
                target.panel.clone(),
                target.workspace_paths.clone(),
            ))
        } else {
            let mut open_paths: Vec<String> = workspace_targets
                .iter()
                .flat_map(|target| target.workspace_paths.iter().cloned())
                .collect();
            open_paths.sort();
            open_paths.dedup();
            let open_desc = if open_paths.is_empty() {
                "none".to_string()
            } else {
                open_paths.join(", ")
            };
            Err(anyhow!(
                "No open Zed workspace matched workspace_query {workspace_query:?}. \
                 Open workspaces: {open_desc}"
            ))
        }
    } else if let Some(caller_record) = caller_session_id
        .as_ref()
        .and_then(|caller_sid| find_caller_location(&open_records, caller_sid))
    {
        Ok((
            caller_record.window_handle.into(),
            Some(caller_record.workspace.clone()),
            caller_record.panel.clone(),
            caller_record.workspace_paths.clone(),
        ))
    } else if let Some((weak_panel, window_handle)) = default_panel {
        if let Some(panel) = weak_panel.upgrade() {
            if let Some(target) = workspace_targets
                .iter()
                .find(|target| target.panel.entity_id() == panel.entity_id())
            {
                Ok((
                    target.window_handle.into(),
                    Some(target.workspace.clone()),
                    target.panel.clone(),
                    target.workspace_paths.clone(),
                ))
            } else {
                let workspace = panel.read(cx).workspace().upgrade();
                let workspace_paths = workspace
                    .as_ref()
                    .map(|ws| workspace_paths_for_workspace(ws, cx))
                    .unwrap_or_default();
                Ok((window_handle, workspace, panel, workspace_paths))
            }
        } else {
            Err(anyhow!("Agent panel is no longer available"))
        }
    } else if let Some(target) = pick_best_workspace_target(&workspace_targets, None, None) {
        Ok((
            target.window_handle.into(),
            Some(target.workspace.clone()),
            target.panel.clone(),
            target.workspace_paths.clone(),
        ))
    } else {
        Err(anyhow!(
            "No open Zed window with an Agent Panel is available to host a new thread."
        ))
    };

    let (target_window, target_workspace, target_panel, target_workspace_paths) =
        match resolved_target {
            Ok(target) => target,
            Err(error) => return Task::ready(Err(error)),
        };

    let agent_choice = match resolve_agent_choice(request.agent_id.as_deref(), &target_panel, cx) {
        Ok(choice) => choice,
        Err(error) => return Task::ready(Err(error)),
    };

    let display_title: SharedString = if request.title.trim().is_empty() {
        DEFAULT_THREAD_TITLE.into()
    } else {
        request.title.trim().to_string().into()
    };

    let explicit_parent_identifier = request
        .parent_thread_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string);

    let (resolved_parent_session_id, reply_sender_thread_id, reply_sender_session_id, parent_hop) =
        if let Some(parent_identifier) = explicit_parent_identifier {
            let open_parent = open_records
                .iter()
                .find(|record| record.matches_identifier(&parent_identifier));
            if let Some(parent) = open_parent {
                let parent_sid = parent.session_id.clone().or_else(|| {
                    parent.thread_id.and_then(|tid| {
                        ThreadMetadataStore::try_global(cx).and_then(|store| {
                            store
                                .read(cx)
                                .entry(tid)
                                .and_then(|meta| meta.session_id.clone())
                        })
                    })
                });
                let Some(parent_sid) = parent_sid else {
                    return Task::ready(Err(anyhow!(
                        "Parent thread '{parent_identifier}' does not have an active session ID yet."
                    )));
                };
                let hop = parent
                    .target_thread_view
                    .as_ref()
                    .map(|tv| tv.read(cx).thread.read(cx).cross_thread_hop())
                    .unwrap_or(0);
                (
                    Some(parent_sid.clone()),
                    parent.thread_id,
                    Some(parent_sid),
                    hop,
                )
            } else if let Some(meta) = find_metadata_by_identifier(&parent_identifier, cx) {
                let Some(parent_sid) = meta.session_id.clone() else {
                    return Task::ready(Err(anyhow!(
                        "Parent thread '{parent_identifier}' does not have a session ID yet."
                    )));
                };
                (
                    Some(parent_sid.clone()),
                    Some(meta.thread_id),
                    Some(parent_sid),
                    0,
                )
            } else {
                return Task::ready(Err(anyhow!(
                    "Parent thread '{parent_identifier}' was not found in open windows or Zed thread metadata."
                )));
            }
        } else if request.as_subagent {
            let caller_record = caller_session_id
                .as_ref()
                .and_then(|caller_sid| find_caller_location(&open_records, caller_sid));
            let parent_sid = caller_record
                .and_then(|record| record.session_id.clone())
                .or_else(|| caller_session_id.clone());
            let Some(parent_sid) = parent_sid else {
                return Task::ready(Err(anyhow!(
                    "Cannot set as_subagent=true without an active caller session or explicit parent_thread_id."
                )));
            };
            let hop = caller_record
                .and_then(|record| record.target_thread_view.as_ref())
                .map(|tv| tv.read(cx).thread.read(cx).cross_thread_hop())
                .unwrap_or(0);
            (
                Some(parent_sid.clone()),
                caller_record.and_then(|record| record.thread_id),
                Some(parent_sid),
                hop,
            )
        } else if request.report_back == Some(true) {
            let caller_record = caller_session_id
                .as_ref()
                .and_then(|caller_sid| find_caller_location(&open_records, caller_sid));
            let sender_sid = caller_record
                .and_then(|record| record.session_id.clone())
                .or_else(|| caller_session_id.clone());
            let hop = caller_record
                .and_then(|record| record.target_thread_view.as_ref())
                .map(|tv| tv.read(cx).thread.read(cx).cross_thread_hop())
                .unwrap_or(0);
            (
                None,
                caller_record.and_then(|record| record.thread_id),
                sender_sid,
                hop,
            )
        } else {
            (None, None, None, 0)
        };

    let should_report_back = request
        .report_back
        .unwrap_or(resolved_parent_session_id.is_some());
    if should_report_back && reply_sender_thread_id.is_none() && reply_sender_session_id.is_none() {
        return Task::ready(Err(anyhow!(
            "Cannot set report_back=true because there is no caller or parent thread to report back to."
        )));
    }
    let child_target_hop = parent_hop.saturating_add(1);
    if should_report_back && child_target_hop > DEFAULT_MAX_CROSS_THREAD_HOPS {
        return Task::ready(Err(anyhow!(
            "Cross-thread hop limit ({DEFAULT_MAX_CROSS_THREAD_HOPS}) exceeded (current hop: {parent_hop}). Wait for a user message to reset the hop counter."
        )));
    }

    cx.spawn(async move |cx| {
        let initial_content = AgentInitialContent::ContentBlock {
            blocks: vec![acp_v2::ContentBlock::Text(acp_v2::TextContent::new(
                request.prompt.clone(),
            ))],
            auto_submit: true,
        };

        let has_model_override = request
            .model
            .as_deref()
            .is_some_and(|model| !model.trim().is_empty())
            || request
                .effort
                .as_deref()
                .is_some_and(|effort| !effort.trim().is_empty());
        let (model_override_result_tx, model_override_result_rx) = if has_model_override {
            let (tx, rx) = futures::channel::oneshot::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let options = CreateThreadOptions {
            title: Some(display_title.clone()),
            initial_content: Some(initial_content),
            agent: agent_choice.clone(),
            model: request.model.clone(),
            effort: request.effort.clone(),
            work_dirs: None,
            parent_session_id: resolved_parent_session_id.clone(),
            model_override_result_tx,
        };

        let mut worktree_warning: Option<String> = None;
        let (final_workspace, final_panel, final_workspace_paths) = if request.use_new_worktree {
            let workspace = target_workspace
                .ok_or_else(|| anyhow!("Source workspace is no longer available"))?;
            let branch_target = match request.base_ref.as_ref() {
                Some(ref_name) => zed_actions::NewWorktreeBranchTarget::ExistingBranch {
                    name: ref_name.clone(),
                },
                None => zed_actions::NewWorktreeBranchTarget::CurrentBranch,
            };
            let action = zed_actions::CreateWorktree {
                worktree_name: request.worktree_name.clone(),
                branch_target,
            };
            let creation = target_window.update(cx, |_root, window, cx| {
                workspace.update(cx, |workspace, cx| {
                    git_ui_core::worktree_service::create_worktree_workspace(
                        workspace, &action, window, None, cx,
                    )
                })
            })?;
            let created = creation
                .await
                .context("failed to create worktree workspace")?;
            if created.consolidated_worktrees {
                worktree_warning = Some(
                    "The project contained multiple worktrees backed by the same git \
                     repository, so they were consolidated into a single new worktree. \
                     The new thread's worktree is based on one of them and may not \
                     reflect the exact state of the others."
                        .to_string(),
                );
            }
            let new_panel = created
                .workspace
                .read_with(cx, |workspace, cx| workspace.panel::<AgentPanel>(cx))
                .ok_or_else(|| anyhow!("new workspace did not register an agent panel"))?;
            let new_paths = cx.update(|cx| workspace_paths_for_workspace(&created.workspace, cx));
            (Some(created.workspace), new_panel, new_paths)
        } else {
            (target_workspace, target_panel, target_workspace_paths)
        };

        let (thread_id, session_id, resolved_agent_id, resolved_agent_label) = target_window
            .update(cx, |_root, window, cx| {
                let (thread_id, conversation_view) = final_panel.update(cx, |panel, cx| {
                    panel.create_thread_with_options_and_view(
                        options,
                        AgentThreadSource::AgentPanel,
                        window,
                        cx,
                    )
                });

                let (resolved_agent, session_id) = {
                    let cv = conversation_view.read(cx);
                    let agent = cv.agent_key().clone();
                    let sid = cv
                        .root_thread(cx)
                        .map(|thread| thread.read(cx).session_id().0.to_string())
                        .or_else(|| cv.root_session_id.as_ref().map(|sid| sid.0.to_string()));
                    (agent, sid)
                };
                let resolved_agent_id = resolved_agent.id();
                let resolved_agent_label = agent_display_label(&resolved_agent, &final_panel, cx);

                if should_report_back {
                    let workspace_display = if final_workspace_paths.is_empty() {
                        "none".to_string()
                    } else {
                        final_workspace_paths.join(", ")
                    };
                    let reply_to = CrossThreadReplyTarget {
                        sender_thread_id: reply_sender_thread_id,
                        sender_session_id: reply_sender_session_id.clone(),
                        target_thread_id: thread_id.to_key_string(),
                        target_title: display_title.to_string(),
                        target_agent_id: resolved_agent_id.0.to_string(),
                        target_workspace: workspace_display,
                        is_subagent_report_back: resolved_parent_session_id.is_some(),
                    };
                    attach_initial_turn_reply_watcher(
                        &conversation_view,
                        child_target_hop,
                        reply_to,
                        cx,
                    );
                }

                if request.activate {
                    if let Some(ws) = final_workspace.as_ref() {
                        if let Some(multi_workspace) = window.root::<MultiWorkspace>().flatten() {
                            let needs_activate =
                                multi_workspace.read(cx).workspace().entity_id() != ws.entity_id();
                            if needs_activate {
                                multi_workspace.update(cx, |mw, cx| {
                                    mw.activate(ws.clone(), None, window, cx);
                                });
                            }
                        }
                    }
                    window.activate_window();
                    if let Some(ws) = final_workspace.as_ref() {
                        ws.update(cx, |workspace, cx| {
                            workspace.focus_panel::<AgentPanel>(window, cx);
                        });
                    }
                    final_panel.update(cx, |panel, cx| {
                        panel.load_agent_thread(
                            resolved_agent,
                            thread_id,
                            None,
                            Some(display_title.clone()),
                            true,
                            AgentThreadSource::AgentPanel,
                            window,
                            cx,
                        );
                    });
                }

                (
                    thread_id,
                    session_id,
                    resolved_agent_id,
                    resolved_agent_label,
                )
            })?;

        let (session_id, resolved_model) = if let Some(rx) = model_override_result_rx {
            match rx.await {
                Ok(Ok(applied)) => (Some(applied.session_id), applied.model.or(request.model)),
                Ok(Err(error_msg)) => {
                    if !request.activate {
                        target_window
                            .update(cx, |_root, _window, cx| {
                                final_panel.update(cx, |panel, cx| {
                                    panel.discard_unactivated_thread(thread_id, cx);
                                });
                            })
                            .ok();
                    }
                    return Err(anyhow!("{error_msg}"));
                }
                Err(_) => {
                    if !request.activate {
                        target_window
                            .update(cx, |_root, _window, cx| {
                                final_panel.update(cx, |panel, cx| {
                                    panel.discard_unactivated_thread(thread_id, cx);
                                });
                            })
                            .ok();
                    }
                    return Err(anyhow!(
                        "Thread creation ended before the requested model override could be applied."
                    ));
                }
            }
        } else {
            (session_id, request.model)
        };

        let thread_id_str = thread_id.to_key_string();
        let link = format_thread_link(&thread_id_str, display_title.as_ref());

        Ok(SiblingThreadInfo {
            thread_id: thread_id_str,
            session_id,
            parent_session_id: resolved_parent_session_id.map(|sid| sid.0.to_string()),
            title: display_title,
            agent_id: resolved_agent_id.0.to_string(),
            agent_label: Some(resolved_agent_label),
            model: resolved_model,
            workspace_paths: final_workspace_paths,
            link,
            activated: request.activate,
            report_back: should_report_back,
            warning: worktree_warning,
        })
    })
}

fn find_metadata_by_identifier(identifier: &str, cx: &App) -> Option<ThreadMetadata> {
    let trimmed = identifier.trim();
    if trimmed.is_empty() {
        return None;
    }
    let store = ThreadMetadataStore::try_global(cx)?;
    let store = store.read(cx);
    if let Some(thread_id) = ThreadId::parse_key_string(trimmed)
        && let Some(meta) = store.entry(thread_id)
    {
        return Some(meta.clone());
    }
    let session_id = acp_v2::SessionId::new(trimmed);
    store.entry_by_session(&session_id).cloned()
}

fn pick_best_workspace_target<'a>(
    targets: &'a [OpenWorkspaceTarget],
    preferred_paths: Option<&PathList>,
    fallback_workspace: Option<&Entity<Workspace>>,
) -> Option<&'a OpenWorkspaceTarget> {
    if targets.is_empty() {
        return None;
    }

    let preferred_set: Vec<&std::path::Path> = preferred_paths
        .map(|list| list.paths().iter().map(|path| path.as_path()).collect())
        .unwrap_or_default();

    targets.iter().max_by_key(|target| {
        let overlap = if preferred_set.is_empty() {
            0usize
        } else {
            target
                .workspace_path_bufs
                .iter()
                .filter(|path| preferred_set.contains(&path.as_path()))
                .count()
        };
        let is_fallback = fallback_workspace
            .is_some_and(|fallback| fallback.entity_id() == target.workspace.entity_id());
        (
            overlap,
            usize::from(is_fallback),
            usize::from(target.is_active_window),
            usize::from(target.is_active_workspace),
            std::cmp::Reverse(target.window_index),
        )
    })
}

fn escape_xml_attr(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '"' => escaped.push_str("&quot;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '\n' | '\r' => escaped.push(' '),
            other => escaped.push(other),
        }
    }
    escaped
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}\n\n[... truncated to {max_chars} chars ...]")
    } else {
        prefix
    }
}

fn format_cross_thread_message_envelope(
    sender_thread_id: &str,
    sender_title: &str,
    sender_agent_id: &str,
    sender_workspace: &str,
    hop: u8,
    max_hops: u8,
    expect_reply: bool,
    message: &str,
) -> String {
    format!(
        "<thread_message from_thread_id=\"{}\" from_title=\"{}\" from_agent=\"{}\" from_workspace=\"{}\" hop=\"{hop}\" max_hops=\"{max_hops}\" expect_reply=\"{expect_reply}\">\n{}\n</thread_message>",
        escape_xml_attr(sender_thread_id),
        escape_xml_attr(sender_title),
        escape_xml_attr(sender_agent_id),
        escape_xml_attr(sender_workspace),
        message.trim(),
    )
}

fn format_cross_thread_reply_envelope(
    reply_to: &CrossThreadReplyTarget,
    reply_body: &str,
    reply_hop: u8,
) -> String {
    format!(
        "<thread_reply from_thread_id=\"{}\" from_title=\"{}\" from_agent=\"{}\" from_workspace=\"{}\" hop=\"{reply_hop}\" max_hops=\"{DEFAULT_MAX_CROSS_THREAD_HOPS}\">\n{}\n</thread_reply>",
        escape_xml_attr(&reply_to.target_thread_id),
        escape_xml_attr(&reply_to.target_title),
        escape_xml_attr(&reply_to.target_agent_id),
        escape_xml_attr(&reply_to.target_workspace),
        reply_body.trim(),
    )
}

pub(crate) fn message_thread(
    caller_session_id: Option<acp_v2::SessionId>,
    input: MessageThreadToolInput,
    cx: &mut App,
) -> Task<Result<MessageThreadToolOutput>> {
    cx.spawn(async move |cx| {
        let target_identifier = input.target_thread_id.trim().to_string();
        if target_identifier.is_empty() {
            return Ok(MessageThreadToolOutput::Error {
                error: "target_thread_id must not be empty".to_string(),
            });
        }
        if input.message.trim().is_empty() {
            return Ok(MessageThreadToolOutput::Error {
                error: "message must not be empty".to_string(),
            });
        }

        let (
            sender_thread_id,
            sender_session_id,
            sender_title,
            sender_agent_id,
            sender_workspace,
            sender_hop,
            existing_target,
            closed_target_load,
        ) = cx.update(|cx| {
            let (_windows, workspace_targets, open_records) = snapshot_open_state(cx);

            let sender = caller_session_id
                .as_ref()
                .and_then(|caller_sid| find_caller_record(&open_records, caller_sid));

            let (
                sender_thread_id,
                sender_session_id,
                sender_title,
                sender_agent_id,
                sender_workspace,
                sender_hop,
            ) = if let Some(sender) = sender {
                (
                    sender.thread_id,
                    sender
                        .session_id
                        .clone()
                        .or_else(|| caller_session_id.clone()),
                    sender.title.clone(),
                    sender.agent_id.clone(),
                    sender.workspace_display(),
                    sender.cross_thread_hop,
                )
            } else {
                (
                    None,
                    caller_session_id.clone(),
                    "External thread".to_string(),
                    "unknown".to_string(),
                    "none".to_string(),
                    0,
                )
            };

            let existing_target = open_records
                .into_iter()
                .find(|record| record.matches_identifier(&target_identifier));

            let closed_target_load = if existing_target.is_none() && input.open_if_closed {
                find_metadata_by_identifier(&target_identifier, cx).and_then(|metadata| {
                    let target_ws = pick_best_workspace_target(
                        &workspace_targets,
                        Some(metadata.folder_paths()),
                        None,
                    )?;
                    Some((
                        metadata,
                        target_ws.window_handle,
                        target_ws.panel.clone(),
                        target_ws.workspace_paths.clone(),
                    ))
                })
            } else {
                None
            };

            (
                sender_thread_id,
                sender_session_id,
                sender_title,
                sender_agent_id,
                sender_workspace,
                sender_hop,
                existing_target,
                closed_target_load,
            )
        });

        let next_hop = sender_hop.saturating_add(1);
        if next_hop > DEFAULT_MAX_CROSS_THREAD_HOPS {
            return Ok(MessageThreadToolOutput::Error {
                error: format!(
                    "Cross-thread hop limit ({DEFAULT_MAX_CROSS_THREAD_HOPS}) exceeded (current hop: {sender_hop}). Wait for a user message to reset the hop counter."
                ),
            });
        }

        if input.expect_reply && sender_thread_id.is_none() && sender_session_id.is_none() {
            return Ok(MessageThreadToolOutput::Error {
                error: "Cannot set expect_reply=true because the sender thread is not open in a Zed window."
                    .to_string(),
            });
        }

        let (
            target_window_handle,
            target_conversation_view,
            target_hosted_session_id,
            target_thread_id_str,
            target_title,
            target_agent_id,
            target_workspace,
            opened_from_closed,
        ) = if let Some(target) = existing_target {
            if (sender_thread_id.is_some() && sender_thread_id == target.thread_id)
                || (caller_session_id.is_some() && target.session_id == caller_session_id)
            {
                return Ok(MessageThreadToolOutput::Error {
                    error: "Cannot send a cross-thread message to the same thread.".to_string(),
                });
            }
            let workspace_display = target.workspace_display();
            let hosted_session_id = target
                .is_hosted_child
                .then(|| target.session_id.clone())
                .flatten();
            let canonical_id = target.canonical_id();
            (
                target.window_handle,
                target.conversation_view,
                hosted_session_id,
                canonical_id,
                target.title,
                target.agent_id,
                workspace_display,
                false,
            )
        } else if let Some((metadata, window_handle, panel, workspace_paths)) = closed_target_load {
            if sender_thread_id == Some(metadata.thread_id)
                || (caller_session_id.is_some() && metadata.session_id == caller_session_id)
            {
                return Ok(MessageThreadToolOutput::Error {
                    error: "Cannot send a cross-thread message to the same thread.".to_string(),
                });
            }

            let agent = Agent::from(metadata.agent_id.clone());
            let title = metadata.title();
            let folder_paths = metadata.folder_paths().clone();
            let thread_id = metadata.thread_id;
            let display_title = metadata.display_title().to_string();
            let agent_id_str = metadata.agent_id.0.to_string();
            let workspace_display = if workspace_paths.is_empty() {
                "none".to_string()
            } else {
                workspace_paths.join(", ")
            };

            let loaded_view = window_handle.update(cx, |_, window, cx| {
                panel.update(cx, |panel, cx| {
                    panel.load_agent_thread_in_background(
                        agent,
                        thread_id,
                        Some(folder_paths),
                        title,
                        window,
                        cx,
                    )
                })
            })?;

            (
                window_handle,
                loaded_view,
                None,
                thread_id.to_key_string(),
                display_title,
                agent_id_str,
                workspace_display,
                true,
            )
        } else if input.open_if_closed {
            return Ok(MessageThreadToolOutput::Error {
                error: format!(
                    "Target thread '{target_identifier}' was not found in open windows or Zed thread history (or no open Zed window is available to load it)."
                ),
            });
        } else {
            return Ok(MessageThreadToolOutput::Error {
                error: format!(
                    "Target thread '{target_identifier}' is not currently open in any Zed window. Call list_open_threads first or pass open_if_closed=true to load it from history."
                ),
            });
        };

        // Wait for the target ConversationView to finish connecting AND streaming
        // history replay before delivering, so prompts are never sent mid-replay or
        // silently dropped when loading a closed thread in the background.
        let wait_started = Instant::now();
        let target_thread_view = loop {
            enum TargetReadyState {
                Ready(Entity<ThreadView>),
                Loading,
                Failed(String),
            }
            let state = cx.update(|cx| {
                let cv = target_conversation_view.read(cx);
                if let Some(error) = cv.load_error_message() {
                    return TargetReadyState::Failed(error);
                }
                if target_hosted_session_id.is_none() && cv.is_session_load_in_progress(cx) {
                    return TargetReadyState::Loading;
                }
                let thread_view_opt = match target_hosted_session_id.as_ref() {
                    Some(session_id) => cv.thread_view(session_id),
                    None => cv.root_thread_view(),
                };
                match thread_view_opt {
                    Some(thread_view) => {
                        let tv = thread_view.read(cx);
                        if tv.is_loading_contents || tv.thread.read(cx).is_loading_history() {
                            TargetReadyState::Loading
                        } else {
                            TargetReadyState::Ready(thread_view)
                        }
                    }
                    None => TargetReadyState::Failed(format!(
                        "Target thread '{target_thread_id_str}' failed to connect and cannot accept messages."
                    )),
                }
            });
            match state {
                TargetReadyState::Ready(thread_view) => break thread_view,
                TargetReadyState::Failed(error) => {
                    return Ok(MessageThreadToolOutput::Error { error });
                }
                TargetReadyState::Loading => {
                    if wait_started.elapsed() >= OPEN_IF_CLOSED_CONNECT_TIMEOUT {
                        return Ok(MessageThreadToolOutput::Error {
                            error: format!(
                                "Timed out waiting for target thread '{target_thread_id_str}' to finish loading history."
                            ),
                        });
                    }
                    cx.background_executor()
                        .timer(OPEN_IF_CLOSED_POLL_INTERVAL)
                        .await;
                }
            }
        };

        let target_session_id = cx.update(|cx| {
            Some(
                target_thread_view
                    .read(cx)
                    .thread
                    .read(cx)
                    .session_id()
                    .clone(),
            )
        });

        let sender_id_display = sender_thread_id
            .map(|id| id.to_key_string())
            .or_else(|| sender_session_id.as_ref().map(|sid| sid.0.to_string()))
            .unwrap_or_else(|| "external".to_string());

        let envelope = format_cross_thread_message_envelope(
            &sender_id_display,
            &sender_title,
            &sender_agent_id,
            &sender_workspace,
            next_hop,
            DEFAULT_MAX_CROSS_THREAD_HOPS,
            input.expect_reply,
            &input.message,
        );

        let reply_to = if input.expect_reply {
            Some(CrossThreadReplyTarget {
                sender_thread_id,
                sender_session_id: sender_session_id.clone(),
                target_thread_id: target_thread_id_str.clone(),
                target_title: target_title.clone(),
                target_agent_id: target_agent_id.clone(),
                target_workspace: target_workspace.clone(),
                is_subagent_report_back: false,
            })
        } else {
            None
        };

        let delivery_meta = QueuedCrossThreadDelivery {
            hop: next_hop,
            max_hops: DEFAULT_MAX_CROSS_THREAD_HOPS,
            sender_thread_id: sender_id_display,
            sender_title,
            sender_agent_id,
            sender_workspace,
            is_reply: false,
            expect_reply: input.expect_reply,
            body: input.message.trim().to_string(),
            reply_to,
        };

        let delivery_result = target_window_handle.update(cx, |_, window, cx| {
            target_thread_view.update(cx, |thread_view, cx| {
                thread_view.deliver_cross_thread_message(
                    envelope,
                    input.delivery_mode,
                    delivery_meta,
                    window,
                    cx,
                )
            })
        })?;
        let (delivery_status, queue_entry_id) = match delivery_result {
            Ok(outcome) => outcome,
            Err(error) => {
                return Ok(MessageThreadToolOutput::Error {
                    error: error.to_string(),
                });
            }
        };

        Ok(MessageThreadToolOutput::Delivered {
            target_thread_id: target_thread_id_str.clone(),
            target_session_id: target_session_id.map(|sid| sid.0.to_string()),
            target_title: target_title.clone(),
            target_agent_id,
            delivery_status: delivery_status.to_string(),
            queue_entry_id,
            hop: next_hop,
            max_hops: DEFAULT_MAX_CROSS_THREAD_HOPS,
            expect_reply: input.expect_reply,
            opened_from_closed,
            link: format_thread_link(&target_thread_id_str, &target_title),
        })
    })
}

fn ensure_metadata_for_thread_view(
    store: &Entity<ThreadMetadataStore>,
    session_id: acp_v2::SessionId,
    thread_view: &Entity<ThreadView>,
    cx: &mut App,
) -> ThreadMetadata {
    let target_acp_thread = thread_view.read(cx).thread.clone();
    let (default_parent, agent_id, title, worktree_paths, remote_connection) = {
        let thread_ref = target_acp_thread.read(cx);
        let project = thread_ref.project().read(cx);
        (
            thread_ref.parent_session_id().cloned(),
            thread_ref.connection().agent_id(),
            thread_ref.title(),
            project.worktree_paths(cx),
            project.remote_connection_options(cx).cloned(),
        )
    };
    store.update(cx, |store, cx| {
        store.ensure_session_metadata(
            session_id,
            default_parent,
            agent_id,
            title,
            worktree_paths,
            remote_connection,
            cx,
        )
    })
}

pub(crate) fn rename_thread(
    _caller_session_id: Option<acp_v2::SessionId>,
    input: RenameThreadToolInput,
    cx: &mut App,
) -> Task<Result<RenameThreadToolOutput>> {
    cx.spawn(async move |cx| {
        let target_identifier = input.target_thread_id.trim().to_string();
        if target_identifier.is_empty() {
            return Ok(RenameThreadToolOutput::Error {
                error: "target_thread_id must not be empty".to_string(),
            });
        }

        let normalized_title: String = input
            .title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if normalized_title.is_empty() {
            return Ok(RenameThreadToolOutput::Error {
                error: "title must not be empty".to_string(),
            });
        }
        let new_title_shared: SharedString = normalized_title.clone().into();

        struct ResolvedRenameTarget {
            thread_id_str: String,
            session_id: Option<acp_v2::SessionId>,
            previous_title: Option<String>,
            is_open: bool,
            is_native_closed: bool,
            closed_folder_paths: PathList,
            open_handle: Option<(WindowHandle<MultiWorkspace>, Entity<ThreadView>)>,
        }

        let resolved = cx.update(|cx| {
            let (_windows, _targets, open_records) = snapshot_open_state(cx);
            let open_record = open_records
                .into_iter()
                .find(|record| record.matches_identifier(&target_identifier));

            if let Some(record) = open_record {
                let metadata = ThreadMetadataStore::try_global(cx).and_then(|store| {
                    let store = store.read(cx);
                    record
                        .thread_id
                        .and_then(|tid| store.entry(tid).cloned())
                        .or_else(|| {
                            record
                                .session_id
                                .as_ref()
                                .and_then(|sid| store.entry_by_session(sid).cloned())
                        })
                });
                let previous_title = metadata
                    .as_ref()
                    .and_then(|meta| meta.title())
                    .map(|title| title.to_string())
                    .or_else(|| {
                        let trimmed = record.title.trim();
                        (!trimmed.is_empty() && trimmed != DEFAULT_THREAD_TITLE)
                            .then(|| trimmed.to_string())
                    });
                let session_id = record
                    .session_id
                    .clone()
                    .or_else(|| metadata.as_ref().and_then(|meta| meta.session_id.clone()));

                let metadata = metadata.or_else(|| {
                    let store = ThreadMetadataStore::try_global(cx)?;
                    let sid = session_id.clone()?;
                    let tv = record.target_thread_view.as_ref()?;
                    Some(ensure_metadata_for_thread_view(&store, sid, tv, cx))
                });

                if let Some(store) = ThreadMetadataStore::try_global(cx)
                    && let Some(meta_thread_id) = metadata.as_ref().map(|meta| meta.thread_id)
                {
                    store.update(cx, |store, cx| {
                        store.set_title_override(meta_thread_id, new_title_shared.clone(), cx);
                    });
                }

                let thread_id_str = metadata
                    .as_ref()
                    .map(|meta| meta.thread_id.to_key_string())
                    .unwrap_or_else(|| record.canonical_id());
                let open_handle = record
                    .target_thread_view
                    .map(|thread_view| (record.window_handle, thread_view));

                return Some(ResolvedRenameTarget {
                    thread_id_str,
                    session_id,
                    previous_title,
                    is_open: true,
                    is_native_closed: false,
                    closed_folder_paths: PathList::default(),
                    open_handle,
                });
            }

            let metadata = find_metadata_by_identifier(&target_identifier, cx)?;
            let previous_title = metadata.title().map(|title| title.to_string());
            let is_native_closed = metadata.agent_id == *agent::ZED_AGENT_ID;
            let closed_folder_paths = metadata.folder_paths().clone();
            if let Some(store) = ThreadMetadataStore::try_global(cx) {
                store.update(cx, |store, cx| {
                    store.set_title_override(metadata.thread_id, new_title_shared.clone(), cx);
                });
            }

            Some(ResolvedRenameTarget {
                thread_id_str: metadata.thread_id.to_key_string(),
                session_id: metadata.session_id,
                previous_title,
                is_open: false,
                is_native_closed,
                closed_folder_paths,
                open_handle: None,
            })
        });

        let Some(target) = resolved else {
            return Ok(RenameThreadToolOutput::Error {
                error: format!(
                    "Target thread '{target_identifier}' was not found in open windows or Zed thread metadata."
                ),
            });
        };

        if let Some((window_handle, thread_view)) = target.open_handle {
            window_handle
                .update(cx, |_, window, cx| {
                    thread_view.update(cx, |thread_view, cx| {
                        thread_view.sync_title_editor(new_title_shared.clone(), window, cx);
                        thread_view.sync_renamed_title_quietly(new_title_shared.clone(), cx);
                    });
                })
                .log_err();
        } else if target.is_native_closed
            && let Some(session_id) = target.session_id.clone()
        {
            let maybe_load_task = cx.update(|cx| {
                agent::ThreadStore::try_global(cx).map(|store| {
                    let task = store.update(cx, |store, cx| {
                        store.load_thread(session_id.clone(), cx)
                    });
                    (store, task)
                })
            });
            if let Some((store, load_task)) = maybe_load_task {
                if let Some(mut db_thread) = load_task.await.log_err().flatten() {
                    db_thread.title = new_title_shared.clone();
                    let save_task = cx.update(|cx| {
                        store.update(cx, |store, cx| {
                            store.save_thread(
                                session_id,
                                db_thread,
                                target.closed_folder_paths,
                                cx,
                            )
                        })
                    });
                    save_task.await.log_err();
                }
            }
        }

        let thread_id_str = target.thread_id_str;
        Ok(RenameThreadToolOutput::Renamed {
            thread_id: thread_id_str.clone(),
            session_id: target.session_id.map(|sid| sid.0.to_string()),
            previous_title: target.previous_title,
            title: normalized_title.clone(),
            is_open: target.is_open,
            link: format_thread_link(&thread_id_str, &normalized_title),
        })
    })
}

pub(crate) fn reparent_thread(
    _caller_session_id: Option<acp_v2::SessionId>,
    input: ReparentThreadToolInput,
    cx: &mut App,
) -> Task<Result<ReparentThreadToolOutput>> {
    let target_identifier = input.target_thread_id.trim().to_string();
    if target_identifier.is_empty() {
        return Task::ready(Ok(ReparentThreadToolOutput::Error {
            error: "target_thread_id must not be empty".to_string(),
        }));
    }

    let Some(store) = ThreadMetadataStore::try_global(cx) else {
        return Task::ready(Ok(ReparentThreadToolOutput::Error {
            error: "Thread metadata store is not available in this window.".to_string(),
        }));
    };

    let (_targets, open_locations) = snapshot_open_thread_locations(cx);

    let target_meta = find_metadata_by_identifier(&target_identifier, cx).or_else(|| {
        let open_target = open_locations
            .iter()
            .find(|location| location.matches_identifier(&target_identifier))?;
        let existing = {
            let store_ref = store.read(cx);
            open_target
                .thread_id
                .and_then(|tid| store_ref.entry(tid).cloned())
                .or_else(|| {
                    open_target
                        .session_id
                        .as_ref()
                        .and_then(|sid| store_ref.entry_by_session(sid).cloned())
                })
        };
        if existing.is_some() {
            return existing;
        }
        let target_sid = open_target.session_id.clone()?;
        let target_tv = open_target.target_thread_view.as_ref()?;
        Some(ensure_metadata_for_thread_view(
            &store, target_sid, target_tv, cx,
        ))
    });

    let Some(target_meta) = target_meta else {
        return Task::ready(Ok(ReparentThreadToolOutput::Error {
            error: format!(
                "Target thread '{target_identifier}' was not found in Zed thread metadata."
            ),
        }));
    };

    let parent_identifier = input
        .parent_thread_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());

    let new_parent_session_id = if let Some(parent_identifier) = parent_identifier {
        let open_parent = open_locations
            .iter()
            .find(|location| location.matches_identifier(parent_identifier));
        let resolved_parent = open_parent
            .and_then(|location| location.session_id.clone())
            .or_else(|| {
                find_metadata_by_identifier(parent_identifier, cx).and_then(|meta| meta.session_id)
            });
        match resolved_parent {
            Some(parent_sid) => Some(parent_sid),
            None => {
                let exists = open_parent.is_some()
                    || find_metadata_by_identifier(parent_identifier, cx).is_some();
                let error = if exists {
                    format!(
                        "Parent thread '{parent_identifier}' does not have an active session ID yet and cannot be used as a parent."
                    )
                } else {
                    format!(
                        "Parent thread '{parent_identifier}' was not found in open windows or Zed thread metadata."
                    )
                };
                return Task::ready(Ok(ReparentThreadToolOutput::Error { error }));
            }
        }
    } else {
        None
    };

    let previous_parent_session_id = target_meta.parent_session_id.clone();
    if let Some(candidate_parent_sid) = new_parent_session_id.as_ref() {
        let target_live_session_id = target_meta.session_id.clone().or_else(|| {
            open_locations
                .iter()
                .find(|location| location.thread_id == Some(target_meta.thread_id))
                .and_then(|location| location.session_id.clone())
        });
        let mut creates_cycle = target_live_session_id.as_ref() == Some(candidate_parent_sid);
        if !creates_cycle {
            let store_ref = store.read(cx);
            let mut visited_sessions: HashSet<acp_v2::SessionId> = HashSet::default();
            let mut current = Some(candidate_parent_sid.clone());
            while let Some(session_id) = current {
                if !visited_sessions.insert(session_id.clone()) {
                    break;
                }
                if target_live_session_id.as_ref() == Some(&session_id) {
                    creates_cycle = true;
                    break;
                }
                if let Some(entry) = store_ref.entry_by_session(&session_id) {
                    if entry.thread_id == target_meta.thread_id {
                        creates_cycle = true;
                        break;
                    }
                    current = entry.parent_session_id.clone();
                } else if let Some(open_loc) = open_locations
                    .iter()
                    .find(|location| location.session_id.as_ref() == Some(&session_id))
                {
                    if open_loc.thread_id == Some(target_meta.thread_id) {
                        creates_cycle = true;
                        break;
                    }
                    current = open_loc
                        .thread_id
                        .and_then(|tid| store_ref.entry(tid))
                        .and_then(|entry| entry.parent_session_id.clone());
                } else {
                    break;
                }
            }
        }
        if creates_cycle {
            return Task::ready(Ok(ReparentThreadToolOutput::Error {
                error: format!(
                    "Cannot reparent thread {} under itself or one of its descendants",
                    target_meta.copyable_id()
                ),
            }));
        }
    }

    let result = store.update(cx, |store, cx| {
        store.reparent_thread(target_meta.thread_id, new_parent_session_id.clone(), cx)
    });

    match result {
        Ok(()) => {
            let thread_id_str = target_meta.thread_id.to_key_string();
            let title = target_meta.display_title().to_string();
            Task::ready(Ok(ReparentThreadToolOutput::Reparented {
                thread_id: thread_id_str.clone(),
                session_id: target_meta.session_id.map(|sid| sid.0.to_string()),
                previous_parent_session_id: previous_parent_session_id.map(|sid| sid.0.to_string()),
                parent_session_id: new_parent_session_id.map(|sid| sid.0.to_string()),
                link: format_thread_link(&thread_id_str, &title),
            }))
        }
        Err(error) => Task::ready(Ok(ReparentThreadToolOutput::Error {
            error: error.to_string(),
        })),
    }
}

pub(crate) fn manage_thread_queue(
    _caller_session_id: Option<acp_v2::SessionId>,
    input: ManageThreadQueueToolInput,
    cx: &mut App,
) -> Task<Result<ManageThreadQueueToolOutput>> {
    cx.spawn(async move |cx| {
        let target_identifier = input.target_thread_id.trim().to_string();
        if target_identifier.is_empty() {
            return Ok(ManageThreadQueueToolOutput::Error {
                error: "target_thread_id must not be empty".to_string(),
            });
        }

        let target = cx.update(|cx| {
            let (_windows, _targets, open_records) = snapshot_open_state(cx);
            open_records
                .into_iter()
                .find(|record| record.matches_identifier(&target_identifier))
        });

        let Some(target) = target else {
            return Ok(ManageThreadQueueToolOutput::Error {
                error: format!(
                    "Target thread '{target_identifier}' is not currently open in any Zed window (only open threads have live message queues)."
                ),
            });
        };

        let target_thread_id_str = target.canonical_id();
        let Some(thread_view) = target.target_thread_view else {
            return Ok(ManageThreadQueueToolOutput::Error {
                error: format!(
                    "Target thread '{target_thread_id_str}' is not connected yet and has no active queue."
                ),
            });
        };

        let action = input.action;
        let outcome = target.window_handle.update(cx, |_, window, cx| {
            thread_view.update(cx, |tv, cx| -> Result<(Option<usize>, Vec<agent::QueuedThreadMessageSummary>)> {
                let affected_entry_id = tv.manage_queued_message(
                    action,
                    input.entry_id,
                    input.steer,
                    input.text,
                    window,
                    cx,
                )?;
                let summaries = tv.queued_message_summaries(cx);
                Ok((affected_entry_id, summaries))
            })
        })?;

        let (affected_entry_id, queued_messages) = match outcome {
            Ok(result) => result,
            Err(error) => {
                return Ok(ManageThreadQueueToolOutput::Error {
                    error: error.to_string(),
                });
            }
        };

        let queued_count = queued_messages.len();
        Ok(ManageThreadQueueToolOutput::Ok {
            target_thread_id: target_thread_id_str.clone(),
            target_session_id: target.session_id.map(|sid| sid.0.to_string()),
            target_title: target.title.clone(),
            action,
            affected_entry_id,
            queued_count,
            queued_messages,
            link: format_thread_link(&target_thread_id_str, &target.title),
        })
    })
}

fn attach_initial_turn_reply_watcher(
    conversation_view: &Entity<ConversationView>,
    target_hop: u8,
    reply_to: CrossThreadReplyTarget,
    cx: &mut App,
) {
    if let Some(root_thread) = conversation_view.read(cx).root_thread(cx) {
        root_thread.update(cx, |thread, _| {
            thread.set_cross_thread_hop(target_hop);
        });
        let finished_text = {
            let thread = root_thread.read(cx);
            if thread.status() == ThreadStatus::Idle {
                let text = thread.assistant_text_since(0, cx);
                (!text.trim().is_empty())
                    .then(|| truncate_chars(&text, MAX_CROSS_THREAD_REPLY_CHARS))
            } else {
                None
            }
        };
        if let Some(reply_body) = finished_text {
            let reply_hop = reply_to.reply_hop_for(target_hop);
            let envelope = format_cross_thread_reply_envelope(&reply_to, &reply_body, reply_hop);
            cx.spawn(async move |cx| {
                cx.update(|cx| {
                    deliver_reply_to_sender(&reply_to, envelope, reply_body, reply_hop, cx)
                        .log_err();
                });
            })
            .detach();
        } else {
            let _watcher = watch_for_cross_thread_reply(&root_thread, 0, target_hop, reply_to, cx);
        }
        return;
    }

    let (done_tx, done_rx) = futures::channel::oneshot::channel::<()>();
    let pending = Rc::new(RefCell::new(Some((reply_to, done_tx))));

    let pending_for_root = pending.clone();
    let root_subscription =
        cx.subscribe(conversation_view, move |view, _: &RootThreadUpdated, cx| {
            let Some(root_thread) = view.read(cx).root_thread(cx) else {
                return;
            };
            let Some((reply_to, done_tx)) = pending_for_root.borrow_mut().take() else {
                return;
            };
            root_thread.update(cx, |thread, _| {
                thread.set_cross_thread_hop(target_hop);
            });
            let _watcher = watch_for_cross_thread_reply(&root_thread, 0, target_hop, reply_to, cx);
            let _ = done_tx.send(());
        });

    let pending_for_error = pending;
    let state_subscription = cx.subscribe(conversation_view, move |view, _: &StateChange, cx| {
        let Some(error) = view.read(cx).load_error_message() else {
            return;
        };
        let Some((reply_to, done_tx)) = pending_for_error.borrow_mut().take() else {
            return;
        };
        let reply_body =
            format!("(Target thread failed to connect before producing a reply: {error})");
        let reply_hop = reply_to.reply_hop_for(target_hop);
        let envelope = format_cross_thread_reply_envelope(&reply_to, &reply_body, reply_hop);
        deliver_reply_to_sender(&reply_to, envelope, reply_body, reply_hop, cx).log_err();
        let _ = done_tx.send(());
    });

    cx.spawn(async move |_cx| {
        let _root_subscription = root_subscription;
        let _state_subscription = state_subscription;
        let _ = done_rx.await;
    })
    .detach();
}

pub(crate) fn watch_for_cross_thread_reply(
    target_thread: &Entity<AcpThread>,
    start_entry_index: usize,
    target_hop: u8,
    reply_to: CrossThreadReplyTarget,
    cx: &mut App,
) -> CrossThreadReplyWatcher {
    let (tx, rx) = futures::channel::oneshot::channel::<CrossThreadTurnOutcome>();
    let tx_slot = Rc::new(RefCell::new(Some(tx)));
    let tx_for_sub = tx_slot.clone();

    let subscription = cx.subscribe(target_thread, move |_thread, event, _cx| {
        let outcome = match event {
            AcpThreadEvent::Stopped { stop_reason, .. } => Some(CrossThreadTurnOutcome::Stopped {
                stop_reason: stop_reason.clone(),
            }),
            AcpThreadEvent::ConnectionLost => Some(CrossThreadTurnOutcome::ConnectionLost),
            AcpThreadEvent::Error => Some(CrossThreadTurnOutcome::Error(
                "Target thread reported an error during its turn.".to_string(),
            )),
            _ => None,
        };
        if let Some(outcome) = outcome
            && let Some(tx) = tx_for_sub.borrow_mut().take()
        {
            if tx.send(outcome).is_err() {
                log::debug!("cross-thread reply receiver dropped before event delivery");
            }
        }
    });

    let target_thread_weak = target_thread.downgrade();
    cx.spawn(async move |cx| {
        let _subscription = subscription;
        let Ok(outcome) = rx.await else {
            return;
        };
        drop(_subscription);

        let reply_body = target_thread_weak
            .read_with(cx, |thread, cx| {
                let text = thread.assistant_text_since(start_entry_index, cx);
                if !text.trim().is_empty() {
                    truncate_chars(&text, MAX_CROSS_THREAD_REPLY_CHARS)
                } else {
                    match outcome {
                        CrossThreadTurnOutcome::ConnectionLost => {
                            "(Target thread lost its agent connection before producing a reply.)"
                                .to_string()
                        }
                        CrossThreadTurnOutcome::Error(error) => {
                            format!("(Target thread failed before producing a reply: {error})")
                        }
                        CrossThreadTurnOutcome::Stopped {
                            stop_reason: Some(reason),
                        } => format!(
                            "(Target thread finished with stop_reason={reason:?} and no assistant text.)"
                        ),
                        CrossThreadTurnOutcome::Stopped { stop_reason: None } => {
                            "(Target thread finished its turn with no assistant text.)".to_string()
                        }
                    }
                }
            })
            .unwrap_or_else(|_| {
                "(Target thread closed before its reply could be read.)".to_string()
            });

        let reply_hop = reply_to.reply_hop_for(target_hop);
        let envelope = format_cross_thread_reply_envelope(&reply_to, &reply_body, reply_hop);
        cx.update(|cx| {
            deliver_reply_to_sender(&reply_to, envelope, reply_body, reply_hop, cx).log_err();
        });
    })
    .detach();

    CrossThreadReplyWatcher { tx: tx_slot }
}

fn deliver_reply_to_sender(
    reply_to: &CrossThreadReplyTarget,
    envelope: String,
    reply_body: String,
    reply_hop: u8,
    cx: &mut App,
) -> Result<()> {
    let (_targets, open_records) = snapshot_open_thread_locations(cx);
    let sender = reply_to
        .sender_session_id
        .as_ref()
        .and_then(|sid| {
            open_records
                .iter()
                .find(|record| record.matches_identifier(sid.0.as_ref()))
        })
        .or_else(|| {
            reply_to.sender_thread_id.and_then(|tid| {
                open_records
                    .iter()
                    .find(|record| record.thread_id == Some(tid))
            })
        })
        .or_else(|| {
            reply_to
                .sender_session_id
                .as_ref()
                .and_then(|sid| find_caller_location(&open_records, sid))
        });

    let sender_label = reply_to
        .sender_thread_id
        .map(|tid| tid.to_key_string())
        .or_else(|| {
            reply_to
                .sender_session_id
                .as_ref()
                .map(|sid| sid.0.to_string())
        })
        .unwrap_or_else(|| "unknown".to_string());

    let Some(sender) = sender else {
        log::info!(
            "Skipping cross-thread reply delivery: sender thread {sender_label} is no longer open"
        );
        return Ok(());
    };

    let Some(sender_thread_view) = sender.target_thread_view.clone() else {
        log::info!(
            "Skipping cross-thread reply delivery: sender thread {sender_label} is not connected"
        );
        return Ok(());
    };

    sender.window_handle.update(cx, |_, window, cx| {
        sender_thread_view.update(cx, |thread_view, cx| {
            thread_view.deliver_cross_thread_message(
                envelope,
                CrossThreadDeliveryMode::Queue,
                QueuedCrossThreadDelivery {
                    hop: reply_hop,
                    max_hops: DEFAULT_MAX_CROSS_THREAD_HOPS,
                    sender_thread_id: reply_to.target_thread_id.clone(),
                    sender_title: reply_to.target_title.clone(),
                    sender_agent_id: reply_to.target_agent_id.clone(),
                    sender_workspace: reply_to.target_workspace.clone(),
                    is_reply: true,
                    expect_reply: false,
                    body: reply_body.trim().to_string(),
                    reply_to: None,
                },
                window,
                cx,
            )
        })
    })??;
    Ok(())
}

pub(crate) fn lookup_thread_title(identifier: &str, cx: &App) -> Option<SharedString> {
    let trimmed = identifier.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(title) = find_metadata_by_identifier(trimmed, cx)
        .and_then(|metadata| metadata.title())
        .filter(|title| !title.trim().is_empty())
    {
        return Some(title);
    }

    // Fall back to open ConversationViews without calling Entity<ThreadView>::read(cx),
    // because lookup_thread_title is called from ThreadView::render and click/toggle handlers.
    let (_targets, open_locations) = snapshot_open_thread_locations(cx);
    if let Some(open_location) = open_locations
        .into_iter()
        .find(|record| record.matches_identifier(trimmed))
    {
        if !open_location.title.trim().is_empty() {
            return Some(SharedString::from(open_location.title));
        }
    }

    None
}

fn activate_and_load_in_window(
    target_window_handle: WindowHandle<MultiWorkspace>,
    target_workspace: Entity<Workspace>,
    target_panel: Entity<AgentPanel>,
    load_action: impl FnOnce(&mut AgentPanel, &mut Window, &mut gpui::Context<AgentPanel>) + 'static,
    fallback_window: &mut Window,
    cx: &mut App,
) {
    let is_same_window =
        target_window_handle.window_id() == fallback_window.window_handle().window_id();
    // Defer activation and thread loading so any caller currently holding an
    // entity lease (e.g. a ThreadView click listener or MultiWorkspace update)
    // releases it before AgentPanel switches or focuses views.
    fallback_window.defer(cx, move |fallback_window, cx| {
        if is_same_window {
            if let Some(multi_workspace) = fallback_window.root::<MultiWorkspace>().flatten() {
                let needs_activate = multi_workspace.read(cx).workspace().entity_id()
                    != target_workspace.entity_id();
                if needs_activate {
                    multi_workspace.update(cx, |mw, cx| {
                        mw.activate(target_workspace.clone(), None, fallback_window, cx);
                    });
                }
            }
            target_workspace.update(cx, |workspace, cx| {
                workspace.focus_panel::<AgentPanel>(fallback_window, cx);
            });
            target_panel.update(cx, |panel, cx| {
                load_action(panel, fallback_window, cx);
            });
        } else {
            target_window_handle
                .update(cx, |multi_workspace, window, cx| {
                    if multi_workspace.workspace().entity_id() != target_workspace.entity_id() {
                        multi_workspace.activate(target_workspace.clone(), None, window, cx);
                    }
                    window.activate_window();
                    target_workspace.update(cx, |workspace, cx| {
                        workspace.focus_panel::<AgentPanel>(window, cx);
                    });
                    target_panel.update(cx, |panel, cx| {
                        load_action(panel, window, cx);
                    });
                })
                .log_err();
        }
    });
}

/// Opens or jumps to any thread across all open Zed windows, workspaces, and agent
/// backends (Zed Native Agent and external ACP agents).
///
/// Resolution order:
/// 1. Already-open / retained live `ConversationView` in any window (activates that
///    window + workspace + focuses `AgentPanel` + switches to the thread).
/// 2. Persisted `ThreadMetadataStore` row by `ThreadId` or `SessionId` (picks the
///    best-matching open workspace and loads with `Agent::from(metadata.agent_id)`).
/// 3. Fallback to `AgentPanel::open_thread` in `fallback_workspace` (or active window).
pub(crate) fn open_thread_by_identifier(
    identifier: &str,
    title: Option<SharedString>,
    fallback_workspace: Option<Entity<Workspace>>,
    fallback_window: &mut Window,
    cx: &mut App,
) -> bool {
    let trimmed = identifier.trim();
    if trimmed.is_empty() {
        return false;
    }

    let (workspace_targets, open_records) = snapshot_open_thread_locations(cx);

    if let Some(open_record) = open_records
        .into_iter()
        .find(|record| record.matches_identifier(trimmed))
    {
        let agent = open_record.conversation_view.read(cx).agent_key().clone();
        let conversation_view = open_record.conversation_view.clone();
        let host_thread_id = open_record.host_thread_id;
        let hosted_child_session_id = open_record
            .is_hosted_child
            .then_some(open_record.session_id)
            .flatten();
        let load_thread_id = open_record.thread_id.unwrap_or(host_thread_id);
        activate_and_load_in_window(
            open_record.window_handle,
            open_record.workspace,
            open_record.panel,
            move |panel, window, cx| {
                if let Some(child_sid) = hosted_child_session_id {
                    panel.load_agent_thread(
                        agent,
                        host_thread_id,
                        None,
                        title,
                        true,
                        AgentThreadSource::AgentPanel,
                        window,
                        cx,
                    );
                    conversation_view.update(cx, |view, cx| {
                        view.navigate_to_thread(child_sid, window, cx);
                    });
                } else {
                    panel.load_agent_thread(
                        agent,
                        load_thread_id,
                        None,
                        title,
                        true,
                        AgentThreadSource::AgentPanel,
                        window,
                        cx,
                    );
                }
            },
            fallback_window,
            cx,
        );
        return true;
    }

    if let Some(metadata) = find_metadata_by_identifier(trimmed, cx) {
        let target = pick_best_workspace_target(
            &workspace_targets,
            Some(metadata.folder_paths()),
            fallback_workspace.as_ref(),
        );
        if let Some(target) = target {
            let agent = Agent::from(metadata.agent_id.clone());
            let thread_id = metadata.thread_id;
            let work_dirs = Some(metadata.folder_paths().clone());
            let resolved_title = metadata.title().or(title);
            activate_and_load_in_window(
                target.window_handle,
                target.workspace.clone(),
                target.panel.clone(),
                move |panel, window, cx| {
                    panel.load_agent_thread(
                        agent,
                        thread_id,
                        work_dirs,
                        resolved_title,
                        true,
                        AgentThreadSource::AgentPanel,
                        window,
                        cx,
                    );
                },
                fallback_window,
                cx,
            );
            return true;
        }
    }

    if let Some(workspace) = fallback_workspace
        && let Some(panel) = workspace.read(cx).panel::<AgentPanel>(cx)
    {
        let session_id = acp_v2::SessionId::new(trimmed);
        fallback_window.defer(cx, move |window, cx| {
            workspace.update(cx, |workspace, cx| {
                workspace.focus_panel::<AgentPanel>(window, cx);
            });
            panel.update(cx, |panel, cx| {
                panel.open_thread(session_id, None, title, window, cx);
            });
        });
        return true;
    }

    if let Some(target) = pick_best_workspace_target(&workspace_targets, None, None) {
        let session_id = acp_v2::SessionId::new(trimmed);
        activate_and_load_in_window(
            target.window_handle,
            target.workspace.clone(),
            target.panel.clone(),
            move |panel, window, cx| {
                panel.open_thread(session_id, None, title, window, cx);
            },
            fallback_window,
            cx,
        );
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use acp_thread::StubAgentConnection;
    use agent::ThreadQueueAction;
    use agent_client_protocol::v1::schema as acp_v1;
    use fs::FakeFs;
    use gpui::{AppContext as _, TestAppContext, VisualTestContext};
    use project::Project;
    use util::path;

    use crate::test_support::{init_test, open_thread_with_connection};

    #[test]
    fn test_parse_and_format_thread_links() {
        let formatted = format_thread_link("1234-abcd", "Deploy Fix");
        assert!(formatted.starts_with("zed:///agent/thread/1234-abcd?name="));

        assert_eq!(
            parse_thread_link_url(&formatted),
            Some(("1234-abcd".to_string(), Some("Deploy Fix".to_string())))
        );
        assert_eq!(
            parse_thread_link_url("zed:///agent/thread/1234-abcd"),
            Some(("1234-abcd".to_string(), None))
        );
        assert_eq!(
            parse_thread_link_url("conversation://6a85cf5a-98a8-4527-b22a-6f33e2b26394"),
            Some(("6a85cf5a-98a8-4527-b22a-6f33e2b26394".to_string(), None))
        );
        assert_eq!(
            parse_thread_link_url("conversation:///6a85cf5a-98a8-4527-b22a-6f33e2b26394"),
            Some(("6a85cf5a-98a8-4527-b22a-6f33e2b26394".to_string(), None))
        );
        assert_eq!(
            parse_thread_link_url("https://example.com/agent/thread/1"),
            None
        );
        assert_eq!(parse_thread_link_url("file:///tmp/foo.rs"), None);
    }

    #[gpui::test]
    async fn test_list_open_threads_and_cross_thread_messaging_with_reply_and_hop_limit(
        cx: &mut TestAppContext,
    ) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });

        let fs_a = FakeFs::new(cx.executor());
        fs_a.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project_a = Project::test(fs_a, [path!("/alpha").as_ref()], cx).await;

        let fs_b = FakeFs::new(cx.executor());
        fs_b.insert_tree(path!("/beta"), serde_json::json!({ "b.rs": "" }))
            .await;
        let project_b = Project::test(fs_b, [path!("/beta").as_ref()], cx).await;

        let window_a =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_a.clone(), window, cx));
        let workspace_a = window_a
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_a = VisualTestContext::from_window(window_a.into(), cx);
        let conn_a = StubAgentConnection::new();
        let panel_a = workspace_a.update_in(&mut cx_a, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_a, conn_a.clone(), &mut cx_a);

        let window_b =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_b.clone(), window, cx));
        let workspace_b = window_b
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_b = VisualTestContext::from_window(window_b.into(), cx);
        let conn_b = StubAgentConnection::new();
        let panel_b = workspace_b.update_in(&mut cx_b, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_b, conn_b.clone(), &mut cx_b);

        let (thread_a_id, session_a, acp_thread_a) = panel_a.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let acp = cv.root_thread(cx).unwrap();
            let sid = acp.read(cx).session_id().clone();
            (cv.thread_id.to_key_string(), sid, acp)
        });
        let (thread_b_id, session_b, acp_thread_b) = panel_b.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let acp = cv.root_thread(cx).unwrap();
            let sid = acp.read(cx).session_id().clone();
            (cv.thread_id.to_key_string(), sid, acp)
        });

        // 1. Live radar lists both open threads across both windows.
        let list_out = cx
            .update(|cx| {
                list_open_threads(
                    Some(session_a.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match list_out {
            ListOpenThreadsToolOutput::Ok {
                current_thread_id,
                open_thread_count,
                windows,
                threads,
                ..
            } => {
                assert_eq!(current_thread_id.as_deref(), Some(thread_a_id.as_str()));
                assert_eq!(open_thread_count, 2);
                assert_eq!(windows.len(), 2);
                assert_eq!(threads.len(), 2);
                let summary_a = threads.iter().find(|t| t.thread_id == thread_a_id).unwrap();
                let summary_b = threads.iter().find(|t| t.thread_id == thread_b_id).unwrap();
                assert!(summary_a.is_self);
                assert!(!summary_b.is_self);
                assert!(summary_b.link.starts_with("zed:///agent/thread/"));
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // 2. Self-send is rejected.
        let self_send = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_a_id.clone(),
                        message: "ping myself".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(self_send, MessageThreadToolOutput::Error { .. }));

        // 3. Hop limit rejects automated loops beyond DEFAULT_MAX_CROSS_THREAD_HOPS.
        acp_thread_a.update(cx, |thread, _| {
            thread.set_cross_thread_hop(DEFAULT_MAX_CROSS_THREAD_HOPS);
        });
        let hop_blocked = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "one hop too many".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(hop_blocked, MessageThreadToolOutput::Error { .. }));
        acp_thread_a.update(cx, |thread, _| thread.set_cross_thread_hop(0));

        // 4. Direct delivery with `expect_reply: true` triggers automatic `<thread_reply>` back to A.
        conn_b.set_next_prompt_updates(vec![acp_v1::SessionUpdate::AgentMessageChunk(
            acp_v1::ContentChunk::new("Build is green on beta".into()),
        )]);
        let delivered = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "What is beta build status?".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: true,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match delivered {
            MessageThreadToolOutput::Delivered {
                delivery_status,
                hop,
                expect_reply,
                opened_from_closed,
                ..
            } => {
                assert_eq!(delivery_status, "sent_immediately");
                assert_eq!(hop, 1);
                assert!(expect_reply);
                assert!(!opened_from_closed);
            }
            MessageThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }
        cx.run_until_parked();

        acp_thread_b.read_with(cx, |thread, cx| {
            assert_eq!(thread.cross_thread_hop(), 1);
            let md = thread.to_markdown(cx);
            assert!(md.contains("<thread_message "));
            assert!(md.contains("What is beta build status?"));
        });
        acp_thread_a.read_with(cx, |thread, cx| {
            assert_eq!(thread.cross_thread_hop(), 2);
            let md = thread.to_markdown(cx);
            assert!(md.contains("<thread_reply "));
            assert!(md.contains("Build is green on beta"));
        });
        conn_a.end_turn(session_a.clone(), acp_v1::StopReason::EndTurn);
        cx.run_until_parked();

        // 5. While B is actively generating, Queue mode appends to B's message queue and shows in radar.
        acp_thread_a.update(cx, |thread, _| thread.set_cross_thread_hop(0));
        let finish_first_turn = conn_b.defer_next_prompt_response();
        let first_delivery = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "Start long task".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(
            first_delivery,
            MessageThreadToolOutput::Delivered {
                ref delivery_status,
                ..
            } if delivery_status == "sent_immediately"
        ));
        cx.run_until_parked();

        let queued_delivery = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "Queued follow-up".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(
            queued_delivery,
            MessageThreadToolOutput::Delivered {
                ref delivery_status,
                ..
            } if delivery_status == "queued"
        ));

        let active_only = cx
            .update(|cx| {
                list_open_threads(
                    Some(session_a.clone()),
                    ListOpenThreadsToolInput {
                        only_active_or_attention: true,
                        ..Default::default()
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match active_only {
            ListOpenThreadsToolOutput::Ok { threads, .. } => {
                let summary_b = threads.iter().find(|t| t.thread_id == thread_b_id).unwrap();
                assert_eq!(summary_b.status, "generating");
                assert_eq!(summary_b.queued_messages, 1);
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        finish_first_turn
            .send(Ok(acp_v1::PromptResponse::new(acp_v1::StopReason::EndTurn)))
            .unwrap();
        cx.run_until_parked();
        acp_thread_b.read_with(cx, |thread, cx| {
            assert!(thread.to_markdown(cx).contains("Queued follow-up"));
        });
        conn_b.end_turn(session_b.clone(), acp_v1::StopReason::EndTurn);
        cx.run_until_parked();

        // 6. Cross-window smart link jump from window A resolves thread B cleanly.
        let jumped = window_a
            .update(cx, |_, window, cx| {
                open_thread_by_identifier(&thread_b_id, None, Some(workspace_a.clone()), window, cx)
            })
            .unwrap();
        assert!(jumped);
    }

    #[gpui::test]
    async fn test_create_thread_across_windows_background_activate_and_errors(
        cx: &mut TestAppContext,
    ) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });

        let fs_a = FakeFs::new(cx.executor());
        fs_a.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project_a = Project::test(fs_a, [path!("/alpha").as_ref()], cx).await;

        let fs_b = FakeFs::new(cx.executor());
        fs_b.insert_tree(path!("/beta"), serde_json::json!({ "b.rs": "" }))
            .await;
        let project_b = Project::test(fs_b, [path!("/beta").as_ref()], cx).await;

        let window_a =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_a.clone(), window, cx));
        let workspace_a = window_a
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_a = VisualTestContext::from_window(window_a.into(), cx);
        let conn_a = StubAgentConnection::new();
        let panel_a = workspace_a.update_in(&mut cx_a, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_a, conn_a.clone(), &mut cx_a);

        let window_b =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_b.clone(), window, cx));
        let workspace_b = window_b
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_b = VisualTestContext::from_window(window_b.into(), cx);
        let conn_b = StubAgentConnection::new();
        let panel_b = workspace_b.update_in(&mut cx_b, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_b, conn_b.clone(), &mut cx_b);

        let (thread_a_id, session_a) = panel_a.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let sid = cv.root_thread(cx).unwrap().read(cx).session_id().clone();
            (cv.thread_id, sid)
        });
        let thread_b_id = panel_b.read_with(cx, |panel, cx| {
            panel.active_conversation_view().unwrap().read(cx).thread_id
        });

        // 1. Available agents always includes native Zed agent.
        let available = cx.update(|cx| list_available_agents(cx));
        assert!(
            available
                .agents
                .iter()
                .any(|agent| agent.id == agent::ZED_AGENT_ID.as_ref() && agent.is_native),
            "expected native zed agent in available agents: {:?}",
            available.agents
        );

        // 2. Empty prompt, unknown agent, and unknown workspace_query fail with clear errors.
        let empty_prompt = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Empty".into(),
                        prompt: "   ".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await;
        assert!(empty_prompt.is_err());

        let unknown_agent = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Bad Agent".into(),
                        prompt: "Run checks".to_string(),
                        agent_id: Some("nonexistent-agent".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await;
        let unknown_agent_err = unknown_agent.unwrap_err().to_string();
        assert!(
            unknown_agent_err.contains("Unknown agent id")
                && unknown_agent_err.contains(agent::ZED_AGENT_ID.as_ref()),
            "unexpected error: {unknown_agent_err}"
        );

        let unknown_workspace = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Bad Workspace".into(),
                        prompt: "Run checks".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: Some("gamma".to_string()),
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await;
        let unknown_ws_err = unknown_workspace.unwrap_err().to_string();
        assert!(
            unknown_ws_err.contains("No open Zed workspace matched")
                && unknown_ws_err.contains("alpha")
                && unknown_ws_err.contains("beta"),
            "unexpected error: {unknown_ws_err}"
        );

        // 3. Background creation in caller's workspace does not steal active focus and shows up in radar.
        let bg_created = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Alpha Audit".into(),
                        prompt: "Audit alpha crate".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();

        assert_eq!(bg_created.title.as_ref(), "Alpha Audit");
        assert_eq!(bg_created.agent_id, agent::ZED_AGENT_ID.as_ref());
        assert_eq!(bg_created.agent_label.as_deref(), Some("Zed Agent"));
        assert!(!bg_created.activated);
        assert!(bg_created.link.starts_with("zed:///agent/thread/"));
        assert!(
            bg_created
                .workspace_paths
                .iter()
                .any(|p| p.contains("alpha")),
            "expected alpha workspace path, got {:?}",
            bg_created.workspace_paths
        );
        panel_a.read_with(cx, |panel, cx| {
            assert_eq!(
                panel.active_thread_id(cx),
                Some(thread_a_id),
                "background create_thread must not steal active thread in panel A"
            );
        });

        let radar = cx
            .update(|cx| {
                list_open_threads(
                    Some(session_a.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match radar {
            ListOpenThreadsToolOutput::Ok { threads, .. } => {
                assert!(
                    threads.iter().any(|t| t.thread_id == bg_created.thread_id),
                    "new background thread should immediately appear in list_open_threads"
                );
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // 4. Targeting window B via `workspace_query: Some("beta")` with `activate: true` activates in panel B.
        let fg_created = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Beta Fix".into(),
                        prompt: "Fix beta build".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: Some("beta".to_string()),
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: true,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();

        assert_eq!(fg_created.title.as_ref(), "Beta Fix");
        assert!(fg_created.activated);
        assert!(
            fg_created
                .workspace_paths
                .iter()
                .any(|p| p.contains("beta")),
            "expected beta workspace path, got {:?}",
            fg_created.workspace_paths
        );
        panel_b.read_with(cx, |panel, cx| {
            let active_id = panel.active_thread_id(cx).unwrap();
            assert_ne!(active_id, thread_b_id);
            assert_eq!(active_id.to_key_string(), fg_created.thread_id);
        });
    }

    #[gpui::test]
    async fn test_rename_thread_updates_open_and_closed_threads(cx: &mut TestAppContext) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });
        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(path!("/alpha"), serde_json::json!({ "lib.rs": "" }))
            .await;

        let project = Project::test(fs.clone(), [path!("/alpha").as_ref()], cx).await;
        let window =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project.clone(), window, cx));
        let workspace = window
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut vcx = VisualTestContext::from_window(window.into(), cx);
        let conn = StubAgentConnection::new().with_supports_set_title(false);
        let panel = workspace.update_in(&mut vcx, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel, conn.clone(), &mut vcx);

        let (open_thread_id, open_session_id, open_thread_view) =
            panel.read_with(cx, |panel, cx| {
                let cv = panel.active_conversation_view().unwrap().read(cx);
                let tv = cv.root_thread_view().unwrap();
                let sid = tv.read(cx).thread.read(cx).session_id().clone();
                (cv.thread_id, sid, tv)
            });

        // Persist open thread metadata so set_title_override updates sidebar_threads.
        cx.update(|cx| {
            let store = ThreadMetadataStore::global(cx);
            store.update(cx, |store, cx| {
                store.save(
                    ThreadMetadata {
                        thread_id: open_thread_id,
                        session_id: Some(open_session_id.clone()),
                        parent_session_id: None,
                        agent_id: project::AgentId::new("stub-agent"),
                        title: Some("Raw first prompt".into()),
                        title_override: None,
                        updated_at: Utc::now(),
                        created_at: Some(Utc::now()),
                        interacted_at: None,
                        worktree_paths: Default::default(),
                        remote_connection: None,
                        archived: false,
                    },
                    cx,
                );
            });
        });
        cx.run_until_parked();

        // 1. Rename open thread by thread_id.
        let renamed_open = cx
            .update(|cx| {
                rename_thread(
                    None,
                    RenameThreadToolInput {
                        target_thread_id: open_thread_id.to_key_string(),
                        title: "  Clean  Live\nTitle  ".to_string(),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();

        match renamed_open {
            RenameThreadToolOutput::Renamed {
                thread_id,
                session_id,
                previous_title,
                title,
                is_open,
                link,
            } => {
                assert_eq!(thread_id, open_thread_id.to_key_string());
                assert_eq!(session_id.as_deref(), Some(open_session_id.0.as_ref()));
                assert_eq!(previous_title.as_deref(), Some("Raw first prompt"));
                assert_eq!(title, "Clean Live Title");
                assert!(is_open);
                assert!(link.starts_with("zed:///agent/thread/"));
            }
            RenameThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // Metadata store keeps title_override, title editor synced, and later SessionInfoUpdate does not clobber.
        cx.read(|cx| {
            let meta = ThreadMetadataStore::global(cx)
                .read(cx)
                .entry(open_thread_id)
                .cloned()
                .unwrap();
            assert_eq!(meta.title_override.as_deref(), Some("Clean Live Title"));
            assert_eq!(meta.title().as_deref(), Some("Clean Live Title"));
            assert_eq!(
                open_thread_view.read(cx).title_editor.read(cx).text(cx),
                "Clean Live Title"
            );
        });

        open_thread_view.update(cx, |tv, cx| {
            tv.thread.update(cx, |thread, cx| {
                thread.update_session_info(
                    acp_v2::SessionInfoUpdate::new().title("Auto generated overwrite attempt"),
                    cx,
                );
            });
        });
        cx.run_until_parked();

        cx.read(|cx| {
            let meta = ThreadMetadataStore::global(cx)
                .read(cx)
                .entry(open_thread_id)
                .cloned()
                .unwrap();
            assert_eq!(meta.title_override.as_deref(), Some("Clean Live Title"));
            assert_eq!(meta.title().as_deref(), Some("Clean Live Title"));
        });

        // 2. Rename a closed thread stored only in ThreadMetadataStore by ACP session_id.
        let closed_thread_id = ThreadId::new();
        let closed_session_id = acp_v2::SessionId::new("closed-acp-session-123");
        cx.update(|cx| {
            let store = ThreadMetadataStore::global(cx);
            store.update(cx, |store, cx| {
                store.save(
                    ThreadMetadata {
                        thread_id: closed_thread_id,
                        session_id: Some(closed_session_id.clone()),
                        parent_session_id: None,
                        agent_id: project::AgentId::new("stub-agent"),
                        title: Some("Old Closed Prompt".into()),
                        title_override: None,
                        updated_at: Utc::now(),
                        created_at: Some(Utc::now()),
                        interacted_at: None,
                        worktree_paths: Default::default(),
                        remote_connection: None,
                        archived: false,
                    },
                    cx,
                );
            });
        });
        cx.run_until_parked();

        let renamed_closed = cx
            .update(|cx| {
                rename_thread(
                    None,
                    RenameThreadToolInput {
                        target_thread_id: closed_session_id.0.to_string(),
                        title: "Renamed Closed Thread".to_string(),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();

        match renamed_closed {
            RenameThreadToolOutput::Renamed {
                thread_id,
                session_id,
                previous_title,
                title,
                is_open,
                ..
            } => {
                assert_eq!(thread_id, closed_thread_id.to_key_string());
                assert_eq!(session_id.as_deref(), Some("closed-acp-session-123"));
                assert_eq!(previous_title.as_deref(), Some("Old Closed Prompt"));
                assert_eq!(title, "Renamed Closed Thread");
                assert!(!is_open);
            }
            RenameThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        cx.read(|cx| {
            let meta = ThreadMetadataStore::global(cx)
                .read(cx)
                .entry(closed_thread_id)
                .cloned()
                .unwrap();
            assert_eq!(
                meta.title_override.as_deref(),
                Some("Renamed Closed Thread")
            );
        });

        // 3. Invalid inputs return clean errors.
        let missing = cx
            .update(|cx| {
                rename_thread(
                    None,
                    RenameThreadToolInput {
                        target_thread_id: "does-not-exist".to_string(),
                        title: "Nope".to_string(),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(missing, RenameThreadToolOutput::Error { .. }));
    }

    #[gpui::test]
    async fn test_cross_thread_steer_promotes_and_manage_thread_queue(cx: &mut TestAppContext) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });
        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        fs.insert_tree(path!("/beta"), serde_json::json!({ "b.rs": "" }))
            .await;

        let project_a = Project::test(fs.clone(), [path!("/alpha").as_ref()], cx).await;
        let project_b = Project::test(fs.clone(), [path!("/beta").as_ref()], cx).await;

        let window_a =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_a.clone(), window, cx));
        let workspace_a = window_a
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_a = VisualTestContext::from_window(window_a.into(), cx);
        let conn_a = StubAgentConnection::new();
        let panel_a = workspace_a.update_in(&mut cx_a, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_a, conn_a.clone(), &mut cx_a);

        let window_b =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_b.clone(), window, cx));
        let workspace_b = window_b
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_b = VisualTestContext::from_window(window_b.into(), cx);
        let conn_b = StubAgentConnection::new().with_steer_at_boundary(true);
        let panel_b = workspace_b.update_in(&mut cx_b, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_b, conn_b.clone(), &mut cx_b);

        let session_a = panel_a.read_with(cx, |panel, cx| {
            panel
                .active_conversation_view()
                .unwrap()
                .read(cx)
                .root_thread(cx)
                .unwrap()
                .read(cx)
                .session_id()
                .clone()
        });
        let (thread_b_id, session_b) = panel_b.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let sid = cv.root_thread(cx).unwrap().read(cx).session_id().clone();
            (cv.thread_id.to_key_string(), sid)
        });

        // Start a long-running generation on B.
        let finish_turn = conn_b.defer_next_prompt_response();
        let initial = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "Initial long turn".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(
            initial,
            MessageThreadToolOutput::Delivered {
                ref delivery_status,
                ..
            } if delivery_status == "sent_immediately"
        ));
        cx.run_until_parked();
        let _ = conn_b.take_steer_at_boundary_calls();

        // Queue a normal (non-steer) message first.
        let queued = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "Non-steer follow-up".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        let queued_entry_id = match queued {
            MessageThreadToolOutput::Delivered {
                delivery_status,
                queue_entry_id,
                ..
            } => {
                assert_eq!(delivery_status, "queued");
                queue_entry_id.expect("queued entry should return queue_entry_id")
            }
            MessageThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        };
        assert!(conn_b.take_steer_at_boundary_calls().is_empty());

        // Now send a cross-thread Steer message behind the queued non-steer entry.
        // It MUST promote ahead of the non-steer entry AND invoke set_end_turn_at_next_boundary(true).
        let steered = cx
            .update(|cx| {
                message_thread(
                    Some(session_a.clone()),
                    MessageThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        message: "Urgent steer".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Steer,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        let steered_entry_id = match steered {
            MessageThreadToolOutput::Delivered {
                delivery_status,
                queue_entry_id,
                ..
            } => {
                assert_eq!(delivery_status, "steered");
                queue_entry_id.expect("steered entry should return queue_entry_id")
            }
            MessageThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        };

        let steer_calls = conn_b.take_steer_at_boundary_calls();
        assert_eq!(
            steer_calls,
            vec![(session_b.clone(), true)],
            "Steer behind non-steer queued message must trigger set_end_turn_at_next_boundary(true)"
        );

        // List queue and confirm steered entry is index 0 ahead of non-steer entry.
        let listed = cx
            .update(|cx| {
                manage_thread_queue(
                    Some(session_a.clone()),
                    ManageThreadQueueToolInput {
                        target_thread_id: thread_b_id.clone(),
                        action: ThreadQueueAction::List,
                        entry_id: None,
                        steer: None,
                        text: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match listed {
            ManageThreadQueueToolOutput::Ok {
                queued_count,
                queued_messages,
                ..
            } => {
                assert_eq!(queued_count, 2);
                assert_eq!(queued_messages[0].entry_id, steered_entry_id);
                assert!(queued_messages[0].steer);
                assert_eq!(queued_messages[0].preview, "Urgent steer");
                assert_eq!(queued_messages[1].entry_id, queued_entry_id);
                assert!(!queued_messages[1].steer);
                assert_eq!(queued_messages[1].preview, "Non-steer follow-up");
            }
            ManageThreadQueueToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // Replace text on the queued non-steer message.
        let replaced = cx
            .update(|cx| {
                manage_thread_queue(
                    Some(session_a.clone()),
                    ManageThreadQueueToolInput {
                        target_thread_id: thread_b_id.clone(),
                        action: ThreadQueueAction::ReplaceText,
                        entry_id: Some(queued_entry_id),
                        steer: None,
                        text: Some("Updated follow-up body".to_string()),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match replaced {
            ManageThreadQueueToolOutput::Ok {
                queued_messages, ..
            } => {
                assert_eq!(queued_messages[1].preview, "Updated follow-up body");
            }
            ManageThreadQueueToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // Remove the steered entry -> boundary flag must clear back to false!
        let removed = cx
            .update(|cx| {
                manage_thread_queue(
                    Some(session_a.clone()),
                    ManageThreadQueueToolInput {
                        target_thread_id: thread_b_id.clone(),
                        action: ThreadQueueAction::Remove,
                        entry_id: Some(steered_entry_id),
                        steer: None,
                        text: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match removed {
            ManageThreadQueueToolOutput::Ok {
                queued_count,
                queued_messages,
                ..
            } => {
                assert_eq!(queued_count, 1);
                assert_eq!(queued_messages[0].entry_id, queued_entry_id);
            }
            ManageThreadQueueToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }
        assert_eq!(
            conn_b.take_steer_at_boundary_calls(),
            vec![(session_b.clone(), false)]
        );

        // SetSteer(true) on remaining entry re-enables boundary steer.
        let promoted = cx
            .update(|cx| {
                manage_thread_queue(
                    Some(session_a.clone()),
                    ManageThreadQueueToolInput {
                        target_thread_id: thread_b_id.clone(),
                        action: ThreadQueueAction::SetSteer,
                        entry_id: Some(queued_entry_id),
                        steer: Some(true),
                        text: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(promoted, ManageThreadQueueToolOutput::Ok { .. }));
        assert_eq!(
            conn_b.take_steer_at_boundary_calls(),
            vec![(session_b.clone(), true)]
        );

        // Clear queue removes everything and clears boundary steer.
        let cleared = cx
            .update(|cx| {
                manage_thread_queue(
                    Some(session_a.clone()),
                    ManageThreadQueueToolInput {
                        target_thread_id: thread_b_id.clone(),
                        action: ThreadQueueAction::Clear,
                        entry_id: None,
                        steer: None,
                        text: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match cleared {
            ManageThreadQueueToolOutput::Ok { queued_count, .. } => assert_eq!(queued_count, 0),
            ManageThreadQueueToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }
        assert_eq!(
            conn_b.take_steer_at_boundary_calls(),
            vec![(session_b, false)]
        );

        finish_turn
            .send(Ok(acp_v1::PromptResponse::new(acp_v1::StopReason::EndTurn)))
            .ok();
        cx.run_until_parked();
    }

    #[gpui::test]
    async fn test_message_thread_waits_for_streaming_history_load(cx: &mut TestAppContext) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });
        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        fs.insert_tree(path!("/beta"), serde_json::json!({ "b.rs": "" }))
            .await;

        let project_a = Project::test(fs.clone(), [path!("/alpha").as_ref()], cx).await;
        let project_b = Project::test(fs.clone(), [path!("/beta").as_ref()], cx).await;

        let window_a =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_a.clone(), window, cx));
        let workspace_a = window_a
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_a = VisualTestContext::from_window(window_a.into(), cx);
        let conn_a = StubAgentConnection::new();
        let panel_a = workspace_a.update_in(&mut cx_a, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_a, conn_a.clone(), &mut cx_a);

        let window_b =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_b.clone(), window, cx));
        let workspace_b = window_b
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_b = VisualTestContext::from_window(window_b.into(), cx);
        let conn_b = StubAgentConnection::new();
        let panel_b = workspace_b.update_in(&mut cx_b, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_b, conn_b.clone(), &mut cx_b);

        let session_a = panel_a.read_with(cx, |panel, cx| {
            panel
                .active_conversation_view()
                .unwrap()
                .read(cx)
                .root_thread(cx)
                .unwrap()
                .read(cx)
                .session_id()
                .clone()
        });
        let (thread_b_id, acp_thread_b) = panel_b.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let thread = cv.root_thread(cx).unwrap();
            (cv.thread_id.to_key_string(), thread)
        });

        // Simulate streaming `session/load` replay in progress on thread B.
        acp_thread_b.update(cx, |thread, cx| {
            thread.set_loading_history(true, cx);
        });

        let delivery_task = cx.update(|cx| {
            message_thread(
                Some(session_a.clone()),
                MessageThreadToolInput {
                    target_thread_id: thread_b_id.clone(),
                    message: "Delivered after replay completes".to_string(),
                    delivery_mode: CrossThreadDeliveryMode::Queue,
                    expect_reply: false,
                    open_if_closed: false,
                },
                cx,
            )
        });
        cx.run_until_parked();

        // While replay is in flight, no prompt may have been sent yet.
        acp_thread_b.read_with(cx, |thread, cx| {
            assert!(
                !thread
                    .to_markdown(cx)
                    .contains("Delivered after replay completes"),
                "message must NOT be dispatched while is_loading_history() is true"
            );
        });

        // Finish history load and advance clock past poll interval.
        acp_thread_b.update(cx, |thread, cx| {
            thread.set_loading_history(false, cx);
        });
        cx.background_executor
            .advance_clock(OPEN_IF_CLOSED_POLL_INTERVAL + Duration::from_millis(10));
        cx.run_until_parked();

        let delivered = delivery_task.await.unwrap();
        assert!(matches!(
            delivered,
            MessageThreadToolOutput::Delivered {
                ref delivery_status,
                ..
            } if delivery_status == "sent_immediately"
        ));
        cx.run_until_parked();

        acp_thread_b.read_with(cx, |thread, cx| {
            let md = thread.to_markdown(cx);
            assert!(
                md.contains("Delivered after replay completes"),
                "expected delivered message in transcript after replay finished, got: {md}"
            );
        });
    }

    #[gpui::test]
    async fn test_lookup_and_open_thread_while_thread_view_is_leased_does_not_panic(
        cx: &mut TestAppContext,
    ) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });

        let fs_a = FakeFs::new(cx.executor());
        fs_a.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project_a = Project::test(fs_a, [path!("/alpha").as_ref()], cx).await;

        let fs_b = FakeFs::new(cx.executor());
        fs_b.insert_tree(path!("/beta"), serde_json::json!({ "b.rs": "" }))
            .await;
        let project_b = Project::test(fs_b, [path!("/beta").as_ref()], cx).await;

        let window_a =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_a.clone(), window, cx));
        let workspace_a = window_a
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_a = VisualTestContext::from_window(window_a.into(), cx);
        let conn_a = StubAgentConnection::new();
        let panel_a = workspace_a.update_in(&mut cx_a, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_a, conn_a.clone(), &mut cx_a);

        let window_b =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_b.clone(), window, cx));
        let workspace_b = window_b
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_b = VisualTestContext::from_window(window_b.into(), cx);
        let conn_b = StubAgentConnection::new();
        let panel_b = workspace_b.update_in(&mut cx_b, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_b, conn_b.clone(), &mut cx_b);

        let (thread_a_id, thread_view_a, acp_thread_a) = panel_a.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            (
                cv.thread_id.to_key_string(),
                cv.root_thread_view().unwrap(),
                cv.root_thread(cx).unwrap(),
            )
        });
        let (thread_b_id, acp_thread_b) = panel_b.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            (cv.thread_id.to_key_string(), cv.root_thread(cx).unwrap())
        });

        let set_title_a = acp_thread_a.update(cx, |thread, cx| {
            thread.set_title("Coordinator Thread".into(), cx)
        });
        let set_title_b = acp_thread_b.update(cx, |thread, cx| {
            thread.set_title("Peer Target Thread".into(), cx)
        });
        set_title_a.await.unwrap();
        set_title_b.await.unwrap();
        cx.run_until_parked();

        // Push an in-progress `message_thread` tool call targeting thread B without
        // `target_title` in its output, matching the exact render-time path that calls
        // `lookup_thread_title` from `ThreadView::render` / `collect_agent_messages`.
        acp_thread_a.update(cx, |thread, cx| {
            thread
                .handle_session_update(
                    acp_v1::SessionUpdate::ToolCall(
                        acp_v1::ToolCall::new("msg-in-flight", "message_thread")
                            .status(acp_v1::ToolCallStatus::InProgress)
                            .raw_input(serde_json::json!({
                                "target_thread_id": thread_b_id,
                                "message": "Check status",
                                "delivery_mode": "queue",
                            })),
                    ),
                    cx,
                )
                .unwrap();
        });
        cx_a.run_until_parked();

        // 1. Drawing thread_view_a with an in-progress `message_thread` tool call must not
        //    re-entrantly read `ThreadView`.
        cx_a.refresh().unwrap();
        cx_a.run_until_parked();

        // 2. Calling `lookup_thread_title` and `open_thread_by_identifier` while `thread_view_a`
        //    is mutably leased (matching `ThreadView::render`, `toggle_tool_call_entry`, and
        //    `cx.listener`) must succeed without panicking.
        let (looked_up_b, looked_up_a, jumped) =
            thread_view_a.update_in(&mut cx_a, |_view, window, cx| {
                let title_b = lookup_thread_title(&thread_b_id, cx);
                let title_a = lookup_thread_title(&thread_a_id, cx);
                let jumped = open_thread_by_identifier(
                    &thread_b_id,
                    None,
                    Some(workspace_a.clone()),
                    window,
                    cx,
                );
                (title_b, title_a, jumped)
            });
        cx.run_until_parked();

        assert_eq!(looked_up_b.as_deref(), Some("Peer Target Thread"));
        assert_eq!(looked_up_a.as_deref(), Some("Coordinator Thread"));
        assert!(jumped);
    }

    #[gpui::test]
    async fn test_create_thread_as_subagent_parenting_report_back_and_reparent(
        cx: &mut TestAppContext,
    ) {
        init_test(cx);
        let fake_provider = cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx)
        });
        let default_model = cx.update(|cx| {
            language_model::LanguageModelRegistry::global(cx)
                .read(cx)
                .default_model()
                .unwrap()
        });

        let fs_a = FakeFs::new(cx.executor());
        fs_a.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project_a = Project::test(fs_a, [path!("/alpha").as_ref()], cx).await;

        let fs_b = FakeFs::new(cx.executor());
        fs_b.insert_tree(path!("/beta"), serde_json::json!({ "b.rs": "" }))
            .await;
        let project_b = Project::test(fs_b, [path!("/beta").as_ref()], cx).await;

        let window_a =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_a.clone(), window, cx));
        let workspace_a = window_a
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_a = VisualTestContext::from_window(window_a.into(), cx);
        let conn_a = StubAgentConnection::new();
        let panel_a = workspace_a.update_in(&mut cx_a, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_a, conn_a.clone(), &mut cx_a);

        let window_b =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project_b.clone(), window, cx));
        let workspace_b = window_b
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut cx_b = VisualTestContext::from_window(window_b.into(), cx);
        let conn_b = StubAgentConnection::new();
        let panel_b = workspace_b.update_in(&mut cx_b, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel_b, conn_b.clone(), &mut cx_b);

        let (acp_thread_a, session_a) = panel_a.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let thread = cv.root_thread(cx).unwrap();
            let sid = thread.read(cx).session_id().clone();
            (thread, sid)
        });
        let (thread_b_id, session_b) = panel_b.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let sid = cv.root_thread(cx).unwrap().read(cx).session_id().clone();
            (cv.thread_id.to_key_string(), sid)
        });

        // 1. Spawn a cross-harness subagent from thread A using native Zed agent.
        let created = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Cross-Harness Worker".into(),
                        prompt: "Verify alpha crate build".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: true,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();

        assert_eq!(
            created.parent_session_id.as_deref(),
            Some(session_a.0.as_ref()),
            "as_subagent=true should parent the new thread under caller session"
        );
        assert!(
            created.report_back,
            "as_subagent=true should default report_back=true"
        );

        // Verify persisted metadata and live list_open_threads parent_session_id + rollup.
        let child_tid = ThreadId::parse_key_string(&created.thread_id).unwrap();
        cx.read(|cx| {
            let store = ThreadMetadataStore::global(cx);
            let meta = store
                .read(cx)
                .entry(child_tid)
                .expect("child metadata saved");
            assert_eq!(meta.parent_session_id.as_ref(), Some(&session_a));
        });

        let radar_while_running = cx
            .update(|cx| {
                list_open_threads(
                    Some(session_a.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match radar_while_running {
            ListOpenThreadsToolOutput::Ok { threads, .. } => {
                let child = threads
                    .iter()
                    .find(|t| t.thread_id == created.thread_id)
                    .expect("child thread should appear in list_open_threads");
                assert_eq!(
                    child.parent_session_id.as_deref(),
                    Some(session_a.0.as_ref())
                );
                let parent = threads
                    .iter()
                    .find(|t| t.session_id.as_deref() == Some(session_a.0.as_ref()))
                    .expect("parent thread should appear in list_open_threads");
                assert_eq!(
                    parent.running_subagents, 1,
                    "running cross-harness child should roll up into parent running_subagents"
                );
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // 2. Complete the native child's turn and verify automatic <thread_reply> reaches thread A.
        fake_provider.send_last_text(&default_model, "Cross-harness worker verdict: all green");
        fake_provider.end_last(&default_model);
        cx.run_until_parked();

        acp_thread_a.read_with(cx, |thread, cx| {
            assert_eq!(thread.cross_thread_hop(), 0);
            let md = thread.to_markdown(cx);
            assert!(
                md.contains("<thread_reply "),
                "expected <thread_reply> in parent thread A, got:\n{md}"
            );
            assert!(
                md.contains("Cross-harness worker verdict: all green"),
                "expected child assistant text in parent reply, got:\n{md}"
            );
        });
        conn_a.end_turn(session_a.clone(), acp_v1::StopReason::EndTurn);
        cx.run_until_parked();

        // 2b. Sequential sibling subagents (> DEFAULT_MAX_CROSS_THREAD_HOPS) all succeed without
        // exhausting the parent's hop budget, while recursive depth > DEFAULT_MAX_CROSS_THREAD_HOPS
        // is still rejected.
        for round in 2..=(DEFAULT_MAX_CROSS_THREAD_HOPS + 2) {
            let sibling = cx
                .update(|cx| {
                    create_thread(
                        Some(session_a.clone()),
                        None,
                        SiblingThreadRequest {
                            title: format!("Sequential Subagent Round {round}").into(),
                            prompt: format!("Run round {round}"),
                            agent_id: Some("zed".to_string()),
                            model: None,
                            effort: None,
                            workspace_query: None,
                            use_new_worktree: false,
                            worktree_name: None,
                            base_ref: None,
                            activate: false,
                            as_subagent: true,
                            parent_thread_id: None,
                            report_back: Some(true),
                        },
                        cx,
                    )
                })
                .await
                .unwrap_or_else(|error| panic!("sequential subagent round {round} failed: {error}"));
            assert!(sibling.report_back);
            cx.run_until_parked();
            fake_provider.send_last_text(&default_model, format!("Round {round} complete"));
            fake_provider.end_last(&default_model);
            cx.run_until_parked();
            acp_thread_a.read_with(cx, |thread, _| {
                assert_eq!(
                    thread.cross_thread_hop(),
                    0,
                    "direct subagent report-back should preserve parent hop depth"
                );
            });
            conn_a.end_turn(session_a.clone(), acp_v1::StopReason::EndTurn);
            cx.run_until_parked();
        }

        acp_thread_a.update(cx, |thread, _| {
            thread.set_cross_thread_hop(DEFAULT_MAX_CROSS_THREAD_HOPS);
        });
        let too_deep = cx
            .update(|cx| {
                create_thread(
                    Some(session_a.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Too Deep Nested Subagent".into(),
                        prompt: "Should fail depth limit".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: true,
                        parent_thread_id: None,
                        report_back: Some(true),
                    },
                    cx,
                )
            })
            .await;
        assert!(
            too_deep.is_err(),
            "recursive subagent nesting beyond DEFAULT_MAX_CROSS_THREAD_HOPS must still be rejected"
        );
        acp_thread_a.update(cx, |thread, _| {
            thread.set_cross_thread_hop(0);
        });

        // 3. Reparent the child thread from A to B.
        let moved = cx
            .update(|cx| {
                reparent_thread(
                    Some(session_a.clone()),
                    ReparentThreadToolInput {
                        target_thread_id: created.thread_id.clone(),
                        parent_thread_id: Some(thread_b_id.clone()),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match moved {
            ReparentThreadToolOutput::Reparented {
                previous_parent_session_id,
                parent_session_id,
                ..
            } => {
                assert_eq!(
                    previous_parent_session_id.as_deref(),
                    Some(session_a.0.as_ref())
                );
                assert_eq!(parent_session_id.as_deref(), Some(session_b.0.as_ref()));
            }
            ReparentThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // 4. Reject self-parenting and cycle (reparenting B under its own child).
        let self_parent = cx
            .update(|cx| {
                reparent_thread(
                    Some(session_a.clone()),
                    ReparentThreadToolInput {
                        target_thread_id: created.thread_id.clone(),
                        parent_thread_id: Some(created.thread_id.clone()),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(
            self_parent,
            ReparentThreadToolOutput::Error { .. }
        ));

        let cycle = cx
            .update(|cx| {
                reparent_thread(
                    Some(session_a.clone()),
                    ReparentThreadToolInput {
                        target_thread_id: thread_b_id.clone(),
                        parent_thread_id: Some(created.thread_id.clone()),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(cycle, ReparentThreadToolOutput::Error { .. }));

        // 5. Unparent the child into a top-level thread.
        let unparented = cx
            .update(|cx| {
                reparent_thread(
                    Some(session_a.clone()),
                    ReparentThreadToolInput {
                        target_thread_id: created.thread_id.clone(),
                        parent_thread_id: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        match unparented {
            ReparentThreadToolOutput::Reparented {
                previous_parent_session_id,
                parent_session_id,
                ..
            } => {
                assert_eq!(
                    previous_parent_session_id.as_deref(),
                    Some(session_b.0.as_ref())
                );
                assert_eq!(parent_session_id, None);
            }
            ReparentThreadToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }
        cx.read(|cx| {
            let store = ThreadMetadataStore::global(cx);
            assert_eq!(
                store.read(cx).entry(child_tid).unwrap().parent_session_id,
                None
            );
        });
    }

    #[gpui::test]
    async fn test_hosted_child_subagent_uniform_control_plane_addressing(cx: &mut TestAppContext) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });

        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project = Project::test(fs, [path!("/alpha").as_ref()], cx).await;

        let window =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project.clone(), window, cx));
        let workspace = window
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut vcx = VisualTestContext::from_window(window.into(), cx);
        let conn = StubAgentConnection::new();
        let panel = workspace.update_in(&mut vcx, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel, conn.clone(), &mut vcx);

        let (acp_thread_parent, parent_session_id) = panel.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let thread = cv.root_thread(cx).unwrap();
            let sid = thread.read(cx).session_id().clone();
            (thread, sid)
        });

        let child_session_id = acp_v2::SessionId::new("hosted-subagent-1");
        let child_thread = cx.update(|cx| {
            let action_log = cx.new(|_| action_log::ActionLog::new(project.clone()));
            let thread = cx.new(|cx| {
                AcpThread::new(
                    Some(parent_session_id.clone()),
                    Some("Hosted Inspector".into()),
                    None,
                    Rc::new(conn.clone()),
                    project.clone(),
                    action_log,
                    child_session_id.clone(),
                    watch::Receiver::constant(acp_v2::PromptCapabilities::new()),
                    cx,
                )
            });
            conn.track_session(&thread, cx);
            thread
        });
        acp_thread_parent.update(cx, |parent, cx| {
            parent.register_subagent(child_thread.clone(), cx);
        });
        cx.run_until_parked();

        // 1. Hosted child appears directly in list_open_threads with parent_session_id.
        let listed = cx
            .update(|cx| {
                list_open_threads(
                    Some(child_session_id.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match listed {
            ListOpenThreadsToolOutput::Ok {
                current_session_id,
                threads,
                ..
            } => {
                assert_eq!(
                    current_session_id.as_deref(),
                    Some(child_session_id.0.as_ref())
                );
                let child = threads
                    .iter()
                    .find(|t| t.session_id.as_deref() == Some(child_session_id.0.as_ref()))
                    .expect("hosted child should appear in list_open_threads");
                assert!(
                    child.is_self,
                    "hosted child calling radar should mark itself is_self"
                );
                assert_eq!(
                    child.parent_session_id.as_deref(),
                    Some(parent_session_id.0.as_ref())
                );
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // 2. Rename hosted child via rename_thread using its session_id.
        let renamed = cx
            .update(|cx| {
                rename_thread(
                    Some(parent_session_id.clone()),
                    RenameThreadToolInput {
                        target_thread_id: child_session_id.0.to_string(),
                        title: "Renamed Hosted Worker".to_string(),
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(
            renamed,
            RenameThreadToolOutput::Renamed { ref title, is_open: true, .. }
            if title == "Renamed Hosted Worker"
        ));

        // 3. Deliver a message directly to the hosted child via message_thread.
        let sent = cx
            .update(|cx| {
                message_thread(
                    Some(parent_session_id.clone()),
                    MessageThreadToolInput {
                        target_thread_id: child_session_id.0.to_string(),
                        message: "Focus on lock contention".to_string(),
                        delivery_mode: CrossThreadDeliveryMode::Queue,
                        expect_reply: false,
                        open_if_closed: false,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(sent, MessageThreadToolOutput::Delivered { .. }));
        cx.run_until_parked();
        child_thread.read_with(cx, |thread, cx| {
            let md = thread.to_markdown(cx);
            assert!(
                md.contains("Focus on lock contention"),
                "expected direct message inside hosted child thread, got:\n{md}"
            );
        });

        // 4. Unparent hosted child via reparent_thread and verify list_open_threads reflects it.
        let unparented = cx
            .update(|cx| {
                reparent_thread(
                    Some(parent_session_id.clone()),
                    ReparentThreadToolInput {
                        target_thread_id: child_session_id.0.to_string(),
                        parent_thread_id: None,
                    },
                    cx,
                )
            })
            .await
            .unwrap();
        assert!(matches!(
            unparented,
            ReparentThreadToolOutput::Reparented {
                parent_session_id: None,
                ..
            }
        ));
        let listed_after = cx
            .update(|cx| {
                list_open_threads(
                    Some(parent_session_id.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match listed_after {
            ListOpenThreadsToolOutput::Ok { threads, .. } => {
                let child = threads
                    .iter()
                    .find(|t| t.session_id.as_deref() == Some(child_session_id.0.as_ref()))
                    .expect("unparented hosted child should still appear in list_open_threads");
                assert_eq!(child.parent_session_id, None);
                assert_eq!(child.title, "Renamed Hosted Worker");
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }
    }

    #[gpui::test]
    async fn test_create_thread_model_override_error_discards_thread_and_valid_model_succeeds(
        cx: &mut TestAppContext,
    ) {
        init_test(cx);
        let valid_model = cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            let fake_provider = language_model::LanguageModelRegistry::test(cx);
            let test_model = fake_provider.model("fake");
            format!("{}/{}", test_model.provider_id().0, test_model.id().0)
        });

        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project = Project::test(fs, [path!("/alpha").as_ref()], cx).await;

        let window =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project.clone(), window, cx));
        let workspace = window
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut vcx = VisualTestContext::from_window(window.into(), cx);
        let conn = StubAgentConnection::new();
        let panel = workspace.update_in(&mut vcx, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel, conn.clone(), &mut vcx);

        let (initial_thread_id, caller_session_id) = panel.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let sid = cv.root_thread(cx).unwrap().read(cx).session_id().clone();
            (cv.thread_id, sid)
        });

        // 1. Invalid model fails loudly and discards the unactivated background thread.
        let invalid = cx
            .update(|cx| {
                create_thread(
                    Some(caller_session_id.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Bad Model".into(),
                        prompt: "Should not run".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: Some("nonexistent/bad-model".to_string()),
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await;
        let err = invalid.expect_err("invalid model must fail loudly").to_string();
        assert!(
            err.contains("nonexistent/bad-model"),
            "error should mention rejected model, got: {err}"
        );
        cx.run_until_parked();

        panel.read_with(cx, |panel, cx| {
            assert_eq!(panel.active_thread_id(cx), Some(initial_thread_id));
        });
        let listed = cx
            .update(|cx| {
                list_open_threads(
                    Some(caller_session_id.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match listed {
            ListOpenThreadsToolOutput::Ok { threads, .. } => {
                assert!(
                    !threads.iter().any(|t| t.title == "Bad Model"),
                    "failed background thread must be discarded, got: {threads:?}"
                );
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }

        // 2. Valid registered native model succeeds and reports the applied model ID.
        let created = cx
            .update(|cx| {
                create_thread(
                    Some(caller_session_id.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Good Model".into(),
                        prompt: "Run with valid model".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: Some(valid_model.clone()),
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: false,
                        parent_thread_id: None,
                        report_back: None,
                    },
                    cx,
                )
            })
            .await
            .expect("valid native model should succeed");
        assert_eq!(created.model.as_deref(), Some(valid_model.as_str()));
        assert!(created.session_id.is_some());
    }

    #[gpui::test]
    async fn test_list_open_threads_deduplicates_top_level_child_mounted_as_subagent(
        cx: &mut TestAppContext,
    ) {
        init_test(cx);
        cx.update(|cx| {
            agent::ThreadStore::init_global(cx);
            ThreadMetadataStore::init_global(cx);
            language_model::LanguageModelRegistry::test(cx);
        });

        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(path!("/alpha"), serde_json::json!({ "a.rs": "" }))
            .await;
        let project = Project::test(fs, [path!("/alpha").as_ref()], cx).await;

        let window =
            cx.add_window(|window, cx| MultiWorkspace::test_new(project.clone(), window, cx));
        let workspace = window
            .read_with(cx, |mw, _| mw.workspace().clone())
            .unwrap();
        let mut vcx = VisualTestContext::from_window(window.into(), cx);
        let parent_conn = StubAgentConnection::new();
        let panel = workspace.update_in(&mut vcx, |workspace, window, cx| {
            let panel = cx.new(|cx| AgentPanel::new(workspace, window, cx));
            workspace.add_panel(panel.clone(), window, cx);
            workspace.focus_panel::<AgentPanel>(window, cx);
            panel
        });
        open_thread_with_connection(&panel, parent_conn.clone(), &mut vcx);

        let (parent_thread, parent_session_id) = panel.read_with(cx, |panel, cx| {
            let cv = panel.active_conversation_view().unwrap().read(cx);
            let root = cv.root_thread(cx).unwrap();
            let sid = root.read(cx).session_id().clone();
            (root, sid)
        });

        // Create a background parented child thread via `create_thread(as_subagent=true)`.
        let created = cx
            .update(|cx| {
                create_thread(
                    Some(parent_session_id.clone()),
                    None,
                    SiblingThreadRequest {
                        title: "Mounted Child".into(),
                        prompt: "Inspect".to_string(),
                        agent_id: Some("zed".to_string()),
                        model: None,
                        effort: None,
                        workspace_query: None,
                        use_new_worktree: false,
                        worktree_name: None,
                        base_ref: None,
                        activate: false,
                        as_subagent: true,
                        parent_thread_id: None,
                        report_back: Some(true),
                    },
                    cx,
                )
            })
            .await
            .expect("child thread created");
        cx.run_until_parked();

        // Also register that exact live child `AcpThread` as a hosted subagent of the parent.
        let child_thread = panel.read_with(cx, |panel, cx| {
            panel
                .conversation_views()
                .into_iter()
                .find_map(|view| {
                    let cv = view.read(cx);
                    (cv.thread_id.to_key_string() == created.thread_id)
                        .then(|| cv.root_thread(cx))
                        .flatten()
                })
                .expect("child conversation view must exist")
        });
        let child_sid = child_thread.read_with(cx, |thread, _| thread.session_id().clone());
        parent_thread.update(cx, |parent, cx| {
            parent.register_subagent(child_thread.clone(), cx);
        });
        cx.run_until_parked();

        // `list_open_threads` must report the child session exactly once (no duplicate hosted-child copy).
        let listed = cx
            .update(|cx| {
                list_open_threads(
                    Some(parent_session_id.clone()),
                    ListOpenThreadsToolInput::default(),
                    cx,
                )
            })
            .await
            .unwrap();
        match listed {
            ListOpenThreadsToolOutput::Ok { threads, .. } => {
                let matching: Vec<_> = threads
                    .iter()
                    .filter(|t| t.session_id.as_deref() == Some(child_sid.0.as_ref()))
                    .collect();
                assert_eq!(
                    matching.len(),
                    1,
                    "child thread must appear exactly once even when mounted in parent subagents: {matching:?}"
                );
            }
            ListOpenThreadsToolOutput::Error { error } => panic!("unexpected error: {error}"),
        }
    }
}
