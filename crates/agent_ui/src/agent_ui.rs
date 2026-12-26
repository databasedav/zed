mod agent_configuration;
pub mod agent_connection_store;
mod agent_diff;
mod agent_panel;
mod agent_registry_ui;
mod completion_provider;
mod config_options;
mod context_server_configuration;
pub(crate) mod conversation_view;
mod diagnostics;
pub mod draft_prompt_store;
mod entry_view_state;
mod external_source_prompt;
mod mention_set;
mod message_editor;
mod mode_selector;
mod model_search;
mod model_selector;
mod model_selector_popover;
mod profile_selector;
mod system_notifications;
pub mod terminal_thread_metadata_store;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod thread_control_plane;
mod thread_import;
pub mod thread_metadata_store;
pub mod thread_worktree_archive;

pub mod threads_archive_view;
mod ui;
mod unicode_confusables;

use std::rc::Rc;
use std::sync::Arc;

use ::ui::{Color, Icon, IconName, IconSize};
use notifications::status_toast::StatusToast;
use agent_client_protocol::v2::schema as acp_v2;
use agent_settings::{AgentProfileId, AgentSettings};
use anyhow::Context as _;
use command_palette_hooks::CommandPaletteFilter;
use editor::{Editor, scroll::Autoscroll};
use feature_flags::FeatureFlagAppExt as _;
use fs::Fs;
use gpui::{
    Action, App, ClipboardItem, Context, Entity, ImageSource, ReadGlobal as _, Resource,
    SharedString, SharedUri, TaskExt, WeakEntity, Window, actions,
};
use language::{
    LanguageRegistry,
    language_settings::{AllLanguageSettings, EditPredictionProvider},
};
use language_model::{LanguageModelId, LanguageModelProviderId, LanguageModelRegistry};
use project::{AgentId, DisableAiSettings, Project, ProjectPath};
use prompt_store::{self, rules_to_skills_migration};
use rope::Point;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use settings::{LanguageModelSelection, Settings as _, SettingsStore, SidebarSide};
use std::any::TypeId;
use std::path::{Path, PathBuf};
use util::{
    paths::SanitizedPath,
    rel_path::{RelPath, RelPathBuf},
};
use workspace::Workspace;

use crate::agent_configuration::ManageProfilesModal;
pub use crate::agent_connection_store::{ActiveAcpConnection, AgentConnectionStore};
pub use crate::agent_panel::{
    AgentPanel, AgentPanelEvent, AgentPanelTerminalInfo, TerminalId, ThreadTitleRegenerationResult,
};
use crate::agent_registry_ui::AgentRegistryPage;
pub use crate::message_editor::MessageEditorEvent;
pub use crate::thread_metadata_store::{ThreadId, copyable_thread_id};
pub use agent_diff::{AgentDiffPane, AgentDiffToolbar};
pub use conversation_view::open_markdown_in_workspace;
pub use conversation_view::{ConversationView, StateChange};
pub use external_source_prompt::ExternalSourcePrompt;
pub(crate) use mode_selector::ModeSelector;
pub(crate) use model_selector::ModelSelector;
pub(crate) use model_selector_popover::ModelSelectorPopover;
pub use thread_import::{
    AcpThreadImportOnboarding, CrossChannelImportOnboarding, ThreadImportModal,
    channels_with_threads, import_threads_from_other_channels,
};
pub use zed_actions::agent::CycleFavoriteModels;
pub use zed_actions::{CreateWorktree, NewWorktreeBranchTarget, SwitchWorktree};

pub fn copy_thread_id_to_clipboard(
    thread_id: impl Into<String>,
    workspace: Option<WeakEntity<Workspace>>,
    cx: &mut App,
) {
    let thread_id = thread_id.into();
    cx.write_to_clipboard(ClipboardItem::new_string(thread_id.clone()));
    let Some(workspace) = workspace else {
        return;
    };
    cx.defer(move |cx| {
        if let Some(workspace) = workspace.upgrade() {
            workspace.update(cx, |workspace, cx| {
                struct ThreadIdCopiedToast;
                workspace.show_toast(
                    workspace::Toast::new(
                        workspace::notifications::NotificationId::unique::<ThreadIdCopiedToast>(),
                        format!("Copied thread ID: {thread_id}"),
                    )
                    .autohide(),
                    cx,
                );
            });
        }
    });
}

pub(crate) fn resolve_agent_image(
    dest_url: &str,
    worktree_roots: &[PathBuf],
) -> Option<ImageSource> {
    if dest_url.starts_with("http://") || dest_url.starts_with("https://") {
        return Some(ImageSource::Resource(Resource::Uri(SharedUri::from(
            dest_url.to_string(),
        ))));
    }

    let path = Path::new(dest_url);
    if path.is_absolute() && path.exists() {
        return Some(ImageSource::Resource(Resource::Path(Arc::from(path))));
    }

    for root in worktree_roots {
        let absolute_path = root.join(dest_url);
        if absolute_path.exists() {
            return Some(ImageSource::Resource(Resource::Path(Arc::from(
                absolute_path.as_path(),
            ))));
        }
    }

    None
}

pub(crate) fn project_path_for_file_link(
    project: &Project,
    path: &Path,
    cx: &App,
) -> Option<ProjectPath> {
    let path_style = project.path_style(cx);
    let validate_path = |project_path: ProjectPath, relative_path: &str| {
        if project.get_open_buffer(&project_path, cx).is_none()
            && !project.entry_for_path(&project_path, cx)?.is_file()
        {
            return None;
        }
        let worktree = project.worktree_for_id(project_path.worktree_id, cx)?;
        let worktree = worktree.read(cx);
        let mut prefix = RelPathBuf::new();
        for component in relative_path.split(path_style.separators_ch()) {
            match component {
                "" | "." => {}
                ".." => {
                    let entry = worktree.entry_for_path(&prefix)?;
                    if !entry.is_dir() || entry.canonical_path.is_some() || !prefix.pop() {
                        return None;
                    }
                }
                component => prefix.push_component(component).ok()?,
            }
        }
        Some(project_path)
    };
    let path = SanitizedPath::new(path).as_path();
    if path_style.is_absolute(path) {
        let project_path = project.project_path_for_absolute_path(path, cx)?;
        let worktree = project.worktree_for_id(project_path.worktree_id, cx)?;
        let root = worktree.read(cx).abs_path();
        let root_length = root
            .to_str()?
            .trim_end_matches(path_style.separators_ch())
            .len();
        let relative_path = path
            .to_str()?
            .get(root_length..)?
            .trim_start_matches(path_style.separators_ch());
        validate_path(project_path, relative_path)
    } else {
        project.visible_worktrees(cx).find_map(|worktree| {
            let worktree = worktree.read(cx);
            [
                path.strip_prefix(worktree.root_name().as_std_path()).ok(),
                Some(path),
            ]
            .into_iter()
            .flatten()
            .find_map(|relative_path| {
                let path = RelPath::new(relative_path, path_style).ok()?.into_arc();
                validate_path(
                    ProjectPath {
                        worktree_id: worktree.id(),
                        path,
                    },
                    relative_path.to_str()?,
                )
            })
        })
    }
}

/// Opens `abs_path` in the workspace, moving the cursor to `point` when one
/// is given. Paths outside every worktree are only opened when a file exists
/// there, so broken agent links don't create empty buffers.
pub(crate) fn open_abs_path_at_point(
    workspace: &mut Workspace,
    abs_path: PathBuf,
    point: Option<Point>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    let project_path = workspace.project().read_with(cx, |project, cx| {
        project_path_for_file_link(project, &abs_path, cx)
    });
    let project = workspace.project().downgrade();
    let workspace = cx.weak_entity();
    window
        .spawn(cx, async move |cx| {
            let task = if let Some(project_path) = project_path {
                workspace
                    .update_in(cx, |workspace, window, cx| {
                        workspace.open_path(project_path, None, true, window, cx)
                    })
                    .ok()
            } else {
                let path = abs_path
                    .to_str()
                    .context("file link path is not valid UTF-8")?;
                let Ok(task) =
                    project.update(cx, |project, cx| project.resolve_abs_file_link(path, cx))
                else {
                    return Ok(());
                };
                let Some(resolved_path) = task
                    .await
                    .with_context(|| format!("resolving agent file link {abs_path:?}"))?
                else {
                    log::warn!(
                        "Could not resolve agent file link to {abs_path:?}: no matching file"
                    );
                    let display_name = abs_path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| abs_path.display().to_string());
                    workspace
                        .update(cx, |workspace, cx| {
                            let toast = StatusToast::new(
                                format!("Could not open file `{display_name}`: file not found"),
                                cx,
                                |this, _cx| {
                                    this.icon(
                                        Icon::new(IconName::Warning)
                                            .size(IconSize::Small)
                                            .color(Color::Warning),
                                    )
                                },
                            );
                            workspace.toggle_status_toast(toast, cx);
                        })
                        .ok();
                    return Ok(());
                };
                workspace
                    .update_in(cx, |workspace, window, cx| {
                        workspace.open_resolved_path(resolved_path, window, cx)
                    })
                    .ok()
            };
            let Some(task) = task else {
                return Ok(());
            };
            let item = task.await?;
            let Some(point) = point else {
                return Ok(());
            };
            let Some(editor) = item.downcast::<Editor>() else {
                return Ok(());
            };
            editor
                .update_in(cx, |editor, window, cx| {
                    if let Some(buffer) = editor.buffer().read(cx).as_singleton() {
                        let point = buffer
                            .read(cx)
                            .snapshot()
                            .point_from_external_input(point.row, point.column);
                        editor.go_to_singleton_buffer_point(point, window, cx);
                        editor.request_autoscroll(Autoscroll::center(), cx);
                    }
                })
                .ok();
            anyhow::Ok(())
        })
        .detach_and_log_err(cx);
}

pub const DEFAULT_THREAD_TITLE: &str = "New Agent Thread";
const PARALLEL_AGENT_LAYOUT_BACKFILL_KEY: &str = "parallel_agent_layout_backfilled";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AgentThreadSource {
    AgentPanel,
    GitPanel,
    Sidebar,
}

impl AgentThreadSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AgentPanel => "agent_panel",
            Self::GitPanel => "git_panel",
            Self::Sidebar => "sidebar",
        }
    }
}

pub(crate) fn agent_sidebar_side(cx: &App) -> &'static str {
    match AgentSettings::get_global(cx).sidebar_side() {
        SidebarSide::Left => "left",
        SidebarSide::Right => "right",
    }
}

actions!(
    agent,
    [
        /// Toggles the menu to create new agent threads.
        ToggleNewThreadMenu,
        /// Toggles the options menu for agent settings and preferences.
        ToggleOptionsMenu,
        /// Toggles the profile or mode selector for switching between agent profiles.
        ToggleProfileSelector,
        /// Cycles through available session modes.
        CycleModeSelector,
        /// Expands the message editor to full size.
        ExpandMessageEditor,
        /// Toggles focus between the message editor and the transcript output.
        ToggleInputOutputFocus,
        /// Archives the currently selected thread.
        ArchiveSelectedThread,
        /// Removes the currently selected thread.
        RemoveSelectedThread,
        /// Renames the currently selected thread.
        RenameSelectedThread,
        /// Forks the currently selected thread.
        ForkSelectedThread,
        /// Starts a chat conversation with follow-up enabled.
        ChatWithFollow,
        /// Opens the active thread as a markdown file.
        OpenActiveThreadAsMarkdown,
        /// Opens the agent diff view to review changes.
        OpenAgentDiff,
        /// Copies the thread ID of the focused or selected thread to the clipboard.
        CopyThreadId,
        /// Copies the current thread to the clipboard as JSON for debugging.
        CopyThreadToClipboard,
        /// Loads a thread from the clipboard JSON for debugging.
        LoadThreadFromClipboard,
        /// Reruns the rules-to-skills migration.
        RerunRulesToSkillsMigration,
        /// Keeps the current suggestion or change.
        Keep,
        /// Rejects the current suggestion or change.
        Reject,
        /// Rejects all suggestions or changes.
        RejectAll,
        /// Undoes the most recent reject operation, restoring the rejected changes.
        UndoLastReject,
        /// Keeps all suggestions or changes.
        KeepAll,
        /// Allow this operation only this time.
        AllowOnce,
        /// Allow this operation and remember the choice.
        AllowAlways,
        /// Reject this operation only this time.
        RejectOnce,
        /// Follows the agent's suggestions.
        Follow,
        /// Resets the trial upsell notification.
        ResetTrialUpsell,
        /// Resets the trial end upsell notification.
        ResetTrialEndUpsell,
        /// Re-enables the fast mode warning for every provider and model.
        ResetFastModeWarnings,
        /// Opens the "Add Context" menu in the message editor.
        OpenAddContextMenu,
        /// Interrupts the current generation and sends the message immediately.
        SendImmediately,
        /// Stops the active agent generation in the current thread.
        StopGeneration,
        /// Sends the next queued message immediately.
        SendNextQueuedMessage,
        /// Removes the first message from the queue (the next one to be sent).
        RemoveFirstQueuedMessage,
        /// Edits the first message in the queue (the next one to be sent).
        EditFirstQueuedMessage,
        /// Toggles steering for the first queued message: when on, it interrupts
        /// the agent at its next step instead of waiting for it to finish.
        ToggleSteerFirstQueuedMessage,
        /// Clears all messages from the queue.
        ClearMessageQueue,
        /// Opens the permission granularity dropdown for the current tool call.
        OpenPermissionDropdown,
        /// Toggles thinking mode for models that support extended thinking.
        ToggleThinkingMode,
        /// Cycles through available thinking effort levels for the current model.
        CycleThinkingEffort,
        /// Toggles the thinking effort selector menu open or closed.
        ToggleThinkingEffortMenu,
        /// Toggles fast mode for models that support it.
        ToggleFastMode,
        /// Switches between Fast and Ultrafast when faster responses are enabled.
        CycleResponseSpeed,
        /// Resets a thread-only thread to your default profile, model, and model options.
        ResetThreadToDefaults,
        /// Saves a thread-only thread's profile, model, and model options as your defaults.
        SaveThreadAsDefaults,
        /// Scroll the output by one page up.
        ScrollOutputPageUp,
        /// Scroll the output by one page down.
        ScrollOutputPageDown,
        /// Scroll the output up by three lines.
        ScrollOutputLineUp,
        /// Scroll the output down by three lines.
        ScrollOutputLineDown,
        /// Scroll the output to the top.
        ScrollOutputToTop,
        /// Scroll the output to the bottom.
        ScrollOutputToBottom,
        /// Scroll the output to the previous user message.
        ScrollOutputToPreviousMessage,
        /// Scroll the output to the next user message.
        ScrollOutputToNextMessage,
        /// Selects the previous navigable entry in the agent transcript.
        SelectPreviousTranscriptEntry,
        /// Selects the next navigable entry in the agent transcript.
        SelectNextTranscriptEntry,
        /// Selects the previous user or assistant message in the agent transcript.
        SelectPreviousChatMessage,
        /// Selects the next user or assistant message in the agent transcript.
        SelectNextChatMessage,
        /// Toggles or activates the selected entry in the agent transcript.
        ToggleSelectedTranscriptEntry,
        /// Toggles in-thread search over the current agent thread's contents.
        ToggleSearch,
        /// Toggles display of timestamps on chat messages in the agent thread view.
        ToggleMessageTimestamps,
        /// Import agent threads from other Zed release channels (e.g. Preview, Nightly).
        ImportThreadsFromOtherChannels,
        /// Starts a new terminal thread.
        NewTerminalThread,
    ]
);

actions!(
    dev,
    [
        /// Shows metadata for the currently active thread.
        ShowThreadMetadata,
        /// Shows metadata for all threads in the sidebar.
        ShowAllSidebarThreadMetadata,
    ]
);

/// Action to authorize a tool call with a specific permission option.
/// This is used by the permission granularity dropdown to authorize tool calls.
#[derive(Clone, PartialEq, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct AuthorizeToolCall {
    /// The tool call ID to authorize.
    pub tool_call_id: String,
    #[serde(default)]
    #[schemars(with = "Option<String>")]
    pub request_id: Option<acp_thread::PermissionRequestId>,
    #[serde(default)]
    pub session_id: Option<String>,
    /// The permission option ID to use.
    pub option_id: String,
    /// The kind of permission option (serialized as string).
    pub option_kind: String,
}

/// Action to select a permission granularity option from the dropdown.
/// This updates the selected granularity without triggering authorization.
#[derive(Clone, PartialEq, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct SelectPermissionGranularity {
    /// The tool call ID for which to select the granularity.
    pub tool_call_id: String,
    #[serde(default)]
    #[schemars(with = "Option<String>")]
    pub request_id: Option<acp_thread::PermissionRequestId>,
    #[serde(default)]
    pub session_id: Option<String>,
    /// The index of the selected granularity option.
    pub index: usize,
}

/// Action to toggle a command pattern checkbox in the permission dropdown.
#[derive(Clone, PartialEq, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct ToggleCommandPattern {
    /// The tool call ID for which to toggle the pattern.
    pub tool_call_id: String,
    #[serde(default)]
    #[schemars(with = "Option<String>")]
    pub request_id: Option<acp_thread::PermissionRequestId>,
    #[serde(default)]
    pub session_id: Option<String>,
    /// The index of the command pattern to toggle.
    pub pattern_index: usize,
}

/// Creates a new conversation thread, optionally based on an existing thread.
#[derive(Default, Clone, PartialEq, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct NewThread;

/// Creates a new external agent conversation thread.
#[derive(Clone, PartialEq, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct NewExternalAgentThread {
    /// The agent id to use for the conversation.
    #[serde(deserialize_with = "deserialize_external_agent_id")]
    agent: AgentId,
}

fn deserialize_external_agent_id<'de, D>(deserializer: D) -> Result<AgentId, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AgentIdOrLegacyAgent {
        LegacyAgent(Agent),
        AgentId(AgentId),
    }

    match AgentIdOrLegacyAgent::deserialize(deserializer)? {
        AgentIdOrLegacyAgent::AgentId(agent_id) => Ok(agent_id),
        AgentIdOrLegacyAgent::LegacyAgent(Agent::Custom { id }) => Ok(id),
        AgentIdOrLegacyAgent::LegacyAgent(Agent::NativeAgent) => Ok(Agent::NativeAgent.id()),
        #[cfg(any(test, feature = "test-support"))]
        AgentIdOrLegacyAgent::LegacyAgent(Agent::Stub) => Ok(Agent::Stub.id()),
    }
}

#[derive(Clone, PartialEq, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct NewNativeAgentThreadFromSummary {
    from_session_id: acp_v2::SessionId,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Agent {
    #[default]
    #[serde(alias = "NativeAgent", alias = "TextThread")]
    NativeAgent,
    #[serde(alias = "Custom")]
    Custom {
        #[serde(rename = "name")]
        id: AgentId,
    },
    #[cfg(any(test, feature = "test-support"))]
    Stub,
}

impl From<AgentId> for Agent {
    fn from(id: AgentId) -> Self {
        if id.as_ref() == agent::ZED_AGENT_ID.as_ref() {
            return Self::NativeAgent;
        }
        #[cfg(any(test, feature = "test-support"))]
        if id.as_ref() == "stub" {
            return Self::Stub;
        }
        Self::Custom { id }
    }
}

impl Agent {
    pub fn id(&self) -> AgentId {
        match self {
            Self::NativeAgent => agent::ZED_AGENT_ID.clone(),
            Self::Custom { id } => id.clone(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Stub => "stub".into(),
        }
    }

    pub fn is_native(&self) -> bool {
        matches!(self, Self::NativeAgent)
    }

    pub fn label(&self) -> SharedString {
        match self {
            Self::NativeAgent => "Zed Agent".into(),
            Self::Custom { id, .. } => id.0.clone(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Stub => "Stub Agent".into(),
        }
    }

    pub fn icon(&self) -> Option<IconName> {
        match self {
            Self::NativeAgent => None,
            Self::Custom { .. } => Some(IconName::Sparkle),
            #[cfg(any(test, feature = "test-support"))]
            Self::Stub => None,
        }
    }

    pub fn server(
        &self,
        fs: Arc<dyn fs::Fs>,
        thread_store: Entity<agent::ThreadStore>,
    ) -> Rc<dyn agent_servers::AgentServer> {
        match self {
            Self::NativeAgent => Rc::new(agent::NativeAgentServer::new(fs, thread_store)),
            Self::Custom { id: name } => {
                Rc::new(agent_servers::CustomAgentServer::new(name.clone()))
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Stub => Rc::new(crate::test_support::StubAgentServer::default_response()),
        }
    }
}

/// Content to initialize new external agent with.
pub enum AgentInitialContent {
    ThreadSummary {
        session_id: acp_v2::SessionId,
        title: Option<SharedString>,
    },
    ContentBlock {
        blocks: Vec<acp_v2::ContentBlock>,
        auto_submit: bool,
    },
    FromExternalSource(ExternalSourcePrompt),
}

impl From<ExternalSourcePrompt> for AgentInitialContent {
    fn from(prompt: ExternalSourcePrompt) -> Self {
        Self::FromExternalSource(prompt)
    }
}

/// Opens the profile management interface for configuring agent tools and settings.
#[derive(PartialEq, Clone, Default, Debug, Deserialize, JsonSchema, Action)]
#[action(namespace = agent)]
#[serde(deny_unknown_fields)]
pub struct ManageProfiles {
    #[serde(default)]
    pub customize_tools: Option<AgentProfileId>,
}

pub(crate) fn humanize_token_count(count: u64) -> String {
    match count {
        0..=999 => count.to_string(),
        1000..=9999 => {
            let thousands = count / 1000;
            let hundreds = (count % 1000 + 50) / 100;
            if hundreds == 0 {
                format!("{}k", thousands)
            } else if hundreds == 10 {
                format!("{}k", thousands + 1)
            } else {
                format!("{}.{}k", thousands, hundreds)
            }
        }
        10_000..=999_999 => format!("{}k", (count + 500) / 1000),
        1_000_000..=9_999_999 => {
            let millions = count / 1_000_000;
            let hundred_thousands = (count % 1_000_000 + 50_000) / 100_000;
            if hundred_thousands == 0 {
                format!("{}M", millions)
            } else if hundred_thousands == 10 {
                format!("{}M", millions + 1)
            } else {
                format!("{}.{}M", millions, hundred_thousands)
            }
        }
        10_000_000.. => format!("{}M", (count + 500_000) / 1_000_000),
    }
}

struct AgentUiNativeSubagentBridge {
    fs: Arc<dyn Fs>,
    fallback_native_agent: std::cell::RefCell<Option<Entity<agent::NativeAgent>>>,
}

impl AgentUiNativeSubagentBridge {
    fn resolve_native_agent(
        &self,
        project: &Entity<Project>,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<Entity<agent::NativeAgent>>> {
        let target_project_id = project.entity_id();
        let panel_connect_task = workspace::AppState::try_global(cx).and_then(|app_state| {
            let workspaces: Vec<_> = app_state
                .workspace_store
                .read(cx)
                .workspaces()
                .cloned()
                .collect();
            let matching_panel = workspaces.iter().find_map(|workspace| {
                workspace
                    .read_with(cx, |workspace, cx| {
                        (workspace.project().entity_id() == target_project_id)
                            .then(|| workspace.panel::<AgentPanel>(cx))
                            .flatten()
                    })
                    .ok()
                    .flatten()
            });
            let panel = matching_panel.or_else(|| {
                workspaces.iter().find_map(|workspace| {
                    workspace
                        .read_with(cx, |workspace, cx| workspace.panel::<AgentPanel>(cx))
                        .ok()
                        .flatten()
                })
            })?;
            Some(panel.update(cx, |panel, cx| panel.request_native_agent_connection(cx)))
        });

        if let Some(connect_task) = panel_connect_task {
            return cx.spawn(async move |_cx| {
                let connected = connect_task
                    .await
                    .map_err(|error| anyhow::anyhow!("Failed connecting native agent: {error}"))?;
                let native = connected
                    .connection
                    .into_any()
                    .downcast::<agent::NativeAgentConnection>()
                    .map_err(|_| {
                        anyhow::anyhow!("Native agent connection had unexpected concrete type")
                    })?;
                Ok(native.0.clone())
            });
        }

        if let Some(existing) = self.fallback_native_agent.borrow().clone() {
            return gpui::Task::ready(Ok(existing));
        }

        let thread_store = agent::ThreadStore::global(cx);
        let native_agent =
            agent::NativeAgent::new(thread_store, agent::Templates::new(), self.fs.clone(), cx);
        *self.fallback_native_agent.borrow_mut() = Some(native_agent.clone());
        gpui::Task::ready(Ok(native_agent))
    }
}

fn parse_query_request(
    request: agent_servers::NativeSubagentQueryRequest,
) -> anyhow::Result<agent::QuerySubagentToolInput> {
    let entry_kinds = request
        .entry_kinds
        .map(|kinds| {
            kinds
                .into_iter()
                .map(|kind| match kind.as_str() {
                    "user_message" => Ok(agent::SubagentEntryKindFilter::UserMessage),
                    "assistant_message" => Ok(agent::SubagentEntryKindFilter::AssistantMessage),
                    "thinking" => Ok(agent::SubagentEntryKindFilter::Thinking),
                    "tool_call" => Ok(agent::SubagentEntryKindFilter::ToolCall),
                    other => anyhow::bail!("Unsupported entry kind filter: {other:?}"),
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
        .transpose()?;

    let statuses = request
        .statuses
        .map(|statuses| {
            statuses
                .into_iter()
                .map(|status| match status.as_str() {
                    "pending" => Ok(agent::SubagentToolStatusFilter::Pending),
                    "waiting_for_confirmation" => {
                        Ok(agent::SubagentToolStatusFilter::WaitingForConfirmation)
                    }
                    "in_progress" => Ok(agent::SubagentToolStatusFilter::InProgress),
                    "paused" => Ok(agent::SubagentToolStatusFilter::Paused),
                    "completed" => Ok(agent::SubagentToolStatusFilter::Completed),
                    "failed" => Ok(agent::SubagentToolStatusFilter::Failed),
                    "rejected" => Ok(agent::SubagentToolStatusFilter::Rejected),
                    "canceled" => Ok(agent::SubagentToolStatusFilter::Canceled),
                    other => anyhow::bail!("Unsupported status filter: {other:?}"),
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
        .transpose()?;

    Ok(agent::QuerySubagentToolInput {
        session_id: request.session_id,
        entry_kinds,
        tool_names: request.tool_names,
        statuses,
        path_glob: request.path_glob,
        search_regex: request.search_regex,
        case_sensitive: request.case_sensitive,
        from_entry: request.from_entry,
        to_entry: request.to_entry,
        limit: request.limit,
        tail: request.tail,
        include_file_changes: Some(request.include_file_changes),
        include_diffs: request.include_diffs,
        max_content_chars: request.max_content_chars,
    })
}

fn parse_thread_history_query_request(
    request: agent_servers::NativeThreadHistoryQueryRequest,
) -> anyhow::Result<agent::QueryThreadHistoryToolInput> {
    let entry_kinds = request
        .entry_kinds
        .map(|kinds| {
            kinds
                .into_iter()
                .map(|kind| match kind.as_str() {
                    "user_message" => Ok(agent::ThreadHistoryEntryKindFilter::UserMessage),
                    "assistant_message" => {
                        Ok(agent::ThreadHistoryEntryKindFilter::AssistantMessage)
                    }
                    "thinking" => Ok(agent::ThreadHistoryEntryKindFilter::Thinking),
                    "tool_call" => Ok(agent::ThreadHistoryEntryKindFilter::ToolCall),
                    "compaction" => Ok(agent::ThreadHistoryEntryKindFilter::Compaction),
                    "subagent_result" => Ok(agent::ThreadHistoryEntryKindFilter::SubagentResult),
                    other => anyhow::bail!("Unsupported thread history entry kind: {other:?}"),
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
        .transpose()?;

    Ok(agent::QueryThreadHistoryToolInput {
        thread_id: request.thread_id,
        list_threads: request.list_threads,
        thread_query: request.thread_query,
        workspace_only: request.workspace_only,
        include_subagents: request.include_subagents,
        before_latest_compaction: request.before_latest_compaction,
        entry_kinds,
        tool_names: request.tool_names,
        search_regex: request.search_regex,
        case_sensitive: request.case_sensitive,
        from_index: request.from_index,
        to_index: request.to_index,
        limit: request.limit,
        tail: request.tail,
        max_content_chars: request.max_content_chars,
    })
}

impl agent_servers::NativeSubagentBridge for AgentUiNativeSubagentBridge {
    fn list_models(&self, cx: &mut App) -> Vec<agent_servers::NativeSubagentModelInfo> {
        agent::list_native_subagent_models(cx)
            .into_iter()
            .map(|model| agent_servers::NativeSubagentModelInfo {
                id: model.id,
                name: model.name,
                provider_id: model.provider_id,
                provider_name: model.provider_name,
                is_default: model.is_default,
                supports_thinking: model.supports_thinking,
                default_effort: model.default_effort,
                supported_efforts: model.supported_efforts,
                supports_fast_mode: model.supports_fast_mode,
                default_speed: model.default_speed,
            })
            .collect()
    }

    fn spawn_or_follow_up(
        &self,
        request: agent_servers::NativeSubagentSpawnRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<agent_servers::NativeSubagentSpawnResponse>> {
        let project = request.parent_acp_thread.read(cx).project().clone();
        let native_agent_task = self.resolve_native_agent(&project, cx);
        cx.spawn(async move |cx| {
            let native_agent = native_agent_task.await?;
            let on_finished = request.on_finished;
            let external_request = agent::ExternalSubagentSpawnRequest {
                parent_acp_thread: request.parent_acp_thread,
                tool_call_id: request.tool_call_id,
                label: request.label,
                message: request.message,
                session_id: request.session_id,
                model: request.model,
                effort: request.effort,
                speed: request.speed,
                interrupt: request.interrupt,
                on_finished: Box::new(move |event| {
                    on_finished(agent_servers::NativeSubagentFinishedEvent {
                        parent_session_id: event.parent_session_id,
                        session_id: event.session_id,
                        tool_call_id: event.tool_call_id,
                        label: event.label,
                        status: event.status,
                        output: event.output,
                        message_end_index: event.message_end_index,
                        model_name: event.model_name,
                        thinking_effort: event.thinking_effort,
                        speed: event.speed,
                        canceled_by_parent_stop: event.canceled_by_parent_stop,
                    });
                }),
            };
            let spawn_task = native_agent.update(cx, |agent, cx| {
                agent.spawn_or_follow_up_external_subagent(external_request, cx)
            });
            let response = spawn_task.await?;
            Ok(agent_servers::NativeSubagentSpawnResponse {
                session_id: response.session_id,
                status: response.status,
                model_id: response.model_id,
                model_name: response.model_name,
                thinking_effort: response.thinking_effort,
                speed: response.speed,
                message_start_index: response.message_start_index,
                interrupt: response.interrupt,
                pending_steers: response.pending_steers,
            })
        })
    }

    fn query(
        &self,
        parent_acp_thread: Entity<acp_thread::AcpThread>,
        request: agent_servers::NativeSubagentQueryRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let input = match parse_query_request(request) {
            Ok(input) => input,
            Err(error) => return gpui::Task::ready(Err(error)),
        };
        let project = parent_acp_thread.read(cx).project().clone();
        let native_agent_task = self.resolve_native_agent(&project, cx);
        cx.spawn(async move |cx| {
            let native_agent = native_agent_task.await?;
            let query_task = native_agent.update(cx, |agent, cx| {
                agent.query_external_subagents(parent_acp_thread, input, cx)
            });
            let output = query_task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn query_thread_history(
        &self,
        parent_acp_thread: Entity<acp_thread::AcpThread>,
        request: agent_servers::NativeThreadHistoryQueryRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let input = match parse_thread_history_query_request(request) {
            Ok(input) => input,
            Err(error) => return gpui::Task::ready(Err(error)),
        };
        let project = parent_acp_thread.read(cx).project().clone();
        let native_agent_task = self.resolve_native_agent(&project, cx);
        cx.spawn(async move |cx| {
            let native_agent = native_agent_task.await?;
            let query_task = native_agent.update(cx, |agent, cx| {
                agent.query_thread_history_for_project(project, input, cx)
            });
            let output = query_task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn cancel(
        &self,
        parent_acp_thread: Entity<acp_thread::AcpThread>,
        session_id: acp_v2::SessionId,
        canceled_by_parent_stop: bool,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<bool>> {
        let project = parent_acp_thread.read(cx).project().clone();
        let native_agent_task = self.resolve_native_agent(&project, cx);
        cx.spawn(async move |cx| {
            let native_agent = native_agent_task.await?;
            let canceled = native_agent.update(cx, |agent, cx| {
                agent.cancel_external_subagent(&session_id, canceled_by_parent_stop, cx)
            });
            Ok(canceled)
        })
    }

    fn list_open_threads(
        &self,
        caller_acp_thread: Option<Entity<acp_thread::AcpThread>>,
        request: agent_servers::NativeListOpenThreadsRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let caller_session_id =
            caller_acp_thread.map(|thread| thread.read(cx).session_id().clone());
        let input = agent::ListOpenThreadsToolInput {
            include_recent_closed: request.include_recent_closed,
            workspace_query: request.workspace_query,
            agent_id: request.agent_id,
            only_active_or_attention: request.only_active_or_attention,
            limit: request.limit,
        };
        let task = thread_control_plane::list_open_threads(caller_session_id, input, cx);
        cx.spawn(async move |_cx| {
            let output = task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn list_available_agents(&self, cx: &mut App) -> Vec<agent_servers::NativeAvailableAgentInfo> {
        thread_control_plane::list_available_agents(cx)
            .agents
            .into_iter()
            .map(|agent| agent_servers::NativeAvailableAgentInfo {
                id: agent.id,
                name: agent.name.to_string(),
                is_native: agent.is_native,
            })
            .collect()
    }

    fn message_thread(
        &self,
        caller_acp_thread: Entity<acp_thread::AcpThread>,
        request: agent_servers::NativeMessageThreadRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let delivery_mode = match request.delivery_mode.as_deref().map(str::trim) {
            None | Some("") | Some("queue") => agent::CrossThreadDeliveryMode::Queue,
            Some("steer") => agent::CrossThreadDeliveryMode::Steer,
            Some("interrupt") => agent::CrossThreadDeliveryMode::Interrupt,
            Some(other) => {
                return gpui::Task::ready(Err(anyhow::anyhow!(
                    "Invalid delivery_mode '{other}': expected 'queue', 'steer', or 'interrupt'"
                )));
            }
        };
        let caller_session_id = Some(caller_acp_thread.read(cx).session_id().clone());
        let input = agent::MessageThreadToolInput {
            target_thread_id: request.target_thread_id,
            message: request.message,
            delivery_mode,
            expect_reply: request.expect_reply,
            open_if_closed: request.open_if_closed,
        };
        let task = thread_control_plane::message_thread(caller_session_id, input, cx);
        cx.spawn(async move |_cx| {
            let output = task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn create_thread(
        &self,
        caller_acp_thread: Option<Entity<acp_thread::AcpThread>>,
        request: agent_servers::NativeCreateThreadRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let caller_session_id =
            caller_acp_thread.map(|thread| thread.read(cx).session_id().clone());
        let sibling_request = agent::SiblingThreadRequest {
            title: request.title.into(),
            prompt: request.prompt,
            agent_id: request.agent,
            model: request.model,
            effort: request.effort,
            workspace_query: request.workspace_query,
            use_new_worktree: request.use_new_worktree,
            worktree_name: request.worktree_name,
            base_ref: request.base_ref,
            activate: request.activate,
            as_subagent: request.as_subagent,
            parent_thread_id: request.parent_thread_id,
            report_back: request.report_back,
        };
        let task =
            thread_control_plane::create_thread(caller_session_id, None, sibling_request, cx);
        cx.spawn(async move |_cx| {
            let info = task.await?;
            let output = agent::CreateThreadToolOutput::Success {
                thread_id: info.thread_id,
                session_id: info.session_id,
                parent_session_id: info.parent_session_id,
                title: info.title.to_string(),
                agent_id: info.agent_id,
                agent_label: info.agent_label,
                model: info.model,
                workspace_paths: info.workspace_paths,
                link: info.link,
                activated: info.activated,
                report_back: info.report_back,
                warning: info.warning,
            };
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn rename_thread(
        &self,
        caller_acp_thread: Option<Entity<acp_thread::AcpThread>>,
        request: agent_servers::NativeRenameThreadRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let caller_session_id =
            caller_acp_thread.map(|thread| thread.read(cx).session_id().clone());
        let input = agent::RenameThreadToolInput {
            target_thread_id: request.target_thread_id,
            title: request.title,
        };
        let task = thread_control_plane::rename_thread(caller_session_id, input, cx);
        cx.spawn(async move |_cx| {
            let output = task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn reparent_thread(
        &self,
        caller_acp_thread: Option<Entity<acp_thread::AcpThread>>,
        request: agent_servers::NativeReparentThreadRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let caller_session_id =
            caller_acp_thread.map(|thread| thread.read(cx).session_id().clone());
        let input = agent::ReparentThreadToolInput {
            target_thread_id: request.target_thread_id,
            parent_thread_id: request.parent_thread_id,
        };
        let task = thread_control_plane::reparent_thread(caller_session_id, input, cx);
        cx.spawn(async move |_cx| {
            let output = task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }

    fn manage_thread_queue(
        &self,
        caller_acp_thread: Option<Entity<acp_thread::AcpThread>>,
        request: agent_servers::NativeManageThreadQueueRequest,
        cx: &mut App,
    ) -> gpui::Task<anyhow::Result<String>> {
        let caller_session_id =
            caller_acp_thread.map(|thread| thread.read(cx).session_id().clone());
        let action = match request.action.trim().to_ascii_lowercase().as_str() {
            "list" => agent::ThreadQueueAction::List,
            "remove" | "cancel" => agent::ThreadQueueAction::Remove,
            "clear" => agent::ThreadQueueAction::Clear,
            "set_steer" | "steer" | "toggle_steer" => agent::ThreadQueueAction::SetSteer,
            "promote_to_front" | "promote" => agent::ThreadQueueAction::PromoteToFront,
            "send_now" => agent::ThreadQueueAction::SendNow,
            "replace_text" | "edit" | "replace" => agent::ThreadQueueAction::ReplaceText,
            other => {
                let output = agent::ManageThreadQueueToolOutput::Error {
                    error: format!(
                        "Unknown queue action '{other}'. Expected one of: list, remove, clear, set_steer, promote_to_front, send_now, replace_text."
                    ),
                };
                return gpui::Task::ready(
                    serde_json::to_string_pretty(&output).map_err(anyhow::Error::from),
                );
            }
        };
        let input = agent::ManageThreadQueueToolInput {
            target_thread_id: request.target_thread_id,
            action,
            entry_id: request.entry_id,
            steer: request.steer,
            text: request.text,
        };
        let task = thread_control_plane::manage_thread_queue(caller_session_id, input, cx);
        cx.spawn(async move |_cx| {
            let output = task.await?;
            Ok(serde_json::to_string_pretty(&output)?)
        })
    }
}

/// Initializes the `agent` crate.
pub fn init(
    fs: Arc<dyn Fs>,
    language_registry: Arc<LanguageRegistry>,
    is_new_install: bool,
    is_eval: bool,
    cx: &mut App,
) {
    agent::ThreadStore::init_global(cx);

    cx.set_global(agent_skills::SkillsUpdatedHook(std::rc::Rc::new(|cx| {
        let workspaces: Vec<_> = workspace::AppState::global(cx)
            .workspace_store
            .read(cx)
            .workspaces()
            .cloned()
            .collect();

        for workspace in workspaces {
            workspace
                .update(cx, |workspace, cx| {
                    if let Some(panel) = workspace.panel::<AgentPanel>(cx) {
                        panel.update(cx, |panel, cx| panel.refresh_skills(cx));
                    }
                })
                .ok();
        }
    })));
    cx.set_global(agent_servers::GlobalNativeSubagentBridge(Rc::new(
        AgentUiNativeSubagentBridge {
            fs: fs.clone(),
            fallback_native_agent: std::cell::RefCell::new(None),
        },
    )));
    cx.set_global(agent::GlobalThreadControlPlaneHost(Rc::new(
        thread_control_plane::AgentUiThreadControlPlaneHost,
    )));

    if !is_eval {
        // Initializing the language model from the user settings messes with the eval, so we only initialize them when
        // we're not running inside of the eval.
        init_language_model_settings(cx);
    }
    agent_panel::init(cx);
    context_server_configuration::init(language_registry, fs.clone(), cx);
    thread_metadata_store::init(cx);
    terminal_thread_metadata_store::init(cx);

    cx.observe_new(|workspace: &mut Workspace, _window, _cx| {
        workspace.register_action(
            move |workspace: &mut Workspace,
                  _: &zed_actions::AcpRegistry,
                  window: &mut Window,
                  cx: &mut Context<Workspace>| {
                let existing = workspace
                    .active_pane()
                    .read(cx)
                    .items()
                    .find_map(|item| item.downcast::<AgentRegistryPage>());

                if let Some(existing) = existing {
                    existing.update(cx, |_, cx| {
                        project::AgentRegistryStore::global(cx)
                            .update(cx, |store, cx| store.refresh(cx));
                    });
                    workspace.activate_item(&existing, true, true, window, cx);
                } else {
                    let registry_page = AgentRegistryPage::new(workspace, window, cx);
                    workspace.add_item_to_active_pane(
                        Box::new(registry_page),
                        None,
                        true,
                        window,
                        cx,
                    );
                }
            },
        );
    })
    .detach();
    cx.observe_new(ManageProfilesModal::register).detach();
    cx.observe_new(|workspace: &mut Workspace, _window, _cx| {
        workspace.register_action(
            |workspace: &mut Workspace,
             _: &ImportThreadsFromOtherChannels,
             _window: &mut Window,
             cx: &mut Context<Workspace>| {
                import_threads_from_other_channels(workspace, cx);
            },
        );
    })
    .detach();

    {
        let fs = fs.clone();
        cx.observe_new(move |workspace: &mut Workspace, _window, _cx| {
            let fs = fs.clone();
            workspace.register_action(
                move |workspace: &mut Workspace,
                      _: &RerunRulesToSkillsMigration,
                      window: &mut Window,
                      cx: &mut Context<Workspace>| {
                    rerun_rules_to_skills_migration(workspace, fs.clone(), window, cx);
                },
            );
        })
        .detach();
    }

    // Update command palette filter based on AI settings
    update_command_palette_filter(cx);

    // Watch for settings changes
    cx.observe_global::<SettingsStore>(|app_cx| {
        // When settings change, update the command palette filter
        update_command_palette_filter(app_cx);
    })
    .detach();

    cx.on_flags_ready(|_, cx| {
        update_command_palette_filter(cx);
    })
    .detach();

    // Kick off the one-time migration of non-Default Rules to global
    // Skills. Test builds keep the old feature-flag deferral because
    // server flags are never received in `gpui::test` contexts, avoiding
    // sqlite worker activity that can race with the deterministic scheduler.
    #[cfg(any(test, feature = "test-support"))]
    {
        let fs = fs.clone();
        cx.on_flags_ready(move |_, cx| {
            rules_to_skills_migration::migrate_rules_to_skills_if_needed(fs.clone(), cx);
        })
        .detach();
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        rules_to_skills_migration::migrate_rules_to_skills_if_needed(fs.clone(), cx);
    }

    maybe_backfill_editor_layout(fs, is_new_install, cx);
}

fn rerun_rules_to_skills_migration(
    _workspace: &mut Workspace,
    fs: Arc<dyn Fs>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    let workspace = cx.weak_entity();
    window
        .spawn(cx, async move |cx| {
            let migration_task = cx.update(|_window, cx| {
                rules_to_skills_migration::rerun_rules_to_skills_migration(fs, cx)
            })?;
            let result = migration_task.await?;
            log::info!("Forced rules-to-skills migration result: {result:?}");

            cx.update(|_window, cx| {
                show_rules_to_skills_migration_toast(
                    &workspace,
                    "Rules-to-skills migration rerun. Please double-check AGENTS.md and Skills for missing or duplicated prompts.",
                    cx,
                );
            })?;
            anyhow::Ok(())
        })
        .detach_and_log_err(cx);
}

fn show_rules_to_skills_migration_toast(
    workspace: &gpui::WeakEntity<Workspace>,
    message: &'static str,
    cx: &mut App,
) {
    if let Some(workspace) = workspace.upgrade() {
        workspace.update(cx, |workspace, cx| {
            struct RulesToSkillsMigrationRerunToast;
            workspace.show_toast(
                workspace::Toast::new(
                    workspace::notifications::NotificationId::unique::<
                        RulesToSkillsMigrationRerunToast,
                    >(),
                    message,
                )
                .autohide(),
                cx,
            );
        });
    }
}

fn maybe_backfill_editor_layout(fs: Arc<dyn Fs>, is_new_install: bool, cx: &mut App) {
    let kvp = db::kvp::KeyValueStore::global(cx);
    let already_backfilled =
        util::ResultExt::log_err(kvp.read_kvp(PARALLEL_AGENT_LAYOUT_BACKFILL_KEY))
            .flatten()
            .is_some();

    if !already_backfilled {
        if !is_new_install {
            AgentSettings::backfill_editor_layout(fs, cx);
        }

        db::write_and_log(cx, move || async move {
            kvp.write_kvp(
                PARALLEL_AGENT_LAYOUT_BACKFILL_KEY.to_string(),
                "1".to_string(),
            )
            .await
        });
    }
}

fn update_command_palette_filter(cx: &mut App) {
    let disable_ai = DisableAiSettings::get_global(cx).disable_ai;
    let agent_enabled = AgentSettings::get_global(cx).enabled;

    let edit_prediction_provider = AllLanguageSettings::get_global(cx)
        .edit_predictions
        .provider;

    CommandPaletteFilter::update_global(cx, |filter, _| {
        use editor::actions::{
            AcceptEditPrediction, AcceptNextLineEditPrediction, AcceptNextWordEditPrediction,
            NextEditPrediction, PreviousEditPrediction, ShowEditPrediction, ToggleEditPrediction,
        };
        let edit_prediction_actions = [
            TypeId::of::<AcceptEditPrediction>(),
            TypeId::of::<AcceptNextWordEditPrediction>(),
            TypeId::of::<AcceptNextLineEditPrediction>(),
            TypeId::of::<ShowEditPrediction>(),
            TypeId::of::<NextEditPrediction>(),
            TypeId::of::<PreviousEditPrediction>(),
            TypeId::of::<ToggleEditPrediction>(),
        ];

        let manage_skills_action = [TypeId::of::<zed_actions::assistant::ManageSkills>()];
        let skill_creator_actions = [
            TypeId::of::<zed_actions::assistant::OpenSkillCreator>(),
            TypeId::of::<zed_actions::assistant::CreateSkillFromUrl>(),
        ];

        if disable_ai {
            filter.hide_namespace("agent");
            filter.hide_namespace("agents");
            filter.hide_namespace("assistant");
            filter.hide_namespace("copilot");
            filter.hide_namespace("zed_predict_onboarding");
            filter.hide_namespace("edit_prediction");

            filter.hide_action_types(&edit_prediction_actions);
            filter.hide_action_types(&[TypeId::of::<zed_actions::OpenZedPredictOnboarding>()]);
        } else {
            if agent_enabled {
                filter.show_namespace("agent");
                filter.show_namespace("agents");
                filter.show_namespace("assistant");
            } else {
                filter.hide_namespace("agent");
                filter.hide_namespace("agents");
                filter.hide_namespace("assistant");
            }

            match edit_prediction_provider {
                EditPredictionProvider::None => {
                    filter.hide_namespace("edit_prediction");
                    filter.hide_namespace("copilot");
                    filter.hide_action_types(&edit_prediction_actions);
                }
                EditPredictionProvider::Copilot => {
                    filter.show_namespace("edit_prediction");
                    filter.show_namespace("copilot");
                    filter.show_action_types(edit_prediction_actions.iter());
                }
                EditPredictionProvider::Zed
                | EditPredictionProvider::Codestral
                | EditPredictionProvider::Ollama
                | EditPredictionProvider::OpenAiCompatibleApi
                | EditPredictionProvider::Mercury => {
                    filter.show_namespace("edit_prediction");
                    filter.hide_namespace("copilot");
                    filter.show_action_types(edit_prediction_actions.iter());
                }
            }

            filter.show_namespace("zed_predict_onboarding");
            filter.show_action_types(&[TypeId::of::<zed_actions::OpenZedPredictOnboarding>()]);

            filter.show_namespace("multi_workspace");
        }

        // Skills are surfaced through the settings UI now, so this command
        // should never appear in the palette.
        filter.hide_action_types(&manage_skills_action);
        if !disable_ai {
            filter.show_action_types(skill_creator_actions.iter());
        } else {
            filter.hide_action_types(&skill_creator_actions);
        }
    });
}

fn init_language_model_settings(cx: &mut App) {
    update_active_language_model_from_settings(cx);

    cx.observe_global::<SettingsStore>(update_active_language_model_from_settings)
        .detach();
    cx.subscribe(
        &LanguageModelRegistry::global(cx),
        |registry, event: &language_model::Event, cx| match event {
            language_model::Event::ProviderStateChanged(_)
            | language_model::Event::AddedProvider(_)
            | language_model::Event::RemovedProvider(_) => {
                registry.update(cx, |registry, cx| registry.refresh_fallback_model(cx));
                update_active_language_model_from_settings(cx);
            }
            _ => {}
        },
    )
    .detach();
}

fn update_active_language_model_from_settings(cx: &mut App) {
    let settings = AgentSettings::get_global(cx);

    fn to_selected_model(selection: &LanguageModelSelection) -> language_model::SelectedModel {
        language_model::SelectedModel {
            provider: LanguageModelProviderId::from(selection.provider.0.clone()),
            model: LanguageModelId::from(selection.model.clone()),
        }
    }

    let should_use_fallback = SettingsStore::global(cx)
        .raw_user_settings()
        .and_then(|user| user.content.agent.as_ref())
        .and_then(|agent| agent.default_model.as_ref())
        .is_none();

    let default = settings.default_model.as_ref().map(to_selected_model);
    let commit_message = settings
        .commit_message_model
        .as_ref()
        .map(to_selected_model);
    let thread_summary = settings
        .thread_summary_model
        .as_ref()
        .map(to_selected_model);
    let compaction = settings.compaction_model.as_ref().map(to_selected_model);

    LanguageModelRegistry::global(cx).update(cx, |registry, cx| {
        registry.select_default_model(default.as_ref(), cx);
        registry.select_commit_message_model(commit_message.as_ref(), cx);
        registry.select_thread_summary_model(thread_summary.as_ref(), cx);
        registry.select_compaction_model(compaction.as_ref(), cx);
        registry.set_should_use_fallback(should_use_fallback);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_settings::{AgentProfileId, AgentSettings};
    use command_palette_hooks::CommandPaletteFilter;
    use db::kvp::KeyValueStore;
    use editor::actions::AcceptEditPrediction;
    use gpui::{BorrowAppContext, TestAppContext, px};
    use project::DisableAiSettings;
    use settings::{
        DockPosition, NotifyWhenAgentWaiting, PlaySoundWhenAgentDone, Settings, SettingsStore,
    };

    #[gpui::test]
    fn test_removed_saved_hosted_default_and_background_model_recovery(cx: &mut TestAppContext) {
        use language_model::{
            LanguageModelProvider, LanguageModelProviderName,
            fake_provider::FakeLanguageModelProvider,
        };

        let hosted = Arc::new(FakeLanguageModelProvider::new(
            language_model::ZED_CLOUD_PROVIDER_ID,
            language_model::ZED_CLOUD_PROVIDER_NAME,
        ));
        let claude = hosted.update_model("fake", |model| {
            model.id = LanguageModelId("claude-opus-4-6".into());
            model.name = "Claude Opus 4.6".to_string().into();
        });
        let personal = Arc::new(FakeLanguageModelProvider::new(
            LanguageModelProviderId("personal".into()),
            LanguageModelProviderName("Personal API key".into()),
        ));
        let personal_model = personal.model("personal-model");
        let selection = |provider: &str, model: &str| LanguageModelSelection {
            provider: provider.to_string().into(),
            model: model.to_string(),
            enable_thinking: false,
            effort: None,
            speed: None,
        };
        cx.update(|cx| {
            let store = SettingsStore::test(cx);
            cx.set_global(store);
            AgentSettings::register(cx);
            language_model::init(cx);
            LanguageModelRegistry::global(cx).update(cx, |registry, cx| {
                registry.register_provider(hosted.clone(), cx);
                registry.register_provider(personal.clone(), cx);
            });
            cx.update_global::<SettingsStore, _>(|store, cx| {
                store.update_user_settings(cx, |settings| {
                    let agent = settings.agent.get_or_insert_default();
                    agent.default_model = Some(selection("zed.dev", "claude-opus-4-6"));
                });
            });
            init_language_model_settings(cx);
            let registry = LanguageModelRegistry::read_global(cx);
            assert_eq!(registry.default_model().unwrap().id(), claude.id());
            assert_eq!(registry.default_fast_model(cx).unwrap().id(), claude.id());
            assert_eq!(registry.commit_message_model(cx).unwrap().id(), claude.id());
        });
        cx.run_until_parked();

        let luna_only = Arc::new(FakeLanguageModelProvider::new(
            language_model::ZED_CLOUD_PROVIDER_ID,
            language_model::ZED_CLOUD_PROVIDER_NAME,
        ));
        let luna = luna_only.update_model("fake", |model| {
            model.id = LanguageModelId("gpt-6-luna".into());
            model.name = "GPT-6 Luna".to_string().into();
        });
        cx.update(|cx| {
            LanguageModelRegistry::global(cx).update(cx, |registry, cx| {
                registry.register_provider(luna_only.clone(), cx);
            });
        });
        cx.run_until_parked();
        cx.read(|cx| {
            let registry = LanguageModelRegistry::read_global(cx);
            assert!(luna_only.default_fast_model(cx).is_some());
            assert!(registry.default_model().is_none());
            assert!(registry.default_fast_model(cx).is_none());
            assert!(registry.commit_message_model(cx).is_none());
            assert!(registry.thread_summary_model(cx).is_none());
            assert_eq!(
                AgentSettings::get_global(cx)
                    .default_model
                    .as_ref()
                    .unwrap()
                    .model,
                "claude-opus-4-6",
                "catalog updates must not rewrite saved preferences"
            );
            assert!(registry.provider_for_model(&personal_model).is_ok());
        });

        // Explicitly changing the saved default restores background selection.
        cx.update(|cx| {
            cx.update_global::<SettingsStore, _>(|store, cx| {
                store.update_user_settings(cx, |settings| {
                    let agent = settings.agent.get_or_insert_default();
                    agent.default_model = Some(selection("zed.dev", "gpt-6-luna"));
                    agent.commit_message_model = Some(selection("zed.dev", "claude-opus-4-6"));
                });
            });
        });
        cx.run_until_parked();
        cx.read(|cx| {
            let registry = LanguageModelRegistry::read_global(cx);
            assert_eq!(registry.default_model().unwrap().id(), luna.id());
            assert_eq!(registry.default_fast_model(cx).unwrap().id(), luna.id());
            assert_eq!(registry.commit_message_model(cx).unwrap().id(), luna.id());
            assert_eq!(registry.thread_summary_model(cx).unwrap().id(), luna.id());
        });

        // A personal default and explicit background override remain independent.
        cx.update(|cx| {
            cx.update_global::<SettingsStore, _>(|store, cx| {
                store.update_user_settings(cx, |settings| {
                    let agent = settings.agent.get_or_insert_default();
                    agent.default_model = Some(selection("personal", "personal-model"));
                    agent.commit_message_model = Some(selection("personal", "personal-model"));
                });
            });
            LanguageModelRegistry::global(cx).update(cx, |registry, cx| {
                registry.register_provider(luna_only, cx);
            });
        });
        cx.run_until_parked();
        cx.read(|cx| {
            let registry = LanguageModelRegistry::read_global(cx);
            assert_eq!(
                registry.default_model().unwrap().provider_id(),
                personal.id()
            );
            assert_eq!(
                registry.commit_message_model(cx).unwrap().provider_id(),
                personal.id()
            );
        });
    }

    #[gpui::test]
    fn test_agent_command_palette_visibility(cx: &mut TestAppContext) {
        // Init settings
        cx.update(|cx| {
            let store = SettingsStore::test(cx);
            cx.set_global(store);
            command_palette_hooks::init(cx);
            AgentSettings::register(cx);
            DisableAiSettings::register(cx);
            AllLanguageSettings::register(cx);
        });

        let agent_settings = AgentSettings {
            enabled: true,
            button: true,
            dock: DockPosition::Right,
            flexible: true,
            default_width: px(300.),
            default_height: px(600.),
            max_content_width: Some(px(850.)),
            thread_title_max_lines: None,
            default_model: None,
            subagent_model: None,
            commit_message_model: None,
            commit_message_include_project_rules: true,
            commit_message_instructions: None,
            thread_summary_model: None,
            compaction_model: None,
            favorite_models: vec![],
            default_profile: AgentProfileId::default(),
            profiles: Default::default(),
            notify_when_agent_waiting: NotifyWhenAgentWaiting::default(),
            play_sound_when_agent_done: PlaySoundWhenAgentDone::Never,
            prevent_idle_sleep: true,
            single_file_review: false,
            model_parameters: vec![],
            auto_compact: agent_settings::AutoCompactSettings {
                enabled: false,
                threshold: agent_settings::AutoCompactThreshold::DEFAULT,
            },
            enable_feedback: false,
            expand_edit_card: true,
            expand_terminal_card: true,
            terminal_init_command: None,
            cancel_generation_on_terminal_stop: true,
            use_modifier_to_send: true,
            message_editor_min_lines: 1,
            tool_permissions: Default::default(),
            sandbox_permissions: Default::default(),
            show_turn_stats: false,
            show_message_timestamps: false,
            show_merge_conflict_indicator: true,
            auto_generate_thread_titles: true,
            lazy_mcp_servers: true,
            project_scopes: Default::default(),
            default_project_scope: None,
            max_idle_retained_threads: 5,
            threads_sidebar: agent_settings::ThreadsSidebarSettings {
                auto_open: true,
                default_width: px(300.),
                position: settings::SidebarDockPosition::Left,
            },
            thinking_display: Default::default(),
            reasoning_summary: None,
            terminal_output_limit_bytes: agent_settings::DEFAULT_TERMINAL_OUTPUT_LIMIT_BYTES,
        };

        cx.update(|cx| {
            AgentSettings::override_global(agent_settings.clone(), cx);
            DisableAiSettings::override_global(DisableAiSettings { disable_ai: false }, cx);

            // Initial update
            update_command_palette_filter(cx);
        });

        // Assert visible
        cx.update(|cx| {
            let filter = CommandPaletteFilter::try_global(cx).unwrap();
            assert!(
                !filter.is_hidden(&NewThread),
                "NewThread should be visible by default"
            );
            assert!(
                !filter.is_hidden(&NewTerminalThread),
                "NewTerminalThread should be visible by default"
            );
            assert!(
                !filter.is_hidden(&zed_actions::assistant::OpenSkillCreator),
                "OpenSkillCreator should be visible by default"
            );
            assert!(
                !filter.is_hidden(&zed_actions::assistant::CreateSkillFromUrl),
                "CreateSkillFromUrl should be visible by default"
            );
            assert!(
                !filter.is_hidden(&zed_actions::assistant::OpenGlobalAgentsMdRules),
                "OpenGlobalAgentsMdRules should be visible by default"
            );
            assert!(
                !filter.is_hidden(&zed_actions::assistant::OpenProjectAgentsMdRules),
                "OpenProjectAgentsMdRules should be visible by default"
            );
            assert!(
                filter.is_hidden(&zed_actions::assistant::ManageSkills),
                "ManageSkills should be hidden even when AI is enabled"
            );
        });

        // Disable agent
        cx.update(|cx| {
            let mut new_settings = agent_settings.clone();
            new_settings.enabled = false;
            AgentSettings::override_global(new_settings, cx);

            // Trigger update
            update_command_palette_filter(cx);
        });

        // Assert hidden
        cx.update(|cx| {
            let filter = CommandPaletteFilter::try_global(cx).unwrap();
            assert!(
                filter.is_hidden(&NewThread),
                "NewThread should be hidden when agent is disabled"
            );
            assert!(
                filter.is_hidden(&NewTerminalThread),
                "NewTerminalThread should be hidden when agent is disabled"
            );
            assert!(
                filter.is_hidden(&zed_actions::assistant::OpenGlobalAgentsMdRules),
                "OpenGlobalAgentsMdRules should be hidden when agent is disabled"
            );
            assert!(
                filter.is_hidden(&zed_actions::assistant::OpenProjectAgentsMdRules),
                "OpenProjectAgentsMdRules should be hidden when agent is disabled"
            );
        });

        // Test EditPredictionProvider
        // Enable EditPredictionProvider::Copilot
        cx.update(|cx| {
            cx.update_global::<SettingsStore, _>(|store, cx| {
                store.update_user_settings(cx, |s| {
                    s.project
                        .all_languages
                        .edit_predictions
                        .get_or_insert(Default::default())
                        .provider = Some(EditPredictionProvider::Copilot);
                });
            });
            update_command_palette_filter(cx);
        });

        cx.update(|cx| {
            let filter = CommandPaletteFilter::try_global(cx).unwrap();
            assert!(
                !filter.is_hidden(&AcceptEditPrediction),
                "EditPrediction should be visible when provider is Copilot"
            );
        });

        // Disable EditPredictionProvider (None)
        cx.update(|cx| {
            cx.update_global::<SettingsStore, _>(|store, cx| {
                store.update_user_settings(cx, |s| {
                    s.project
                        .all_languages
                        .edit_predictions
                        .get_or_insert(Default::default())
                        .provider = Some(EditPredictionProvider::None);
                });
            });
            update_command_palette_filter(cx);
        });

        cx.update(|cx| {
            let filter = CommandPaletteFilter::try_global(cx).unwrap();
            assert!(
                filter.is_hidden(&AcceptEditPrediction),
                "EditPrediction should be hidden when provider is None"
            );
        });

        // Disable AI entirely
        cx.update(|cx| {
            AgentSettings::override_global(agent_settings.clone(), cx);
            DisableAiSettings::override_global(DisableAiSettings { disable_ai: true }, cx);
            update_command_palette_filter(cx);
        });

        cx.update(|cx| {
            let filter = CommandPaletteFilter::try_global(cx).unwrap();
            assert!(
                filter.is_hidden(&zed_actions::assistant::ManageSkills),
                "ManageSkills should be hidden when AI is disabled"
            );
            assert!(
                filter.is_hidden(&zed_actions::assistant::OpenSkillCreator),
                "OpenSkillCreator should be hidden when AI is disabled"
            );
            assert!(
                filter.is_hidden(&NewThread),
                "NewThread should be hidden when AI is disabled"
            );
        });
    }

    async fn setup_backfill_test(cx: &mut TestAppContext) -> Arc<dyn Fs> {
        let fs = fs::FakeFs::new(cx.background_executor.clone());
        fs.save(
            paths::settings_file().as_path(),
            &"{}".into(),
            Default::default(),
        )
        .await
        .unwrap();

        cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            let store = SettingsStore::test(cx);
            cx.set_global(store);
            AgentSettings::register(cx);
            DisableAiSettings::register(cx);
            cx.set_staff(true);
        });

        fs
    }

    #[gpui::test]
    async fn test_backfill_sets_kvp_flag(cx: &mut TestAppContext) {
        let fs = setup_backfill_test(cx).await;

        cx.update(|cx| {
            let kvp = KeyValueStore::global(cx);
            assert!(
                kvp.read_kvp(PARALLEL_AGENT_LAYOUT_BACKFILL_KEY)
                    .unwrap()
                    .is_none()
            );

            maybe_backfill_editor_layout(fs.clone(), false, cx);
        });

        cx.run_until_parked();

        let kvp = cx.update(|cx| KeyValueStore::global(cx));
        assert!(
            kvp.read_kvp(PARALLEL_AGENT_LAYOUT_BACKFILL_KEY)
                .unwrap()
                .is_some(),
            "flag should be set after backfill"
        );
    }

    #[gpui::test]
    async fn test_backfill_new_install_sets_flag_without_writing_settings(cx: &mut TestAppContext) {
        let fs = setup_backfill_test(cx).await;

        cx.update(|cx| {
            maybe_backfill_editor_layout(fs.clone(), true, cx);
        });

        cx.run_until_parked();

        let kvp = cx.update(|cx| KeyValueStore::global(cx));
        assert!(
            kvp.read_kvp(PARALLEL_AGENT_LAYOUT_BACKFILL_KEY)
                .unwrap()
                .is_some(),
            "flag should be set even for new installs"
        );

        let written = fs.load(paths::settings_file().as_path()).await.unwrap();
        assert_eq!(written.trim(), "{}", "settings file should be unchanged");
    }

    #[gpui::test]
    async fn test_backfill_is_idempotent(cx: &mut TestAppContext) {
        let fs = setup_backfill_test(cx).await;

        cx.update(|cx| {
            maybe_backfill_editor_layout(fs.clone(), false, cx);
        });

        cx.run_until_parked();

        let after_first = fs.load(paths::settings_file().as_path()).await.unwrap();

        cx.update(|cx| {
            maybe_backfill_editor_layout(fs.clone(), false, cx);
        });

        cx.run_until_parked();

        let after_second = fs.load(paths::settings_file().as_path()).await.unwrap();
        assert_eq!(
            after_first, after_second,
            "second call should not change settings"
        );
    }

    #[test]
    fn test_deserialize_external_agent_variants() {
        assert_eq!(
            serde_json::from_str::<Agent>(r#""NativeAgent""#).unwrap(),
            Agent::NativeAgent,
        );
        assert_eq!(
            serde_json::from_str::<Agent>(r#"{"Custom":{"name":"my-agent"}}"#).unwrap(),
            Agent::Custom {
                id: "my-agent".into(),
            },
        );
    }

    #[test]
    fn test_deserialize_new_external_agent_thread() {
        let action = serde_json::from_str::<NewExternalAgentThread>(r#"{"agent":"gemini"}"#)
            .expect("should deserialize agent id");
        assert_eq!(action.agent, AgentId::from("gemini"));

        let action = serde_json::from_str::<NewExternalAgentThread>(
            r#"{"agent":{"custom":{"name":"gemini"}}}"#,
        )
        .expect("should deserialize legacy custom agent payload");
        assert_eq!(action.agent, AgentId::from("gemini"));

        let action = serde_json::from_str::<NewExternalAgentThread>(r#"{"agent":"NativeAgent"}"#)
            .expect("should deserialize legacy native agent payload");
        assert_eq!(action.agent, Agent::NativeAgent.id());

        assert!(serde_json::from_str::<NewExternalAgentThread>(r#"{}"#).is_err());
    }
}
