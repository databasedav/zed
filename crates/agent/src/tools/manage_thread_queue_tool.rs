use agent_client_protocol::v2::schema as acp;
use gpui::{App, SharedString, Task};
use language_model::LanguageModelToolResultContent;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::sync::Arc;

use crate::{AgentTool, ThreadEnvironment, ToolCallEventStream, ToolInput};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ThreadQueueAction {
    /// Inspect all queued messages on the target thread without modifying them.
    List,
    /// Cancel and remove a single queued message identified by `entry_id`.
    Remove,
    /// Cancel and remove all queued messages on the target thread.
    Clear,
    /// Set or toggle boundary steering on a queued message identified by `entry_id`.
    /// When `steer` is omitted, toggles the entry's current steering state. Setting
    /// `steer: true` promotes the entry ahead of non-steer queued entries and requests
    /// a cooperative turn-boundary yield.
    SetSteer,
    /// Move a queued message identified by `entry_id` to index 0 so it runs next.
    PromoteToFront,
    /// Immediately interrupt any active turn on the target thread (without stealing focus)
    /// and dispatch the queued message identified by `entry_id` (or the front entry if omitted).
    SendNow,
    /// Replace the text of a queued message identified by `entry_id` with `text`.
    ReplaceText,
}

/// Inspect and manage queued messages on another open agent thread across any
/// open Zed window, workspace, or agent backend.
///
/// Use `action: "list"` to inspect stable `entry_id` values, queue order, previews,
/// and `steer` flags; then use `"remove"`, `"clear"`, `"set_steer"`,
/// `"promote_to_front"`, `"send_now"`, or `"replace_text"` to cancel or update
/// queued messages before they dispatch.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ManageThreadQueueToolInput {
    /// Target open thread identifier (`thread_id` UUID or ACP `session_id`) from
    /// `list_open_threads`.
    pub target_thread_id: String,
    /// Queue management operation to perform.
    pub action: ThreadQueueAction,
    /// Stable queued message identifier returned by `list` or `message_thread`'s
    /// `queue_entry_id`. Required for `remove`, `set_steer`, `promote_to_front`,
    /// and `replace_text`; optional for `send_now` (defaults to the front entry).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_id: Option<usize>,
    /// Desired boundary-steering state for `set_steer`. Omit to toggle the entry's
    /// current `steer` flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steer: Option<bool>,
    /// Replacement message text for `replace_text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedThreadMessageSummary {
    pub entry_id: usize,
    pub index: usize,
    pub preview: String,
    pub steer: bool,
    pub is_cross_thread: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sender_thread_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ManageThreadQueueToolOutput {
    Ok {
        target_thread_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_session_id: Option<String>,
        target_title: String,
        action: ThreadQueueAction,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        affected_entry_id: Option<usize>,
        queued_count: usize,
        queued_messages: Vec<QueuedThreadMessageSummary>,
        link: String,
    },
    Error {
        error: String,
    },
}

impl From<ManageThreadQueueToolOutput> for LanguageModelToolResultContent {
    fn from(output: ManageThreadQueueToolOutput) -> Self {
        let json = serde_json::to_string_pretty(&output).unwrap_or_else(|error| {
            format!("Failed to serialize manage_thread_queue output: {error}")
        });
        Self::Text(json.into())
    }
}

pub struct ManageThreadQueueTool {
    environment: Rc<dyn ThreadEnvironment>,
}

impl ManageThreadQueueTool {
    pub fn new(environment: Rc<dyn ThreadEnvironment>) -> Self {
        Self { environment }
    }
}

impl AgentTool for ManageThreadQueueTool {
    type Input = ManageThreadQueueToolInput;
    type Output = ManageThreadQueueToolOutput;

    const NAME: &'static str = "manage_thread_queue";

    fn kind() -> acp::ToolKind {
        acp::ToolKind::Other
    }

    fn initial_title(
        &self,
        input: Result<Self::Input, serde_json::Value>,
        _cx: &mut App,
    ) -> SharedString {
        match input {
            Ok(i) => {
                let short_id = util::truncate_and_trailoff(i.target_thread_id.trim(), 12);
                format!("Manage thread queue {short_id}").into()
            }
            Err(value) => value
                .get("target_thread_id")
                .and_then(|v| v.as_str())
                .map(|id| {
                    let short_id = util::truncate_and_trailoff(id.trim(), 12);
                    format!("Manage thread queue {short_id}").into()
                })
                .unwrap_or_else(|| "Manage thread queue".into()),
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
                .map_err(|error| ManageThreadQueueToolOutput::Error {
                    error: format!("Failed to receive tool input: {error}"),
                })?;

            if input.target_thread_id.trim().is_empty() {
                return Err(ManageThreadQueueToolOutput::Error {
                    error: "target_thread_id must not be empty".to_string(),
                });
            }

            match input.action {
                ThreadQueueAction::Remove
                | ThreadQueueAction::SetSteer
                | ThreadQueueAction::PromoteToFront
                | ThreadQueueAction::ReplaceText => {
                    if input.entry_id.is_none() {
                        return Err(ManageThreadQueueToolOutput::Error {
                            error: format!("entry_id is required for action {:?}", input.action),
                        });
                    }
                }
                ThreadQueueAction::List | ThreadQueueAction::Clear | ThreadQueueAction::SendNow => {
                }
            }

            if matches!(input.action, ThreadQueueAction::ReplaceText)
                && input
                    .text
                    .as_deref()
                    .map(str::trim)
                    .is_none_or(str::is_empty)
            {
                return Err(ManageThreadQueueToolOutput::Error {
                    error: "text must not be empty for replace_text".to_string(),
                });
            }

            let task = cx.update(|cx| self.environment.manage_thread_queue(input, cx));
            match task.await {
                Ok(output) => Ok(output),
                Err(error) => Err(ManageThreadQueueToolOutput::Error {
                    error: error.to_string(),
                }),
            }
        })
    }
}
