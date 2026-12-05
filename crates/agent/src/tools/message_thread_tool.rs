use agent_client_protocol::v2::schema as acp;
use gpui::{App, SharedString, Task};
use language_model::LanguageModelToolResultContent;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::sync::Arc;

use crate::{AgentTool, ThreadEnvironment, ToolCallEventStream, ToolInput};

pub const DEFAULT_MAX_CROSS_THREAD_HOPS: u8 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CrossThreadDeliveryMode {
    /// Send immediately if the target thread is idle, or append to its visible
    /// message queue if it is currently generating.
    #[default]
    Queue,
    /// Send immediately if idle, or queue with boundary steering so the target
    /// yields cleanly at its next step/tool boundary if generating.
    Steer,
    /// Send immediately if idle, or interrupt the target's active turn right away
    /// (without stealing window/keyboard focus) and dispatch the message.
    Interrupt,
}

/// Send a direct message to another independent agent thread across any open
/// Zed window, workspace, or agent backend (Zed Native Agent or external ACP agent).
///
/// The delivered message is shown visibly inside the target thread wrapped in a
/// `<thread_message ...>` envelope so the user can see all cross-thread coordination.
///
/// ### Non-blocking replies
/// Set `expect_reply: true` when you want the target thread's final response sent
/// back to this thread automatically once its turn finishes (delivered asynchronously
/// as a `<thread_reply ...>` message). This tool ALWAYS returns immediately without
/// blocking, so end your turn normally if you are waiting on a reply.
///
/// ### Loop prevention
/// Automated cross-thread messages enforce a hop limit (`max_hops = 4`) and disallow
/// self-messaging. Prefer `list_open_threads` first to discover live thread IDs and
/// current status.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MessageThreadToolInput {
    /// Target thread identifier (`thread_id` UUID or ACP `session_id`) from
    /// `list_open_threads` or `query_thread_history`.
    pub target_thread_id: String,
    /// Message text to deliver to the target thread. Include any needed context or
    /// file paths since peer threads have separate conversation histories.
    pub message: String,
    /// How to deliver the message if the target thread is currently generating:
    /// `"queue"` (default), `"steer"` (yield at next step boundary), or `"interrupt"`.
    #[serde(default)]
    pub delivery_mode: CrossThreadDeliveryMode,
    /// When `true`, automatically deliver the target thread's final assistant reply
    /// from that turn back to this thread asynchronously via `<thread_reply>`.
    /// Defaults to `false`.
    #[serde(default)]
    pub expect_reply: bool,
    /// When `true` and the target thread exists in Zed's thread metadata store but is
    /// not currently open in memory, load it in the background of a matching open
    /// workspace without stealing focus and deliver the message. Defaults to `false`.
    #[serde(default)]
    pub open_if_closed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MessageThreadToolOutput {
    Delivered {
        target_thread_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        target_session_id: Option<String>,
        target_title: String,
        target_agent_id: String,
        delivery_status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        queue_entry_id: Option<usize>,
        hop: u8,
        max_hops: u8,
        expect_reply: bool,
        opened_from_closed: bool,
        link: String,
    },
    Error {
        error: String,
    },
}

impl From<MessageThreadToolOutput> for LanguageModelToolResultContent {
    fn from(output: MessageThreadToolOutput) -> Self {
        let json = serde_json::to_string_pretty(&output)
            .unwrap_or_else(|error| format!("Failed to serialize message_thread output: {error}"));
        Self::Text(json.into())
    }
}

pub struct MessageThreadTool {
    environment: Rc<dyn ThreadEnvironment>,
}

impl MessageThreadTool {
    pub fn new(environment: Rc<dyn ThreadEnvironment>) -> Self {
        Self { environment }
    }
}

impl AgentTool for MessageThreadTool {
    type Input = MessageThreadToolInput;
    type Output = MessageThreadToolOutput;

    const NAME: &'static str = "message_thread";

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
                format!("Message thread {short_id}").into()
            }
            Err(value) => value
                .get("target_thread_id")
                .and_then(|v| v.as_str())
                .map(|id| {
                    let short_id = util::truncate_and_trailoff(id.trim(), 12);
                    format!("Message thread {short_id}").into()
                })
                .unwrap_or_else(|| "Message thread".into()),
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
                .map_err(|error| MessageThreadToolOutput::Error {
                    error: format!("Failed to receive tool input: {error}"),
                })?;

            if input.target_thread_id.trim().is_empty() {
                return Err(MessageThreadToolOutput::Error {
                    error: "target_thread_id must not be empty".to_string(),
                });
            }
            if input.message.trim().is_empty() {
                return Err(MessageThreadToolOutput::Error {
                    error: "message must not be empty".to_string(),
                });
            }

            let task = cx.update(|cx| self.environment.message_thread(input, cx));
            match task.await {
                Ok(output) => Ok(output),
                Err(error) => Err(MessageThreadToolOutput::Error {
                    error: error.to_string(),
                }),
            }
        })
    }
}
