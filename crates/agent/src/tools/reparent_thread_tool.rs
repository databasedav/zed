use agent_client_protocol::v2::schema as acp;
use gpui::{App, SharedString, Task};
use language_model::LanguageModelToolResultContent;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::sync::Arc;

use crate::{AgentTool, ThreadEnvironment, ToolCallEventStream, ToolInput};

/// Reparent or unparent a thread in Zed's sidebar hierarchy.
///
/// Works for both open threads (across any window, workspace, or agent backend)
/// and closed threads stored in Zed's thread metadata store. Pass `parent_thread_id`
/// to nest the target thread under another thread, or omit / pass `null` (or empty
/// string) to unparent it into a top-level thread. Rejects self-parenting and cycles.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ReparentThreadToolInput {
    /// Target thread identifier (`thread_id` UUID or ACP `session_id`) from
    /// `list_open_threads`, `create_thread`, or `query_thread_history`.
    pub target_thread_id: String,
    /// Optional new parent thread identifier (`thread_id` UUID or ACP `session_id`).
    /// Omit or pass `null` to unparent the target thread into a top-level thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ReparentThreadToolOutput {
    Reparented {
        thread_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        previous_parent_session_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_session_id: Option<String>,
        link: String,
    },
    Error {
        error: String,
    },
}

impl From<ReparentThreadToolOutput> for LanguageModelToolResultContent {
    fn from(output: ReparentThreadToolOutput) -> Self {
        let json = serde_json::to_string_pretty(&output)
            .unwrap_or_else(|error| format!("Failed to serialize reparent_thread output: {error}"));
        Self::Text(json.into())
    }
}

pub struct ReparentThreadTool {
    environment: Rc<dyn ThreadEnvironment>,
}

impl ReparentThreadTool {
    pub fn new(environment: Rc<dyn ThreadEnvironment>) -> Self {
        Self { environment }
    }
}

impl AgentTool for ReparentThreadTool {
    type Input = ReparentThreadToolInput;
    type Output = ReparentThreadToolOutput;

    const NAME: &'static str = "reparent_thread";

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
                if i.parent_thread_id
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|parent| !parent.is_empty())
                {
                    "Reparent thread".into()
                } else {
                    "Unparent thread".into()
                }
            }
            Err(_) => "Reparent thread".into(),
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
                .map_err(|error| ReparentThreadToolOutput::Error {
                    error: format!("Failed to receive tool input: {error}"),
                })?;

            if input.target_thread_id.trim().is_empty() {
                return Err(ReparentThreadToolOutput::Error {
                    error: "target_thread_id must not be empty".to_string(),
                });
            }

            let task = cx.update(|cx| self.environment.reparent_thread(input, cx));
            match task.await {
                Ok(output) => Ok(output),
                Err(error) => Err(ReparentThreadToolOutput::Error {
                    error: error.to_string(),
                }),
            }
        })
    }
}
