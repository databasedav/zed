use agent_client_protocol::v2::schema as acp;
use gpui::{App, SharedString, Task};
use language_model::LanguageModelToolResultContent;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::sync::Arc;

use crate::{AgentTool, ThreadEnvironment, ToolCallEventStream, ToolInput};

/// Rename an agent thread in Zed's sidebar and active title bar.
///
/// Works for both currently open threads (across any open Zed window, workspace, or
/// backend) and closed threads stored in Zed's thread metadata store. Updates Zed's
/// persistent title override immediately so subsequent session updates do not clobber
/// the new title, and syncs the title to the underlying backend when supported.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RenameThreadToolInput {
    /// Target thread identifier (`thread_id` UUID or ACP `session_id`) from
    /// `list_open_threads` or `query_thread_history`.
    pub target_thread_id: String,
    /// New concise, human-readable title for the thread.
    pub title: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RenameThreadToolOutput {
    Renamed {
        thread_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        previous_title: Option<String>,
        title: String,
        is_open: bool,
        link: String,
    },
    Error {
        error: String,
    },
}

impl From<RenameThreadToolOutput> for LanguageModelToolResultContent {
    fn from(output: RenameThreadToolOutput) -> Self {
        let json = serde_json::to_string_pretty(&output)
            .unwrap_or_else(|error| format!("Failed to serialize rename_thread output: {error}"));
        Self::Text(json.into())
    }
}

pub struct RenameThreadTool {
    environment: Rc<dyn ThreadEnvironment>,
}

impl RenameThreadTool {
    pub fn new(environment: Rc<dyn ThreadEnvironment>) -> Self {
        Self { environment }
    }
}

impl AgentTool for RenameThreadTool {
    type Input = RenameThreadToolInput;
    type Output = RenameThreadToolOutput;

    const NAME: &'static str = "rename_thread";

    fn kind() -> acp::ToolKind {
        acp::ToolKind::Other
    }

    fn initial_title(
        &self,
        input: Result<Self::Input, serde_json::Value>,
        _cx: &mut App,
    ) -> SharedString {
        match input {
            Ok(i) => format!("Rename thread: {}", i.title.trim()).into(),
            Err(value) => value
                .get("title")
                .and_then(|v| v.as_str())
                .map(|title| format!("Rename thread: {}", title.trim()).into())
                .unwrap_or_else(|| "Rename thread".into()),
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
                .map_err(|error| RenameThreadToolOutput::Error {
                    error: format!("Failed to receive tool input: {error}"),
                })?;

            if input.target_thread_id.trim().is_empty() {
                return Err(RenameThreadToolOutput::Error {
                    error: "target_thread_id must not be empty".to_string(),
                });
            }
            if input.title.trim().is_empty() {
                return Err(RenameThreadToolOutput::Error {
                    error: "title must not be empty".to_string(),
                });
            }

            let task = cx.update(|cx| self.environment.rename_thread(input, cx));
            match task.await {
                Ok(output) => Ok(output),
                Err(error) => Err(RenameThreadToolOutput::Error {
                    error: error.to_string(),
                }),
            }
        })
    }
}
