use acp_thread::{
    AgentMessageDirection, AgentMessageInfo, AgentMessageKind, AgentMessageSenderKind, ToolCall,
    ToolCallStatus, UserMessage,
};
use agent_client_protocol::v2::schema as acp_v2;
use gpui::{App, SharedString};
use serde_json::Value;

use crate::thread_control_plane::QueuedCrossThreadDelivery;

const MAX_DEFAULT_EXPANDED_LINES: usize = 8;
const MAX_DEFAULT_EXPANDED_CHARS: usize = 600;
const MAX_RESULT_DEFAULT_EXPANDED_LINES: usize = 5;
const MAX_RESULT_DEFAULT_EXPANDED_CHARS: usize = 360;
const PREVIEW_MAX_CHARS: usize = 160;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AgentMessageCounterpart {
    Subagent {
        session_id: Option<acp_v2::SessionId>,
        label: SharedString,
    },
    ParentThread {
        session_id: Option<acp_v2::SessionId>,
        label: SharedString,
    },
    PeerThread {
        thread_id: Option<String>,
        label: SharedString,
    },
    HumanUser,
}

impl AgentMessageCounterpart {
    pub(crate) fn label(&self) -> SharedString {
        match self {
            Self::Subagent { label, .. }
            | Self::ParentThread { label, .. }
            | Self::PeerThread { label, .. } => label.clone(),
            Self::HumanUser => SharedString::from("You"),
        }
    }

    pub(crate) fn is_navigable(&self) -> bool {
        match self {
            Self::Subagent { session_id, .. } | Self::ParentThread { session_id, .. } => {
                session_id.is_some()
            }
            Self::PeerThread { thread_id, .. } => thread_id
                .as_deref()
                .is_some_and(|id| !id.trim().is_empty() && id != "external"),
            Self::HumanUser => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentMessageBadgeTone {
    Muted,
    Accent,
    Success,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AgentMessageBadge {
    pub label: SharedString,
    pub tone: AgentMessageBadgeTone,
}

impl AgentMessageBadge {
    pub(crate) fn new(label: impl Into<SharedString>, tone: AgentMessageBadgeTone) -> Self {
        Self {
            label: label.into(),
            tone,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentMessageAccent {
    Parent,
    Subagent,
    Peer,
    UserSteer,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AgentMessageCardModel {
    pub kind: AgentMessageKind,
    pub direction: AgentMessageDirection,
    pub accent: AgentMessageAccent,
    pub verb: &'static str,
    pub counterpart: AgentMessageCounterpart,
    pub agent_label: Option<SharedString>,
    pub workspace_label: Option<SharedString>,
    pub badges: Vec<AgentMessageBadge>,
    pub body: String,
    pub default_expanded: bool,
}

impl AgentMessageCardModel {
    pub(crate) fn preview_line(&self) -> Option<String> {
        let first_line = self
            .body
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())?;
        Some(truncate_single_line(first_line, PREVIEW_MAX_CHARS))
    }

    pub(crate) fn body_line_count(&self) -> usize {
        self.body.lines().count().max(1)
    }

    pub(crate) fn can_collapse(&self) -> bool {
        !self.body.trim().is_empty()
            && (self.body_line_count() > 2 || self.body.chars().count() > 140)
    }

    pub(crate) fn from_user_message(
        message: &UserMessage,
        is_subagent_thread: bool,
        parent_session_id: Option<&acp_v2::SessionId>,
        parent_title: Option<&str>,
        cx: &App,
    ) -> Option<Self> {
        let raw_text = message.content.to_markdown(cx);
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return None;
        }

        if let Some(info) = message.agent_message_info() {
            let body = strip_known_envelope(trimmed);
            return Some(Self::from_structured_info(
                info,
                body,
                parent_session_id,
                parent_title,
            ));
        }

        if let Some(parsed) = parse_agent_message_xml(trimmed) {
            return Some(parsed);
        }

        if is_subagent_thread {
            let label = non_empty_trimmed(parent_title)
                .map(SharedString::from)
                .unwrap_or_else(|| SharedString::from("Parent Agent"));
            let body = trimmed.to_string();
            let default_expanded = should_default_expand(AgentMessageKind::SubagentPrompt, &body);
            return Some(Self {
                kind: AgentMessageKind::SubagentPrompt,
                direction: AgentMessageDirection::Incoming,
                accent: AgentMessageAccent::Parent,
                verb: "From",
                counterpart: AgentMessageCounterpart::ParentThread {
                    session_id: parent_session_id.cloned(),
                    label,
                },
                agent_label: None,
                workspace_label: None,
                badges: vec![AgentMessageBadge::new(
                    "Prompt",
                    AgentMessageBadgeTone::Muted,
                )],
                body,
                default_expanded,
            });
        }

        None
    }

    pub(crate) fn from_structured_info(
        info: AgentMessageInfo,
        body: String,
        parent_session_id: Option<&acp_v2::SessionId>,
        parent_title: Option<&str>,
    ) -> Self {
        let default_expanded = should_default_expand(info.kind, &body);
        let agent_label = non_empty_trimmed(info.sender_agent.as_deref())
            .or_else(|| non_empty_trimmed(info.recipient_agent.as_deref()))
            .map(format_agent_display_name);
        let workspace_label =
            non_empty_trimmed(info.sender_workspace.as_deref()).map(format_workspace_short);

        match info.kind {
            AgentMessageKind::SubagentPrompt => {
                if info.sender_kind == Some(AgentMessageSenderKind::User) {
                    let mut badges = Vec::new();
                    if info.interrupt {
                        badges.push(AgentMessageBadge::new(
                            "Interrupt",
                            AgentMessageBadgeTone::Warning,
                        ));
                    }
                    Self {
                        kind: info.kind,
                        direction: info.direction,
                        accent: AgentMessageAccent::UserSteer,
                        verb: "From",
                        counterpart: AgentMessageCounterpart::HumanUser,
                        agent_label: None,
                        workspace_label: None,
                        badges,
                        body,
                        default_expanded,
                    }
                } else {
                    let session_id = non_empty_trimmed(info.sender_id.as_deref())
                        .map(acp_v2::SessionId::new)
                        .or_else(|| parent_session_id.cloned());
                    let label = non_empty_trimmed(info.sender_label.as_deref())
                        .or_else(|| non_empty_trimmed(parent_title))
                        .map(SharedString::from)
                        .unwrap_or_else(|| SharedString::from("Parent Agent"));
                    Self {
                        kind: info.kind,
                        direction: info.direction,
                        accent: AgentMessageAccent::Parent,
                        verb: "From",
                        counterpart: AgentMessageCounterpart::ParentThread { session_id, label },
                        agent_label,
                        workspace_label,
                        badges: vec![AgentMessageBadge::new(
                            "Prompt",
                            AgentMessageBadgeTone::Muted,
                        )],
                        body,
                        default_expanded,
                    }
                }
            }
            AgentMessageKind::SubagentSteer => {
                let is_user = info.sender_kind == Some(AgentMessageSenderKind::User);
                let mut badges = vec![if info.interrupt {
                    AgentMessageBadge::new("Interrupt", AgentMessageBadgeTone::Warning)
                } else {
                    AgentMessageBadge::new("Steer", AgentMessageBadgeTone::Accent)
                }];
                if let Some(status) = non_empty_trimmed(info.status.as_deref()) {
                    badges.push(status_badge_from_str(status));
                }
                if is_user {
                    Self {
                        kind: info.kind,
                        direction: info.direction,
                        accent: AgentMessageAccent::UserSteer,
                        verb: "From",
                        counterpart: AgentMessageCounterpart::HumanUser,
                        agent_label: None,
                        workspace_label: None,
                        badges,
                        body,
                        default_expanded,
                    }
                } else if info.direction == AgentMessageDirection::Outgoing {
                    let session_id =
                        non_empty_trimmed(info.recipient_id.as_deref()).map(acp_v2::SessionId::new);
                    let label = non_empty_trimmed(info.recipient_label.as_deref())
                        .map(SharedString::from)
                        .unwrap_or_else(|| SharedString::from("Subagent"));
                    Self {
                        kind: info.kind,
                        direction: info.direction,
                        accent: AgentMessageAccent::Subagent,
                        verb: "To",
                        counterpart: AgentMessageCounterpart::Subagent { session_id, label },
                        agent_label,
                        workspace_label,
                        badges,
                        body,
                        default_expanded,
                    }
                } else {
                    let session_id = non_empty_trimmed(info.sender_id.as_deref())
                        .map(acp_v2::SessionId::new)
                        .or_else(|| parent_session_id.cloned());
                    let label = non_empty_trimmed(info.sender_label.as_deref())
                        .or_else(|| non_empty_trimmed(parent_title))
                        .map(SharedString::from)
                        .unwrap_or_else(|| SharedString::from("Parent Agent"));
                    Self {
                        kind: info.kind,
                        direction: info.direction,
                        accent: AgentMessageAccent::Parent,
                        verb: "From",
                        counterpart: AgentMessageCounterpart::ParentThread { session_id, label },
                        agent_label,
                        workspace_label,
                        badges,
                        body,
                        default_expanded,
                    }
                }
            }
            AgentMessageKind::SubagentResult => {
                let session_id =
                    non_empty_trimmed(info.sender_id.as_deref()).map(acp_v2::SessionId::new);
                let label = non_empty_trimmed(info.sender_label.as_deref())
                    .map(SharedString::from)
                    .unwrap_or_else(|| SharedString::from("Subagent"));
                let status_str = non_empty_trimmed(info.status.as_deref()).unwrap_or("completed");
                let status_badge = status_badge_from_str(status_str);
                let accent = if matches!(status_badge.tone, AgentMessageBadgeTone::Error) {
                    AgentMessageAccent::Error
                } else {
                    AgentMessageAccent::Subagent
                };
                Self {
                    kind: info.kind,
                    direction: info.direction,
                    accent,
                    verb: "From",
                    counterpart: AgentMessageCounterpart::Subagent { session_id, label },
                    agent_label,
                    workspace_label,
                    badges: vec![
                        AgentMessageBadge::new("Subagent", AgentMessageBadgeTone::Muted),
                        status_badge,
                    ],
                    body,
                    default_expanded,
                }
            }
            AgentMessageKind::ThreadMessage => {
                let is_outgoing = info.direction == AgentMessageDirection::Outgoing;
                let (id, label_raw) = if is_outgoing {
                    (
                        info.recipient_id.as_deref(),
                        info.recipient_label.as_deref(),
                    )
                } else {
                    (info.sender_id.as_deref(), info.sender_label.as_deref())
                };
                let thread_id = non_empty_trimmed(id).map(ToString::to_string);
                let label = non_empty_trimmed(label_raw)
                    .map(SharedString::from)
                    .or_else(|| thread_id.as_deref().map(short_thread_label))
                    .unwrap_or_else(|| SharedString::from("Peer Thread"));
                let mut badges = Vec::new();
                if let Some(status) = non_empty_trimmed(info.status.as_deref()) {
                    badges.push(status_badge_from_str(status));
                } else if let Some(mode) = non_empty_trimmed(info.delivery_mode.as_deref()) {
                    if let Some(badge) = delivery_mode_badge(mode) {
                        badges.push(badge);
                    }
                }
                if info.expect_reply {
                    badges.push(AgentMessageBadge::new(
                        "Awaiting reply",
                        AgentMessageBadgeTone::Accent,
                    ));
                }
                if let Some(hop) = info.hop.filter(|&hop| hop > 1) {
                    let max_hops = info.max_hops.unwrap_or(4);
                    badges.push(AgentMessageBadge::new(
                        format!("Hop {hop}/{max_hops}"),
                        AgentMessageBadgeTone::Muted,
                    ));
                }
                Self {
                    kind: info.kind,
                    direction: info.direction,
                    accent: AgentMessageAccent::Peer,
                    verb: if is_outgoing { "To" } else { "From" },
                    counterpart: AgentMessageCounterpart::PeerThread { thread_id, label },
                    agent_label,
                    workspace_label,
                    badges,
                    body,
                    default_expanded,
                }
            }
            AgentMessageKind::ThreadReply => {
                let thread_id =
                    non_empty_trimmed(info.sender_id.as_deref()).map(ToString::to_string);
                let label = non_empty_trimmed(info.sender_label.as_deref())
                    .map(SharedString::from)
                    .or_else(|| thread_id.as_deref().map(short_thread_label))
                    .unwrap_or_else(|| SharedString::from("Peer Thread"));
                let mut badges = vec![AgentMessageBadge::new(
                    "Reply",
                    AgentMessageBadgeTone::Success,
                )];
                if let Some(hop) = info.hop.filter(|&hop| hop > 1) {
                    let max_hops = info.max_hops.unwrap_or(4);
                    badges.push(AgentMessageBadge::new(
                        format!("Hop {hop}/{max_hops}"),
                        AgentMessageBadgeTone::Muted,
                    ));
                }
                Self {
                    kind: info.kind,
                    direction: info.direction,
                    accent: AgentMessageAccent::Peer,
                    verb: "Reply from",
                    counterpart: AgentMessageCounterpart::PeerThread { thread_id, label },
                    agent_label,
                    workspace_label,
                    badges,
                    body,
                    default_expanded,
                }
            }
            AgentMessageKind::CreateThread => {
                let thread_id =
                    non_empty_trimmed(info.recipient_id.as_deref()).map(ToString::to_string);
                let label = non_empty_trimmed(info.recipient_label.as_deref())
                    .map(SharedString::from)
                    .or_else(|| thread_id.as_deref().map(short_thread_label))
                    .unwrap_or_else(|| SharedString::from("New Thread"));
                Self {
                    kind: info.kind,
                    direction: info.direction,
                    accent: AgentMessageAccent::Peer,
                    verb: "Started thread",
                    counterpart: AgentMessageCounterpart::PeerThread { thread_id, label },
                    agent_label,
                    workspace_label,
                    badges: vec![AgentMessageBadge::new(
                        "Started",
                        AgentMessageBadgeTone::Success,
                    )],
                    body,
                    default_expanded,
                }
            }
        }
    }

    pub(crate) fn from_tool_call(
        tool_call: &ToolCall,
        resolve_subagent_label: impl FnOnce(&acp_v2::SessionId) -> Option<SharedString>,
        resolve_thread_title: impl FnOnce(&str) -> Option<SharedString>,
        cx: &App,
    ) -> Option<Self> {
        if tool_call.is_subagent_steer() {
            return Some(Self::from_subagent_steer_tool_call(
                tool_call,
                resolve_subagent_label,
                cx,
            ));
        }
        if tool_call.is_message_thread() {
            return Some(Self::from_message_thread_tool_call(
                tool_call,
                resolve_thread_title,
                cx,
            ));
        }
        if tool_call.is_create_thread() {
            return Some(Self::from_create_thread_tool_call(
                tool_call,
                resolve_thread_title,
                cx,
            ));
        }
        None
    }

    fn from_subagent_steer_tool_call(
        tool_call: &ToolCall,
        resolve_subagent_label: impl FnOnce(&acp_v2::SessionId) -> Option<SharedString>,
        cx: &App,
    ) -> Self {
        let session_id = tool_call
            .subagent_session_info
            .as_ref()
            .map(|info| info.session_id.clone())
            .or_else(|| {
                tool_call
                    .raw_input
                    .as_ref()
                    .and_then(|v| v.get("session_id"))
                    .and_then(Value::as_str)
                    .and_then(|s| non_empty_trimmed(Some(s)))
                    .map(acp_v2::SessionId::new)
            });

        let resolved_label = session_id
            .as_ref()
            .and_then(resolve_subagent_label)
            .filter(|label| !label.trim().is_empty());
        let label = resolved_label
            .or_else(|| {
                tool_call
                    .raw_input
                    .as_ref()
                    .and_then(|v| v.get("label"))
                    .and_then(Value::as_str)
                    .and_then(|s| non_empty_trimmed(Some(s)))
                    .map(SharedString::from)
            })
            .or_else(|| {
                let raw = tool_call.label.read(cx).source().trim().to_string();
                (!raw.is_empty()).then(|| SharedString::from(raw))
            })
            .unwrap_or_else(|| SharedString::from("Subagent"));

        let interrupt = tool_call
            .raw_input
            .as_ref()
            .and_then(|v| v.get("interrupt"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let body = extract_subagent_steer_body(tool_call, cx);
        let output_json = parse_tool_call_json_output(tool_call, cx);
        let pending_steers = output_json
            .as_ref()
            .and_then(|v| v.get("pending_steers"))
            .and_then(Value::as_u64);

        let mut badges = vec![if interrupt {
            AgentMessageBadge::new("Interrupt", AgentMessageBadgeTone::Warning)
        } else {
            AgentMessageBadge::new("Steer", AgentMessageBadgeTone::Accent)
        }];

        let status_badge = match tool_call.status() {
            ToolCallStatus::Pending | ToolCallStatus::InProgress => {
                AgentMessageBadge::new("Sending…", AgentMessageBadgeTone::Muted)
            }
            ToolCallStatus::Paused => {
                AgentMessageBadge::new("Paused", AgentMessageBadgeTone::Muted)
            }
            ToolCallStatus::WaitingForConfirmation => {
                AgentMessageBadge::new("Waiting approval", AgentMessageBadgeTone::Warning)
            }
            ToolCallStatus::Completed => {
                if let Some(count) = pending_steers.filter(|&count| count > 1) {
                    AgentMessageBadge::new(
                        format!("Queued ({count})"),
                        AgentMessageBadgeTone::Muted,
                    )
                } else {
                    AgentMessageBadge::new("Delivered", AgentMessageBadgeTone::Success)
                }
            }
            ToolCallStatus::Failed => {
                AgentMessageBadge::new("Failed", AgentMessageBadgeTone::Error)
            }
            ToolCallStatus::Canceled | ToolCallStatus::Rejected => {
                AgentMessageBadge::new("Canceled", AgentMessageBadgeTone::Warning)
            }
        };
        badges.push(status_badge);

        let accent = if matches!(tool_call.status(), ToolCallStatus::Failed) {
            AgentMessageAccent::Error
        } else {
            AgentMessageAccent::Subagent
        };
        let default_expanded = should_default_expand(AgentMessageKind::SubagentSteer, &body);

        Self {
            kind: AgentMessageKind::SubagentSteer,
            direction: AgentMessageDirection::Outgoing,
            accent,
            verb: "To",
            counterpart: AgentMessageCounterpart::Subagent { session_id, label },
            agent_label: tool_call
                .subagent_session_info
                .as_ref()
                .and_then(|info| info.model_name.as_deref())
                .and_then(|name| non_empty_trimmed(Some(name)))
                .map(SharedString::from),
            workspace_label: None,
            badges,
            body,
            default_expanded,
        }
    }

    fn from_message_thread_tool_call(
        tool_call: &ToolCall,
        resolve_thread_title: impl FnOnce(&str) -> Option<SharedString>,
        cx: &App,
    ) -> Self {
        let raw_input = tool_call.raw_input.as_ref();
        let input_target_id = raw_input
            .and_then(|v| v.get("target_thread_id"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(ToString::to_string);
        let input_mode = raw_input
            .and_then(|v| v.get("delivery_mode"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let input_expect_reply = raw_input
            .and_then(|v| v.get("expect_reply"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let output_json = parse_tool_call_json_output(tool_call, cx);
        let output_status = output_json
            .as_ref()
            .and_then(|v| v.get("status"))
            .and_then(Value::as_str);
        let output_error = output_json
            .as_ref()
            .and_then(|v| v.get("error"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let output_target_id = output_json
            .as_ref()
            .and_then(|v| v.get("target_thread_id"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(ToString::to_string);
        let output_target_title = output_json
            .as_ref()
            .and_then(|v| v.get("target_title"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(SharedString::from);
        let output_target_agent = output_json
            .as_ref()
            .and_then(|v| v.get("target_agent_id"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(format_agent_display_name);
        let delivery_status = output_json
            .as_ref()
            .and_then(|v| v.get("delivery_status"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let expect_reply = output_json
            .as_ref()
            .and_then(|v| v.get("expect_reply"))
            .and_then(Value::as_bool)
            .unwrap_or(input_expect_reply);
        let opened_from_closed = output_json
            .as_ref()
            .and_then(|v| v.get("opened_from_closed"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hop = output_json
            .as_ref()
            .and_then(|v| v.get("hop"))
            .and_then(Value::as_u64)
            .map(|h| h as u8);
        let max_hops = output_json
            .as_ref()
            .and_then(|v| v.get("max_hops"))
            .and_then(Value::as_u64)
            .map(|h| h as u8);

        let target_thread_id = output_target_id.or(input_target_id);
        let label = output_target_title
            .or_else(|| {
                target_thread_id
                    .as_deref()
                    .and_then(resolve_thread_title)
                    .filter(|title| !title.trim().is_empty())
            })
            .or_else(|| target_thread_id.as_deref().map(short_thread_label))
            .unwrap_or_else(|| SharedString::from("Peer Thread"));

        let is_error =
            matches!(tool_call.status(), ToolCallStatus::Failed) || output_status == Some("error");
        let mut badges = Vec::new();

        if is_error {
            badges.push(AgentMessageBadge::new(
                "Failed",
                AgentMessageBadgeTone::Error,
            ));
        } else if matches!(
            tool_call.status(),
            ToolCallStatus::Canceled | ToolCallStatus::Rejected
        ) {
            badges.push(AgentMessageBadge::new(
                "Canceled",
                AgentMessageBadgeTone::Warning,
            ));
        } else if matches!(tool_call.status(), ToolCallStatus::WaitingForConfirmation) {
            badges.push(AgentMessageBadge::new(
                "Waiting approval",
                AgentMessageBadgeTone::Warning,
            ));
        } else if let Some(delivery) = delivery_status {
            badges.push(status_badge_from_str(delivery));
        } else if matches!(
            tool_call.status(),
            ToolCallStatus::Pending | ToolCallStatus::InProgress
        ) {
            badges.push(AgentMessageBadge::new(
                "Sending…",
                AgentMessageBadgeTone::Muted,
            ));
            if let Some(mode) = input_mode.and_then(delivery_mode_badge) {
                badges.push(mode);
            }
        } else {
            badges.push(AgentMessageBadge::new(
                "Delivered",
                AgentMessageBadgeTone::Success,
            ));
        }

        if expect_reply && !is_error {
            badges.push(AgentMessageBadge::new(
                "Awaiting reply",
                AgentMessageBadgeTone::Accent,
            ));
        }
        if opened_from_closed {
            badges.push(AgentMessageBadge::new(
                "Opened in background",
                AgentMessageBadgeTone::Muted,
            ));
        }
        if let Some(hop) = hop.filter(|&hop| hop > 1) {
            badges.push(AgentMessageBadge::new(
                format!("Hop {hop}/{}", max_hops.unwrap_or(4)),
                AgentMessageBadgeTone::Muted,
            ));
        }

        let body = extract_message_thread_body(tool_call, output_error, cx);
        let default_expanded = should_default_expand(AgentMessageKind::ThreadMessage, &body);

        Self {
            kind: AgentMessageKind::ThreadMessage,
            direction: AgentMessageDirection::Outgoing,
            accent: if is_error {
                AgentMessageAccent::Error
            } else {
                AgentMessageAccent::Peer
            },
            verb: "To",
            counterpart: AgentMessageCounterpart::PeerThread {
                thread_id: target_thread_id,
                label,
            },
            agent_label: output_target_agent,
            workspace_label: None,
            badges,
            body,
            default_expanded,
        }
    }

    fn from_create_thread_tool_call(
        tool_call: &ToolCall,
        resolve_thread_title: impl FnOnce(&str) -> Option<SharedString>,
        cx: &App,
    ) -> Self {
        let raw_input = tool_call.raw_input.as_ref();
        let input_title = raw_input
            .and_then(|v| v.get("title"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(SharedString::from);
        let input_agent = raw_input
            .and_then(|v| v.get("agent"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(format_agent_display_name);
        let input_model = raw_input
            .and_then(|v| v.get("model"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let input_workspace = raw_input
            .and_then(|v| v.get("workspace_query"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(format_workspace_short);
        let use_new_worktree = raw_input
            .and_then(|v| v.get("use_new_worktree"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let worktree_name = raw_input
            .and_then(|v| v.get("worktree_name"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let input_activate = raw_input
            .and_then(|v| v.get("activate"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let output_json = parse_tool_call_json_output(tool_call, cx);
        let output_error = output_json
            .as_ref()
            .and_then(|v| v.get("error"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let output_warning = output_json
            .as_ref()
            .and_then(|v| v.get("warning"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let output_thread_id = output_json
            .as_ref()
            .and_then(|v| v.get("thread_id"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(ToString::to_string);
        let output_title = output_json
            .as_ref()
            .and_then(|v| v.get("title"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(SharedString::from);
        let output_agent = output_json
            .as_ref()
            .and_then(|v| v.get("agent_label"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(SharedString::from)
            .or_else(|| {
                output_json
                    .as_ref()
                    .and_then(|v| v.get("agent_id"))
                    .and_then(Value::as_str)
                    .and_then(|s| non_empty_trimmed(Some(s)))
                    .map(format_agent_display_name)
            });
        let output_model = output_json
            .as_ref()
            .and_then(|v| v.get("model"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let output_workspace = output_json
            .as_ref()
            .and_then(|v| v.get("workspace_paths"))
            .and_then(Value::as_array)
            .and_then(|paths| paths.first())
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)))
            .map(format_workspace_short);
        let activated = output_json
            .as_ref()
            .and_then(|v| v.get("activated"))
            .and_then(Value::as_bool)
            .unwrap_or(input_activate);

        let label = output_title
            .or(input_title)
            .or_else(|| {
                output_thread_id
                    .as_deref()
                    .and_then(resolve_thread_title)
                    .filter(|title| !title.trim().is_empty())
            })
            .or_else(|| output_thread_id.as_deref().map(short_thread_label))
            .unwrap_or_else(|| SharedString::from("New Thread"));

        let is_error =
            matches!(tool_call.status(), ToolCallStatus::Failed) || output_error.is_some();
        let is_active = matches!(
            tool_call.status(),
            ToolCallStatus::Pending | ToolCallStatus::InProgress
        );

        let mut badges = Vec::new();
        if is_error {
            badges.push(AgentMessageBadge::new(
                "Failed",
                AgentMessageBadgeTone::Error,
            ));
        } else if matches!(
            tool_call.status(),
            ToolCallStatus::Canceled | ToolCallStatus::Rejected
        ) {
            badges.push(AgentMessageBadge::new(
                "Canceled",
                AgentMessageBadgeTone::Warning,
            ));
        } else if matches!(tool_call.status(), ToolCallStatus::WaitingForConfirmation) {
            badges.push(AgentMessageBadge::new(
                "Waiting approval",
                AgentMessageBadgeTone::Warning,
            ));
        } else if is_active {
            badges.push(AgentMessageBadge::new(
                "Starting…",
                AgentMessageBadgeTone::Muted,
            ));
        } else if activated {
            badges.push(AgentMessageBadge::new(
                "Focused",
                AgentMessageBadgeTone::Accent,
            ));
        } else {
            badges.push(AgentMessageBadge::new(
                "Background",
                AgentMessageBadgeTone::Success,
            ));
        }

        if let Some(model) = output_model.or(input_model) {
            let short_model = model
                .rsplit('/')
                .next()
                .filter(|segment| !segment.is_empty())
                .unwrap_or(model);
            badges.push(AgentMessageBadge::new(
                short_model.to_string(),
                AgentMessageBadgeTone::Muted,
            ));
        }
        if use_new_worktree {
            let worktree_badge = worktree_name
                .map(|name| format!("Worktree: {name}"))
                .unwrap_or_else(|| "New worktree".to_string());
            badges.push(AgentMessageBadge::new(
                worktree_badge,
                AgentMessageBadgeTone::Muted,
            ));
        }
        if output_warning.is_some() && !is_error {
            badges.push(AgentMessageBadge::new(
                "Warning",
                AgentMessageBadgeTone::Warning,
            ));
        }

        let body = extract_create_thread_body(tool_call, output_warning, output_error, cx);
        let default_expanded = should_default_expand(AgentMessageKind::CreateThread, &body);

        Self {
            kind: AgentMessageKind::CreateThread,
            direction: AgentMessageDirection::Outgoing,
            accent: if is_error {
                AgentMessageAccent::Error
            } else {
                AgentMessageAccent::Peer
            },
            verb: if is_active {
                "Starting thread"
            } else {
                "Started thread"
            },
            counterpart: AgentMessageCounterpart::PeerThread {
                thread_id: output_thread_id,
                label,
            },
            agent_label: output_agent.or(input_agent),
            workspace_label: output_workspace.or(input_workspace),
            badges,
            body,
            default_expanded,
        }
    }

    pub(crate) fn from_queued_cross_thread(
        delivery: &QueuedCrossThreadDelivery,
        is_sending: bool,
        is_steer: bool,
    ) -> Self {
        let kind = if delivery.is_reply {
            AgentMessageKind::ThreadReply
        } else {
            AgentMessageKind::ThreadMessage
        };
        let label = non_empty_trimmed(Some(&delivery.sender_title))
            .map(SharedString::from)
            .or_else(|| non_empty_trimmed(Some(&delivery.sender_thread_id)).map(short_thread_label))
            .unwrap_or_else(|| SharedString::from("Peer Thread"));
        let mut badges = Vec::new();
        if delivery.is_reply {
            badges.push(AgentMessageBadge::new(
                "Reply",
                AgentMessageBadgeTone::Success,
            ));
        }
        if is_sending {
            badges.push(AgentMessageBadge::new(
                "Sending…",
                AgentMessageBadgeTone::Accent,
            ));
        } else if is_steer {
            badges.push(AgentMessageBadge::new(
                "Steer",
                AgentMessageBadgeTone::Accent,
            ));
        } else {
            badges.push(AgentMessageBadge::new(
                "Queued",
                AgentMessageBadgeTone::Muted,
            ));
        }
        if delivery.expect_reply {
            badges.push(AgentMessageBadge::new(
                "Awaiting reply",
                AgentMessageBadgeTone::Accent,
            ));
        }
        if delivery.hop > 1 {
            badges.push(AgentMessageBadge::new(
                format!("Hop {}/{}", delivery.hop, delivery.max_hops.max(1)),
                AgentMessageBadgeTone::Muted,
            ));
        }

        let body = delivery.body.clone();
        let default_expanded = should_default_expand(kind, &body);

        Self {
            kind,
            direction: AgentMessageDirection::Incoming,
            accent: AgentMessageAccent::Peer,
            verb: if delivery.is_reply {
                "Reply from"
            } else {
                "From"
            },
            counterpart: AgentMessageCounterpart::PeerThread {
                thread_id: non_empty_trimmed(Some(&delivery.sender_thread_id))
                    .map(ToString::to_string),
                label,
            },
            agent_label: non_empty_trimmed(Some(&delivery.sender_agent_id))
                .map(format_agent_display_name),
            workspace_label: non_empty_trimmed(Some(&delivery.sender_workspace))
                .map(format_workspace_short),
            badges,
            body,
            default_expanded,
        }
    }
}

pub(crate) fn is_user_message_agent_card(
    message: &UserMessage,
    is_subagent_thread: bool,
    cx: &App,
) -> bool {
    let raw_text = message.content.to_markdown(cx);
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return false;
    }

    is_subagent_thread
        || message.agent_message_info().is_some()
        || parse_agent_message_xml(trimmed).is_some()
}

pub(crate) fn extract_user_message_card_body(
    message: &UserMessage,
    is_subagent_thread: bool,
    cx: &App,
) -> Option<String> {
    let raw_text = message.content.to_markdown(cx);
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return None;
    }

    if message.agent_message_info().is_some() {
        return Some(strip_known_envelope(trimmed));
    }

    if let Some(parsed) = parse_agent_message_xml(trimmed) {
        return Some(parsed.body);
    }

    if is_subagent_thread {
        return Some(trimmed.to_string());
    }

    None
}

pub(crate) fn extract_tool_call_card_body(tool_call: &ToolCall, cx: &App) -> Option<String> {
    if tool_call.is_subagent_steer() {
        let body = extract_subagent_steer_body(tool_call, cx);
        return (!body.trim().is_empty()).then_some(body);
    }
    if tool_call.is_message_thread() {
        let output_json = parse_tool_call_json_output(tool_call, cx);
        let output_error = output_json
            .as_ref()
            .and_then(|v| v.get("error"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let body = extract_message_thread_body(tool_call, output_error, cx);
        return (!body.trim().is_empty()).then_some(body);
    }
    if tool_call.is_create_thread() {
        let output_json = parse_tool_call_json_output(tool_call, cx);
        let output_warning = output_json
            .as_ref()
            .and_then(|v| v.get("warning"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let output_error = output_json
            .as_ref()
            .and_then(|v| v.get("error"))
            .and_then(Value::as_str)
            .and_then(|s| non_empty_trimmed(Some(s)));
        let body = extract_create_thread_body(tool_call, output_warning, output_error, cx);
        return (!body.trim().is_empty()).then_some(body);
    }
    None
}

fn extract_subagent_steer_body(tool_call: &ToolCall, cx: &App) -> String {
    if let Some(message) = tool_call
        .raw_input
        .as_ref()
        .and_then(|v| v.get("message"))
        .and_then(Value::as_str)
        .and_then(|s| non_empty_trimmed(Some(s)))
    {
        return message.to_string();
    }
    extract_tool_call_text_content(tool_call, cx)
}

fn extract_message_thread_body(
    tool_call: &ToolCall,
    output_error: Option<&str>,
    cx: &App,
) -> String {
    let message = tool_call
        .raw_input
        .as_ref()
        .and_then(|v| v.get("message"))
        .and_then(Value::as_str)
        .and_then(|s| non_empty_trimmed(Some(s)))
        .map(ToString::to_string)
        .unwrap_or_default();

    match (message.is_empty(), output_error) {
        (false, Some(error)) => format!("{message}\n\n> **Error:** {error}"),
        (false, None) => message,
        (true, Some(error)) => error.to_string(),
        (true, None) => extract_tool_call_text_content(tool_call, cx),
    }
}

fn extract_create_thread_body(
    tool_call: &ToolCall,
    output_warning: Option<&str>,
    output_error: Option<&str>,
    cx: &App,
) -> String {
    let mut parts = Vec::new();
    if let Some(prompt) = tool_call
        .raw_input
        .as_ref()
        .and_then(|v| v.get("prompt"))
        .and_then(Value::as_str)
        .and_then(|s| non_empty_trimmed(Some(s)))
    {
        parts.push(prompt.to_string());
    }
    if let Some(warning) = output_warning {
        parts.push(format!("> **Warning:** {warning}"));
    }
    if let Some(error) = output_error {
        parts.push(format!("> **Error:** {error}"));
    }
    if parts.is_empty() {
        extract_tool_call_text_content(tool_call, cx)
    } else {
        parts.join("\n\n")
    }
}

fn extract_tool_call_text_content(tool_call: &ToolCall, cx: &App) -> String {
    tool_call
        .content()
        .iter()
        .filter_map(|content| match content {
            acp_thread::ToolCallContent::Text { markdown, .. }
            | acp_thread::ToolCallContent::Other { markdown, .. } => {
                let text = markdown.read(cx).source().trim().to_string();
                (!text.is_empty()).then_some(text)
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn parse_tool_call_json_output(tool_call: &ToolCall, cx: &App) -> Option<Value> {
    if let Some(raw_output) = &tool_call.raw_output {
        if let Some(unwrapped) = unwrap_json_output_value(raw_output) {
            return Some(unwrapped);
        }
    }

    for content in tool_call.content() {
        let text = match content {
            acp_thread::ToolCallContent::Text { markdown, .. }
            | acp_thread::ToolCallContent::Other { markdown, .. } => {
                markdown.read(cx).source().trim()
            }
            _ => continue,
        };
        if text.starts_with('{') {
            if let Ok(parsed) = serde_json::from_str::<Value>(text) {
                if let Some(unwrapped) = unwrap_json_output_value(&parsed) {
                    return Some(unwrapped);
                }
            }
        }
    }

    None
}

fn unwrap_json_output_value(value: &Value) -> Option<Value> {
    match value {
        Value::Object(map) => {
            if map.contains_key("status")
                || map.contains_key("target_thread_id")
                || map.contains_key("delivery_status")
                || map.contains_key("pending_steers")
                || map.contains_key("error")
            {
                return Some(value.clone());
            }
            if let Some(inner_str) = map.get("result").and_then(Value::as_str) {
                if let Ok(inner) = serde_json::from_str::<Value>(inner_str.trim()) {
                    if inner.is_object() {
                        return Some(inner);
                    }
                }
            }
            if let Some(inner_obj) = map.get("result").filter(|v| v.is_object()) {
                return Some(inner_obj.clone());
            }
            None
        }
        Value::String(text) => serde_json::from_str::<Value>(text.trim())
            .ok()
            .filter(|v| v.is_object()),
        _ => None,
    }
}

pub(crate) fn strip_known_envelope(text: &str) -> String {
    let trimmed = text.trim();
    for tag in ["thread_message", "thread_reply", "subagent_result"] {
        if let Some((_, body)) = parse_single_xml_envelope(trimmed, tag) {
            return body;
        }
    }
    trimmed.to_string()
}

pub(crate) fn parse_agent_message_xml(text: &str) -> Option<AgentMessageCardModel> {
    let trimmed = text.trim();

    if let Some((attrs, body)) = parse_single_xml_envelope(trimmed, "thread_message") {
        let info = AgentMessageInfo {
            kind: AgentMessageKind::ThreadMessage,
            direction: AgentMessageDirection::Incoming,
            sender_kind: Some(AgentMessageSenderKind::PeerThread),
            sender_id: attr_value(&attrs, "from_thread_id"),
            sender_label: attr_value(&attrs, "from_title"),
            sender_agent: attr_value(&attrs, "from_agent"),
            sender_workspace: attr_value(&attrs, "from_workspace"),
            recipient_id: None,
            recipient_label: None,
            recipient_agent: None,
            delivery_mode: None,
            status: None,
            hop: attr_value(&attrs, "hop").and_then(|v| v.parse::<u8>().ok()),
            max_hops: attr_value(&attrs, "max_hops").and_then(|v| v.parse::<u8>().ok()),
            expect_reply: attr_value(&attrs, "expect_reply").as_deref() == Some("true"),
            interrupt: false,
        };
        return Some(AgentMessageCardModel::from_structured_info(
            info, body, None, None,
        ));
    }

    if let Some((attrs, body)) = parse_single_xml_envelope(trimmed, "thread_reply") {
        let info = AgentMessageInfo {
            kind: AgentMessageKind::ThreadReply,
            direction: AgentMessageDirection::Incoming,
            sender_kind: Some(AgentMessageSenderKind::PeerThread),
            sender_id: attr_value(&attrs, "from_thread_id"),
            sender_label: attr_value(&attrs, "from_title"),
            sender_agent: attr_value(&attrs, "from_agent"),
            sender_workspace: attr_value(&attrs, "from_workspace"),
            recipient_id: None,
            recipient_label: None,
            recipient_agent: None,
            delivery_mode: None,
            status: None,
            hop: attr_value(&attrs, "hop").and_then(|v| v.parse::<u8>().ok()),
            max_hops: attr_value(&attrs, "max_hops").and_then(|v| v.parse::<u8>().ok()),
            expect_reply: false,
            interrupt: false,
        };
        return Some(AgentMessageCardModel::from_structured_info(
            info, body, None, None,
        ));
    }

    if let Some((attrs, body)) = parse_single_xml_envelope(trimmed, "subagent_result") {
        let info = AgentMessageInfo {
            kind: AgentMessageKind::SubagentResult,
            direction: AgentMessageDirection::Incoming,
            sender_kind: Some(AgentMessageSenderKind::Subagent),
            sender_id: attr_value(&attrs, "session_id"),
            sender_label: attr_value(&attrs, "label"),
            sender_agent: None,
            sender_workspace: None,
            recipient_id: None,
            recipient_label: None,
            recipient_agent: None,
            delivery_mode: None,
            status: attr_value(&attrs, "status"),
            hop: None,
            max_hops: None,
            expect_reply: false,
            interrupt: false,
        };
        return Some(AgentMessageCardModel::from_structured_info(
            info, body, None, None,
        ));
    }

    if let Some(multi) = parse_multiple_subagent_results(trimmed) {
        return Some(multi);
    }

    None
}

fn parse_single_xml_envelope(text: &str, tag: &str) -> Option<(Vec<(String, String)>, String)> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    if !text.starts_with(&open_prefix) || !text.ends_with(&close_tag) {
        return None;
    }

    let after_name = &text[open_prefix.len()..];
    if !after_name.starts_with(|c: char| c.is_whitespace() || c == '>') {
        return None;
    }

    let open_end = find_tag_close(after_name)?;
    let attrs_str = &after_name[..open_end];
    let body_start = open_prefix.len() + open_end + 1;
    let body_end = text.len().checked_sub(close_tag.len())?;
    if body_start > body_end {
        return None;
    }

    let inner = &text[body_start..body_end];
    // Reject if the inner text contains another closing tag of the same name
    // (indicating multiple sibling envelopes rather than a single one).
    if inner.contains(&close_tag) {
        return None;
    }

    let attrs = parse_xml_attributes(attrs_str);
    Some((attrs, inner.trim().to_string()))
}

fn parse_multiple_subagent_results(text: &str) -> Option<AgentMessageCardModel> {
    if !text.starts_with("<subagent_result") || !text.ends_with("</subagent_result>") {
        return None;
    }

    let mut remaining = text;
    let mut blocks = Vec::new();
    while !remaining.is_empty() {
        remaining = remaining.trim_start();
        if remaining.is_empty() {
            break;
        }
        if !remaining.starts_with("<subagent_result") {
            return None;
        }
        let after_name = &remaining["<subagent_result".len()..];
        let open_end = find_tag_close(after_name)?;
        let attrs = parse_xml_attributes(&after_name[..open_end]);
        let body_start = "<subagent_result".len() + open_end + 1;
        let close_offset = remaining[body_start..].find("</subagent_result>")?;
        let body = remaining[body_start..body_start + close_offset]
            .trim()
            .to_string();
        blocks.push((attrs, body));
        remaining = &remaining[body_start + close_offset + "</subagent_result>".len()..];
    }

    if blocks.len() < 2 {
        return None;
    }

    let mut combined_body = String::new();
    let mut any_error = false;
    for (idx, (attrs, body)) in blocks.iter().enumerate() {
        if idx > 0 {
            combined_body.push_str("\n\n---\n\n");
        }
        let label = attr_value(attrs, "label").unwrap_or_else(|| "Subagent".to_string());
        let status = attr_value(attrs, "status").unwrap_or_else(|| "completed".to_string());
        if status.eq_ignore_ascii_case("error") || status.eq_ignore_ascii_case("failed") {
            any_error = true;
        }
        combined_body.push_str(&format!("**{label}** ({status})\n\n{body}"));
    }

    let count = blocks.len();
    let default_expanded = should_default_expand(AgentMessageKind::SubagentResult, &combined_body);
    Some(AgentMessageCardModel {
        kind: AgentMessageKind::SubagentResult,
        direction: AgentMessageDirection::Incoming,
        accent: if any_error {
            AgentMessageAccent::Error
        } else {
            AgentMessageAccent::Subagent
        },
        verb: "From",
        counterpart: AgentMessageCounterpart::Subagent {
            session_id: None,
            label: SharedString::from(format!("{count} Subagents")),
        },
        agent_label: None,
        workspace_label: None,
        badges: vec![AgentMessageBadge::new(
            format!("{count} results"),
            if any_error {
                AgentMessageBadgeTone::Warning
            } else {
                AgentMessageBadgeTone::Success
            },
        )],
        body: combined_body,
        default_expanded,
    })
}

fn find_tag_close(s: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    for (idx, ch) in s.char_indices() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == '>' => return Some(idx),
            None => {}
        }
    }
    None
}

fn parse_xml_attributes(input: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let name = input[name_start..i].to_string();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'=' {
            if i == name_start {
                i += 1;
            }
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        let raw_val = &input[val_start..i];
        if i < bytes.len() {
            i += 1;
        }
        if !name.is_empty() {
            attrs.push((name, unescape_xml_attr(raw_val)));
        }
    }

    attrs
}

fn attr_value(attrs: &[(String, String)], key: &str) -> Option<String> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| non_empty_trimmed(Some(v.as_str())).map(ToString::to_string))
}

fn unescape_xml_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(tail) = after.strip_prefix("&quot;") {
            out.push('"');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&apos;") {
            out.push('\'');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&lt;") {
            out.push('<');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&gt;") {
            out.push('>');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&amp;") {
            out.push('&');
            rest = tail;
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn should_default_expand(kind: AgentMessageKind, body: &str) -> bool {
    let lines = body.lines().count();
    let chars = body.chars().count();
    match kind {
        AgentMessageKind::SubagentResult => {
            lines <= MAX_RESULT_DEFAULT_EXPANDED_LINES && chars <= MAX_RESULT_DEFAULT_EXPANDED_CHARS
        }
        _ => lines <= MAX_DEFAULT_EXPANDED_LINES && chars <= MAX_DEFAULT_EXPANDED_CHARS,
    }
}

fn status_badge_from_str(status: &str) -> AgentMessageBadge {
    match status.trim().to_ascii_lowercase().as_str() {
        "completed" => AgentMessageBadge::new("Completed", AgentMessageBadgeTone::Success),
        "delivered" => AgentMessageBadge::new("Delivered", AgentMessageBadgeTone::Success),
        "sent_immediately" => AgentMessageBadge::new("Sent", AgentMessageBadgeTone::Success),
        "queued" => AgentMessageBadge::new("Queued", AgentMessageBadgeTone::Accent),
        "steered" => AgentMessageBadge::new("Steered", AgentMessageBadgeTone::Accent),
        "interrupted" => AgentMessageBadge::new("Interrupted", AgentMessageBadgeTone::Warning),
        "canceled" | "cancelled" => {
            AgentMessageBadge::new("Canceled", AgentMessageBadgeTone::Warning)
        }
        "error" | "failed" => AgentMessageBadge::new("Failed", AgentMessageBadgeTone::Error),
        other => AgentMessageBadge::new(other.to_string(), AgentMessageBadgeTone::Muted),
    }
}

fn delivery_mode_badge(mode: &str) -> Option<AgentMessageBadge> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "steer" => Some(AgentMessageBadge::new(
            "Steer",
            AgentMessageBadgeTone::Accent,
        )),
        "interrupt" => Some(AgentMessageBadge::new(
            "Interrupt",
            AgentMessageBadgeTone::Warning,
        )),
        _ => None,
    }
}

fn format_agent_display_name(raw: &str) -> SharedString {
    match raw.trim() {
        "zed" => SharedString::from("Zed Agent"),
        other => SharedString::from(other.to_string()),
    }
}

fn format_workspace_short(raw: &str) -> SharedString {
    let first = raw.split(',').next().unwrap_or(raw).trim();
    let leaf = first
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .filter(|segment| !segment.is_empty())
        .unwrap_or(first);
    SharedString::from(leaf.to_string())
}

fn short_thread_label(thread_id: &str) -> SharedString {
    let trimmed = thread_id.trim();
    let short: String = trimmed.chars().take(8).collect();
    if short.is_empty() {
        SharedString::from("Peer Thread")
    } else {
        SharedString::from(format!("Thread {short}"))
    }
}

fn non_empty_trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn truncate_single_line(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_thread_message_xml_with_escaped_attrs() {
        let raw = "<thread_message from_thread_id=\"tid-123\" from_title=\"Fix &quot;auth&quot; &amp; tests\" from_agent=\"zed\" from_workspace=\"/home/avi/zed\" hop=\"2\" max_hops=\"4\" expect_reply=\"true\">\nPlease verify the OAuth proxy.\n</thread_message>";
        let model = parse_agent_message_xml(raw).expect("should parse thread_message");
        assert_eq!(model.kind, AgentMessageKind::ThreadMessage);
        assert_eq!(model.direction, AgentMessageDirection::Incoming);
        assert_eq!(model.verb, "From");
        assert_eq!(
            model.counterpart,
            AgentMessageCounterpart::PeerThread {
                thread_id: Some("tid-123".to_string()),
                label: SharedString::from("Fix \"auth\" & tests"),
            }
        );
        assert_eq!(model.agent_label.as_deref(), Some("Zed Agent"));
        assert_eq!(model.workspace_label.as_deref(), Some("zed"));
        assert_eq!(model.body, "Please verify the OAuth proxy.");
        assert!(
            model
                .badges
                .iter()
                .any(|b| b.label.as_ref() == "Awaiting reply")
        );
        assert!(model.badges.iter().any(|b| b.label.as_ref() == "Hop 2/4"));
    }

    #[test]
    fn parses_thread_reply_xml() {
        let raw = "<thread_reply from_thread_id=\"tid-999\" from_title=\"Backend Thread\" from_agent=\"Google Antigravity\" from_workspace=\"/home/avi/aaro\" hop=\"2\" max_hops=\"4\">\nAll checks pass.\n</thread_reply>";
        let model = parse_agent_message_xml(raw).expect("should parse thread_reply");
        assert_eq!(model.kind, AgentMessageKind::ThreadReply);
        assert_eq!(model.verb, "Reply from");
        assert_eq!(
            model.counterpart,
            AgentMessageCounterpart::PeerThread {
                thread_id: Some("tid-999".to_string()),
                label: SharedString::from("Backend Thread"),
            }
        );
        assert_eq!(model.agent_label.as_deref(), Some("Google Antigravity"));
        assert_eq!(model.workspace_label.as_deref(), Some("aaro"));
        assert_eq!(model.body, "All checks pass.");
        assert!(model.badges.iter().any(|b| b.label.as_ref() == "Reply"));
    }

    #[test]
    fn parses_single_and_multiple_subagent_results() {
        let single = "<subagent_result session_id=\"sub-1\" label=\"Investigate tests\" status=\"completed\">\nFound 2 failing assertions.\n</subagent_result>";
        let model = parse_agent_message_xml(single).expect("should parse subagent_result");
        assert_eq!(model.kind, AgentMessageKind::SubagentResult);
        assert_eq!(
            model.counterpart,
            AgentMessageCounterpart::Subagent {
                session_id: Some(acp_v2::SessionId::new("sub-1")),
                label: SharedString::from("Investigate tests"),
            }
        );
        assert_eq!(model.body, "Found 2 failing assertions.");
        assert!(model.badges.iter().any(|b| b.label.as_ref() == "Completed"));

        let multi = "<subagent_result session_id=\"sub-1\" label=\"Worker A\" status=\"completed\">\nDone A\n</subagent_result>\n\n<subagent_result session_id=\"sub-2\" label=\"Worker B\" status=\"error\">\nFailed B\n</subagent_result>";
        let multi_model = parse_agent_message_xml(multi).expect("should parse multi results");
        assert_eq!(multi_model.kind, AgentMessageKind::SubagentResult);
        assert_eq!(multi_model.counterpart.label().as_ref(), "2 Subagents");
        assert_eq!(multi_model.accent, AgentMessageAccent::Error);
        assert!(multi_model.body.contains("**Worker A** (completed)"));
        assert!(multi_model.body.contains("**Worker B** (error)"));
    }

    #[test]
    fn strips_envelope_only_when_matching() {
        let wrapped =
            "<thread_message from_thread_id=\"a\" from_title=\"B\">\nHello\n</thread_message>";
        assert_eq!(strip_known_envelope(wrapped), "Hello");
        assert_eq!(strip_known_envelope("Plain text"), "Plain text");
    }

    #[test]
    fn distinguishes_user_and_parent_steers_from_structured_info() {
        let user_steer = AgentMessageInfo {
            kind: AgentMessageKind::SubagentSteer,
            direction: AgentMessageDirection::Incoming,
            sender_kind: Some(AgentMessageSenderKind::User),
            sender_id: None,
            sender_label: None,
            sender_agent: None,
            sender_workspace: None,
            recipient_id: None,
            recipient_label: None,
            recipient_agent: None,
            delivery_mode: None,
            status: None,
            hop: None,
            max_hops: None,
            expect_reply: false,
            interrupt: true,
        };
        let model = AgentMessageCardModel::from_structured_info(
            user_steer,
            "Stop and check tests".to_string(),
            None,
            None,
        );
        assert_eq!(model.counterpart, AgentMessageCounterpart::HumanUser);
        assert_eq!(model.accent, AgentMessageAccent::UserSteer);
        assert!(model.badges.iter().any(|b| b.label.as_ref() == "Interrupt"));

        let parent_steer = AgentMessageInfo {
            kind: AgentMessageKind::SubagentSteer,
            direction: AgentMessageDirection::Incoming,
            sender_kind: Some(AgentMessageSenderKind::ParentAgent),
            sender_id: Some("parent-1".to_string()),
            sender_label: Some("Main Refactor".to_string()),
            sender_agent: None,
            sender_workspace: None,
            recipient_id: None,
            recipient_label: None,
            recipient_agent: None,
            delivery_mode: None,
            status: None,
            hop: None,
            max_hops: None,
            expect_reply: false,
            interrupt: false,
        };
        let parent_model = AgentMessageCardModel::from_structured_info(
            parent_steer,
            "Also update docs".to_string(),
            None,
            None,
        );
        assert_eq!(
            parent_model.counterpart,
            AgentMessageCounterpart::ParentThread {
                session_id: Some(acp_v2::SessionId::new("parent-1")),
                label: SharedString::from("Main Refactor"),
            }
        );
        assert_eq!(parent_model.accent, AgentMessageAccent::Parent);
        assert!(
            parent_model
                .badges
                .iter()
                .any(|b| b.label.as_ref() == "Steer")
        );
    }

    #[test]
    fn unwraps_direct_and_string_wrapped_tool_outputs() {
        let direct = serde_json::json!({
            "status": "delivered",
            "target_thread_id": "abc",
            "target_title": "Alpha",
            "delivery_status": "queued"
        });
        assert_eq!(unwrap_json_output_value(&direct), Some(direct.clone()));

        let wrapped = serde_json::json!({
            "result": serde_json::to_string(&direct).unwrap()
        });
        assert_eq!(unwrap_json_output_value(&wrapped), Some(direct));
    }

    #[test]
    fn parse_xml_attributes_terminates_on_malformed_delimiters() {
        let attrs =
            parse_xml_attributes(r#"from_thread_id="abc" / bare=unquoted / utf8=— / status="ok""#);
        assert_eq!(attr_value(&attrs, "from_thread_id").as_deref(), Some("abc"));
        assert_eq!(attr_value(&attrs, "status").as_deref(), Some("ok"));
    }
}
