use crate::error::{AdkError, AdkResult};
use serde::{Deserialize, Serialize};
use siumai::types::{ContentPart, MessageContent};
use uuid::Uuid;

/// 事件动作，描述一次模型或工具调用产生的副作用
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EventActions {
    /// 简单状态增量，后续可以接 Session 机制
    pub state_delta: serde_json::Map<String, serde_json::Value>,
    /// 转移到其他 Agent 的指令（多 Agent 系统使用）
    pub transfer_to_agent: Option<String>,
    /// 是否请求提前结束当前调用（例如 `exit_loop` 工具）
    pub exit_run: bool,
    /// 是否需要用户选择（例如 `get_user_choice` 工具）
    pub awaiting_user_choice: bool,
    /// 是否请求“升级”当前任务，由外层 Loop/Flow 决定如何处理（例如 LoopAgent 结束循环）。
    ///
    /// 对齐 Python ADK 中 `event.actions.escalate` 的语义：当某个子 Agent 认为当前
    /// 循环应该结束并交由上层处理时，可以设置该标志。典型用法是由内置 `escalate`
    /// 工具 + [`ControlToolPlugin`] 设置。
    #[serde(default)]
    pub escalate: bool,
}

impl EventActions {
    /// Merge another `EventActions` into this one.
    ///
    /// 合并语义（方便在未来支持“并行工具调用 + 合并事件”时复用）：
    /// - `state_delta`：按 key 覆盖合并，后者优先；
    /// - `transfer_to_agent`：如果对方有值，则覆盖本值（后者优先）；
    /// - `exit_run` / `awaiting_user_choice` / `escalate`：逻辑或（只要任一为 true 即为 true）。
    pub fn merge_from(&mut self, other: &EventActions) {
        // Merge state_delta (shallow map merge, other overrides).
        for (k, v) in &other.state_delta {
            self.state_delta.insert(k.clone(), v.clone());
        }

        // Prefer the latest non-empty transfer target.
        if let Some(target) = &other.transfer_to_agent {
            self.transfer_to_agent = Some(target.clone());
        }

        // Control flags: once any tool requests它们就应当生效。
        self.exit_run = self.exit_run || other.exit_run;
        self.awaiting_user_choice = self.awaiting_user_choice || other.awaiting_user_choice;
        self.escalate = self.escalate || other.escalate;
    }
}

/// 对话过程中的一条事件记录
///
/// 当前版本只覆盖最基础字段，后续可以逐步对齐 python ADK 的 Event 模型。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    /// 事件唯一 ID
    pub id: Uuid,
    /// 当前调用的 ID（单次 run 的标识）
    pub invocation_id: Uuid,
    /// 作者："user" 或 agent 名称
    pub author: String,
    /// 是否为部分响应（流式时使用）
    pub partial: bool,
    /// 是否为本次调用的最终响应
    pub final_response: bool,
    /// 模型或工具返回的内容
    pub content: Option<MessageContent>,
    /// 动作信息（状态变更等）
    pub actions: EventActions,
    /// IDs of long-running tool calls associated with this event (if any).
    ///
    /// 对齐 Python ADK `Event.long_running_tool_ids` 概念，用于标记哪些工具调用是
    /// 长耗时操作，方便会话服务或宿主在暂停/恢复调用时做特殊处理。
    #[serde(default)]
    pub long_running_tool_ids: Vec<String>,
}

impl Event {
    pub fn new_model_event(
        invocation_id: Uuid,
        agent_name: &str,
        content: MessageContent,
        final_response: bool,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            invocation_id,
            author: agent_name.to_string(),
            partial: !final_response,
            final_response,
            content: Some(content),
            actions: EventActions::default(),
            long_running_tool_ids: Vec::new(),
        }
    }

    pub fn new_tool_event(invocation_id: Uuid, agent_name: &str, content: MessageContent) -> Self {
        Self {
            id: Uuid::new_v4(),
            invocation_id,
            author: agent_name.to_string(),
            partial: false,
            final_response: false,
            content: Some(content),
            actions: EventActions::default(),
            long_running_tool_ids: Vec::new(),
        }
    }

    /// Merge multiple tool events for the same invocation/agent into one.
    ///
    /// 设计用途：对齐 Python ADK `merge_parallel_function_response_events` 的语义，
    /// 便于在未来支持“并行工具调用 + 合并后的单一事件”：
    /// - `content`：将所有事件中的 `ContentPart` 依次拼接成一个 MultiModal；
    /// - `actions`：通过 [`EventActions::merge_from`] 合并（state_delta / 控制标志等）；
    /// - 其它字段（invocation_id/author/branch 等）以第一个事件为基准。
    ///
    /// 当前实现不在内部自动调用该方法，主要为宿主或后续并行执行器提供复用能力。
    pub fn merge_tool_events(events: &[Event]) -> AdkResult<Event> {
        if events.is_empty() {
            return Err(AdkError::Internal(
                "merge_tool_events: events list must not be empty".to_string(),
            ));
        }

        let base = &events[0];

        // 合并 content parts
        let mut merged_parts: Vec<ContentPart> = Vec::new();
        for e in events {
            if let Some(content) = &e.content {
                match content {
                    MessageContent::MultiModal(parts) => {
                        merged_parts.extend(parts.clone());
                    }
                    MessageContent::Text(text) => {
                        if !text.is_empty() {
                            merged_parts.push(ContentPart::Text { text: text.clone() });
                        }
                    }
                }
            }
        }

        let merged_content = if merged_parts.is_empty() {
            None
        } else {
            Some(MessageContent::MultiModal(merged_parts))
        };

        // 合并 actions
        let mut merged_actions = EventActions::default();
        for e in events {
            merged_actions.merge_from(&e.actions);
        }

        // partial / final_response：工具事件通常是非最终响应，但这里仍按“任一 partial 即 partial；全部 final 才 final”处理。
        let partial = events.iter().any(|e| e.partial);
        let final_response = events.iter().all(|e| e.final_response);

        // 合并 long_running_tool_ids（去重留给上层，如有需要）
        let mut merged_long_running_ids: Vec<String> = Vec::new();
        for e in events {
            for id in &e.long_running_tool_ids {
                merged_long_running_ids.push(id.clone());
            }
        }

        Ok(Event {
            id: Uuid::new_v4(),
            invocation_id: base.invocation_id,
            author: base.author.clone(),
            partial,
            final_response,
            content: merged_content,
            actions: merged_actions,
            long_running_tool_ids: merged_long_running_ids,
        })
    }
}

/// 简单的事件流类型别名，后续可以切换为真正的 Stream
pub type EventList = Vec<AdkResult<Event>>;

/// Helper: extract the final model text response from a list of events.
///
/// 约定：
/// - 优先从末尾开始查找 `final_response == true` 且带文本内容的事件；
/// - 如果找不到这样的事件，则回退为“从末尾起第一个带文本内容的事件”；
/// - 仅考虑成功事件（`Ok(Event)`），忽略错误。
///
/// 这使得诸如 Flow 和 Evaluation 等模块在提取“最终回答”时，语义保持一致，
/// 并利用 Runner / 插件已经标记好的 `final_response` 标志。
pub fn final_text_from_events(events: &[AdkResult<Event>]) -> Option<String> {
    // 优先查找 final_response 事件
    for evt_res in events.iter().rev() {
        if let Ok(evt) = evt_res {
            if !evt.final_response {
                continue;
            }
            if let Some(content) = &evt.content {
                if let Some(text) = content.text() {
                    return Some(text.to_string());
                }
            }
        }
    }

    // 回退：查找最后一个带文本内容的事件
    for evt_res in events.iter().rev() {
        if let Ok(evt) = evt_res {
            if let Some(content) = &evt.content {
                if let Some(text) = content.text() {
                    return Some(text.to_string());
                }
            }
        }
    }
    None
}
