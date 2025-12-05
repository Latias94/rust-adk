use crate::artifact::ArtifactStore;
use crate::error::{AdkError, AdkResult};
use crate::event::Event;
use crate::invocation::InvocationContext;
use async_trait::async_trait;
use base64::Engine;
use siumai::types::{ContentPart, MediaSource, MessageContent};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::info;
use uuid::Uuid;

/// 插件接口，用于在不侵入核心逻辑的前提下扩展行为。
///
/// 当前阶段提供三个挂点：
/// - before_run: 调用开始前，通常用于打点、注入 metadata 等
/// - after_run: 调用结束后，通常用于汇总日志、上报指标等
/// - on_event: 每个事件产生后（写入 Session 之前）调用，可用于过滤或增强事件
#[async_trait]
pub trait Plugin: Send + Sync {
    async fn before_run(&self, _ctx: &mut InvocationContext) -> AdkResult<()> {
        Ok(())
    }

    async fn after_run(&self, _ctx: &InvocationContext) -> AdkResult<()> {
        Ok(())
    }

    async fn on_event(&self, _ctx: &InvocationContext, _event: &mut Event) -> AdkResult<()> {
        Ok(())
    }
}

pub type Plugins = Vec<Arc<dyn Plugin>>;

/// 解析 `transfer_to_agent` 工具结果并设置 `event.actions.transfer_to_agent` 的插件。
///
/// 使用约定：
/// - 模型通过调用工具 `transfer_to_agent` 表示希望切换到其他 Agent。
/// - 工具应返回形如 { "agent": "target_name", "input": "...(可选)" } 的 JSON。
/// - 本插件会从工具结果中读取 agent，并写入 `event.actions.transfer_to_agent`。
pub struct TransferToAgentPlugin;

#[async_trait]
impl Plugin for TransferToAgentPlugin {
    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        // 已经有 transfer_to_agent 的话不重复设置
        if event.actions.transfer_to_agent.is_some() {
            return Ok(());
        }

        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult {
                tool_name, output, ..
            } = part
            {
                if tool_name != "transfer_to_agent" {
                    continue;
                }

                // 工具结果转换为 JSON，再解析出 agent / input
                let value = output.to_json_value();

                #[derive(serde::Deserialize)]
                struct TransferResult {
                    agent: String,
                    #[serde(default)]
                    input: Option<String>,
                }

                let parsed: TransferResult =
                    serde_json::from_value(value.clone()).map_err(|e| {
                        AdkError::Config(format!("Invalid transfer_to_agent result payload: {e}"))
                    })?;

                if parsed.agent.trim().is_empty() {
                    return Err(AdkError::Config(
                        "transfer_to_agent.agent must not be empty".to_string(),
                    ));
                }

                event.actions.transfer_to_agent = Some(parsed.agent);

                // 可选：把 input 放入 state_delta，供后续使用
                if let Some(input) = parsed.input {
                    event.actions.state_delta.insert(
                        "transfer_input".to_string(),
                        serde_json::Value::String(input),
                    );
                }
            }
        }

        Ok(())
    }
}

/// Memory tool plugin: interprets the result of the built-in `set_memory` tool
/// and writes it into `event.actions.state_delta`, so it is later applied to
/// `Session.state` by the runner.
pub struct MemoryToolPlugin;

#[async_trait]
impl Plugin for MemoryToolPlugin {
    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult {
                tool_name, output, ..
            } = part
            {
                let name = tool_name.as_str();

                match name {
                    "set_memory" => {
                        let value = output.to_json_value();

                        #[derive(serde::Deserialize)]
                        struct SetMemoryResult {
                            key: String,
                            value: String,
                        }

                        let parsed: SetMemoryResult = serde_json::from_value(value.clone())
                            .map_err(|e| {
                                AdkError::Config(format!("Invalid set_memory result payload: {e}"))
                            })?;

                        if parsed.key.trim().is_empty() {
                            return Err(AdkError::Config(
                                "set_memory.key must not be empty".to_string(),
                            ));
                        }

                        event
                            .actions
                            .state_delta
                            .insert(parsed.key, serde_json::Value::String(parsed.value));
                    }
                    "set_profile" => {
                        let value = output.to_json_value();

                        #[derive(serde::Deserialize)]
                        struct SetProfileResult {
                            #[serde(default)]
                            name: Option<String>,
                            #[serde(default)]
                            goal: Option<String>,
                            #[serde(default)]
                            level: Option<String>,
                        }

                        let parsed: SetProfileResult = serde_json::from_value(value.clone())
                            .map_err(|e| {
                                AdkError::Config(format!("Invalid set_profile result payload: {e}"))
                            })?;

                        if let Some(name) = parsed.name {
                            event.actions.state_delta.insert(
                                "profile:name".to_string(),
                                serde_json::Value::String(name),
                            );
                        }
                        if let Some(goal) = parsed.goal {
                            event.actions.state_delta.insert(
                                "profile:goal".to_string(),
                                serde_json::Value::String(goal),
                            );
                        }
                        if let Some(level) = parsed.level {
                            event.actions.state_delta.insert(
                                "profile:level".to_string(),
                                serde_json::Value::String(level),
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        Ok(())
    }
}

/// Control tool plugin: interprets built-in control tools such as
/// `exit_loop`, `escalate`, and `get_user_choice` and updates `EventActions`.
pub struct ControlToolPlugin;

#[async_trait]
impl Plugin for ControlToolPlugin {
    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult {
                tool_name, output, ..
            } = part
            {
                let name = tool_name.as_str();

                match name {
                    "exit_loop" => {
                        // Simple control: mark exit_run = true
                        event.actions.exit_run = true;
                    }
                    "escalate" => {
                        // LoopAgent/上层 orchestrator 用的升级信号：标记 escalate，
                        // 并通常提前结束当前 Runner 调用。
                        event.actions.escalate = true;
                        event.actions.exit_run = true;
                    }
                    "get_user_choice" => {
                        // Interpret tool output as `{ "options": [...], "prompt": "..." }`
                        let value = output.to_json_value();

                        #[derive(serde::Deserialize)]
                        struct UserChoiceResult {
                            options: Vec<String>,
                            #[serde(default)]
                            prompt: Option<String>,
                        }

                        let parsed: UserChoiceResult = serde_json::from_value(value.clone())
                            .map_err(|e| {
                                AdkError::Config(format!(
                                    "Invalid get_user_choice result payload: {e}"
                                ))
                            })?;

                        if parsed.options.is_empty() {
                            return Err(AdkError::Config(
                                "get_user_choice.options must not be empty".to_string(),
                            ));
                        }

                        event.actions.awaiting_user_choice = true;
                        event.actions.exit_run = true;
                        event.actions.state_delta.insert(
                            "user_choice_pending".to_string(),
                            serde_json::json!({
                                "options": parsed.options,
                                "prompt": parsed.prompt,
                            }),
                        );
                    }
                    _ => {}
                }
            }
        }

        Ok(())
    }
}

/// Tool confirmation plugin: interprets the result of the built-in
/// `request_tool_confirmation` tool and writes a pending confirmation
/// descriptor into `event.actions.state_delta`.
///
/// 该插件的约定：
/// - 当 Agent 调用 `request_tool_confirmation` 时，表示希望宿主在执行某个工具前
///   进行显式用户确认；
/// - 插件会设置：
///   - `awaiting_user_choice = true`；
///   - `exit_run = true`；
///   - `state_delta["tool_confirmation_pending"] = { tool_name, hint, tool_args }`；
/// - 宿主随后可通过 `PendingToolConfirmation` 读取这一状态，并在用户确认后决定
///   是否执行对应工具。
pub struct ToolConfirmationPlugin;

#[async_trait]
impl Plugin for ToolConfirmationPlugin {
    async fn on_event(&self, ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult {
                tool_name, output, ..
            } = part
            {
                if tool_name != "request_tool_confirmation" {
                    continue;
                }

                let value = output.to_json_value();

                #[derive(serde::Deserialize)]
                struct RequestToolConfirmationResult {
                    tool_name: String,
                    #[serde(default)]
                    hint: String,
                    #[serde(default)]
                    tool_args: serde_json::Value,
                }

                let parsed: RequestToolConfirmationResult = serde_json::from_value(value.clone())
                    .map_err(|e| {
                    AdkError::Config(format!(
                        "Invalid request_tool_confirmation result payload: {e}"
                    ))
                })?;

                if parsed.tool_name.trim().is_empty() {
                    return Err(AdkError::Config(
                        "request_tool_confirmation.tool_name must not be empty".to_string(),
                    ));
                }

                event.actions.awaiting_user_choice = true;
                event.actions.exit_run = true;
                event.actions.state_delta.insert(
                    "tool_confirmation_pending".to_string(),
                    serde_json::json!({
                        "agent_name": ctx.agent_name,
                        "tool_name": parsed.tool_name,
                        "hint": parsed.hint,
                        "tool_args": parsed.tool_args,
                    }),
                );
            }
        }

        Ok(())
    }
}

/// Artifact injection plugin: interprets the result of the built-in
/// `load_text_artifact` tool and writes a small injection descriptor into
/// `event.actions.state_delta`.
///
/// The runner can then read this descriptor from `Session.state` before the
/// next invocation and prepend the loaded artifact content to the user input.
pub struct ArtifactInjectionPlugin;

#[async_trait]
impl Plugin for ArtifactInjectionPlugin {
    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult {
                tool_name, output, ..
            } = part
            {
                if tool_name != "load_text_artifact" {
                    continue;
                }

                let value = output.to_json_value();

                #[derive(serde::Deserialize)]
                struct LoadTextArtifactResult {
                    name: String,
                    found: bool,
                    #[serde(default)]
                    content: Option<String>,
                }

                let parsed: LoadTextArtifactResult = serde_json::from_value(value.clone())
                    .map_err(|e| {
                        AdkError::Config(format!("Invalid load_text_artifact result payload: {e}"))
                    })?;

                if !parsed.found {
                    // Nothing to inject if the artifact was not found.
                    continue;
                }

                let Some(content) = parsed.content else {
                    continue;
                };

                event.actions.state_delta.insert(
                    "artifact_injection".to_string(),
                    serde_json::json!({
                        "name": parsed.name,
                        "content": content,
                    }),
                );
            }
        }

        Ok(())
    }
}

/// Code execution artifact plugin: save any text-based file outputs attached
/// to model responses as artifacts via an [`ArtifactStore`].
///
/// 设计目标：
/// - 不侵入代码执行器本身，仅依赖 `CodeExecutionResponseProcessor` 把输出文件
///   以 `ContentPart::File` 的形式挂在模型响应上；
/// - 仅处理 `media_type` 以 `text/` 开头且来源为 base64 的文件，其它类型文件由
///   宿主自行决定如何处理；
/// - 将保存结果以简单的 key 写入 `event.actions.state_delta`：
///   - `code_execution_artifacts`：数组，每个元素包含 `name` / `uri` / `version`。
pub struct CodeExecutionArtifactPlugin {
    store: Arc<dyn ArtifactStore>,
}

impl CodeExecutionArtifactPlugin {
    pub fn new(store: Arc<dyn ArtifactStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Plugin for CodeExecutionArtifactPlugin {
    async fn on_event(&self, ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        let mut saved = Vec::new();

        for part in parts {
            if let ContentPart::File {
                source,
                media_type,
                filename,
            } = part
            {
                // 只处理 text/* 类型的文件，其它类型（如图片、二进制）交给宿主处理。
                if !media_type.starts_with("text/") {
                    continue;
                }

                let name = match filename.as_deref() {
                    Some(n) if !n.is_empty() => n.to_string(),
                    _ => continue,
                };

                // 仅处理 base64 源，避免对 URL/Binary 做不合适的解码。
                let base64_data = match source {
                    MediaSource::Base64 { data } => data.clone(),
                    _ => continue,
                };

                // 尝试按 UTF-8 文本解码；失败时跳过该文件。
                let bytes = match base64::engine::general_purpose::STANDARD.decode(base64_data) {
                    Ok(b) => b,
                    Err(e) => {
                        tracing::warn!(
                            "CodeExecutionArtifactPlugin: failed to decode base64 for file `{}`: {e}",
                            name
                        );
                        continue;
                    }
                };
                let text = String::from_utf8_lossy(&bytes).to_string();

                let meta = self
                    .store
                    .save_text(&ctx.app_name, &ctx.user_id, &ctx.session_id, &name, &text)
                    .await?;

                saved.push(serde_json::json!({
                    "name": meta.name,
                    "uri": meta.uri,
                    "version": meta.version,
                    "size_bytes": meta.size_bytes,
                }));
            }
        }

        if !saved.is_empty() {
            event.actions.state_delta.insert(
                "code_execution_artifacts".to_string(),
                serde_json::Value::Array(saved),
            );
        }

        Ok(())
    }
}

/// Model response tool plugin: interprets the result of the built-in
/// `set_model_response` tool and writes the structured payload into
/// `event.actions.state_delta["model_response"]`.
///
/// 设计目的（对齐 Python ADK `_OutputSchemaRequestProcessor` + `SetModelResponseTool`）：  
/// - 当模型调用 `set_model_response` 工具提交最终结构化回答时，将该 JSON 结果保存到
///   会话状态中，方便宿主读取；  
/// - 同时将当前事件标记为最终响应（`event.final_response = true`），便于消费端识别。
pub struct ModelResponseToolPlugin;

#[async_trait]
impl Plugin for ModelResponseToolPlugin {
    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult {
                tool_name, output, ..
            } = part
            {
                if tool_name != "set_model_response" {
                    continue;
                }

                // 直接将工具输出转换为 JSON 并写入 state_delta["model_response"]
                let value = output.to_json_value();
                event
                    .actions
                    .state_delta
                    .insert("model_response".to_string(), value);
                // 将本事件标记为最终响应，方便调用方识别
                event.final_response = true;
            }
        }

        Ok(())
    }
}

/// 基础遥测插件：记录每次调用的事件数量、各 Agent 事件分布以及 transfer 次数，
/// 在调用结束时输出一条简要日志。
pub struct BasicTelemetryPlugin {
    inner: Mutex<HashMap<Uuid, InvocationMetrics>>,
}

#[derive(Debug)]
struct InvocationMetrics {
    start: Instant,
    total_events: u64,
    per_agent_events: HashMap<String, u64>,
    transfer_count: u64,
}

impl BasicTelemetryPlugin {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl Plugin for BasicTelemetryPlugin {
    async fn before_run(&self, ctx: &mut InvocationContext) -> AdkResult<()> {
        if let Ok(mut guard) = self.inner.lock() {
            guard.insert(
                ctx.invocation_id,
                InvocationMetrics {
                    start: Instant::now(),
                    total_events: 0,
                    per_agent_events: HashMap::new(),
                    transfer_count: 0,
                },
            );
        } else {
            // 遥测属于“尽力而为”，不应因为内部锁问题影响主流程。
            tracing::warn!(
                "BasicTelemetryPlugin: failed to lock metrics mutex in before_run (poisoned)"
            );
        }
        Ok(())
    }

    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!(
                    "BasicTelemetryPlugin: failed to lock metrics mutex in on_event: {e}"
                );
                return Ok(());
            }
        };
        let Some(metrics) = guard.get_mut(&event.invocation_id) else {
            return Ok(());
        };

        metrics.total_events += 1;
        *metrics
            .per_agent_events
            .entry(event.author.clone())
            .or_insert(0) += 1;

        if event.actions.transfer_to_agent.is_some() {
            metrics.transfer_count += 1;
        }

        Ok(())
    }

    async fn after_run(&self, ctx: &InvocationContext) -> AdkResult<()> {
        let metrics_opt = match self.inner.lock() {
            Ok(mut guard) => guard.remove(&ctx.invocation_id),
            Err(e) => {
                tracing::warn!(
                    "BasicTelemetryPlugin: failed to lock metrics mutex in after_run: {e}"
                );
                None
            }
        };

        if let Some(metrics) = metrics_opt {
            let duration = metrics.start.elapsed();
            info!(
                target: "rust_adk::telemetry",
                "Invocation {} for app={} user={} session={} finished in {:?}: total_events={}, llm_calls_estimate={}, transfer_count={}, agents={:?}",
                ctx.invocation_id,
                ctx.app_name,
                ctx.user_id,
                ctx.session_id,
                duration,
                metrics.total_events,
                metrics.total_events, // 近似估算：按事件数
                metrics.transfer_count,
                metrics.per_agent_events,
            );
        }

        Ok(())
    }
}

/// 工具级遥测插件：统计每次调用中各工具被调用的次数，并在结束时输出汇总日志。
///
/// 设计目标：
/// - 不修改核心行为，仅做观察与记录；
/// - 统计粒度：按 invocation + tool_name 维度聚合；
/// - 对 host 透明：通过 `tracing` 日志输出，方便后续接入 metrics 系统。
pub struct ToolMetricsPlugin {
    inner: Mutex<HashMap<Uuid, ToolMetrics>>,
}

#[derive(Debug, Default)]
struct ToolMetrics {
    total_tool_events: u64,
    per_tool_calls: HashMap<String, u64>,
}

impl ToolMetricsPlugin {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl Plugin for ToolMetricsPlugin {
    async fn before_run(&self, ctx: &mut InvocationContext) -> AdkResult<()> {
        if let Ok(mut guard) = self.inner.lock() {
            guard.insert(ctx.invocation_id, ToolMetrics::default());
        } else {
            tracing::warn!(
                "ToolMetricsPlugin: failed to lock metrics mutex in before_run (poisoned)"
            );
        }
        Ok(())
    }

    async fn on_event(&self, _ctx: &InvocationContext, event: &mut Event) -> AdkResult<()> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!("ToolMetricsPlugin: failed to lock metrics mutex in on_event: {e}");
                return Ok(());
            }
        };
        let Some(metrics) = guard.get_mut(&event.invocation_id) else {
            return Ok(());
        };

        let content = match &event.content {
            Some(c) => c,
            None => return Ok(()),
        };

        let parts = match content {
            MessageContent::MultiModal(parts) => parts,
            MessageContent::Text(_) => return Ok(()),
        };

        for part in parts {
            if let ContentPart::ToolResult { tool_name, .. } = part {
                metrics.total_tool_events += 1;
                *metrics
                    .per_tool_calls
                    .entry(tool_name.to_string())
                    .or_insert(0) += 1;
            }
        }

        Ok(())
    }

    async fn after_run(&self, ctx: &InvocationContext) -> AdkResult<()> {
        let metrics_opt = match self.inner.lock() {
            Ok(mut guard) => guard.remove(&ctx.invocation_id),
            Err(e) => {
                tracing::warn!("ToolMetricsPlugin: failed to lock metrics mutex in after_run: {e}");
                None
            }
        };

        if let Some(metrics) = metrics_opt {
            info!(
                target: "rust_adk::telemetry",
                "Tool metrics for invocation {} in app={} user={} session={}: total_tool_events={}, per_tool_calls={:?}",
                ctx.invocation_id,
                ctx.app_name,
                ctx.user_id,
                ctx.session_id,
                metrics.total_tool_events,
                metrics.per_tool_calls,
            );
        }

        Ok(())
    }
}
