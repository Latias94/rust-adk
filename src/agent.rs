use crate::error::{AdkError, AdkResult};
use crate::event::{Event, EventList};
use crate::pipeline::{
    CodeExecutionRequestProcessor, CodeExecutionResponseProcessor, IdentityProcessor,
    MemoryPreloadProcessor, PlanReactFinalAnswerProcessor, ProfileContextProcessor,
    RequestProcessor, ResponseProcessor, SystemInstructionProcessor,
};
use crate::tool::{Tool, ToolContext};
use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use siumai::traits::ChatCapability;
use siumai::types::{
    ChatMessage, ChatStreamEvent, ContentPart, MessageContent, Tool as SiumaiTool,
};
use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

/// Hook interface for intercepting tool invocations at the agent level.
///
/// 设计目标（轻量版对齐 Python ADK `functions.py` 中的 before/after/error 回调）：
/// - `before_tool`：在实际调用工具前运行，可以修改参数，或直接返回一个替代结果；
/// - `after_tool`：在工具成功返回后运行，可以就地修改结果；
/// - `on_tool_error`：当工具报错时运行，可以选择返回一个替代结果以“吞掉”错误。
///
/// 默认实现全部为 no‑op，方便按需实现其中一部分。
#[async_trait]
pub trait ToolHook: Send + Sync {
    /// Called before the tool is invoked.
    ///
    /// - 可以修改 `args`（用于注入默认参数、补充上下文等）；
    /// - 返回 `Ok(Some(json))` 时将**跳过实际工具调用**，直接把该 JSON 当作工具结果；
    /// - 返回 `Ok(None)` 时继续后续 hook 或真正调用工具。
    async fn before_tool(
        &self,
        _ctx: &crate::invocation::InvocationContext,
        _tool: &dyn Tool,
        _tool_ctx: &ToolContext<'_>,
        _args: &mut JsonValue,
    ) -> AdkResult<Option<JsonValue>> {
        Ok(None)
    }

    /// Called after the tool has successfully returned a JSON result.
    ///
    /// - 可以就地修改 `result`，例如裁剪字段、补充元数据等；
    /// - 返回错误会终止当前工具调用，并把错误传递给调用方。
    async fn after_tool(
        &self,
        _ctx: &crate::invocation::InvocationContext,
        _tool: &dyn Tool,
        _tool_ctx: &ToolContext<'_>,
        _args: &JsonValue,
        _result: &mut JsonValue,
    ) -> AdkResult<()> {
        Ok(())
    }

    /// Called when the tool invocation fails with an [`AdkError`].
    ///
    /// - 可以记录日志、打点或将错误转换为用户可见的 JSON 结果；
    /// - 返回 `Ok(Some(json))` 时会**用该 JSON 替代错误**，视为工具成功；
    /// - 返回 `Ok(None)` 时保留原错误并向外传播。
    async fn on_tool_error(
        &self,
        _ctx: &crate::invocation::InvocationContext,
        _tool: &dyn Tool,
        _tool_ctx: &ToolContext<'_>,
        _args: &JsonValue,
        _error: &AdkError,
    ) -> AdkResult<Option<JsonValue>> {
        Ok(None)
    }
}

/// Agent 指令配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionConfig {
    /// 静态系统指令
    pub system: Option<String>,
}

impl Default for InstructionConfig {
    fn default() -> Self {
        Self { system: None }
    }
}

/// Abstract agent interface used by the runner.
///
/// 设计目标：
/// - 为未来的多种 Agent 类型（如 LlmAgent、LoopAgent、SequentialAgent 等）提供统一
///   的调度接口；
/// - 保持对象安全，便于在 Runner 中以 `Arc<dyn Agent>` 的形式持有根 Agent；
/// - 不直接暴露底层模型客户端类型，而是通过 `&dyn ChatCapability` 进行调用。
pub trait Agent: Any + Send + Sync {
    /// Logical agent name (unique within an app).
    fn name(&self) -> &str;

    /// Human-friendly description.
    fn description(&self) -> &str;

    /// Optional model hint (for host-side routing).
    ///
    /// Runner / 应用层可以利用该字段选择不同的模型客户端，例如：
    /// - `"fast"` / `"deep"` 之类的逻辑别名；
    /// - 或者直接使用具体模型名 `"gpt-5"`。
    fn model_hint(&self) -> Option<&str> {
        None
    }

    /// Find an agent by name within this agent tree (including self).
    ///
    /// 复合 Agent（如包含子 Agent 的 LlmAgent 或未来的 LoopAgent）应在内部按名称递归
    /// 查找；简单 Agent 可以只在名称相等时返回自身。
    fn find_agent_dyn(&self, name: &str) -> Option<&dyn Agent>;

    /// Expose a `Any` view of this agent for downcasting.
    ///
    /// 仅在少数需要访问具体实现类型的辅助函数中使用（例如针对 `LlmAgent` 的特殊逻辑），
    /// 常规调度请优先使用其它接口。
    fn as_any(&self) -> &dyn Any;

    /// Run the agent as an event stream with the given invocation context.
    ///
    /// - `client`：底层 LLM 客户端，以 trait object 形式传入；
    /// - `ctx`：携带 app/user/session/run_config 等调用信息；
    /// - `user_message`：当前轮的用户消息（通常由 Runner 构造）。
    fn run_stream_with_ctx<'a>(
        &'a self,
        client: &'a dyn ChatCapability,
        ctx: crate::invocation::InvocationContext,
        user_message: ChatMessage,
    ) -> BoxStream<'a, AdkResult<Event>>;
}

/// 单 Agent，基于一个 ChatCapability 客户端和一组工具
#[derive(Clone)]
pub struct LlmAgent {
    pub name: String,
    pub description: String,
    pub instruction: InstructionConfig,
    /// Optional model name hint for this agent (for host-side routing).
    ///
    /// `rust-adk` 本身不会根据该字段自动切换 `ChatCapability`，而是将其作为元数据
    /// 暴露给宿主应用，用于在外层按 agent 选择不同的模型客户端。
    pub model: Option<String>,
    /// 如果设置了该字段，则在 Agent 产生最终文本回复时，会把回复文本写入
    /// `EventActions.state_delta[output_key]`，由 Runner 应用到 `Session.state` 中。
    ///
    /// 这与 Python ADK 中 `LlmAgent.output_key` 的用法类似，适合做后续工具/Agent
    /// 间的数据传递（例如“把当前 Agent 的输出保存为某个命名字段”）。
    pub output_key: Option<String>,
    pub tools: Vec<Arc<dyn Tool>>,
    /// 子 Agent 列表，后续可用于多 Agent 协同
    pub sub_agents: Vec<LlmAgent>,
    /// Request-level processors that can adjust the outbound message list
    /// before calling the LLM.
    pub request_processors: Vec<Arc<dyn RequestProcessor>>,
    /// Response-level processors that can inspect/transform the raw LLM
    /// response before events are emitted and tools are invoked.
    pub response_processors: Vec<Arc<dyn ResponseProcessor>>,
    /// Optional tool-level hooks that can intercept tool calls for this agent.
    ///
    /// 这些 Hook 与 Python ADK 中的 before/after/on_error 工具回调类似，但以
    /// Rust trait 形式暴露，方便宿主在 Agent 维度做审计、改写或降级处理。
    pub tool_hooks: Vec<Arc<dyn ToolHook>>,
}

impl LlmAgent {
    pub fn builder(name: impl Into<String>) -> LlmAgentBuilder {
        LlmAgentBuilder::new(name)
    }

    /// 返回当前 Agent 的子 Agent 列表
    pub fn sub_agents(&self) -> &[LlmAgent] {
        &self.sub_agents
    }

    /// Optional model name for this agent (from config/spec if provided).
    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// 在当前 Agent 树中按名称查找 Agent（包含自身和所有后代）
    pub fn find_agent(&self, name: &str) -> Option<&LlmAgent> {
        if self.name == name {
            return Some(self);
        }
        for child in &self.sub_agents {
            if let Some(found) = child.find_agent(name) {
                return Some(found);
            }
        }
        None
    }

    /// Internal helper: invoke a tool while applying all configured ToolHooks.
    ///
    /// 流程对齐 Python ADK 中 `_execute_single_function_call_async` 的核心思想：
    /// - 依次运行所有 `before_tool` hook，若有返回 Some(result) 则直接短路；
    /// - 否则调用实际工具；如报错则依次运行 `on_tool_error` hook，若返回
    ///   Some(result) 则用该结果替代错误，否则保留错误；
    /// - 最后依次运行所有 `after_tool` hook，可就地修改结果。
    async fn invoke_tool_with_hooks(
        &self,
        ctx: &crate::invocation::InvocationContext,
        tool: &Arc<dyn Tool>,
        tool_ctx: &ToolContext<'_>,
        args: &mut JsonValue,
    ) -> AdkResult<JsonValue> {
        // Step 1: before_tool hooks 可以修改参数，或直接返回替代结果。
        let mut maybe_result: Option<JsonValue> = None;
        if !self.tool_hooks.is_empty() {
            for hook in &self.tool_hooks {
                if let Some(json) = hook.before_tool(ctx, tool.as_ref(), tool_ctx, args).await? {
                    maybe_result = Some(json);
                    break;
                }
            }
        }

        // Step 2: 如果没有 hook 提供结果，则调用实际工具；如抛错则交给 on_tool_error。
        let mut result = match maybe_result {
            Some(json) => json,
            None => {
                let invoke_res = tool.invoke(tool_ctx, args.clone()).await;
                match invoke_res {
                    Ok(json) => json,
                    Err(err) => {
                        // 允许 on_tool_error hook 把错误转换为成功结果。
                        let mut override_result: Option<JsonValue> = None;
                        if !self.tool_hooks.is_empty() {
                            for hook in &self.tool_hooks {
                                if let Some(json) = hook
                                    .on_tool_error(ctx, tool.as_ref(), tool_ctx, args, &err)
                                    .await?
                                {
                                    override_result = Some(json);
                                    break;
                                }
                            }
                        }

                        match override_result {
                            Some(json) => json,
                            None => return Err(err),
                        }
                    }
                }
            }
        };

        // Step 3: after_tool hooks 可以就地修改成功结果。
        if !self.tool_hooks.is_empty() {
            for hook in &self.tool_hooks {
                hook.after_tool(ctx, tool.as_ref(), tool_ctx, args, &mut result)
                    .await?;
            }
        }

        Ok(result)
    }

    /// 运行一次单 Agent 调用，支持工具调用。
    ///
    /// 注意：
    /// - 该方法仅构造一个占位的 [`crate::invocation::InvocationContext`]（`app_name` /
    ///   `user_id` / `session_id` 为 `"unknown_*"`，且 `session_state` 为空），不会加载或
    ///   保存 Session，也不会触发 Runner 级插件；
    /// - 因此，它主要适合作为低层调试或一次性调用的便捷入口，而不是完整的 ADK 调用链；
    /// - 在实际应用中，更推荐通过 [`crate::runner::Runner`] 或
    ///   [`LlmAgent::run_with_tools_stream_with_ctx`] 携带完整上下文运行。
    #[deprecated(
        note = "此方法仅用于简单场景，无法携带 Session/插件上下文。建议使用 Runner 或 run_with_tools_stream_with_ctx。"
    )]
    pub async fn run_with_tools<C>(&self, client: &C, user_message: ChatMessage) -> EventList
    where
        C: ChatCapability + Sync,
    {
        let invocation_id = Uuid::new_v4();
        self.run_with_tools_with_id(client, invocation_id, user_message)
            .await
    }

    /// 与 [`run_with_tools`] 相同，但允许外部指定 `invocation_id`。
    ///
    /// 仍然只构造占位上下文，不会加载/保存 Session 或触发 Runner 级插件。推荐在需要
    /// 完整 ADK 语义时改用 [`crate::runner::Runner`]。
    #[deprecated(
        note = "此方法仅用于简单场景，无法携带 Session/插件上下文。建议使用 Runner 或 run_with_tools_stream_with_ctx。"
    )]
    pub async fn run_with_tools_with_id<C>(
        &self,
        client: &C,
        invocation_id: Uuid,
        user_message: ChatMessage,
    ) -> EventList
    where
        C: ChatCapability + Sync,
    {
        let mut stream = self.run_with_tools_stream_with_id(client, invocation_id, user_message);
        let mut events: EventList = Vec::new();
        while let Some(evt) = stream.next().await {
            events.push(evt);
        }
        events
    }

    /// 将响应处理器产生的状态增量合并到事件的 `actions.state_delta` 中。
    ///
    /// 当前主要用于承接 [`crate::pipeline::CodeExecutionResponseProcessor::event_state_delta`]
    /// 暴露的 code execution 上下文（例如 `_code_execution_context` 等），但设计上不限定于
    /// 某种具体处理器：任何实现了 `ResponseProcessor::event_state_delta` 的处理器都可以通过
    /// 该机制把一小段 `state_delta` 持久化到会话中。
    ///
    /// 行为约定：
    /// - 如果当前 Agent 未配置带状态增量的响应处理器，或本轮响应未产生增量，则为 no-op；
    /// - 如有多次增量对同一键赋值，后一次将覆盖前一次，最终由 Runner 统一应用到
    ///   `Session.state`。
    fn merge_response_state_delta(&self, event: &mut Event) {
        for processor in &self.response_processors {
            if let Some(delta) = processor.event_state_delta() {
                for (k, v) in delta {
                    event.actions.state_delta.insert(k, v);
                }
            }
        }
    }

    /// 以 Stream 形式运行 Agent，按事件粒度流式返回（模型响应和工具结果）。
    ///
    /// 注意：
    /// - 该方法不负责记录 user 事件，由 Runner 外层处理；
    /// - 会为内部调用构造一个占位的 [`crate::invocation::InvocationContext`]，不会加载
    ///   实际 Session 或触发 Runner 级插件；
    /// - 调用方可以一边消费事件一边更新 UI 或日志。更推荐在需要完整语义时改用
    ///   [`run_with_tools_stream_with_ctx`] 或 Runner。
    #[deprecated(
        note = "此方法使用占位 InvocationContext，无法访问真实 Session。建议使用 run_with_tools_stream_with_ctx。"
    )]
    pub fn run_with_tools_stream_with_id<'a, C>(
        &'a self,
        client: &'a C,
        invocation_id: Uuid,
        user_message: ChatMessage,
    ) -> BoxStream<'a, crate::error::AdkResult<Event>>
    where
        C: ChatCapability + Sync + 'a,
    {
        // 为兼容旧接口，构造一个占位 InvocationContext
        let ctx = crate::invocation::InvocationContext::new(
            "unknown_app",
            "unknown_user",
            "unknown_session",
            invocation_id,
            self.name.clone(),
            crate::run_config::RunConfig::default(),
            serde_json::Map::new(),
        );
        self.run_with_tools_stream_with_ctx(client, ctx, user_message)
    }

    /// 使用 InvocationContext 进行流式运行，可以利用 RunConfig 等高级配置。
    pub fn run_with_tools_stream_with_ctx<'a, C>(
        &'a self,
        client: &'a C,
        ctx: crate::invocation::InvocationContext,
        user_message: ChatMessage,
    ) -> BoxStream<'a, crate::error::AdkResult<Event>>
    where
        C: ChatCapability + Sync + 'a + ?Sized,
    {
        use async_stream::stream;

        let name = self.name.clone();

        // 构造初始消息列表：默认以用户消息开头，系统指令等通过 RequestProcessor
        // 注入，便于对齐 ADK 的 request processor pipeline 设计。
        let mut messages = Vec::new();
        messages.push(user_message);

        // 工具映射：tool_name -> Tool
        let mut tool_map: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        let mut siumai_tools: Vec<SiumaiTool> = Vec::new();
        for t in &self.tools {
            let name = t.name().to_string();
            tool_map.insert(name.clone(), Arc::clone(t));
            siumai_tools.push(t.as_siumai_tool());
        }

        let tool_ctx_agent_name = name.clone();

        Box::pin(stream! {
            let mut ctx = ctx;

            // 在第一次调用 LLM 之前，允许 request_processors 对消息进行预处理。
            if !self.request_processors.is_empty() {
                let mut processed = messages;
                for p in &self.request_processors {
                    match p.process(&ctx, processed).await {
                        Ok(m) => processed = m,
                        Err(e) => {
                            yield Err(e);
                            return;
                        }
                    }
                }
                messages = processed;
            }

            // 分支 1：纯 LLM Agent 且 RunConfig.streaming_mode 要求事件流式，
            // 则尝试使用底层 provider 的流式接口（仅对无工具的 Agent 生效）。
            if self.tools.is_empty()
                && matches!(ctx.run_config.streaming_mode, crate::run_config::StreamingMode::Events)
            {
                if let Err(e) = ctx.increment_llm_call_count() {
                    yield Err(e);
                    return;
                }

                let mut stream = match client.chat_stream(messages.clone(), None).await {
                    Ok(s) => s,
                    Err(e) => {
                        yield Err(AdkError::from(e));
                        return;
                    }
                };

                let mut accumulated = String::new();
                let mut final_response_opt: Option<siumai::types::ChatResponse> = None;

                while let Some(evt_res) = stream.next().await {
                    match evt_res {
                        Ok(ChatStreamEvent::ContentDelta { delta, .. }) => {
                            accumulated.push_str(&delta);

                            let content = MessageContent::Text(accumulated.clone());
                            let model_event = Event::new_model_event(
                                ctx.invocation_id,
                                &name,
                                content,
                                false,
                            );
                            yield Ok(model_event);
                        }
                        Ok(ChatStreamEvent::StreamEnd { response }) => {
                            final_response_opt = Some(response);
                            break;
                        }
                        Ok(ChatStreamEvent::Error { error }) => {
                            yield Err(AdkError::Internal(format!(
                                "streaming error: {error}"
                            )));
                            return;
                        }
                        // 其它事件类型（ToolCallDelta / ThinkingDelta / UsageUpdate / StreamStart / Custom）
                        // 暂时忽略，不影响基本文本流式能力。
                        Ok(_) => {}
                        Err(e) => {
                            yield Err(AdkError::from(e));
                            return;
                        }
                    }
                }

                let mut response = match final_response_opt {
                    Some(r) => r,
                    None => {
                        // 未收到 StreamEnd，视为内部错误
                        yield Err(AdkError::Internal(
                            "streaming ended without final response".to_string(),
                        ));
                        return;
                    }
                };

                // 在生成最终事件之前，允许 response_processors 对原始响应做一轮处理。
                if !self.response_processors.is_empty() {
                    for p in &self.response_processors {
                        match p.process(&ctx, response).await {
                            Ok(resp) => response = resp,
                            Err(e) => {
                                yield Err(e);
                                return;
                            }
                        }
                    }
                }

                // 将最终模型响应加入对话历史
                let assistant_msg = response.to_assistant_message();
                messages.push(assistant_msg);

                // 记录最终模型事件
                let mut final_event = Event::new_model_event(
                    ctx.invocation_id,
                    &name,
                    response.content.clone(),
                    true,
                );

                // 如果配置了 output_key，则把最终文本写入 state_delta[output_key]。
                if let Some(key) = &self.output_key {
                    if let Some(text) = response.content_text() {
                        final_event
                            .actions
                            .state_delta
                            .insert(key.clone(), serde_json::json!(text));
                    }
                }

                // 合并响应处理器产生的状态增量（如有），便于 Runner 写回 Session.state。
                self.merge_response_state_delta(&mut final_event);

                yield Ok(final_event);
                return;
            }

            // 分支 2：带工具且要求流式事件。
            //
            // 这里我们复用与非流式版本相同的工具循环语义，只是每轮模型调用改为
            // 使用 `chat_stream` 获取文本增量，并在 StreamEnd 处拿到完整的
            // `ChatResponse` 再进入工具处理逻辑。
            if !self.tools.is_empty()
                && matches!(ctx.run_config.streaming_mode, crate::run_config::StreamingMode::Events)
            {
                // 简单工具循环，最多 16 步防止死循环
                for _step in 0..16 {
                    // 调用前先更新 LLM 调用计数
                    if let Err(e) = ctx.increment_llm_call_count() {
                        yield Err(e);
                        break;
                    }

                    let mut stream = match client
                        .chat_stream(messages.clone(), Some(siumai_tools.clone()))
                        .await
                    {
                        Ok(s) => s,
                        Err(e) => {
                            yield Err(AdkError::from(e));
                            break;
                        }
                    };

                    let mut accumulated = String::new();
                    let mut final_response_opt: Option<siumai::types::ChatResponse> = None;

                    while let Some(evt_res) = stream.next().await {
                        match evt_res {
                            Ok(ChatStreamEvent::ContentDelta { delta, .. }) => {
                                accumulated.push_str(&delta);

                                let content = MessageContent::Text(accumulated.clone());
                                let model_event = Event::new_model_event(
                                    ctx.invocation_id,
                                    &name,
                                    content,
                                    false,
                                );
                                yield Ok(model_event);
                            }
                            Ok(ChatStreamEvent::StreamEnd { response }) => {
                                final_response_opt = Some(response);
                                break;
                            }
                            Ok(ChatStreamEvent::Error { error }) => {
                                yield Err(AdkError::Internal(format!(
                                    "streaming error: {error}"
                                )));
                                return;
                            }
                            // ToolCallDelta / ThinkingDelta / UsageUpdate / StreamStart / Custom：
                            // 当前实现仅依赖最终聚合好的 ChatResponse 中的 tool_calls，
                            // 因此这里直接忽略增量工具事件。
                            Ok(_) => {}
                            Err(e) => {
                                yield Err(AdkError::from(e));
                                return;
                            }
                        }
                    }

                    let mut response = match final_response_opt {
                        Some(r) => r,
                        None => {
                            // 未收到 StreamEnd，视为内部错误
                            yield Err(AdkError::Internal(
                                "streaming ended without final response".to_string(),
                            ));
                            return;
                        }
                    };

                    // 在生成事件之前，允许 response_processors 对原始响应做一轮处理。
                    if !self.response_processors.is_empty() {
                        for p in &self.response_processors {
                            match p.process(&ctx, response).await {
                                Ok(resp) => response = resp,
                                Err(e) => {
                                    yield Err(e);
                                    return;
                                }
                            }
                        }
                    }

                    // 将本轮模型响应加入对话历史，确保后续工具结果消息有正确的前置 assistant 消息
                    let assistant_msg = response.to_assistant_message();
                    messages.push(assistant_msg);

                    // 记录模型事件
                    let mut model_event = Event::new_model_event(
                        ctx.invocation_id,
                        &name,
                        response.content.clone(),
                        !response.has_tool_calls(),
                    );

                    // 如果没有工具调用，并且配置了 output_key，则把文本写入 state_delta[output_key]。
                    if !response.has_tool_calls() {
                        if let Some(key) = &self.output_key {
                            if let Some(text) = response.content_text() {
                                model_event
                                    .actions
                                    .state_delta
                                    .insert(key.clone(), serde_json::json!(text));
                            }
                        }
                    }

                    // 合并响应处理器产生的状态增量（如有）。
                    self.merge_response_state_delta(&mut model_event);

                    yield Ok(model_event);

                    // 如果没有工具调用，结束循环
                    if !response.has_tool_calls() {
                        break;
                    }

                    // 提取工具调用
                    let parts = match &response.content {
                        MessageContent::MultiModal(parts) => parts,
                        MessageContent::Text(_) => {
                            // 文本里包含工具调用是非预期情况，直接结束
                            break;
                        }
                    };

                    let mut tool_result_messages: Vec<ChatMessage> = Vec::new();
                    let mut tool_events: Vec<Event> = Vec::new();

                    for part in parts.iter() {
                        if let ContentPart::ToolCall {
                            tool_call_id,
                            tool_name,
                            arguments,
                            provider_executed,
                        } = part
                        {
                            // provider_executed=true 的工具交给 provider 处理，这里只支持本地工具
                            if provider_executed.unwrap_or(false) {
                                continue;
                            }

                            let tool = match tool_map.get(tool_name) {
                                Some(t) => Arc::clone(t),
                                None => {
                                    yield Err(AdkError::UnknownTool((*tool_name).to_string()));
                                    continue;
                                }
                            };

                            let mut args = arguments.clone();
                            let tool_ctx = ToolContext {
                                app_name: &ctx.app_name,
                                user_id: &ctx.user_id,
                                session_id: &ctx.session_id,
                                agent_name: &tool_ctx_agent_name,
                                session_state: &ctx.session_state,
                                memory_service: ctx.memory_service.clone(),
                            };
                            let result = self
                                .invoke_tool_with_hooks(&ctx, &tool, &tool_ctx, &mut args)
                                .await;

                            match result {
                                Ok(json) => {
                                    let msg = ChatMessage::tool_result_json(
                                        tool_call_id.clone(),
                                        tool_name.clone(),
                                        json,
                                    )
                                    .build();

                                    // 先累积工具事件，稍后统一推送（必要时做合并）
                                    let mut evt = Event::new_tool_event(
                                        ctx.invocation_id,
                                        &name,
                                        msg.content.clone(),
                                    );
                                    if tool.is_long_running() {
                                        evt.long_running_tool_ids.push(tool_call_id.clone());
                                    }
                                    tool_events.push(evt);

                                    tool_result_messages.push(msg);
                                }
                                Err(e) => {
                                    // 单个工具失败，立即把错误推给调用方，其它工具结果（如有）
                                    // 仍会在本轮结束时被推送。
                                    yield Err(e);
                                }
                            }
                        }
                    }

                    if tool_events.is_empty() {
                        // 没有可用工具结果，退出循环
                        break;
                    }

                    // 如果只有一个工具事件，保持原有行为；若有多个，则做一次合并，以对齐
                    // Python ADK 对“并行工具调用”合并为单一事件的语义。
                    if tool_events.len() == 1 {
                        yield Ok(tool_events.remove(0));
                    } else {
                        match Event::merge_tool_events(&tool_events) {
                            Ok(merged) => yield Ok(merged),
                            Err(e) => yield Err(e),
                        }
                    }

                    // 把工具结果追加到对话历史中，供下一轮模型调用
                    messages.extend(tool_result_messages);
                }

                return;
            }

            // 分支 3：带工具或非 streaming 模式，使用原有的工具循环逻辑。

            // 在第一次调用 LLM 之前，允许 request_processors 对消息进行预处理。
            // 简单工具循环，最多 16 步防止死循环
            for _step in 0..16 {
                // 调用前先更新 LLM 调用计数
                if let Err(e) = ctx.increment_llm_call_count() {
                    yield Err(e);
                    break;
                }

                let mut response = match client
                    .chat_with_tools(messages.clone(), Some(siumai_tools.clone()))
                    .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        yield Err(AdkError::from(e));
                        break;
                    }
                };

                // 在生成事件之前，允许 response_processors 对原始响应做一轮处理。
                if !self.response_processors.is_empty() {
                    for p in &self.response_processors {
                        match p.process(&ctx, response).await {
                            Ok(resp) => response = resp,
                            Err(e) => {
                                yield Err(e);
                                return;
                            }
                        }
                    }
                }

                // 将本轮模型响应加入对话历史，确保后续工具结果消息有正确的前置 assistant 消息
                //
                // 对于 OpenAI 等提供商，`role = tool` 的消息必须紧跟一条带有 tool_calls 的
                // assistant 消息，否则会触发请求参数错误。
                let assistant_msg = response.to_assistant_message();
                messages.push(assistant_msg);

                // 记录模型事件
                let mut model_event = Event::new_model_event(
                    ctx.invocation_id,
                    &name,
                    response.content.clone(),
                    !response.has_tool_calls(),
                );

                // 如果配置了 output_key，并且本次响应是最终文本回复（没有工具调用），
                // 则把文本写入 state_delta[output_key]，由 Runner 应用到 Session.state。
                if !response.has_tool_calls() {
                    if let Some(key) = &self.output_key {
                        if let Some(text) = response.content_text() {
                            model_event
                                .actions
                                .state_delta
                                .insert(key.clone(), serde_json::json!(text));
                        }
                    }

                }

                // 合并响应处理器产生的状态增量（如有）。
                self.merge_response_state_delta(&mut model_event);

                yield Ok(model_event);

                    // 如果没有工具调用，结束循环
                    if !response.has_tool_calls() {
                        break;
                    }

                // 提取工具调用
                let parts = match &response.content {
                    MessageContent::MultiModal(parts) => parts,
                    MessageContent::Text(_) => {
                        // 文本里包含工具调用是非预期情况，直接结束
                        break;
                    }
                };

                let mut tool_result_messages: Vec<ChatMessage> = Vec::new();
                let mut tool_events: Vec<Event> = Vec::new();

                for part in parts.iter() {
                    if let ContentPart::ToolCall {
                        tool_call_id,
                        tool_name,
                        arguments,
                        provider_executed,
                    } = part
                    {
                        // provider_executed=true 的工具交给 provider 处理，这里只支持本地工具
                        if provider_executed.unwrap_or(false) {
                            continue;
                        }

                        let tool = match tool_map.get(tool_name) {
                            Some(t) => Arc::clone(t),
                            None => {
                                yield Err(AdkError::UnknownTool((*tool_name).to_string()));
                                continue;
                            }
                        };

                        let mut args = arguments.clone();
                        let tool_ctx = ToolContext {
                            app_name: &ctx.app_name,
                            user_id: &ctx.user_id,
                            session_id: &ctx.session_id,
                            agent_name: &tool_ctx_agent_name,
                            session_state: &ctx.session_state,
                            memory_service: ctx.memory_service.clone(),
                        };
                        let result = self
                            .invoke_tool_with_hooks(&ctx, &tool, &tool_ctx, &mut args)
                            .await;

                        match result {
                            Ok(json) => {
                                let msg = ChatMessage::tool_result_json(
                                    tool_call_id.clone(),
                                    tool_name.clone(),
                                    json,
                                )
                                .build();

                                // 先累积工具事件，稍后统一推送（必要时做合并）
                                let mut evt = Event::new_tool_event(
                                    ctx.invocation_id,
                                    &name,
                                    msg.content.clone(),
                                );
                                if tool.is_long_running() {
                                    evt.long_running_tool_ids.push(tool_call_id.clone());
                                }
                                tool_events.push(evt);

                                tool_result_messages.push(msg);
                            }
                            Err(e) => {
                                // 单个工具失败，立即把错误推给调用方，其它工具结果（如有）
                                // 仍会在本轮结束时被推送。
                                yield Err(e);
                            }
                        }
                    }
                }

                if tool_events.is_empty() {
                    // 没有可用工具结果，退出循环
                    break;
                }

                // 如果只有一个工具事件，保持原有行为；若有多个，则做一次合并，以对齐
                // Python ADK 对“并行工具调用”合并为单一事件的语义。
                if tool_events.len() == 1 {
                    yield Ok(tool_events.remove(0));
                } else {
                    match Event::merge_tool_events(&tool_events) {
                        Ok(merged) => yield Ok(merged),
                        Err(e) => yield Err(e),
                    }
                }

                // 把工具结果追加到对话历史中，供下一轮模型调用
                messages.extend(tool_result_messages);
            }
        })
    }
}

/// Agent 构建器
pub struct LlmAgentBuilder {
    name: String,
    description: String,
    instruction: InstructionConfig,
    model: Option<String>,
    output_key: Option<String>,
    tools: Vec<Arc<dyn Tool>>,
    sub_agents: Vec<LlmAgent>,
    request_processors: Vec<Arc<dyn RequestProcessor>>,
    response_processors: Vec<Arc<dyn ResponseProcessor>>,
    tool_hooks: Vec<Arc<dyn ToolHook>>,
}

impl LlmAgentBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            instruction: InstructionConfig::default(),
            model: None,
            output_key: None,
            tools: Vec::new(),
            sub_agents: Vec::new(),
            request_processors: Vec::new(),
            response_processors: Vec::new(),
            tool_hooks: Vec::new(),
        }
    }

    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    /// 设置系统指令
    pub fn instruction(mut self, system: impl Into<String>) -> Self {
        self.instruction.system = Some(system.into());
        self
    }

    /// 设置该 Agent 建议使用的模型名（仅作为元数据，供宿主侧路由使用）。
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// 设置该 Agent 的输出键，用于将最终文本回复写入会话状态。
    ///
    /// 在本 Agent 的一次调用结束时，如果最后一条模型事件包含文本且没有工具调用，
    /// 则会把该文本写入 `Session.state[output_key]`。
    pub fn output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = Some(key.into());
        self
    }

    /// 注册一个工具
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.push(tool);
        self
    }

    /// 注册一个子 Agent
    pub fn sub_agent(mut self, agent: LlmAgent) -> Self {
        self.sub_agents.push(agent);
        self
    }

    /// 批量注册子 Agent
    pub fn sub_agents(mut self, agents: Vec<LlmAgent>) -> Self {
        self.sub_agents.extend(agents);
        self
    }

    /// Attach a request-level processor that can mutate messages before they
    /// are sent to the LLM.
    pub fn request_processor(mut self, processor: Arc<dyn RequestProcessor>) -> Self {
        self.request_processors.push(processor);
        self
    }

    /// Attach a response-level processor that can inspect or modify the raw
    /// `ChatResponse` from the LLM before events are emitted.
    pub fn response_processor(mut self, processor: Arc<dyn ResponseProcessor>) -> Self {
        self.response_processors.push(processor);
        self
    }

    /// Prepend an identity processor that describes this agent to the model.
    ///
    /// 该处理器会在消息列表最前方注入一条 system 消息，内容类似：
    /// `You are an agent. Your internal name is "<name>". The description about you is "<description>".`
    ///
    /// 适合在多 Agent 系统中，让模型明确区分不同 Agent 的职责与身份。
    pub fn with_identity_prompt(mut self) -> Self {
        let processor = IdentityProcessor::new(&self.name, &self.description);
        self.request_processors
            .insert(0, Arc::new(processor) as Arc<dyn RequestProcessor>);
        self
    }

    /// Attach a tool-level hook that can intercept tool calls for this agent.
    ///
    /// 典型用途包括：
    /// - 为所有工具统一做审计与日志；
    /// - 在特定错误发生时返回降级结果而不是直接失败；
    /// - 对某些敏感工具做额外包装（例如强制补充元数据字段）。
    pub fn tool_hook(mut self, hook: Arc<dyn ToolHook>) -> Self {
        self.tool_hooks.push(hook);
        self
    }

    /// Configure this agent with the built-in Plan‑Re‑Act style system
    /// instruction.
    ///
    /// 本方法是对 Python ADK 中 `PlanReActPlanner.build_planning_instruction`
    /// 行为的轻量封装：它不会引入完整的 `Planner` 抽象，只是把预置的
    /// `plan_react_instruction()` 写入 Agent 的系统指令。
    pub fn with_plan_react_instruction(mut self) -> Self {
        self.instruction.system = Some(crate::planner::plan_react_instruction().to_string());
        self
    }

    /// Attach a response processor that keeps only the `/*FINAL_ANSWER*/`
    /// segment of the model output for user-facing text.
    ///
    /// 这相当于在 Plan‑Re‑Act 流水线的最后一步做一次“只保留最终答案”的裁剪，
    /// 与 Python ADK 中对 `FINAL_ANSWER` 部分的处理类似：
    /// - 不修改带工具调用的响应；
    /// - 仅在纯文本回复中截取最后一次 `/*FINAL_ANSWER*/` 标签之后的内容。
    pub fn with_plan_react_final_answer_only(mut self) -> Self {
        self.response_processors
            .push(Arc::new(PlanReactFinalAnswerProcessor::default()));
        self
    }

    /// Attach a code execution response processor that can detect inline code
    /// blocks in the model output and execute them via a [`CodeExecutor`].
    ///
    /// 这是对 Python ADK `_CodeExecutionResponseProcessor` 的轻量版：  
    /// - 仅在纯文本回复中查找首个 ```tool_code``` / ```python``` 代码块；  
    /// - 使用给定的执行器运行代码，并将结果以 ```tool_output``` 包裹的代码块形式
    ///   追加到回复末尾；  
    /// - 不生成额外事件，执行结果直接体现在同一条模型响应中。
    pub fn with_code_execution(
        mut self,
        executor: Arc<dyn crate::code_executor::CodeExecutor>,
    ) -> Self {
        // 请求侧：根据需要对文本/文件内容做轻量标记，提示模型有哪些可用数据文件。
        let req = CodeExecutionRequestProcessor::new(executor.clone());
        self.request_processors
            .push(Arc::new(req) as Arc<dyn RequestProcessor>);

        // 响应侧：从模型输出中提取代码块并执行，把执行结果追加到回复中。
        let processor = CodeExecutionResponseProcessor::with_defaults(executor);
        self.response_processors
            .push(Arc::new(processor) as Arc<dyn ResponseProcessor>);
        self
    }

    /// Configure this agent with a set of default request/response processors
    /// that roughly mirror the Python ADK `SingleFlow` pipeline.
    ///
    /// 当前行为（约等于 SingleFlow 中的大部分通用处理器）：
    /// - 在请求侧：
    ///   - 调用 [`with_identity_prompt`] 注入 Agent 身份说明；
    ///   - 追加 [`ProfileContextProcessor`]，根据 `profile:*` 键生成用户画像上下文；
    ///   - 追加 [`MemoryPreloadProcessor`]，根据当前用户输入从记忆中预加载相关内容；
    ///   - 在 [`build`] 阶段，如果配置了 `instruction.system`，会自动追加
    ///     [`SystemInstructionProcessor`]，完成静态系统指令注入。
    ///
    /// - 在响应侧：当前不强制挂载任何处理器（例如 Plan‑Re‑Act 或 JSON‑only），由调用方
    ///   视具体场景选择 [`with_plan_react_instruction`] / [`with_plan_react_final_answer_only`]
    ///   或自定义 [`ResponseProcessor`]。
    ///
    /// 使用建议：
    /// - 推荐在一个“干净”的 `LlmAgentBuilder` 上调用本方法，以免重复添加处理器；
    /// - 如果已经手动挂载了相同语义的处理器，本方法不会做去重，调用顺序即为追加顺序。
    pub fn with_single_flow_defaults(mut self) -> Self {
        // 身份说明（identity）
        self = self.with_identity_prompt();

        // 用户画像上下文（contents 的一部分）
        self.request_processors
            .push(Arc::new(ProfileContextProcessor::new()));

        // 轻量记忆预加载
        self.request_processors
            .push(Arc::new(MemoryPreloadProcessor::new()));

        self
    }

    /// Configure this agent with defaults approximating the Python ADK
    /// `AutoFlow` pipeline.
    ///
    /// 相比 [`with_single_flow_defaults`]，AutoFlow 侧的“Agent 间迁移（agent transfer）”
    /// 在 Rust 实现中主要由：
    /// - `transfer_to_agent` 工具；
    /// - [`crate::plugin::TransferToAgentPlugin`]；
    /// - [`crate::runner::Runner`] 中的多 Agent 调度逻辑
    /// 共同完成，因此本方法在 Agent 级别仅复用 SingleFlow 的默认处理器。
    ///
    /// 实际使用 AutoFlow 式多 Agent 时，通常还需要在 `Runner` / `AdkAppBuilder` 上
    /// 注册 `TransferToAgentPlugin` 等插件，这部分交由宿主代码或上层 Builder 处理。
    pub fn with_auto_flow_defaults(self) -> Self {
        self.with_single_flow_defaults()
    }

    pub fn build(self) -> LlmAgent {
        // If a static system instruction is configured, install a basic
        // SystemInstructionProcessor by default so that the instruction is
        // always reflected in outbound requests.
        let mut request_processors = self.request_processors;
        if self.instruction.system.is_some() {
            request_processors.push(Arc::new(SystemInstructionProcessor::new(
                self.instruction.system.clone(),
            )));
        }

        LlmAgent {
            name: self.name,
            description: self.description,
            instruction: self.instruction,
            model: self.model,
            output_key: self.output_key,
            tools: self.tools,
            sub_agents: self.sub_agents,
            request_processors,
            response_processors: self.response_processors,
            tool_hooks: self.tool_hooks,
        }
    }
}

impl Agent for LlmAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn model_hint(&self) -> Option<&str> {
        self.model()
    }

    fn find_agent_dyn(&self, name: &str) -> Option<&dyn Agent> {
        if let Some(a) = self.find_agent(name) {
            Some(a as &dyn Agent)
        } else {
            None
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn run_stream_with_ctx<'a>(
        &'a self,
        client: &'a dyn ChatCapability,
        ctx: crate::invocation::InvocationContext,
        user_message: ChatMessage,
    ) -> BoxStream<'a, AdkResult<Event>> {
        // 直接复用现有的基于 InvocationContext 的流式运行实现。
        self.run_with_tools_stream_with_ctx(client, ctx, user_message)
    }
}

/// Loop-style Agent that runs a sequence of sub-agents in a loop until
/// either a sub-agent escalates or `max_iterations` is reached.
///
/// 该 Agent 对齐 Python ADK `LoopAgent` 的核心行为，但当前版本做了以下简化：
/// - 不实现可恢复的 pause/resume 语义（暂不支持 `should_pause_invocation`）；
/// - 仅依赖事件中的 `actions.escalate` 作为退出信号；
/// - 通过 `max_iterations` 控制外层循环上限。
pub struct LoopAgent {
    name: String,
    description: String,
    sub_agents: Vec<Arc<dyn Agent>>,
    max_iterations: Option<u32>,
}

impl LoopAgent {
    pub fn builder(name: impl Into<String>) -> LoopAgentBuilder {
        LoopAgentBuilder {
            name: name.into(),
            description: String::new(),
            sub_agents: Vec::new(),
            max_iterations: None,
        }
    }

    fn sub_agent_names(&self) -> Vec<String> {
        self.sub_agents
            .iter()
            .map(|a| a.name().to_string())
            .collect()
    }
}

pub struct LoopAgentBuilder {
    name: String,
    description: String,
    sub_agents: Vec<Arc<dyn Agent>>,
    max_iterations: Option<u32>,
}

impl LoopAgentBuilder {
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    pub fn sub_agent(mut self, agent: Arc<dyn Agent>) -> Self {
        self.sub_agents.push(agent);
        self
    }

    pub fn max_iterations(mut self, max: u32) -> Self {
        self.max_iterations = Some(max);
        self
    }

    pub fn build(self) -> LoopAgent {
        LoopAgent {
            name: self.name,
            description: self.description,
            sub_agents: self.sub_agents,
            max_iterations: self.max_iterations,
        }
    }
}

impl Agent for LoopAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn model_hint(&self) -> Option<&str> {
        None
    }

    fn find_agent_dyn(&self, name: &str) -> Option<&dyn Agent> {
        if self.name == name {
            return Some(self);
        }
        for sub in &self.sub_agents {
            if let Some(found) = sub.find_agent_dyn(name) {
                return Some(found);
            }
        }
        None
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn run_stream_with_ctx<'a>(
        &'a self,
        client: &'a dyn ChatCapability,
        ctx: crate::invocation::InvocationContext,
        user_message: ChatMessage,
    ) -> BoxStream<'a, AdkResult<Event>> {
        use async_stream::try_stream;
        use futures::StreamExt;

        let sub_agents = self.sub_agents.clone();
        let max_iterations = self.max_iterations;
        let name = self.name.clone();

        Box::pin(try_stream! {
            if sub_agents.is_empty() {
                return;
            }

            let mut times_looped: u32 = 0;
            let mut should_exit = false;

            // 简化版本：每一轮都从第一个子 Agent 开始执行完整一轮。
            while (max_iterations.is_none() || times_looped < max_iterations.unwrap())
                && !should_exit
            {
                for sub in &sub_agents {
                    // 为子 Agent 构造上下文，仅替换 agent_name。
                    let sub_ctx = crate::invocation::InvocationContext {
                        agent_name: sub.name().to_string(),
                        ..ctx.clone()
                    };

                    let mut stream = sub.run_stream_with_ctx(client, sub_ctx, user_message.clone());

                    while let Some(evt_res) = stream.next().await {
                        let evt = evt_res?;
                        let escalate = evt.actions.escalate;
                        yield evt;

                        if escalate {
                            should_exit = true;
                            break;
                        }
                    }

                    if should_exit {
                        break;
                    }
                }

                times_looped = times_looped.saturating_add(1);
            }
        })
    }
}
