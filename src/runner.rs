use crate::agent::Agent;
use crate::error::AdkResult;
use crate::event::{Event, EventActions, EventList};
use crate::memory::MemoryService;
use crate::plugin::Plugins;
use crate::session::{Session, SessionService};
use crate::{invocation::InvocationContext, run_config::RunConfig};
use futures::StreamExt;
use futures::stream::BoxStream;
use serde_json::Value as JsonValue;
use siumai::traits::ChatCapability;
use siumai::types::{ChatMessage, ContentPart, MessageContent};
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

/// Convenience alias for a trait-object LLM client.
pub type DynChatClient = dyn ChatCapability + Send + Sync;

/// Registry mapping logical model names to LLM clients.
///
/// This is intentionally lightweight and host-oriented:
/// - keys are arbitrary strings (e.g. `"fast"`, `"deep"`, `"gpt-4o-mini"`),
/// - values are `Arc<dyn ChatCapability>` clients constructed by the host,
/// - a single default client is always available.
///
/// `rust-adk` core 不直接根据模型名创建客户端，而是将这一层交给宿主应用，通过
/// `ModelRegistry` 等辅助类型来实现多模型路由。
pub struct ModelRegistry {
    default: Arc<DynChatClient>,
    by_name: HashMap<String, Arc<DynChatClient>>,
}

impl ModelRegistry {
    /// Create a new registry with the given default client.
    pub fn new(default: Arc<DynChatClient>) -> Self {
        Self {
            default,
            by_name: HashMap::new(),
        }
    }

    /// Register or override a named client.
    pub fn with_model(mut self, name: impl Into<String>, client: Arc<DynChatClient>) -> Self {
        self.by_name.insert(name.into(), client);
        self
    }

    /// Look up a client by optional model name.
    ///
    /// If `name` is `None` or not found, the default client is returned.
    pub fn get(&self, name: Option<&str>) -> Arc<DynChatClient> {
        match name.and_then(|n| self.by_name.get(n)) {
            Some(c) => Arc::clone(c),
            None => Arc::clone(&self.default),
        }
    }
}

/// Routing strategy for choosing an LLM client per agent.
///
/// The router can decide based on:
/// - `agent_name`: the logical name in the agent tree,
/// - `model_hint`: the optional model name from `LlmAgent.model()` / `AgentSpec.model`.
pub trait AgentClientRouter {
    fn client_for_agent(&self, agent_name: &str, model_hint: Option<&str>) -> Arc<DynChatClient>;
}

impl AgentClientRouter for ModelRegistry {
    fn client_for_agent(&self, _agent_name: &str, model_hint: Option<&str>) -> Arc<DynChatClient> {
        self.get(model_hint)
    }
}

/// Apply pending request-level injections (e.g. artifact content) stored in
/// the session state to the given user message.
///
/// Today this looks for a special key `artifact_injection` with shape:
/// `{ "name": <string>, "content": <string> }`.
/// If present, the artifact content is prepended to the user message as text.
fn apply_request_injections_to_message(
    state: &mut serde_json::Map<String, JsonValue>,
    mut message: ChatMessage,
) -> ChatMessage {
    const KEY: &str = "artifact_injection";

    let injection = match state.remove(KEY) {
        Some(v) => v,
        None => return message,
    };

    let (name, content) = match injection {
        JsonValue::Object(map) => {
            let content = map.get("content").and_then(|v| v.as_str());
            let name = map.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(content) = content {
                (name.to_string(), content.to_string())
            } else {
                // Nothing useful to inject
                return message;
            }
        }
        _ => return message,
    };

    // Build a short prefix that explains what this artifact is.
    let mut injected = String::new();
    if !name.is_empty() {
        injected.push_str(&format!(
            "已加载名为 `{}` 的文本 artifact，内容如下：\n\n",
            name
        ));
    } else {
        injected.push_str("已加载文本 artifact，内容如下：\n\n");
    }
    injected.push_str(&content);
    injected.push_str("\n\n请在接下来的回复中结合上述 artifact 内容回答用户的问题。");

    match &mut message.content {
        MessageContent::Text(original) => {
            let mut combined = String::new();
            combined.push_str(&injected);
            combined.push_str("\n\n==== 用户输入 ====\n");
            combined.push_str(original);
            message.content = MessageContent::Text(combined);
        }
        MessageContent::MultiModal(parts) => {
            let mut new_parts = Vec::with_capacity(parts.len() + 1);
            new_parts.push(ContentPart::Text { text: injected });
            new_parts.extend(parts.clone());
            message.content = MessageContent::MultiModal(new_parts);
        }
    }

    message
}

/// 负责串联 Session、Agent 和模型客户端的运行器
///
/// 当前版本专注：
/// - 单 Agent
/// - 每次调用会追加一条 user 事件和若干模型/工具事件到会话
pub struct Runner<S: SessionService> {
    app_name: String,
    agent: Arc<dyn Agent>,
    session_service: S,
    default_run_config: RunConfig,
    plugins: Plugins,
    memory_service: Option<Arc<dyn MemoryService>>,
}

impl<S: SessionService> Runner<S> {
    pub fn new(app_name: impl Into<String>, agent: Arc<dyn Agent>, session_service: S) -> Self {
        Self {
            app_name: app_name.into(),
            agent,
            session_service,
            default_run_config: RunConfig::default(),
            plugins: Vec::new(),
            memory_service: None,
        }
    }

    /// 使用自定义 RunConfig 构造 Runner
    pub fn with_run_config(
        app_name: impl Into<String>,
        agent: Arc<dyn Agent>,
        session_service: S,
        run_config: RunConfig,
    ) -> Self {
        Self {
            app_name: app_name.into(),
            agent,
            session_service,
            default_run_config: run_config,
            plugins: Vec::new(),
            memory_service: None,
        }
    }

    /// Access the root agent for this runner.
    ///
    /// This is mainly useful for host-side helpers that need to locate tools
    /// or sub-agents (for example, executing a pending tool confirmation).
    pub fn root_agent(&self) -> &dyn Agent {
        self.agent.as_ref()
    }

    /// 为 Runner 配置插件集合（覆盖式）。
    pub fn with_plugins(mut self, plugins: Plugins) -> Self {
        self.plugins = plugins;
        self
    }

    /// Attach an external memory service used by tools like `load_memory` and
    /// processors such as `MemoryPreloadProcessor`.
    pub fn with_memory_service(mut self, memory_service: Arc<dyn MemoryService>) -> Self {
        self.memory_service = Some(memory_service);
        self
    }

    /// 向 Runner 添加单个插件。
    pub fn add_plugin(&mut self, plugin: std::sync::Arc<dyn crate::plugin::Plugin>) {
        self.plugins.push(plugin);
    }

    /// 使用已有 `ChatMessage` 运行一次调用（单一模型客户端版本）。
    pub async fn run_with_message<C>(
        &self,
        client: &C,
        user_id: &str,
        session_id: &str,
        user_message: ChatMessage,
    ) -> AdkResult<EventList>
    where
        C: ChatCapability + Sync,
    {
        // 加载或创建 Session
        let mut session = self
            .session_service
            .get_session(&self.app_name, user_id, session_id)
            .await?
            .unwrap_or_else(|| {
                Session::new(
                    self.app_name.clone(),
                    user_id.to_string(),
                    session_id.to_string(),
                )
            });

        // 在本次调用开始前，根据 Session.state 中的特殊键对用户消息做一次注入变换
        let user_message = apply_request_injections_to_message(&mut session.state, user_message);

        // 构造 InvocationContext（带当前会话 state 快照）
        let mut ctx = InvocationContext::new(
            self.app_name.clone(),
            user_id.to_string(),
            session_id.to_string(),
            Uuid::new_v4(),
            self.agent.name().to_string(),
            self.default_run_config.clone(),
            session.state.clone(),
        );
        ctx.memory_service = self.memory_service.clone();

        // 运行 before_run 插件
        for p in &self.plugins {
            p.before_run(&mut ctx).await?;
        }

        // 先把用户输入记录为一条事件
        let user_event = Event {
            id: Uuid::new_v4(),
            invocation_id: ctx.invocation_id,
            author: "user".to_string(),
            partial: false,
            final_response: false,
            content: Some(user_message.content.clone()),
            actions: EventActions::default(),
            long_running_tool_ids: Vec::new(),
        };
        session.events.push(user_event);

        let mut agent_events: EventList = Vec::new();
        // 调用根 Agent，并处理可能的 transfer_to_agent 链（使用单一客户端）
        let client_dyn: &dyn ChatCapability = client;
        self.run_agent_chain(
            client_dyn,
            &ctx,
            user_id,
            session_id,
            user_message,
            &mut session,
            &mut agent_events,
        )
        .await?;

        // 持久化 Session
        self.session_service.save_session(session).await?;

        // 运行 after_run 插件（使用最后一次 ctx）
        // 这里重新构造一个轻量级 ctx 用于标识本次调用
        let ctx_for_after = InvocationContext::new(
            self.app_name.clone(),
            user_id.to_string(),
            session_id.to_string(),
            agent_events
                .iter()
                .filter_map(|e| e.as_ref().ok())
                .next()
                .map(|e| e.invocation_id)
                .unwrap_or_else(Uuid::new_v4),
            self.agent.name().to_string(),
            self.default_run_config.clone(),
            serde_json::Map::new(),
        );
        for p in &self.plugins {
            p.after_run(&ctx_for_after).await?;
        }

        // 返回本次调用产生的事件（不含最初的 user 事件，保持语义简单）
        Ok(agent_events)
    }

    /// 使用已有 `ChatMessage` 运行一次调用（按 Agent 路由模型客户端版本）。
    ///
    /// 与 [`run_with_message`] 不同，本方法不会直接接受一个 LLM 客户端，而是通过
    /// [`AgentClientRouter`] 在每个 Agent 调用点上选择具体的模型客户端。
    pub async fn run_with_message_routed<R>(
        &self,
        router: &R,
        user_id: &str,
        session_id: &str,
        user_message: ChatMessage,
    ) -> AdkResult<EventList>
    where
        R: AgentClientRouter + ?Sized,
    {
        // 加载或创建 Session
        let mut session = self
            .session_service
            .get_session(&self.app_name, user_id, session_id)
            .await?
            .unwrap_or_else(|| {
                Session::new(
                    self.app_name.clone(),
                    user_id.to_string(),
                    session_id.to_string(),
                )
            });

        // 在本次调用开始前，根据 Session.state 中的特殊键对用户消息做一次注入变换
        let user_message = apply_request_injections_to_message(&mut session.state, user_message);

        // 构造 InvocationContext（带当前会话 state 快照）
        let mut ctx = InvocationContext::new(
            self.app_name.clone(),
            user_id.to_string(),
            session_id.to_string(),
            Uuid::new_v4(),
            self.agent.name().to_string(),
            self.default_run_config.clone(),
            session.state.clone(),
        );
        ctx.memory_service = self.memory_service.clone();

        // 运行 before_run 插件
        for p in &self.plugins {
            p.before_run(&mut ctx).await?;
        }

        // 先把用户输入记录为一条事件
        let user_event = Event {
            id: Uuid::new_v4(),
            invocation_id: ctx.invocation_id,
            author: "user".to_string(),
            partial: false,
            final_response: false,
            content: Some(user_message.content.clone()),
            actions: EventActions::default(),
            long_running_tool_ids: Vec::new(),
        };
        session.events.push(user_event);

        let mut agent_events: EventList = Vec::new();
        // 调用根 Agent，并处理可能的 transfer_to_agent 链（按 Agent 路由客户端）
        self.run_agent_chain_routed(
            router,
            &ctx,
            user_id,
            session_id,
            user_message,
            &mut session,
            &mut agent_events,
        )
        .await?;

        // 持久化 Session
        self.session_service.save_session(session).await?;

        // 运行 after_run 插件（使用最后一次 ctx）
        // 这里重新构造一个轻量级 ctx 用于标识本次调用
        let ctx_for_after = InvocationContext::new(
            self.app_name.clone(),
            user_id.to_string(),
            session_id.to_string(),
            agent_events
                .iter()
                .filter_map(|e| e.as_ref().ok())
                .next()
                .map(|e| e.invocation_id)
                .unwrap_or_else(Uuid::new_v4),
            self.agent.name().to_string(),
            self.default_run_config.clone(),
            serde_json::Map::new(),
        );
        for p in &self.plugins {
            p.after_run(&ctx_for_after).await?;
        }

        Ok(agent_events)
    }

    /// 使用纯文本用户输入运行一次调用（单一模型客户端版本）
    pub async fn run_text<C>(
        &self,
        client: &C,
        user_id: &str,
        session_id: &str,
        text: &str,
    ) -> AdkResult<EventList>
    where
        C: ChatCapability + Sync,
    {
        let msg = ChatMessage::user(text.to_string()).build();
        self.run_with_message(client, user_id, session_id, msg)
            .await
    }

    /// 使用纯文本用户输入运行一次调用（按 Agent 路由模型客户端版本）。
    pub async fn run_text_with_router<R>(
        &self,
        router: &R,
        user_id: &str,
        session_id: &str,
        text: &str,
    ) -> AdkResult<EventList>
    where
        R: AgentClientRouter + ?Sized,
    {
        let msg = ChatMessage::user(text.to_string()).build();
        self.run_with_message_routed(router, user_id, session_id, msg)
            .await
    }

    /// 获取当前会话（包含历史事件）
    pub async fn get_session(&self, user_id: &str, session_id: &str) -> AdkResult<Option<Session>> {
        self.session_service
            .get_session(&self.app_name, user_id, session_id)
            .await
    }

    /// 根据 transfer 事件构造子 Agent 的输入消息。
    ///
    /// 优先级：
    /// 1. 如果 state_delta["transfer_input"] 存在且为字符串，则用其内容。
    /// 2. 否则使用事件内容中的文本部分。
    /// 3. 若均为空，则使用一个简单提示。
    fn build_transfer_input(event: &Event) -> ChatMessage {
        // 1. state_delta["transfer_input"]
        if let Some(v) = event.actions.state_delta.get("transfer_input") {
            if let Some(s) = v.as_str() {
                return ChatMessage::user(s.to_string()).build();
            }
        }

        // 2. 事件内容文本
        if let Some(content) = &event.content {
            if let Some(text) = content.text() {
                return ChatMessage::user(text.to_string()).build();
            }
        }

        // 3. 默认提示
        ChatMessage::user("继续处理上一个 agent 转移过来的任务。".to_string()).build()
    }

    /// 运行 Agent，并处理可能的 transfer_to_agent 链（单一模型客户端版本）。
    ///
    /// 内部使用显式的栈来管理多 Agent 调度，避免 async fn 递归。
    async fn run_agent_chain(
        &self,
        client: &dyn ChatCapability,
        root_ctx: &InvocationContext,
        user_id: &str,
        session_id: &str,
        input_message: ChatMessage,
        session: &mut Session,
        agent_events: &mut EventList,
    ) -> AdkResult<()> {
        struct Frame {
            agent_name: String,
            input: ChatMessage,
        }

        let mut stack = vec![Frame {
            agent_name: self.agent.name().to_string(),
            input: input_message,
        }];

        while let Some(frame) = stack.pop() {
            let agent_ref = self
                .agent
                .find_agent_dyn(&frame.agent_name)
                .ok_or_else(|| {
                    crate::error::AdkError::Config(format!(
                        "transfer_to_agent: target agent `{}` not found",
                        frame.agent_name
                    ))
                })?;

            // 为当前 Agent 构造上下文
            let mut ctx_for_agent = InvocationContext::new(
                root_ctx.app_name.clone(),
                root_ctx.user_id.clone(),
                root_ctx.session_id.clone(),
                root_ctx.invocation_id,
                agent_ref.name().to_string(),
                root_ctx.run_config.clone(),
                session.state.clone(),
            );
            ctx_for_agent.memory_service = root_ctx.memory_service.clone();

            let mut stream =
                agent_ref.run_stream_with_ctx(client, ctx_for_agent.clone(), frame.input);

            while let Some(mut evt) = stream.next().await {
                let mut transfer_target: Option<String> = None;
                let mut transfer_event: Option<Event> = None;

                match &mut evt {
                    Ok(e) => {
                        // on_event 插件
                        let ctx_for_event = InvocationContext::new(
                            self.app_name.clone(),
                            user_id.to_string(),
                            session_id.to_string(),
                            e.invocation_id,
                            agent_ref.name().to_string(),
                            self.default_run_config.clone(),
                            session.state.clone(),
                        );
                        for p in &self.plugins {
                            p.on_event(&ctx_for_event, e).await?;
                        }

                        // 应用当前事件中的 state_delta 到 Session
                        Self::apply_state_delta(&mut session.state, &e.actions.state_delta);

                        // 检查是否请求提前结束本次调用
                        if e.actions.exit_run {
                            agent_events.push(Ok(e.clone()));
                            return Ok(());
                        }

                        // 检查是否有 transfer_to_agent 指令
                        if let Some(target) = e.actions.transfer_to_agent.clone() {
                            transfer_target = Some(target);
                            transfer_event = Some(e.clone());
                        }

                        session.events.push(e.clone());
                    }
                    Err(_) => {
                        // 错误不写入 session，仅回传给调用方
                    }
                }
                agent_events.push(evt);

                // 如果当前事件触发了 transfer_to_agent，则把目标 Agent 压栈
                if let (Some(target_name), Some(event)) = (transfer_target, transfer_event) {
                    let next_input = Self::build_transfer_input(&event);
                    stack.push(Frame {
                        agent_name: target_name,
                        input: next_input,
                    });

                    // 当前 Agent 的流在 transfer 后结束
                    break;
                }
            }
        }

        Ok(())
    }

    /// 运行 Agent，并处理可能的 transfer_to_agent 链（按 Agent 路由模型客户端版本）。
    ///
    /// 内部使用显式的栈来管理多 Agent 调度，避免 async fn 递归。
    async fn run_agent_chain_routed<R>(
        &self,
        router: &R,
        root_ctx: &InvocationContext,
        user_id: &str,
        session_id: &str,
        input_message: ChatMessage,
        session: &mut Session,
        agent_events: &mut EventList,
    ) -> AdkResult<()>
    where
        R: AgentClientRouter + ?Sized,
    {
        struct Frame {
            agent_name: String,
            input: ChatMessage,
        }

        let mut stack = vec![Frame {
            agent_name: self.agent.name().to_string(),
            input: input_message,
        }];

        while let Some(frame) = stack.pop() {
            let agent_ref = self
                .agent
                .find_agent_dyn(&frame.agent_name)
                .ok_or_else(|| {
                    crate::error::AdkError::Config(format!(
                        "transfer_to_agent: target agent `{}` not found",
                        frame.agent_name
                    ))
                })?;

            // 为当前 Agent 构造上下文
            let mut ctx_for_agent = InvocationContext::new(
                root_ctx.app_name.clone(),
                root_ctx.user_id.clone(),
                root_ctx.session_id.clone(),
                root_ctx.invocation_id,
                agent_ref.name().to_string(),
                root_ctx.run_config.clone(),
                session.state.clone(),
            );
            ctx_for_agent.memory_service = root_ctx.memory_service.clone();

            // 为当前 Agent 选择具体的模型客户端
            let client_arc = router.client_for_agent(agent_ref.name(), agent_ref.model_hint());
            let client_ref: &DynChatClient = client_arc.as_ref();

            let mut stream =
                agent_ref.run_stream_with_ctx(client_ref, ctx_for_agent.clone(), frame.input);

            while let Some(mut evt) = stream.next().await {
                let mut transfer_target: Option<String> = None;
                let mut transfer_event: Option<Event> = None;

                match &mut evt {
                    Ok(e) => {
                        // on_event 插件
                        let ctx_for_event = InvocationContext::new(
                            self.app_name.clone(),
                            user_id.to_string(),
                            session_id.to_string(),
                            e.invocation_id,
                            agent_ref.name().to_string(),
                            self.default_run_config.clone(),
                            session.state.clone(),
                        );
                        for p in &self.plugins {
                            p.on_event(&ctx_for_event, e).await?;
                        }

                        // 应用当前事件中的 state_delta 到 Session
                        Self::apply_state_delta(&mut session.state, &e.actions.state_delta);

                        // 检查是否请求提前结束本次调用
                        if e.actions.exit_run {
                            agent_events.push(Ok(e.clone()));
                            return Ok(());
                        }

                        // 检查是否有 transfer_to_agent 指令
                        if let Some(target) = e.actions.transfer_to_agent.clone() {
                            transfer_target = Some(target);
                            transfer_event = Some(e.clone());
                        }

                        session.events.push(e.clone());
                    }
                    Err(_) => {
                        // 错误不写入 session，仅回传给调用方
                    }
                }
                agent_events.push(evt);

                // 如果当前事件触发了 transfer_to_agent，则把目标 Agent 压栈
                if let (Some(target_name), Some(event)) = (transfer_target, transfer_event) {
                    let next_input = Self::build_transfer_input(&event);
                    stack.push(Frame {
                        agent_name: target_name,
                        input: next_input,
                    });

                    // 当前 Agent 的流在 transfer 后结束
                    break;
                }
            }
        }

        Ok(())
    }

    /// 将事件中的 state_delta 应用到 Session.state
    fn apply_state_delta(
        state: &mut serde_json::Map<String, JsonValue>,
        delta: &serde_json::Map<String, JsonValue>,
    ) {
        // Delegate to the shared Memory helper so semantics stay consistent.
        crate::memory::Memory::apply_delta(state, delta);
    }

    /// 以事件流的形式运行一次调用。
    ///
    /// 注意：
    /// - 不会把 user 事件推送到流中，仅推送模型与工具事件。
    /// - Session 会在整个流结束后一次性持久化。
    pub fn run_stream_with_message<'a, C>(
        &'a self,
        client: &'a C,
        user_id: &'a str,
        session_id: &'a str,
        user_message: ChatMessage,
    ) -> BoxStream<'a, crate::error::AdkResult<Event>>
    where
        C: ChatCapability + Sync + 'a,
    {
        use async_stream::stream;

        let app_name = self.app_name.clone();
        let root_agent = self.agent.clone();
        let session_service = &self.session_service;
        let user_id = user_id.to_string();
        let session_id = session_id.to_string();
        let run_config = self.default_run_config.clone();
        let plugins = self.plugins.clone();

        Box::pin(stream! {
            // 加载或创建 Session
            let mut session = match session_service
                .get_session(&app_name, &user_id, &session_id)
                .await
            {
                Ok(Some(s)) => s,
                Ok(None) => Session::new(app_name.clone(), user_id.clone(), session_id.clone()),
                Err(e) => {
                    yield Err(e);
                    return;
                }
            };

            // 在本次调用开始前，根据 Session.state 中的特殊键对用户消息做一次注入变换
            let user_message = apply_request_injections_to_message(&mut session.state, user_message);

            let invocation_id = Uuid::new_v4();

            // 构造根 InvocationContext
            let mut root_ctx = InvocationContext::new(
                app_name.clone(),
                user_id.clone(),
                session_id.clone(),
                invocation_id,
                root_agent.name().to_string(),
                run_config.clone(),
                session.state.clone(),
            );

            // before_run 插件
            for p in &plugins {
                if let Err(e) = p.before_run(&mut root_ctx).await {
                    yield Err(e);
                    return;
                }
            }

            // 记录 user 事件（不推送到流中）
            let user_event = Event {
                id: Uuid::new_v4(),
                invocation_id: root_ctx.invocation_id,
                author: "user".to_string(),
                partial: false,
                final_response: false,
                content: Some(user_message.content.clone()),
                actions: EventActions::default(),
                long_running_tool_ids: Vec::new(),
            };
            session.events.push(user_event);

            // 多 Agent 调度栈
            struct Frame {
                agent_name: String,
                input: ChatMessage,
            }

            let mut stack = vec![Frame {
                agent_name: root_agent.name().to_string(),
                input: user_message,
            }];

            let mut should_exit = false;

            while let Some(frame) = stack.pop() {
                let agent_ref = root_agent
                    .find_agent_dyn(&frame.agent_name)
                    .ok_or_else(|| {
                        crate::error::AdkError::Config(format!(
                            "transfer_to_agent: target agent `{}` not found",
                            frame.agent_name
                        ))
                    });

                let agent_ref = match agent_ref {
                    Ok(a) => a,
                    Err(e) => {
                        yield Err(e);
                        return;
                    }
                };

                // 为当前 Agent 构造上下文
                let ctx_for_agent = InvocationContext::new(
                    root_ctx.app_name.clone(),
                    root_ctx.user_id.clone(),
                    root_ctx.session_id.clone(),
                    root_ctx.invocation_id,
                    agent_ref.name().to_string(),
                    root_ctx.run_config.clone(),
                    session.state.clone(),
                );

                let client_dyn: &dyn ChatCapability = client;
                let mut agent_stream =
                    agent_ref.run_stream_with_ctx(client_dyn, ctx_for_agent.clone(), frame.input);

                while let Some(mut evt_res) = agent_stream.next().await {
                    let mut transfer_target: Option<String> = None;
                    let mut transfer_event: Option<Event> = None;

                    match &mut evt_res {
                        Ok(ev) => {
                            // on_event 插件
                            let ctx_for_event = InvocationContext::new(
                                app_name.clone(),
                                user_id.clone(),
                                session_id.clone(),
                                ev.invocation_id,
                                agent_ref.name().to_string(),
                                run_config.clone(),
                                session.state.clone(),
                            );
                            for p in &plugins {
                                if let Err(e) = p.on_event(&ctx_for_event, ev).await {
                                    yield Err(e);
                                    return;
                                }
                            }

                            // Apply state_delta from this event into the Session
                            Self::apply_state_delta(&mut session.state, &ev.actions.state_delta);

                            if ev.actions.exit_run {
                                session.events.push(ev.clone());
                                // 把事件推给调用方，然后结束整个调用
                                yield Ok(ev.clone());
                                should_exit = true;
                                break;
                            }

                            if let Some(target) = ev.actions.transfer_to_agent.clone() {
                                transfer_target = Some(target);
                                transfer_event = Some(ev.clone());
                            }

                            session.events.push(ev.clone());
                        }
                        Err(_) => {
                            // 错误不写入 session，仅传递给调用方
                        }
                    }

                    // 把事件推给调用方（除非前面已经在 exit_run 分支中处理）
                    if !should_exit {
                        yield evt_res;
                    }

                    // 如果当前事件触发了 transfer_to_agent，则把目标 Agent 压栈
                    if let (Some(target_name), Some(event)) = (transfer_target, transfer_event) {
                        let next_input = Self::build_transfer_input(&event);
                        stack.push(Frame {
                            agent_name: target_name,
                            input: next_input,
                        });

                        // 当前 Agent 的流在 transfer 后结束
                        break;
                    }
                }

                if should_exit {
                    break;
                }
            }

            // 最后持久化 Session
            if let Err(e) = session_service.save_session(session).await {
                yield Err(e);
                return;
            }

            // after_run 插件
            for p in &plugins {
                if let Err(e) = p.after_run(&root_ctx).await {
                    yield Err(e);
                    return;
                }
            }
        })
    }

    /// 以文本形式启动流式调用。
    pub fn run_stream_text<'a, C>(
        &'a self,
        client: &'a C,
        user_id: &'a str,
        session_id: &'a str,
        text: &str,
    ) -> BoxStream<'a, crate::error::AdkResult<Event>>
    where
        C: ChatCapability + Sync + 'a,
    {
        let msg = ChatMessage::user(text.to_string()).build();
        self.run_stream_with_message(client, user_id, session_id, msg)
    }
}
