//! High-level App / Builder abstraction on top of `Runner`.
//!
//! This module provides an ergonomic entry point for building and running
//! multi-agent applications, without having to wire `Runner` manually.
//!
//! Design goals:
//! - Keep `rust-adk` ergonomics close to the Python ADK "apps" layer.
//! - Stay thin: `AdkApp` is a lightweight wrapper around `Runner`.
//! - Remain flexible: callers can still use `Runner` directly when needed.
//!
//! In addition to the low-level builder, this module exposes configuration-style
//! specs (`AppSpec`, `AgentSpec`) and a `ToolRegistry` to help construct apps
//! from declarative configurations.

use std::sync::Arc;

use futures::stream::BoxStream;
use siumai::traits::ChatCapability;

use crate::agent::{Agent, LlmAgent};
use crate::error::AdkResult;
use crate::event::{Event, EventList};
use crate::plugin::{
    ArtifactInjectionPlugin, BasicTelemetryPlugin, ControlToolPlugin, MemoryToolPlugin, Plugin,
    Plugins, ToolConfirmationPlugin, TransferToAgentPlugin,
};
use crate::run_config::RunConfig;
use crate::runner::{AgentClientRouter, Runner};
use crate::session::{InMemorySessionService, Session, SessionService};

mod spec;
pub use spec::{AgentSpec, AppSpec, ToolRegistry, build_agent_from_spec, default_tool_registry};

/// High-level application wrapper around a [`Runner`].
///
/// This type is intentionally small:
/// - it owns a configured `Runner`
/// - it exposes a minimal set of convenience methods for running calls
pub struct AdkApp<S: SessionService> {
    name: String,
    runner: Runner<S>,
}

impl<S: SessionService> AdkApp<S> {
    /// Application name (used as `app_name` inside the runner)
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Access the underlying runner for advanced scenarios.
    pub fn runner(&self) -> &Runner<S> {
        &self.runner
    }

    /// Run a non-streaming text call with a single LLM client.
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
        self.runner
            .run_text(client, user_id, session_id, text)
            .await
    }

    /// Run a non-streaming text call using an [`AgentClientRouter`] to choose
    /// the LLM client per agent.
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
        self.runner
            .run_text_with_router(router, user_id, session_id, text)
            .await
    }

    /// Run a streaming text call, returning an event stream.
    pub fn run_stream_text<'a, C>(
        &'a self,
        client: &'a C,
        user_id: &'a str,
        session_id: &'a str,
        text: &str,
    ) -> BoxStream<'a, AdkResult<Event>>
    where
        C: ChatCapability + Sync + 'a,
    {
        self.runner
            .run_stream_text(client, user_id, session_id, text)
    }

    /// Get the current session including historical events.
    pub async fn get_session(&self, user_id: &str, session_id: &str) -> AdkResult<Option<Session>> {
        self.runner.get_session(user_id, session_id).await
    }
}

/// Builder for [`AdkApp`].
///
/// This provides a higher-level ergonomic entry point compared to wiring
/// `Runner` directly. By default it uses `InMemorySessionService`, but callers
/// can swap in any custom [`SessionService`] via [`with_session_service`].
pub struct AdkAppBuilder<S: SessionService> {
    app_name: String,
    root_agent: Option<Arc<dyn Agent>>,
    session_service: S,
    run_config: RunConfig,
    plugins: Plugins,
    memory_service: Option<Arc<dyn crate::memory::MemoryService>>,
}

impl AdkAppBuilder<InMemorySessionService> {
    /// Create a new builder with default in-memory session storage.
    pub fn new(app_name: impl Into<String>) -> Self {
        Self {
            app_name: app_name.into(),
            root_agent: None,
            session_service: InMemorySessionService::default(),
            run_config: RunConfig::default(),
            plugins: Vec::new(),
            memory_service: None,
        }
    }

    /// Create a builder from an [`AppSpec`] and [`ToolRegistry`], using the
    /// default in-memory session service.
    ///
    /// This helper:
    /// - builds the root agent tree from `AppSpec.root_agent`
    /// - applies `AppSpec.run_config` if provided
    /// - maps `AppSpec.plugins` to built-in plugins
    pub fn from_spec(spec: AppSpec, registry: &ToolRegistry) -> AdkResult<Self> {
        let root_agent = build_agent_from_spec(&spec.root_agent, registry)?;

        let mut builder = Self::new(spec.app_name).root_agent_arc(root_agent);

        if let Some(run_cfg) = spec.run_config.clone() {
            builder = builder.run_config(run_cfg);
        }

        // Map plugin names to built-in plugin instances.
        if !spec.plugins.is_empty() {
            let mut plugins: Plugins = Vec::new();
            for name in &spec.plugins {
                match name.as_str() {
                    "transfer_to_agent" => plugins.push(Arc::new(TransferToAgentPlugin)),
                    "basic_telemetry" => plugins.push(Arc::new(BasicTelemetryPlugin::new())),
                    "memory" => plugins.push(Arc::new(MemoryToolPlugin)),
                    "control" => plugins.push(Arc::new(ControlToolPlugin)),
                    "artifact_injection" => plugins.push(Arc::new(ArtifactInjectionPlugin)),
                    "tool_confirmation" => plugins.push(Arc::new(ToolConfirmationPlugin)),
                    other => {
                        return Err(crate::error::AdkError::Config(format!(
                            "Unknown plugin `{other}` in AppSpec.plugins"
                        )));
                    }
                }
            }
            builder = builder.plugins(plugins);
        }

        Ok(builder)
    }

    /// Create a builder from an [`AppSpec`] with a default "SingleFlow-style"
    /// plugin profile.
    ///
    /// 语义对齐 Python ADK 中以 SingleFlow 为基础的典型应用：
    /// - Agent 侧：`build_agent_from_spec` 已通过 [`LlmAgentBuilder::with_single_flow_defaults`]
    ///   启用身份、profile 上下文与记忆预加载等处理器；
    /// - App 侧：本方法在 `from_spec` 的基础上追加一组常用插件：
    ///   - [`MemoryToolPlugin`]：解析 `set_memory` / `set_profile` 等工具结果并写入状态；
    ///   - [`ControlToolPlugin`]：解析 `get_user_choice` / `exit_loop` 等控制类工具；
    ///   - [`ArtifactInjectionPlugin`]：配合 artifacts 工具，将加载的文本注入到下一轮请求。
    ///
    /// 如果 `spec.plugins` 已显式声明插件，本方法会在其基础上**追加**上述插件，
    /// 不做去重检查；如需完全自定义插件集合，请直接使用 [`from_spec`]。
    pub fn from_spec_single_flow(spec: AppSpec, registry: &ToolRegistry) -> AdkResult<Self> {
        let mut builder = Self::from_spec(spec, registry)?;
        builder = builder.with_single_flow_profile();
        Ok(builder)
    }

    /// Create a builder from an [`AppSpec`] with an "AutoFlow-style" plugin
    /// profile (SingleFlow + agent transfer 支持)。
    ///
    /// 在 [`from_spec_single_flow`] 的基础上，额外启用：
    /// - [`TransferToAgentPlugin`]：解析 `transfer_to_agent` 工具结果并驱动多 Agent 调度；
    ///
    /// 注意：AutoFlow 假设你的 Agent 树中存在子 Agent，并且相关 Agent 已声明
    /// `transfer_to_agent` 工具（或由 `build_agent_from_spec` 自动注入）。
    pub fn from_spec_auto_flow(spec: AppSpec, registry: &ToolRegistry) -> AdkResult<Self> {
        let mut builder = Self::from_spec(spec, registry)?;
        builder = builder.with_auto_flow_profile();
        Ok(builder)
    }
}

impl<S: SessionService> AdkAppBuilder<S> {
    /// Set the root agent of the application.
    pub fn root_agent(mut self, agent: LlmAgent) -> Self {
        self.root_agent = Some(Arc::new(agent));
        self
    }

    /// Set the root agent from an existing `Arc<dyn Agent>`.
    pub fn root_agent_arc(mut self, agent: Arc<dyn Agent>) -> Self {
        self.root_agent = Some(agent);
        self
    }

    /// Override the default run configuration.
    pub fn run_config(mut self, config: RunConfig) -> Self {
        self.run_config = config;
        self
    }

    /// Replace the entire plugin list.
    pub fn plugins(mut self, plugins: Plugins) -> Self {
        self.plugins = plugins;
        self
    }

    /// Add a single plugin.
    pub fn plugin(mut self, plugin: Arc<dyn Plugin>) -> Self {
        self.plugins.push(plugin);
        self
    }

    /// Append a default set of plugins for a "SingleFlow-style" app.
    ///
    /// 该方法在现有插件列表基础上追加以下插件（不做去重）：
    /// - [`MemoryToolPlugin`]
    /// - [`ControlToolPlugin`]
    /// - [`ArtifactInjectionPlugin`]
    /// - [`ToolConfirmationPlugin`]
    ///
    /// 适合作为“开箱即用”的默认行为：只要 Agent 使用了对应工具，这些插件就会把工具
    /// 输出转换为 `EventActions` / `Session.state` 的更新。
    pub fn with_single_flow_profile(mut self) -> Self {
        self.plugins.push(Arc::new(MemoryToolPlugin));
        self.plugins.push(Arc::new(ControlToolPlugin));
        self.plugins.push(Arc::new(ArtifactInjectionPlugin));
        self.plugins.push(Arc::new(ToolConfirmationPlugin));
        self
    }

    /// Append a default set of plugins for an "AutoFlow-style" app.
    ///
    /// 在 [`with_single_flow_profile`] 的基础上，额外启用：
    /// - [`TransferToAgentPlugin`]：驱动 `transfer_to_agent` 工具产生的 Agent 间迁移。
    ///
    /// 推荐用法：
    /// - 有多 Agent 树 + 希望复刻 Python ADK AutoFlow 的迁移行为；
    /// - 不在 `spec.plugins` 中显式声明这些插件，而是通过本方法一键注入。
    pub fn with_auto_flow_profile(mut self) -> Self {
        self = self.with_single_flow_profile();
        self.plugins.push(Arc::new(TransferToAgentPlugin));
        self
    }

    /// Attach an external memory service used by tools like `load_memory`
    /// and processors such as `MemoryPreloadProcessor`.
    pub fn memory_service(mut self, memory_service: Arc<dyn crate::memory::MemoryService>) -> Self {
        self.memory_service = Some(memory_service);
        self
    }

    /// Swap the session service while preserving other builder fields.
    pub fn with_session_service<T: SessionService>(self, session_service: T) -> AdkAppBuilder<T> {
        AdkAppBuilder {
            app_name: self.app_name,
            root_agent: self.root_agent,
            session_service,
            run_config: self.run_config,
            plugins: self.plugins,
            memory_service: self.memory_service,
        }
    }

    /// Build the [`AdkApp`] and its underlying [`Runner`].
    pub fn build(self) -> AdkResult<AdkApp<S>> {
        let agent = self.root_agent.ok_or_else(|| {
            crate::error::AdkError::Config("AdkAppBuilder: root_agent is required".to_string())
        })?;

        let mut runner = Runner::with_run_config(
            self.app_name.clone(),
            agent,
            self.session_service,
            self.run_config,
        );

        if let Some(ms) = self.memory_service {
            runner = runner.with_memory_service(ms);
        }

        runner = runner.with_plugins(self.plugins);

        Ok(AdkApp {
            name: self.app_name,
            runner,
        })
    }
}
