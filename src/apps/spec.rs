//! Configuration-style specs for building apps and agents.
//!
//! This module defines simple data structures (`AppSpec`, `AgentSpec`) that
//! describe an application in a configuration-friendly way, plus a minimal
//! tool registry and helpers to construct `LlmAgent` trees from specs.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::agent::{Agent, LlmAgent, LlmAgentBuilder, LoopAgent};
use crate::artifact::ArtifactStore;
use crate::error::{AdkError, AdkResult};
use crate::pipeline::ArtifactHintProcessor;
use crate::run_config::RunConfig;
use crate::tool::Tool;

/// Specification for a single agent in an app.
///
/// This is intentionally minimal and configuration-friendly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentSpec {
    /// Agent type: "LlmAgent" (default) or "LoopAgent".
    ///
    /// 为了与 Python ADK 的 `AgentConfig` 对齐，这里引入 `agent_type` 字段：
    /// - 省略或为 `"LlmAgent"` 时，构建普通的 [`LlmAgent`]；
    /// - 为 `"LoopAgent"` 时，构建基于子 Agent 的循环控制 Agent（[`LoopAgent`]）。
    #[serde(default = "default_agent_type")]
    pub agent_type: String,
    /// Agent name (must be unique within the app).
    pub name: String,
    /// Optional human-readable description.
    #[serde(default)]
    pub description: Option<String>,
    /// Optional system instruction.
    #[serde(default)]
    pub instruction: Option<String>,
    /// Optional model name hint for this agent (e.g. "gpt-4o-mini").
    ///
    /// `rust-adk` 本身不会根据该字段自动切换 LLM 客户端；它仅作为元数据被保存到
    /// [`LlmAgent`] 中，方便宿主应用按 agent 选择不同的模型。
    #[serde(default)]
    pub model: Option<String>,
    /// List of tool names to attach to this agent.
    ///
    /// Names are resolved via [`ToolRegistry`]. Built-in tools can also be
    /// injected automatically when appropriate (e.g. `transfer_to_agent`).
    #[serde(default)]
    pub tools: Vec<String>,
    /// Nested sub-agents (children in the agent tree).
    #[serde(default)]
    pub sub_agents: Vec<AgentSpec>,
}

fn default_agent_type() -> String {
    "LlmAgent".to_string()
}

/// Specification for a whole app.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSpec {
    /// Application name (used as `app_name` in sessions and telemetry).
    pub app_name: String,
    /// Root agent configuration.
    pub root_agent: AgentSpec,
    /// Optional run configuration (streaming mode, LLM call limits, etc.).
    #[serde(default)]
    pub run_config: Option<RunConfig>,
    /// List of plugin names to attach to the app.
    ///
    /// Supported built-ins:
    /// - `transfer_to_agent`
    /// - `basic_telemetry`
    /// - `memory`
    /// - `control`
    #[serde(default)]
    pub plugins: Vec<String>,
}

/// Factory type for creating tools by name.
///
/// We keep factories extremely simple: they return a preconfigured
/// `Arc<dyn Tool>`. Tools are expected to be stateless or internally
/// synchronized.
pub type ToolFactory = Arc<dyn Fn() -> Arc<dyn Tool> + Send + Sync>;

/// Registry mapping tool names to constructors.
#[derive(Default)]
pub struct ToolRegistry {
    factories: HashMap<String, ToolFactory>,
}

impl ToolRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self {
            factories: HashMap::new(),
        }
    }

    /// Register a tool factory for the given name.
    ///
    /// If a factory for this name already exists, it will be overwritten.
    pub fn register_tool<F>(&mut self, name: impl Into<String>, factory: F)
    where
        F: Fn() -> Arc<dyn Tool> + Send + Sync + 'static,
    {
        self.factories.insert(name.into(), Arc::new(factory));
    }

    /// Builder-style API for chaining registrations.
    pub fn with_tool<F>(mut self, name: impl Into<String>, factory: F) -> Self
    where
        F: Fn() -> Arc<dyn Tool> + Send + Sync + 'static,
    {
        self.register_tool(name, factory);
        self
    }

    /// Build a tool by name, if a factory is registered.
    pub fn build_tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.factories.get(name).map(|f| f())
    }
}

/// Build a [`ToolRegistry`] populated with built-in tools.
///
/// - Always registers:
///   - `transfer_to_agent`
///   - `set_memory`, `get_memory`, `get_user_choice`, `exit_loop` (memory/control)
/// - If an [`ArtifactStore`] is provided:
///   - `save_text_artifact`, `load_text_artifact`, `list_artifacts`
pub fn default_tool_registry(artifact_store: Option<Arc<dyn ArtifactStore>>) -> ToolRegistry {
    let mut registry = ToolRegistry::new();

    // transfer_to_agent - allow override by user if desired
    registry.register_tool("transfer_to_agent", || {
        crate::tool::transfer_to_agent_tool()
    });

    // Memory / control tools
    registry.register_tool("set_memory", || crate::memory::set_memory());
    registry.register_tool("get_memory", || crate::memory::get_memory());
    registry.register_tool("load_memory", || crate::memory::load_memory());
    registry.register_tool("set_profile", || crate::memory::set_profile());
    registry.register_tool("get_profile", || crate::memory::get_profile());
    registry.register_tool("get_user_choice", || crate::memory::get_user_choice());
    registry.register_tool("exit_loop", || crate::memory::exit_loop());
    registry.register_tool("request_tool_confirmation", || {
        crate::memory::request_tool_confirmation()
    });

    // Artifact tools (only if a store is provided)
    if let Some(store) = artifact_store {
        let store_save = store.clone();
        let store_load = store.clone();
        let store_list = store.clone();

        registry.register_tool("save_text_artifact", move || {
            crate::artifact::save_text_artifact_tool(store_save.clone())
        });
        registry.register_tool("load_text_artifact", move || {
            crate::artifact::load_text_artifact_tool(store_load.clone())
        });
        registry.register_tool("list_artifacts", move || {
            crate::artifact::list_artifacts_tool(store_list.clone())
        });
    }

    registry
}

/// Build an `LlmAgent` tree from a spec using the given tool registry.
fn build_llm_agent_from_spec(spec: &AgentSpec, registry: &ToolRegistry) -> AdkResult<LlmAgent> {
    // Build sub-agents first (depth-first).
    let mut sub_agents: Vec<LlmAgent> = Vec::new();
    for child in &spec.sub_agents {
        // LlmAgent 目前仅支持 LlmAgent 类型的子 Agent；如果在配置中声明了非 LlmAgent，
        // 这里直接报错，提示用户改为在更高一层挂接 LoopAgent 等复合 Agent。
        if child.agent_type != "LlmAgent" {
            return Err(AdkError::Config(format!(
                "Agent `{}` (type=LlmAgent) cannot have sub-agent `{}` of type `{}`; \
                 please wrap non-LlmAgent nodes under a dedicated LoopAgent or other composite agent.",
                spec.name, child.name, child.agent_type
            )));
        }
        sub_agents.push(build_llm_agent_from_spec(child, registry)?);
    }

    let mut builder = LlmAgentBuilder::new(spec.name.clone());

    if let Some(desc) = &spec.description {
        builder = builder.description(desc.clone());
    }
    if let Some(instr) = &spec.instruction {
        builder = builder.instruction(instr.clone());
    }
    if let Some(model) = &spec.model {
        builder = builder.model(model.clone());
    }

    // Attach tools resolved from registry.
    let mut has_artifact_tools = false;
    for tool_name in &spec.tools {
        if let Some(tool) = registry.build_tool(tool_name) {
            builder = builder.tool(tool);
        } else {
            return Err(AdkError::Config(format!(
                "Tool `{}` not found in ToolRegistry when building agent `{}`",
                tool_name, spec.name
            )));
        }

        // 粗粒度判定：如果该 Agent 声明使用 artifacts 相关工具，则后续自动挂载
        // `ArtifactHintProcessor`，在每次请求前注入一条提示性 system 消息。
        match tool_name.as_str() {
            "save_text_artifact" | "load_text_artifact" | "list_artifacts" => {
                has_artifact_tools = true;
            }
            _ => {}
        }
    }

    // If the agent has sub-agents but no explicit transfer_to_agent tool,
    // inject the built-in one (or from registry) to match ADK ergonomics.
    if !sub_agents.is_empty() && !spec.tools.iter().any(|t| t == "transfer_to_agent") {
        if let Some(tool) = registry.build_tool("transfer_to_agent") {
            builder = builder.tool(tool);
        } else {
            // Fallback to the built-in transfer_to_agent tool.
            builder = builder.tool(crate::tool::transfer_to_agent_tool());
        }
    }

    // 如果该 Agent 使用了 artifacts 工具，自动增加一个轻量的 artifacts 提示处理器，
    // 使其行为更接近 Python ADK 的 `load_artifacts` 流水线。
    if has_artifact_tools {
        builder = builder.request_processor(Arc::new(ArtifactHintProcessor::new()));
    }

    // Attach sub-agents.
    for child in sub_agents {
        builder = builder.sub_agent(child);
    }

    // 为通过配置构建的 Agent 启用一组默认的「SingleFlow 风格」处理器：
    // - 身份说明（identity）
    // - 用户画像上下文（profile）
    // - 轻量记忆预加载（memory preload）
    //
    // 这让基于 AppSpec 的应用在不额外写代码的情况下，就能获得与 Python ADK
    // SingleFlow 相近的默认行为。
    builder = builder.with_single_flow_defaults();

    Ok(builder.build())
}

/// Build a generic [`Agent`] tree from a spec using the given tool registry.
///
/// 当前支持的 `agent_type`：
/// - `"LlmAgent"`（默认）：构建一个具备工具与子 Agent 树的 LlmAgent；
/// - `"LoopAgent"`：构建一个基于子 Agent 的循环调度 Agent（[`LoopAgent`]），其
///   子节点可以是任意 Agent 类型（包括嵌套 LoopAgent）。
pub fn build_agent_from_spec(
    spec: &AgentSpec,
    registry: &ToolRegistry,
) -> AdkResult<Arc<dyn Agent>> {
    match spec.agent_type.as_str() {
        "LlmAgent" | "" => {
            let agent = build_llm_agent_from_spec(spec, registry)?;
            Ok(Arc::new(agent) as Arc<dyn Agent>)
        }
        "LoopAgent" => {
            // 先按子 spec 构建子 Agent 列表
            let mut sub_agents: Vec<Arc<dyn Agent>> = Vec::new();
            for child in &spec.sub_agents {
                sub_agents.push(build_agent_from_spec(child, registry)?);
            }

            let mut builder = LoopAgent::builder(spec.name.clone()).description(
                spec.description
                    .clone()
                    .unwrap_or_else(|| "Loop agent".to_string()),
            );

            // LoopAgent 本身不直接挂工具与模型；相关控制由子 Agent 完成。
            // 如未来需要，可以在此扩展支持 LoopAgent 层面的工具/配置。

            for child in sub_agents {
                builder = builder.sub_agent(child);
            }

            let loop_agent = builder.build();
            Ok(Arc::new(loop_agent) as Arc<dyn Agent>)
        }
        other => Err(AdkError::Config(format!(
            "Unsupported agent_type `{other}` for agent `{}`; expected `LlmAgent` or `LoopAgent`.",
            spec.name
        ))),
    }
}
