//! Rust ADK - 实验性 Agent Development Kit（Rust 版本）
//!
//! 当前阶段目标（已基本实现）：
//! - 支持多 Agent（包括 agent 之间的 transfer 与调用栈调度）
//! - 支持工具调用（基于 siumai 的 function calling）
//! - 提供简洁的人体工学接口，并内置 Runner / Session / 插件体系

pub mod agent;
pub mod agents;
pub mod apps;
pub mod artifact;
pub mod code_executor;
pub mod error;
pub mod evaluation;
pub mod event;
pub mod flows;
pub mod invocation;
mod macros;
pub mod memory;
pub mod pipeline;
pub mod planner;
pub mod plugin;
pub mod run_config;
pub mod runner;
pub mod session;
pub mod tool;
#[cfg(feature = "web-tools")]
pub mod web_tools;

// 常用类型的预导入，方便用户快速上手
pub mod prelude {
    pub use crate::agent::{Agent, LlmAgent, LlmAgentBuilder, LoopAgent, ToolHook};
    pub use crate::agents::LoopOrchestrator;
    pub use crate::apps::{AdkApp, AdkAppBuilder};
    pub use crate::artifact::{
        ArtifactMetadata, ArtifactStore, FileArtifactStore, InMemoryArtifactStore,
        ListArtifactsArgs, LoadTextArtifactArgs, SaveTextArtifactArgs, list_artifacts_tool,
        load_text_artifact_tool, save_text_artifact_tool,
    };
    pub use crate::code_executor::{
        CodeExecutionFile, CodeExecutionInput, CodeExecutionResult, CodeExecutor,
    };
    pub use crate::error::{AdkError, AdkResult};
    pub use crate::evaluation::{
        EvalDataset, EvalJudgeConfig, EvalJudgeResult, EvalRunSummary, EvalSample, EvalStatus,
        ResponseMatchResult, compute_response_match, evaluate_samples,
        hallucination_judge_config_zh, judge_with_llm, quality_judge_config_zh, rouge1_f_score,
        safety_judge_config_zh,
    };
    pub use crate::event::{Event, EventActions};
    pub use crate::flows::{
        Flow, FlowEdgeSpec, FlowErrorStrategy, FlowGraph, FlowGraphBuilder, FlowGraphSpec,
        FlowSpec, FlowStep, FlowStepResult, FlowStepSpec, run_flow, run_flow_with_strategy,
    };
    pub use crate::invocation::InvocationContext;
    pub use crate::memory::{
        EscalateArgs, ExitLoopArgs, GetMemoryArgs, GetProfileArgs, GetUserChoiceArgs,
        InMemoryMemoryService, LoadMemoryArgs, Memory, MemoryEntry, MemoryService, MemoryState,
        PendingToolConfirmation, PendingUserChoice, RequestToolConfirmationArgs, SetMemoryArgs,
        SetProfileArgs, escalate, execute_pending_tool_confirmation, exit_loop, get_memory,
        get_profile, get_user_choice, load_memory, request_tool_confirmation, set_memory,
        set_profile,
    };
    pub use crate::pipeline::{
        ArtifactHintProcessor, IdentityProcessor, JsonOnlyResponseProcessor,
        MemoryPreloadProcessor, PlanReactFinalAnswerProcessor, ProfileContextProcessor,
        RequestProcessor, ResponseProcessor, SystemInstructionProcessor,
    };
    pub use crate::planner::plan_react_instruction;
    pub use crate::plugin::{
        ArtifactInjectionPlugin, BasicTelemetryPlugin, CodeExecutionArtifactPlugin,
        ControlToolPlugin, MemoryToolPlugin, ModelResponseToolPlugin, Plugin, Plugins,
        ToolConfirmationPlugin, ToolMetricsPlugin, TransferToAgentPlugin,
    };
    pub use crate::run_config::{RunConfig, StreamingMode};
    pub use crate::runner::{AgentClientRouter, ModelRegistry, Runner};
    pub use crate::session::{FileSessionService, InMemorySessionService, Session, SessionService};
    pub use crate::tool::{
        FunctionTool, Tool, ToolContext, set_model_response_tool, transfer_to_agent_tool,
    };

    // Web 相关内置工具（仅在启用 `web-tools` feature 时可用）
    #[cfg(feature = "web-tools")]
    pub use crate::web_tools::{LoadWebPageArgs, load_web_page};

    // 直接复用 siumai 的常用类型
    pub use siumai::types::{ChatMessage, ContentPart, MessageContent, Tool as SiumaiTool};

    // 导出宏
    pub use crate::{adk_ctx_tool, adk_tool};
}
