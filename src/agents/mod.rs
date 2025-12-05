//! Higher-level agent orchestration utilities.
//!
//! 当前模块提供一些“工作流级别”的 Agent 封装，例如 LoopOrchestrator。
//! 这些类型通常基于现有的 `AdkApp` / `LlmAgent` / Runner 能力，组合出更高层
//! 的控制流，而不是直接参与 Runner 的内部调度。

pub mod loop_agent;

pub use loop_agent::LoopOrchestrator;
