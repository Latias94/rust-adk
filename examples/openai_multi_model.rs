//! Multi-model multi-agent example using `ModelRegistry` and per-agent model hints.
//!
//! This example demonstrates how to:
//! - Build a small planner/worker agent tree.
//! - Attach a simple `transfer_to_agent` flow so the planner can delegate work.
//! - Use `ModelRegistry` + `run_text_with_router` to route different agents to
//!   different underlying LLM clients.
//!
//! Rough behavior:
//! - `planner` (model hint `"fast"`) runs on a cheaper / faster model.
//! - `writer`  (model hint `"deep"`) runs on a stronger model for final output.

use std::error::Error;
use std::sync::Arc;

use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    // Build two OpenAI clients with different models.
    let fast_client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    let deep_client = LlmBuilder::new().openai().model("gpt-4o").build().await?;

    // Wrap them into a ModelRegistry.
    let fast_arc: Arc<dyn siumai::traits::ChatCapability> = Arc::new(fast_client);
    let deep_arc: Arc<dyn siumai::traits::ChatCapability> = Arc::new(deep_client);

    let model_registry = ModelRegistry::new(fast_arc.clone())
        .with_model("fast", fast_arc.clone())
        .with_model("deep", deep_arc.clone());

    // ---------- Build a multi-agent tree with model hints ----------

    // Worker agent that produces the final study plan, using the "deep" model.
    let writer = LlmAgent::builder("writer")
        .description("A careful writer that produces final, polished answers.")
        .instruction(
            "你是一个负责输出最终学习计划的助手，请根据上游提供的分析和提纲，\
             给出结构清晰、可执行的详细计划。",
        )
        .model("deep")
        .build();

    // Planner agent running on the "fast" model, delegating to the writer.
    let planner = LlmAgent::builder("planner")
        .description("A fast planner that breaks down the task and calls the writer.")
        .instruction(
            "你是任务规划助手，先帮助用户理清需求并给出一个提纲，\
             然后把任务转交给 `writer` agent 生成最终答案。\n\
             当你准备好让 writer 工作时，请使用 `transfer_to_agent` 工具。",
        )
        .model("fast")
        .tool(transfer_to_agent_tool())
        .sub_agent(writer)
        .build();

    // App with planner as the root.
    let app = AdkAppBuilder::new("rust-adk-multi-model")
        .root_agent(planner)
        .plugin(Arc::new(TransferToAgentPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "multi-model-user";
    let session_id = "multi-model-session";

    let prompt = "帮我设计一个为期三天的 Rust 入门学习计划，我每天可以投入 2 小时。";
    println!(">>> 用户输入: {prompt}\n");

    // Use run_text_with_router so that each agent picks its client from the
    // ModelRegistry based on its `model()` hint.
    let events = app
        .run_text_with_router(&model_registry, user_id, session_id, prompt)
        .await?;

    for evt in events.into_iter().filter_map(|e| e.ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                println!("[{}] {}\n", evt.author, text.trim());
            }
        }
    }

    Ok(())
}
