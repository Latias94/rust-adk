//! Example: build and run a simple flow graph using `FlowGraphBuilder`.
//!
//! This shows how to:
//! - Construct a small DAG of `FlowStep`s in code.
//! - Use templates (`{{step:...}}`) across nodes.
//! - Run the graph over a single `AdkApp` and shared session.
//!
//! Usage:
//!   cargo run --example flow_graph --features runtime-tokio

use std::error::Error;
use std::sync::Arc;

use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // ---------- Build a simple assistant app ----------

    let agent = LlmAgent::builder("study-assistant")
        .description("A study planning assistant driven by a FlowGraph.")
        .instruction(
            "你是一位 Rust 学习规划助手，请使用简洁自然的中文回答。\n\
             你会在多个步骤中逐步帮助用户澄清目标并制定学习计划，\
             请记住前面步骤中的对话内容，在后续步骤中加以利用。",
        )
        .build();

    let app = AdkAppBuilder::new("rust-adk-flow-graph")
        .root_agent(agent)
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- Build a flow graph (clarify -> outline -> detailed) ----------

    let builder = FlowGraphBuilder::new("study-plan-graph")
        .add_step(
            "clarify_goal",
            "我的学习目标是：三天内入门 Rust，目标是能读懂简单的开源项目代码。\
             请先帮我用 1-2 句话重新表述这个目标，并补充你认为需要澄清的地方（如果有）。",
        )
        .add_step(
            "outline_plan",
            "在前一步的基础上，请帮我给出一个为期 3 天的 Rust 学习计划大纲，\
             每天给出 2-3 个关键任务即可，不需要展开细节。",
        )
        .add_step(
            "detailed_plan",
            "现在请基于刚才的大纲（{{step:outline_plan}}），输出一个详细的三天学习计划，\
             每天包括具体任务、参考资料建议和注意事项。",
        )
        .add_edge("clarify_goal", "outline_plan")
        .add_edge("outline_plan", "detailed_plan");

    let graph = builder.build()?;

    let user_id = "flow-graph-user";
    let session_id = "flow-graph-session";

    println!("Running flow graph '{}'...\n", graph.name);

    let results = graph.run(&app, &client, user_id, session_id).await;

    for (idx, res) in results.into_iter().enumerate() {
        match res {
            Ok(step_res) => {
                println!("=== Step {}: {} ===", idx + 1, step_res.step_name);
                if let Some(text) = step_res.final_text() {
                    println!("Final response:\n{}\n", text.trim());
                } else {
                    println!("No final text response.\n");
                }
            }
            Err(e) => {
                eprintln!("Step {} failed: {e:?}", idx + 1);
            }
        }
    }

    Ok(())
}
