//! Example: build and run a flow graph from a YAML `FlowGraphSpec`.
//!
//! This shows how to:
//! - Describe a small DAG of steps in YAML (`FlowGraphSpec` + `FlowEdgeSpec`).
//! - Load the spec, turn it into a `FlowGraph`, and execute it.
//! - Reuse the same single-agent app as other flow examples.
//!
//! Usage:
//!   cargo run --example flow_graph_from_yaml --features runtime-tokio

use std::error::Error;
use std::fs;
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
        .description("A study planning assistant driven by a FlowGraph loaded from YAML.")
        .instruction(
            "你是一位 Rust 学习规划助手，请使用简洁自然的中文回答。\n\
             你会在多个步骤中逐步帮助用户澄清目标并制定学习计划，\
             请记住前面步骤中的对话内容，在后续步骤中加以利用。",
        )
        .build();

    let app = AdkAppBuilder::new("rust-adk-flow-graph-from-yaml")
        .root_agent(agent)
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- Load flow graph spec from YAML ----------

    let yaml = fs::read_to_string("examples/flow_graph_spec.yaml")?;
    let spec: FlowGraphSpec = serde_yaml::from_str(&yaml)?;
    let graph = spec.to_graph()?;

    let user_id = "flow-graph-yaml-user";
    let session_id = "flow-graph-yaml-session";

    println!("Running flow graph '{}' from YAML...\n", graph.name);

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
