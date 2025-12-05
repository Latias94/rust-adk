//! Example: build a multi-agent app from a YAML `AppSpec` using
//! AutoFlow-style defaults (SingleFlow pipeline + agent transfer).
//!
//! This demonstrates how to:
//! - Describe a small agent tree (entry -> planner -> writer) in YAML;
//! - Use `transfer_to_agent` for agent-to-agent routing;
//! - Build an `AdkApp` via `AdkAppBuilder::from_spec_auto_flow`.

use std::error::Error;

use rust_adk::apps::{AppSpec, default_tool_registry};
use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    // Build OpenAI client
    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // Load AppSpec from YAML embedded at compile time.
    const APP_SPEC_YAML: &str = include_str!("app_spec_auto_flow.yaml");
    let app_spec: AppSpec = serde_yaml::from_str(APP_SPEC_YAML)?;

    // Built-in tools are sufficient here (`transfer_to_agent` is registered by default).
    let registry = default_tool_registry(None);

    // Build app from spec with AutoFlow-style defaults:
    // - Agent side: SingleFlow-style processors (identity/profile/memory preload)
    // - App side: plugins for memory/control/artifact/confirmation + transfer_to_agent
    let app_builder = AdkAppBuilder::from_spec_auto_flow(app_spec, &registry)?;
    let app = app_builder.build()?;

    let user_id = "auto-flow-user";
    let session_id = "auto-flow-session";

    let prompt = "帮我设计一个三天的 Rust 学习计划，并合理拆分规划和写作的工作。";
    println!(">>> 用户输入: {prompt}\n");

    let events = app.run_text(&client, user_id, session_id, prompt).await?;

    for evt in events.into_iter().filter_map(|e| e.ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                println!("[{}] {}", evt.author, text.trim());
            }
        }
    }

    Ok(())
}
