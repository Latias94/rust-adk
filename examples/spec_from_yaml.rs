//! Example: build an app from a YAML `AppSpec`.
//!
//! This demonstrates how to:
//! - Load an `AppSpec` from a YAML file.
//! - Use `default_tool_registry` plus a custom tool.
//! - Build an `AdkApp` via `AdkAppBuilder::from_spec`.

use std::error::Error;

use rust_adk::apps::{AppSpec, default_tool_registry};
use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use siumai::prelude::*;

#[derive(Debug, Deserialize, JsonSchema)]
struct EchoArgs {
    text: String,
}

// Simple echo tool, same as in `spec_basic`.
rust_adk::adk_tool! {
    pub fn echo(args: EchoArgs) "Echo back the given text with a prefix." {
        Ok(json!({
            "echoed": format!("ECHO: {}", args.text),
        }))
    }
}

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

    // Load AppSpec from YAML embedded at compile time
    const APP_SPEC_YAML: &str = include_str!("app_spec.yaml");
    let app_spec: AppSpec = serde_yaml::from_str(APP_SPEC_YAML)?;

    // Prepare tool registry: built-in tools + custom echo
    let mut registry = default_tool_registry(None);
    registry.register_tool("echo", || echo());

    // Build app from spec with SingleFlow-style defaults.
    let app_builder = AdkAppBuilder::from_spec_single_flow(app_spec, &registry)?;
    let app = app_builder.build()?;

    let user_id = "yaml-user";
    let session_id = "yaml-session";

    let prompt = "请重复这句话，并用工具把原文包在 echo 输出里：Rust ADK from YAML。";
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
