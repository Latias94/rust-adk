//! Minimal example of building an app from `AppSpec` and `ToolRegistry`.
//!
//! This shows how to describe agents in a configuration-friendly way and
//! construct an `AdkApp` without manually wiring `LlmAgent` trees.

use rust_adk::apps::{AgentSpec, AppSpec, default_tool_registry};
use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use siumai::prelude::*;
use std::error::Error;

#[derive(Debug, Deserialize, JsonSchema)]
struct EchoArgs {
    text: String,
}

// Simple tool that echoes the input text with a prefix.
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
    let client = LlmBuilder::new().openai().model("gpt-5").build().await?;

    // Define app/agent spec
    let app_spec = AppSpec {
        app_name: "rust-adk-spec-basic".to_string(),
        root_agent: AgentSpec {
            name: "root".to_string(),
            description: Some("Root agent defined via spec".to_string()),
            instruction: Some(
                "你是一个简单的助手，可以调用 `echo` 工具来复述用户输入，\
                 并在必要时直接用自然语言回答。"
                    .to_string(),
            ),
            model: None,
            tools: vec!["echo".to_string()],
            sub_agents: Vec::new(),
        },
        run_config: None,
        plugins: vec!["basic_telemetry".to_string()],
    };

    // Prepare tool registry: built-in tools + custom "echo"
    let mut registry = default_tool_registry(None);
    registry.register_tool("echo", || echo());

    // Build app from spec with SingleFlow-style defaults (identity/profile/memory).
    let app_builder = AdkAppBuilder::from_spec_single_flow(app_spec, &registry)?;
    let app = app_builder.build()?;

    let user_id = "spec-user";
    let session_id = "spec-session";

    let prompt = "请重复这句话，并用工具把原文包在 echo 输出里：Rust ADK 很好用。";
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
