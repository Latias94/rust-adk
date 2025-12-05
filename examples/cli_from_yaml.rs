//! Simple CLI wrapper that loads an `AppSpec` from a YAML file and runs
//! a single non-streaming call.
//!
//! Usage (from repo root):
//!   cargo run --example cli_from_yaml --features runtime-tokio -- \
//!       examples/app_spec.yaml "你的问题..."

use std::env;
use std::error::Error;
use std::fs;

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

    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 2 {
        eprintln!(
            "Usage: cli_from_yaml <app_spec.yaml> <text>\n\
             Example: cargo run --example cli_from_yaml --features runtime-tokio -- \
             examples/app_spec.yaml \"你好，帮我重复这句话。\""
        );
        return Ok(());
    }

    let spec_path = args.remove(0);
    let text = args.join(" ");

    let yaml = fs::read_to_string(&spec_path)?;
    let app_spec: AppSpec = serde_yaml::from_str(&yaml)?;

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    let mut registry = default_tool_registry(None);
    registry.register_tool("echo", || echo());

    // Build app with SingleFlow-style defaults for the underlying agents.
    let app_builder = AdkAppBuilder::from_spec_single_flow(app_spec, &registry)?;
    let app = app_builder.build()?;

    let user_id = "cli-user";
    let session_id = "cli-session";

    println!(">>> 用户输入: {text}\n");
    let events = app.run_text(&client, user_id, session_id, &text).await?;

    for evt in events.into_iter().filter_map(|e| e.ok()) {
        if let Some(content) = &evt.content {
            if let Some(t) = content.text() {
                println!("[{}] {}", evt.author, t.trim());
            }
        }
    }

    Ok(())
}
