//! Example: use `JsonOnlyResponseProcessor` to enforce JSON-only outputs.
//!
//! 场景：
//! - 我们希望某个 Agent 始终以「纯 JSON 文本」作答，方便后续做结构化处理；
//! - 在系统提示中明确要求只输出 JSON；
//! - 在响应侧挂上 `JsonOnlyResponseProcessor`，如果返回的不是合法 JSON 就直接报错。
//!
//! Usage:
//!   cargo run --example structured_output_processor --features runtime-tokio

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

    // ---------- 构建一个要求输出 JSON 的 Agent ----------

    let json_processor = Arc::new(JsonOnlyResponseProcessor::default());

    let agent = LlmAgent::builder("json-agent")
        .description("返回严格 JSON 的结构化助手。")
        .instruction(
            "你是一个只返回 JSON 的助手。\n\
             请严格按照下面的结构输出，并且不要包含任何额外说明文字：\n\n\
             {\n  \"title\": string,\n  \"summary\": string,\n  \"tags\": string[]\n}\n\n\
             只输出 JSON，不能有前后缀说明。",
        )
        .response_processor(json_processor)
        .build();

    let app = AdkAppBuilder::new("rust-adk-structured-output")
        .root_agent(agent)
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "structured-user";
    let session_id = "structured-session";

    let prompt = "请为一篇介绍 Rust 学习路径的文章生成标题、摘要和 3 个标签。";

    let events = app
        .run_text(&client, user_id, session_id, prompt)
        .await
        .expect("model call failed");

    println!("=== Raw events (JSON-only response expected) ===");
    for evt in &events {
        if let Ok(e) = evt {
            if let Some(content) = &e.content {
                if let Some(text) = content.text() {
                    println!("Event[{}] text:\n{}\n", e.author, text);
                }
            }
        } else if let Err(e) = evt {
            eprintln!("Event error: {e:?}");
        }
    }

    // 也可以从最后一个成功事件中尝试解析 JSON。
    if let Some(Ok(last)) = events.iter().rev().find(|e| e.as_ref().ok().is_some()) {
        if let Some(content) = &last.content {
            if let Some(text) = content.text() {
                println!("=== Parsed JSON object ===");
                match serde_json::from_str::<serde_json::Value>(text) {
                    Ok(v) => println!("{}", serde_json::to_string_pretty(&v)?),
                    Err(e) => eprintln!("Failed to parse JSON from final text: {e}"),
                }
            }
        }
    }

    Ok(())
}
