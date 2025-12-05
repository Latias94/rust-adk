//! Demonstrates a recommended error-handling pattern for `AdkError`.
//!
//! Usage (from repo root):
//!   cargo run --example error_handling --features runtime-tokio -- "你的问题..."
//!
//! This example is intentionally small: it builds a trivial single-agent app
//! and shows how to classify and render different `AdkError` variants.

use std::env;
use std::error::Error;

use rust_adk::prelude::*;
use siumai::prelude::*;

/// Map `AdkError` into a short classification string and a user-facing message.
fn classify_error(err: &AdkError) -> (&'static str, String) {
    match err {
        AdkError::Config(msg) => (
            "config",
            format!("配置错误（请检查 Agent/Flow/App 配置）：{msg}"),
        ),
        AdkError::Model(e) => ("model", format!("模型调用失败（可能是网络/限流问题）：{e}")),
        AdkError::Tool { tool_name, source } => {
            ("tool", format!("工具 `{tool_name}` 执行失败：{source}"))
        }
        AdkError::UnknownTool(name) => (
            "unknown_tool",
            format!("LLM 请求了未知工具 `{name}`，请检查 prompt 或工具注册。"),
        ),
        AdkError::Storage(msg) => (
            "storage",
            format!("持久化/存储错误（Session/Artifact/代码执行）：{msg}"),
        ),
        AdkError::Serialization(msg) => (
            "serialization",
            format!("序列化/反序列化错误（数据格式不合法或损坏）：{msg}"),
        ),
        AdkError::Concurrency(msg) => {
            ("concurrency", format!("并发错误（例如锁被 poison）：{msg}"))
        }
        AdkError::LlmCallsLimitExceeded { max, actual } => (
            "llm_calls_limit",
            format!("LLM 调用次数超出上限：限制 {max}，实际 {actual}。"),
        ),
        AdkError::Internal(msg) => ("internal", format!("内部错误（未细分）：{msg}")),
    }
}

/// Render an `AdkError` to the CLI with a consistent style.
fn render_cli_error(err: &AdkError) {
    let (kind, msg) = classify_error(err);
    eprintln!("\n[ADK ERROR] kind={kind}\n{msg}\n");
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() {
        eprintln!(
            "Usage: error_handling <text>\n\
             Example: cargo run --example error_handling --features runtime-tokio -- \"你好，帮我总结一下 Rust 的所有权。\""
        );
        return Ok(());
    }
    let text = args.join(" ");

    // Build a simple LLM client. In实际项目中你可能会从配置/环境变量构建。
    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // 构造一个最简单的单 Agent 应用：仅使用系统指令和默认工具集（无工具也可）。
    let agent = LlmAgent::builder("assistant")
        .description("Helpful assistant for error-handling demo")
        .instruction(InstructionConfig {
            system: Some(
                "You are a helpful assistant. Answer the user's question in Chinese.".to_string(),
            ),
        })
        .build();

    let runner = Runner::new("error_handling_app".to_string(), Arc::new(agent));
    let app = AdkApp {
        name: "error_handling_app".to_string(),
        runner,
    };

    let user_id = "demo-user";
    let session_id = "demo-session";

    println!(">>> 用户输入: {text}\n");

    match app.run_text(&client, user_id, session_id, &text).await {
        Ok(events) => {
            if let Some(final_text) = rust_adk::event::final_text_from_events(&events) {
                println!("<<< 最终回答:\n{final_text}");
            } else {
                println!("<<< 未找到最终回答（可能是仅工具调用或中间事件）。");
            }
        }
        Err(err) => {
            render_cli_error(&err);
        }
    }

    Ok(())
}
