//! 示例：使用 `plan_react_instruction` 构造一个简单的 Plan‑Re‑Act 风格 Agent。
//!
//! 该示例演示如何：
//! - 使用预置的 `plan_react_instruction()` 作为系统指令；
//! - 让模型按照「先规划、再行动、最后回答」的结构组织输出（带有标签）；
//! - 目前不额外解析这些标签，只是让输出更易读，后续如有需要可以配合
//!   `ResponseProcessor` 或业务逻辑进行进一步拆分。
//!
//! 运行方式：
//!   source .env
//!   cargo run --example plan_react_basic --features runtime-tokio -- \
//!     "请帮我规划三天的 Rust 学习步骤，并给出对应的资源建议。"

use std::env;
use std::error::Error;
use std::sync::Arc;

use futures::StreamExt;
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

    let args: Vec<String> = env::args().skip(1).collect();
    let user_text = if args.is_empty() {
        "请帮我规划三天的 Rust 学习步骤，并给出对应的资源建议。".to_string()
    } else {
        args.join(" ")
    };

    // ---------- 构建带 Plan‑Re‑Act 指令的单 Agent ----------

    let agent = LlmAgent::builder("plan-react-agent")
        .description("使用 Plan‑Re‑Act 风格思考的单 Agent。")
        .instruction(plan_react_instruction())
        .build();

    let app = AdkAppBuilder::new("rust-adk-plan-react-basic")
        .root_agent(agent)
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "plan-react-user";
    let session_id = "plan-react-session";

    println!(">>> 用户输入: {user_text}\n");

    let mut stream = app.run_stream_text(&client, user_id, session_id, &user_text);

    while let Some(event_res) = stream.next().await {
        match event_res {
            Ok(event) => {
                if let Some(content) = &event.content {
                    if let Some(text) = content.text() {
                        println!("[{}] {}", event.author, text.trim());
                    }
                }
            }
            Err(e) => eprintln!("事件处理出错: {e:?}"),
        }
    }

    Ok(())
}
