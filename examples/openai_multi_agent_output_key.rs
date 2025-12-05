//! 多 Agent 示例：使用 `output_key` 在 Agent 之间通过会话记忆传递中间结果。
//!
//! 结构：
//! - planner：负责理解用户需求并生成一个简短的「计划摘要」，同时将摘要写入
//!   `Session.state["plan:summary"]`（通过 `LlmAgent.output_key` 实现），然后调用
//!   `transfer_to_agent` 把任务交给 writer。
//! - writer：从会话记忆 `plan:summary` 中读取 planner 的计划摘要（通过系统指令中的
//!   `{{memory:plan:summary}}` 模板），在此基础上生成最终回答。
//!
//! 运行方式：
//!   source .env
//!   cargo run --example openai_multi_agent_output_key --features runtime-tokio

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

    // ---------- 构建多 Agent ----------

    // writer：根据 planner 的 plan:summary 生成最终回答
    let writer = LlmAgent::builder("writer")
        .description("根据 planner 提供的简要计划摘要，为用户生成最终回答的写作 agent。")
        .instruction(
            "你是写作助手 writer。\n\
             - 会话记忆中，键 `plan:summary` 保存了来自 planner 的计划摘要，\
               你可以通过系统指令中的占位符 {{memory:plan:summary}} 理解该摘要。\n\
             - 请在充分理解摘要的基础上，为用户生成结构清晰、自然流畅的中文回答，\
               可以适当扩展细节，但不要偏离摘要的核心意图。\n\
             - 如果摘要为空或看起来无效，请直接基于当前用户问题自行组织回答。",
        )
        .build();

    // planner：生成计划摘要，并通过 output_key 写入 Session.state["plan:summary"]，
    // 然后把控制权交给 writer。
    let planner = LlmAgent::builder("planner")
        .description("负责理解用户需求并生成计划摘要的规划 agent。")
        .instruction(
            "你是规划助手 planner，负责理解用户的目标并生成一个简短的计划摘要。\n\
             - 请先用 1-3 句话，用中文总结用户的需求和你为其设计的大致处理思路，\
               这个总结将作为后续写作助手的 `plan:summary`。请尽量具体、可执行，但不要展开完整回答。\n\
             - 在完成计划摘要后，你需要调用工具 `transfer_to_agent`，把任务交给 `writer`：\n\
               - agent: 固定为 \"writer\"；\n\
               - input: 用自然语言简要说明你希望 writer 在摘要基础上生成怎样的最终回答（可以直接复用摘要）。\n\
             - 不要在本 agent 中给出最终长文回答。",
        )
        // 把本 Agent 的最终文本输出写入 Session.state["plan:summary"]
        .output_key("plan:summary")
        .tool(transfer_to_agent_tool())
        .sub_agent(writer)
        .build();

    let root_agent = planner;

    // ---------- 构建 App ----------

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(12),
        custom_metadata: None,
    };

    let app = AdkAppBuilder::new("rust-adk-multi-agent-output-key")
        .root_agent(root_agent)
        .run_config(run_config)
        .plugin(Arc::new(TransferToAgentPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- 运行一次示例调用（流式输出） ----------

    let user_id = "demo-user";
    let session_id = "multi-agent-output-key-session";

    let prompt = "请帮我规划一个为期 5 天的 Rust 学习计划，并最终给出每天的具体任务建议。\
                  总学习时间大约是两周内每天 2 小时，目标是能读懂中等复杂度的 Rust 项目。";

    println!(">>> 用户输入: {prompt}\n");

    let mut stream = app.run_stream_text(&client, user_id, session_id, prompt);

    while let Some(event_res) = stream.next().await {
        match event_res {
            Ok(event) => {
                if let Some(content) = &event.content {
                    if let Some(text) = content.text() {
                        println!("[{}] {}", event.author, text.trim());
                    }
                }
            }
            Err(e) => {
                eprintln!("事件处理出错: {e:?}");
            }
        }
    }

    // 打印当前 Session.state，验证 plan:summary 是否已写入
    if let Ok(Some(session)) = app.get_session(user_id, session_id).await {
        println!("\n=== 当前会话记忆 (Session.state) ===");
        for (k, v) in session.state {
            println!("{k}: {v}");
        }
    }

    Ok(())
}
