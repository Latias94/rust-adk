//! Loop-style workflow orchestrator example using `LoopAgent`.
//!
//! 本示例演示如何使用 `agents::LoopAgent` 复刻类似 Python ADK `LoopAgent` 的行为：
//! - planner 与 critic 两个子 App 复用同一个 Session；
//! - 外层 LoopAgent 负责多轮调用 planner/critic，直到 critic 调用 `escalate`；
//! - `max_iterations` 用于防止无限循环。

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use rust_adk::agents::LoopOrchestrator;
use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();

    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rust_adk::telemetry=info".parse().unwrap_or_default()),
        )
        .try_init();

    // ---------- OpenAI 客户端 ----------

    let client = LlmBuilder::new().openai().model("gpt-5").build().await?;

    // ---------- 子 Agent 定义 ----------

    let planner = LlmAgent::builder("planner")
        .description("学习计划规划助手，多轮迭代改进计划。")
        .instruction(
            "你是一个学习计划规划助手，帮用户制定多天的 Rust 学习计划。\n\
             - 每一轮你只需输出当前版本的完整学习计划（用中文），不要解释思路；\n\
             - 如果你认为计划还可以明显改进（结构不清晰、内容不均衡等），就直接给出改进后的新版本；\n\
             - 如果你认为计划已经足够好、进一步修改收益很小，则可以保持当前结构，只做小幅润色；\n\
             - 不要为了追求“完美”而无限细化，保证 1-2 轮改进后就能给出可执行的计划；\n\
             - 最终是否结束循环由 critic 决定，你无需调用 `escalate` 工具，也不要自己输出“停止”“stop”等结束语作为正文。",
        )
        .build();

    let critic = LlmAgent::builder("critic")
        .description("学习计划审阅助手，决定是否需要继续改进。")
        .instruction(
            "你是一个学习计划审阅助手，会阅读当前版本的学习计划并给出改进建议。\n\
             - 输入中会包含当前的计划文本；\n\
             - 如果你认为计划还有明显改进空间，请：\n\
             - 1）简短指出可以改进的地方；\n\
             - 2）说明下一轮 planner 可以如何改进；\n\
             - 此时不要调用任何工具，也不要输出英文单词“stop”；\n\
             - 如果你认为计划已经足够好，可以结束这轮循环，请调用工具 `escalate`，\n\
             - 用于通知宿主“可以停止 planner/critic 的迭代”，然后给出简短的肯定性评价；\n\
             - 调用 `escalate` 时，请不要再输出其它自然语言内容，只发起一次工具调用即可。\n\
             - 对于绝大多数合理的计划，经过 1-3 轮改进后你都应该调用 `escalate`，避免无休止迭代。",
        )
        .tool(escalate())
        .build();

    // ---------- 为每个子 Agent 构建 App（共享 Session 存储） ----------

    let app_name = "rust-adk-loop-orchestrator";
    let session_root = PathBuf::from(".adk").join("sessions-loop-orchestrator");

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(8),
        custom_metadata: None,
    };

    let shared_session = FileSessionService::new(session_root.clone());

    let planner_app = AdkAppBuilder::new(app_name)
        .root_agent(planner)
        .run_config(run_config.clone())
        .with_session_service(FileSessionService::new(session_root.clone()))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let critic_app = AdkAppBuilder::new(app_name)
        .root_agent(critic)
        .run_config(run_config.clone())
        .with_session_service(FileSessionService::new(session_root.clone()))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- 构建 LoopAgent orchestrator ----------

    let loop_agent = LoopOrchestrator::builder("planner_critic_loop")
        .description("Planner + Critic 循环工作流，直到 critic 调用 escalate。")
        .sub_app(planner_app)
        .sub_app(critic_app)
        .max_iterations(4)
        .build();

    let user_id = "loop-user";
    let session_id = "loop-orchestrator-session";

    let user_goal =
        "帮我制定一个 3 天的 Rust 学习计划，每天 2-3 小时，目标是能看懂简单的 Rust 开源项目。";

    println!("=== LoopAgent orchestrator 示例：planner + critic ===\n");
    println!("用户目标：{user_goal}\n");

    let events = loop_agent
        .run_text(&client, user_id, session_id, user_goal)
        .await?;

    // 打印关键文本事件，便于观察最终计划与审阅意见。
    for ev_res in &events {
        if let Ok(ev) = ev_res {
            if let Some(content) = &ev.content {
                if let Some(text) = content.text() {
                    println!("[{}] {}", ev.author, text.trim());
                }
            }
        }
    }

    if let Some(final_text) = rust_adk::event::final_text_from_events(&events) {
        println!("\n=== 最终学习计划（来自事件序列） ===\n{final_text}");
    }

    Ok(())
}
