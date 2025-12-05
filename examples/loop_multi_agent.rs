//! Multi-agent loop-style example using `escalate` as a loop exit signal.
//!
//! 场景说明：
//! - `planner`：根据用户目标给出学习计划草稿；每轮都可以继续改进计划；
//! - `critic`：审阅当前计划，如果觉得还可以明显改进，就给出改进建议；
//!   如果认为“已经足够好”，则调用 `escalate` 工具，请求结束循环；
//! - 宿主代码在同一 Session 上多轮调用 planner/critic，直到：
//!   - 某一轮 critic 调用了 `escalate`，或
//!   - 达到最大迭代次数。
//!
//! 这里我们没有引入正式的 `LoopAgent` 类型，而是展示如何在宿主层 orchestrate
//! 多个 Agent，并通过事件中的 `EventActions.escalate` 信号控制 Loop 行为。
//!
//! 运行方式（仓库根目录）：
//! ```bash
//! source .env
//! cargo run --example loop_multi_agent --features runtime-tokio
//! ```

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt;
use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();

    // 简单日志，方便观察 BasicTelemetryPlugin 输出
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rust_adk::telemetry=info".parse().unwrap_or_default()),
        )
        .try_init();

    // ---------- OpenAI 客户端 ----------

    let client = LlmBuilder::new().openai().model("gpt-5").build().await?;

    // ---------- 构建子 Agent ----------

    let planner = LlmAgent::builder("planner")
        .description("学习计划规划助手，多轮迭代改进计划。")
        .instruction(
            "你是一个学习计划规划助手，帮用户制定多天的 Rust 学习计划。\n\
             - 每一轮你只需输出当前版本的完整学习计划（用中文），不要解释思路，不要输出英文单词“stop”；\n\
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

    // 这里可以进一步加一个 writer Agent，在循环结束后生成最终给用户看的总结；
    // 为了示例简洁，我们先只展示 planner + critic 的循环部分。

    // ---------- 构建两个 App，复用相同的 Session 存储 ----------

    let app_name = "rust-adk-loop-multi-agent";
    let session_root = PathBuf::from(".adk").join("sessions-loop-multi-agent");

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(8),
        custom_metadata: None,
    };

    // planner app
    let planner_app = AdkAppBuilder::new(app_name)
        .root_agent(planner)
        .run_config(run_config.clone())
        .with_session_service(FileSessionService::new(session_root.clone()))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // critic app（同一 app_name + 同一会话存储目录，复用 Session）
    let critic_app = AdkAppBuilder::new(app_name)
        .root_agent(critic)
        .run_config(run_config.clone())
        .with_session_service(FileSessionService::new(session_root.clone()))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "loop-user";
    let session_id = "loop-multi-agent-session";

    let user_goal =
        "帮我制定一个 3 天的 Rust 学习计划，每天 2-3 小时，目标是能看懂简单的 Rust 开源项目。";

    println!("=== Multi-Agent Loop 示例：planner + critic 迭代学习计划 ===\n");
    println!("用户目标：{user_goal}\n");

    let mut last_plan: Option<String> = None;
    let max_iterations = 4usize;

    for iter in 0..max_iterations {
        let round = iter + 1;
        println!("---------------- 第 {round} 轮：planner ----------------");

        let planner_prompt = if iter == 0 {
            format!(
                "请根据以下目标制定一个 3 天的 Rust 学习计划，每天 2-3 小时，并给出每天的任务清单：\n\n{}",
                user_goal
            )
        } else {
            format!(
                "这是上一轮的学习计划，请在此基础上根据 critic 的建议进行改进，并输出新的完整计划：\n\n{}",
                last_plan.as_deref().unwrap_or("（上一轮计划为空）")
            )
        };

        let mut planner_events: Vec<rust_adk::error::AdkResult<rust_adk::event::Event>> =
            Vec::new();
        let mut planner_stream =
            planner_app.run_stream_text(&client, user_id, session_id, &planner_prompt);
        while let Some(ev) = planner_stream.next().await {
            planner_events.push(ev);
        }

        let mut planner_final_text = None;
        for ev_res in &planner_events {
            if let Ok(ev) = ev_res {
                if let Some(content) = &ev.content {
                    if let Some(text) = content.text() {
                        println!("[planner] {}", text.trim());
                    }
                }
            }
        }
        planner_final_text = rust_adk::event::final_text_from_events(&planner_events);

        if let Some(plan) = planner_final_text {
            last_plan = Some(plan);
        } else {
            println!("planner 未产生文本输出，本轮跳过 critic。");
            break;
        }

        println!("\n---------------- 第 {round} 轮：critic ----------------");

        let critic_prompt = format!(
            "下面是当前版本的学习计划，请审阅并判断是否需要继续改进：\n\n{}\n\n\
             - 如果你认为还有明显改进空间，请指出问题并给出下一轮 planner 可以改进的方向；\n\
             - 如果你认为计划已经足够好，请调用工具 `escalate`，并简要说明理由。",
            last_plan.as_deref().unwrap()
        );

        let mut critic_events: Vec<rust_adk::error::AdkResult<rust_adk::event::Event>> = Vec::new();
        let mut critic_stream =
            critic_app.run_stream_text(&client, user_id, session_id, &critic_prompt);
        while let Some(ev) = critic_stream.next().await {
            critic_events.push(ev);
        }

        let mut saw_escalate = false;
        for ev_res in &critic_events {
            match ev_res {
                Ok(ev) => {
                    if let Some(content) = &ev.content {
                        if let Some(text) = content.text() {
                            println!("[critic] {}", text.trim());
                        }
                    }
                    if ev.actions.escalate {
                        saw_escalate = true;
                    }
                }
                Err(e) => {
                    eprintln!("critic 事件出错: {e:?}");
                }
            }
        }

        if saw_escalate {
            println!("\ncritic 已调用 `escalate`，循环结束。");
            break;
        }

        println!("\ncritic 认为可以继续改进，进入下一轮。\n");
    }

    // 循环结束后，打印最终学习计划（来自 Session 中的最后一轮 planner 输出）
    if let Ok(Some(session)) = planner_app.get_session(user_id, session_id).await {
        // 将 Session.events 包装为 `EventList` 风格，便于复用 helper。
        let wrapped_events: Vec<rust_adk::error::AdkResult<rust_adk::event::Event>> =
            session.events.into_iter().map(Ok).collect();
        if let Some(final_text) = rust_adk::event::final_text_from_events(&wrapped_events) {
            println!("\n=== 最终学习计划（基于多轮 planner + critic） ===\n{final_text}");
        }
    }

    Ok(())
}
