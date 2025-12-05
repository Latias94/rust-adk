//! Loop-style agent example using `exit_loop` + persistent session.
//!
//! 场景说明：
//! - 我们希望模拟一个“逐步润色文本”的 LoopAgent：同一个会话里多轮调用同一个 Agent，
//!   让模型在每一轮基于历史继续改写，直到它认为“已经足够好”为止；
//! - 当前 rust-adk 没有单独的 `LoopAgent` 类型，但可以通过：
//!   - 持久化 Session（同一个 user/session 多轮调用）；
//!   - 内置控制工具 `exit_loop` + `ControlToolPlugin`；
//!   - 宿主层的 while 循环
//!   实现类似的行为。
//!
//! 运行方式（仓库根目录）：
//! ```bash
//! source .env
//! cargo run --example loop_agent --features runtime-tokio
//! ```

use std::error::Error;
use std::sync::Arc;

use futures::StreamExt;
use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    // 加载环境变量（例如 OPENAI_API_KEY、HTTP 代理）
    let _ = dotenvy::dotenv();

    // 简单日志，方便观察 BasicTelemetryPlugin 输出
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rust_adk::telemetry=info".parse().unwrap_or_default()),
        )
        .try_init();

    // ---------- 构建 OpenAI 客户端 ----------

    let client = LlmBuilder::new().openai().model("gpt-5").build().await?;

    // ---------- 构建 Loop 风格 Agent ----------
    //
    // 约定：
    // - Agent 每一轮都会基于 Session 历史和当前提示生成一个“改写版本”；
    // - 当它觉得已经没有明显改进空间时，应调用工具 `exit_loop`（参数 `{}`）来告诉
    //   宿主“可以停止整个工作流”，此时 ControlToolPlugin 会将 `exit_run = true`。

    let agent = LlmAgent::builder("loop-agent")
        .description("逐步润色文本的循环 Agent，在认为足够好时调用 exit_loop 结束工作流。")
        .instruction(
            "你是一个中文写作助手，负责多轮逐步润色用户给出的草稿。\n\
             - 整体目标：让文本更通顺、更有条理，但不要改变核心含义；\n\
             - 在每一轮中，你只输出**最新版本的全文**，不要解释过程，不要输出英文单词“stop”；\n\
             - 你可以直接依赖对话历史中的上一轮输出，不要要求用户再次粘贴上一轮的文本；\n\
             - 如果你认为还可以明显改进，就直接给出改进后的版本，不要调用任何工具；\n\
             - 当你认为文本已经足够好、进一步修改收益很小时，请调用工具 `exit_loop` 结束本次工作流；\n\
             - 调用 `exit_loop` 时，请不要再输出任何自然语言内容，只发起一次工具调用即可；\n\
             - `exit_loop` 的调用方式：工具名为 `exit_loop`，参数为一个空对象 `{}`。\n\
             宿主会在你调用 `exit_loop` 之后结束整个循环。",
        )
        .tool(exit_loop())
        .build();

    // ---------- 构建 App + Runner ----------

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(8),
        custom_metadata: None,
    };

    let app = AdkAppBuilder::new("rust-adk-loop-agent-demo")
        .root_agent(agent)
        .run_config(run_config)
        // 解释 `exit_loop` 工具并将其转换为 `EventActions.exit_run = true`
        .plugin(Arc::new(ControlToolPlugin))
        // 轻量遥测，打印每次调用的事件统计
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // 同一个 user/session，用来模拟 LoopAgent 在同一会话内多轮执行。
    let user_id = "loop-user";
    let session_id = "loop-session";

    let original_text = "Rust ADK 是一个用于构建多 Agent 系统的开发框架，我想把这句话润色得更通顺、\
        更适合给新同事介绍。";

    println!("=== LoopAgent 示例：逐步润色文本 ===\n");
    println!("原始文本：{original_text}\n");

    let mut step = 1usize;
    let max_steps = 5usize;

    loop {
        println!("---------------- 第 {step} 轮 ----------------");

        let prompt = if step == 1 {
            format!(
                "下面是需要润色的原始文本：\n\n{}\n\n请给出第一个改写版本，遵循系统指令。",
                original_text
            )
        } else {
            "请在上一轮的基础上，如果你认为还有可以明显改进的地方，给出一个进一步改写版本；\n\
             如果你认为文本已经足够好，请调用工具 `exit_loop` 结束本次工作流。"
                .to_string()
        };

        println!(">>> 用户输入（第 {step} 轮提示）：{prompt}\n");

        let mut stream = app.run_stream_text(&client, user_id, session_id, &prompt);
        let mut saw_exit = false;

        while let Some(event_res) = stream.next().await {
            match event_res {
                Ok(event) => {
                    if let Some(content) = &event.content {
                        if let Some(text) = content.text() {
                            println!("[{}] {}", event.author, text.trim());
                        }
                    }

                    if event.actions.exit_run {
                        // 本轮调用中，Agent 通过 exit_loop 请求结束整个循环
                        saw_exit = true;
                    }
                }
                Err(e) => {
                    eprintln!("事件处理出错: {e:?}");
                }
            }
        }

        if saw_exit {
            println!("\nAgent 已调用 `exit_loop`，循环结束。");
            break;
        }

        if step >= max_steps {
            println!("\n已达到最大轮数 {max_steps}，强制结束循环。");
            break;
        }

        step += 1;
    }

    Ok(())
}
