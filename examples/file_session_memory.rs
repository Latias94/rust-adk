//! 演示使用 `FileSessionService` 实现跨进程会话记忆。
//!
//! 运行方式（在仓库根目录）：
//!   1）初始化用户档案（写入持久化 memory）：
//!       cargo run --example file_session_memory --features runtime-tokio -- init \
//!         "我叫小张，是 Rust 初学者，目标是三个月内能读懂开源项目。"
//!
//!   2）后续任意次数的对话（复用之前的档案）：
//!       cargo run --example file_session_memory --features runtime-tokio -- chat \
//!         "帮我推荐接下来一周的学习计划。"
//!
//! 示例会使用文件会话存储：
//!   - 会话 JSON 会写入 `.adk/sessions/<app>/<user>/<session>.json`
//!   - 你可以使用高阶的 `set_profile`/`get_profile` 工具来读写常见档案字段，
//!     底层依然是 `Session.state` 中的 `profile:*` 键值。

use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt;
use rust_adk::prelude::*;
use siumai::prelude::*;

fn build_prompt(mode: &str, user_text: &str) -> String {
    match mode {
        "init" => {
            format!(
                "我们正在初始化用户档案（profile），请根据下面这段用户自述，总结出 2-3 条关键信息，\
                 然后优先调用 `set_profile` 工具，把这些信息写入会话记忆。\
                 - `name`  字段可用于记录用户名或称呼；\
                 - `goal`  字段可用于记录学习/工作目标；\
                 - `level` 字段可用于记录当前水平或背景描述。\
                 如有需要，也可以补充使用 `set_memory` 工具写入其他自定义 `profile:*` 键。\n\n\
                 用户自述：\n{user_text}\n\n\
                 完成写入后，请简要向用户确认你记录了哪些信息。"
            )
        }
        "chat" => {
            format!(
                "你是一个记住用户档案的学习助手。在回答用户问题之前，你必须先调用一次 `get_profile` 工具，\
                 尝试读取档案信息（`name`/`goal`/`level`）。\
                 - 如果 `get_profile` 返回的 `profile` 中包含非空字段，请在后续回答中结合这些信息，个性化地给出建议；\
                 - 如果 `get_profile` 返回的字段全部为空，说明还没有初始化档案，此时请温和地提示用户先运行初始化步骤。\
                 如有必要，你也可以使用 `get_memory` 读取其他 `profile:*` 键。\n\n\
                 现在的用户问题是：\n{user_text}"
            )
        }
        _ => {
            format!(
                "用户问题：{user_text}\n\n\
                 你可以使用 set_profile/get_profile 或 set_memory/get_memory 工具在会话记忆中读写用户档案信息。"
            )
        }
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 2 {
        eprintln!(
            "用法: file_session_memory <mode:init|chat> <text>\n\
             示例 1（初始化档案）:\n  \
               cargo run --example file_session_memory --features runtime-tokio -- init \"我叫小张，是 Rust 初学者...\"\n\
             示例 2（带档案对话）:\n  \
               cargo run --example file_session_memory --features runtime-tokio -- chat \"帮我推荐接下来一周的学习计划。\""
        );
        return Ok(());
    }

    let mode = args.remove(0);
    let text = args.join(" ");
    let prompt = build_prompt(&mode, &text);

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // ---------- 构建 Agent ----------

    let root_agent = LlmAgent::builder("profile-agent")
        .description("演示使用 set_profile/get_profile（以及底层 set_memory/get_memory）持久化用户档案的简单 Agent。")
        .instruction(
            "你是一个会记住用户档案（profile）的学习助手。\n\
             当前会话中，用户的档案信息（如果已初始化）大致如下：\n\
             - 姓名或称呼：{{memory:profile:name}}\n\
             - 长期目标：{{memory:profile:goal}}\n\
             - 当前水平：{{memory:profile:level}}\n\
             即便某些字段为空，你也可以根据已有信息做出合理假设。\n\
             \n\
             工作方式：\n\
             1. 在初始化阶段，你会根据用户给出的自述，优先调用 `set_profile` 工具把关键信息写入会话记忆，\
                将用户名/目标/水平分别写入 `profile:name`、`profile:goal`、`profile:level`。如有额外信息，可以用 `set_memory` 写入其他键。\n\
             2. 在后续对话阶段，你可以调用 `get_profile` 工具读取之前保存的档案信息，并用这些信息来个性化回答；必要时也可以调用 `get_memory` 读取其他 `profile:*` 信息。\n\
             3. 如果通过 `get_profile` 发现档案为空，请温和地提示用户先运行初始化步骤。\n\
             回答时请用简洁自然的中文，并尽量贴合用户的档案背景。",
        )
        .tool(set_profile())
        .tool(get_profile())
        .tool(set_memory())
        .tool(get_memory())
        .tool(exit_loop())
        .build();

    // ---------- 使用 FileSessionService 持久化会话 ----------

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(8),
        custom_metadata: None,
    };

    // 会话 JSON 持久化根目录：.adk/sessions
    let session_root = PathBuf::from(".adk").join("sessions");
    let file_sessions = FileSessionService::new(session_root);

    let app = AdkAppBuilder::new("rust-adk-file-session-demo")
        .root_agent(root_agent)
        .run_config(run_config)
        .with_session_service(file_sessions)
        .plugin(Arc::new(MemoryToolPlugin))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // 固定一个 user/session，方便多次运行观察效果
    let user_id = "demo-user";
    let session_id = "file-session";

    println!(">>> 模式: {mode}");
    println!(">>> 用户输入: {text}\n");

    let mut stream = app.run_stream_text(&client, user_id, session_id, &prompt);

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

    // 展示当前 Session 的 state，方便验证 memory 是否已经持久化
    if let Ok(Some(session)) = app.get_session(user_id, session_id).await {
        println!("\n=== 当前会话记忆 (Session.state) ===");
        for (k, v) in session.state {
            println!("{k}: {v}");
        }
    }

    Ok(())
}
