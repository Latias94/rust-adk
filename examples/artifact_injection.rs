//! 演示 `load_text_artifact` + `ArtifactInjectionPlugin` 如何把文本 artifact
//! 自动注入到下一次 LLM 请求的用户输入中。
//!
//! 整体流程（单次运行内完成三轮调用，但会话与 artifact 都是可持久化的）：
//!   1. 第一步：把一段示例学习计划保存为名为 `study_plan` 的文本 artifact。
//!   2. 第二步：让 Agent 调用 `load_text_artifact(name="study_plan")`，插件把内容记入 Session.state。
//!   3. 第三步：再次调用 Agent，Runner 会在发送用户问题前自动把 artifact 文本前置注入到用户消息里。
//!
//! 运行：
//!   cargo run --example artifact_injection --features runtime-tokio

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt;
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

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // ---------- 构建 ArtifactStore 和 SessionService ----------

    let artifact_root = PathBuf::from(".adk").join("artifacts");
    let artifact_store: Arc<dyn ArtifactStore> = Arc::new(FileArtifactStore::new(artifact_root));

    let session_root = PathBuf::from(".adk").join("sessions");
    let session_service = FileSessionService::new(session_root);

    // ---------- 构建 Agent ----------

    let artifact_name = "study_plan";

    let root_agent = LlmAgent::builder("artifact-agent")
        .description("演示保存 / 加载文本 artifact 并在下一轮请求中自动注入上下文的 Agent。")
        .instruction(
            "你是一个会使用文本 artifact 的学习助手。\n\
             - 当我给你一段学习计划原文，并要求你保存时，你需要调用工具 \
               `save_text_artifact`，使用提供的 name 和 content 参数（通常 name 固定为 \
               \"study_plan\"），然后调用 `exit_loop` 结束本轮。\n\
             - 当我要求你加载之前保存的学习计划时，你需要调用 \
               `load_text_artifact`（例如 name=\"study_plan\"），再调用 `exit_loop`。\
               这一轮只负责加载，不需要生成正式回答。\n\
             - 下一轮调用中，Runner 会自动把加载到的学习计划文本注入到用户输入之前，\
               你只需要基于用户问题和注入的文本来回答即可。\n\
             回答时请使用简洁的中文。",
        )
        .tool(save_text_artifact_tool(artifact_store.clone()))
        .tool(load_text_artifact_tool(artifact_store.clone()))
        .tool(exit_loop())
        .build();

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(16),
        custom_metadata: None,
    };

    let app = AdkAppBuilder::new("rust-adk-artifact-demo")
        .root_agent(root_agent)
        .run_config(run_config)
        .with_session_service(session_service)
        .plugin(Arc::new(ArtifactInjectionPlugin))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "demo-user";
    let session_id = "artifact-session";

    // ---------- Step 1: 保存学习计划为文本 artifact ----------

    let study_plan_text = r#"这是一个为期三天的 Rust 学习计划：

第 1 天：环境搭建与基础语法
- 安装 Rust 工具链（rustup、cargo）。
- 完成官方教程《The Rust Programming Language》前两章。
- 写两个小程序：命令行 Hello World 和一个简单计算器。

第 2 天：所有权、借用与错误处理
- 集中学习所有权、借用和生命周期的直觉理解。
- 阅读并运行几段示例代码，尝试修改并观察编译器错误。
- 练习使用 Result / Option 进行错误处理。

第 3 天：集合类型与综合练习
- 熟悉 Vec、HashMap 等常用集合。
- 用 Rust 实现一个小工具（例如 Todo 列表或笔记工具）。
- 为关键逻辑编写单元测试，并运行 `cargo test`。
"#;

    let prompt_save = format!(
        "下面是一段学习计划原文，请你调用 `save_text_artifact` 工具，\
         使用 name=\"{artifact_name}\", content=原文内容，\
         然后调用 `exit_loop` 结束本轮。\n\n原文如下：\n{study_plan_text}"
    );

    println!("=== Step 1: 保存学习计划为文本 artifact ===\n");
    run_and_print_stream(&app, &client, user_id, session_id, &prompt_save).await?;
    print_session_state(&app, user_id, session_id, "Step 1").await?;

    // ---------- Step 2: 加载 artifact，触发注入标记 ----------

    let prompt_load = format!(
        "请调用工具 `load_text_artifact`，使用 name=\"{artifact_name}\"，\
         然后调用 `exit_loop`。这一轮只负责加载，不需要生成正式回答。"
    );

    println!("\n=== Step 2: 加载 artifact，写入注入标记 ===\n");
    run_and_print_stream(&app, &client, user_id, session_id, &prompt_load).await?;
    print_session_state(&app, user_id, session_id, "Step 2").await?;

    // ---------- Step 3: 下一轮调用中自动注入 artifact 内容 ----------

    let prompt_use = "现在请基于刚才保存并加载的学习计划，用 3 句话总结给用户一个学习建议。\
                      不需要重复完整计划，只需提炼关键思路和注意事项。";

    println!("\n=== Step 3: 使用自动注入的 artifact 内容回答问题 ===\n");
    run_and_print_stream(&app, &client, user_id, session_id, prompt_use).await?;
    print_session_state(&app, user_id, session_id, "Step 3").await?;

    Ok(())
}

async fn run_and_print_stream<C, S>(
    app: &AdkApp<S>,
    client: &C,
    user_id: &str,
    session_id: &str,
    prompt: &str,
) -> Result<(), Box<dyn Error>>
where
    C: ChatCapability + Sync,
    S: SessionService,
{
    println!(">>> 用户输入: {prompt}\n");

    let mut stream = app.run_stream_text(client, user_id, session_id, prompt);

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

    Ok(())
}

async fn print_session_state<S: SessionService>(
    app: &AdkApp<S>,
    user_id: &str,
    session_id: &str,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    if let Ok(Some(session)) = app.get_session(user_id, session_id).await {
        println!("\n=== {label}: 当前 Session.state ===");
        if session.state.is_empty() {
            println!("<empty>");
        } else {
            for (k, v) in session.state {
                println!("{k}: {v}");
            }
        }
    }
    Ok(())
}
