//! 演示：使用自定义 `CodeExecutor` + `CodeExecutionResponseProcessor` +
//! `CodeExecutionArtifactPlugin`，实现“模型生成代码块 → 执行 → 将输出保存为 artifact”。
//!
//! 流程简化版对齐 Python ADK `_code_execution.py` + `save_files_as_artifacts_plugin`：
//! - Agent 要求模型输出一个 ```tool_code``` 代码块，其中内容就是要保存的“文件文本”；
//! - `CodeExecutionResponseProcessor` 抽取代码块并调用自定义执行器；
//! - 执行器不真正跑代码，而是把收到的 code 作为一个文本文件写入 `output_files`；
//! - 响应处理器把执行结果拼回 assistant 文本，并在 MultiModal 内容中附上一段
//!   `ContentPart::File`（base64 编码）；
//! - `CodeExecutionArtifactPlugin` 看到这些 text 文件后，通过 `ArtifactStore` 将其
//!   保存为 artifacts，并在 `EventActions.state_delta["code_execution_artifacts"]` 中
//!   记录 name/uri/version。
//!
//! 运行方式（需要 OpenAI API Key，且启用 `runtime-tokio` 特性）：
//! ```bash
//! OPENAI_API_KEY=... cargo run --example code_execution_artifacts --features runtime-tokio
//! ```

use std::error::Error;
use std::sync::Arc;

use base64::Engine;
use rust_adk::prelude::*;
use siumai::prelude::*;

/// 一个非常简单的代码执行器实现：
/// - 不真正执行代码；
/// - 直接把收到的 code 内容包装成一个文本文件 `note_from_code.txt`；
/// - 这样可以触发 `CodeExecutionResponseProcessor` 的 output_files 分支，进而被
///   `CodeExecutionArtifactPlugin` 保存为 artifact。
struct DummyTextFileExecutor;

#[async_trait::async_trait]
impl CodeExecutor for DummyTextFileExecutor {
    async fn execute_code(
        &self,
        _ctx: &InvocationContext,
        input: CodeExecutionInput,
    ) -> AdkResult<CodeExecutionResult> {
        // 将 code 内容当作“文件正文”，以 base64 文本形式编码。
        let encoded = base64::engine::general_purpose::STANDARD.encode(input.code.as_bytes());

        let file = CodeExecutionFile {
            name: "note_from_code.txt".to_string(),
            content: encoded,
            mime_type: "text/plain".to_string(),
        };

        Ok(CodeExecutionResult {
            stdout: "DummyTextFileExecutor: captured code as note_from_code.txt".to_string(),
            stderr: String::new(),
            output_files: vec![file],
        })
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    // 读取环境变量（例如 OPENAI_API_KEY）
    let _ = dotenvy::dotenv();

    // 简单的日志，方便观察 telemetry 和 artifact plugin 行为
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rust_adk::telemetry=info".parse().unwrap_or_default()),
        )
        .try_init();

    // 构建 OpenAI 客户端
    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // 使用文件系统会话存储，便于事后查看 Session.state
    let session_root = std::path::PathBuf::from("./.adk_sessions_code_exec_demo");
    let session_service = FileSessionService::new(session_root.clone());

    // 构建 artifact 存储（本地文件系统版）
    let artifact_root = std::path::PathBuf::from("./.adk_artifacts_code_exec_demo");
    let artifact_store: Arc<dyn ArtifactStore> =
        Arc::new(FileArtifactStore::new(artifact_root.clone()));

    // 构造一个带 code execution pipeline 的 Agent
    let executor: Arc<dyn CodeExecutor> = Arc::new(DummyTextFileExecutor);

    let agent = LlmAgent::builder("code_agent")
        .description("A demo agent that writes helpful notes into a code block, which is then saved as a text artifact.")
        .instruction(
            "你是一个会把笔记写进代码块的助手。\n\
             当用户提问时，请按以下步骤回答：\n\
             1. 先用自然语言简要说明你将为对方生成一份学习笔记；\n\
             2. 然后在一个 ```tool_code``` 代码块中，写一份不少于 10 行的 Markdown 学习笔记，\n\
                该代码块的内容将被系统当作一个文本文件保存；\n\
             3. 代码块之外不要重复整份笔记，以免冗长。\n\
             示例结构：\n\
             说明段落...\n\
             ```tool_code\n\
             # 标题\n\
             ...多行内容...\n\
             ```",
        )
        .with_code_execution(executor)
        .build();

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        max_llm_calls: Some(4),
        custom_metadata: None,
    };

    let mut runner = Runner::with_run_config(
        "code-exec-artifact-demo",
        agent,
        session_service,
        run_config,
    );

    // 挂上基础 telemetry 与 code execution artifact 插件
    runner.add_plugin(Arc::new(BasicTelemetryPlugin::new()));
    runner.add_plugin(Arc::new(CodeExecutionArtifactPlugin::new(
        artifact_store.clone(),
    )));

    let user_id = "demo-user";
    let session_id = "code-exec-session";

    let prompt = "请帮我写一份关于 Rust 所有权和借用的学习笔记，重点讲清楚所有权转移、\
                  不可变借用与可变借用的直觉。";

    println!(">>> 用户输入: {prompt}\n");

    let events = runner
        .run_with_message(
            &client,
            user_id,
            session_id,
            ChatMessage::user(prompt.to_string()).build(),
        )
        .await?;

    // 打印最终回答，并查看是否生成了 code_execution_artifacts
    let mut final_text: Option<String> = None;
    for evt_res in &events {
        if let Ok(evt) = evt_res {
            if evt.final_response {
                if let Some(content) = &evt.content {
                    if let Some(text) = content.text() {
                        final_text = Some(text.to_string());
                    }
                }
            }
            if let Some(value) = evt.actions.state_delta.get("code_execution_artifacts") {
                println!(
                    "\n[code_execution_artifacts state_delta]\n{}",
                    serde_json::to_string_pretty(value).unwrap_or_default()
                );
            }
        }
    }

    if let Some(text) = final_text {
        println!("\n[assistant-final]\n{}\n", text.trim());
    }

    println!(
        "Session files are stored under: {:?}",
        session_root.as_os_str()
    );
    println!(
        "Artifacts are stored under: {:?}",
        artifact_root.as_os_str()
    );

    Ok(())
}
