//! 使用 `AppSpec` + 内置 artifact 工具，演示类似 Python ADK `load_artifacts` 的流程。
//!
//! 流程：
//! 1. 第一次调用：让模型写一段 Rust 学习笔记，并通过 `save_text_artifact` 工具
//!    保存为名为 `note1` 的文本 artifact。
//! 2. 第二次调用：让模型基于之前保存的 `note1`，总结 3 条学习建议。
//!
//! 关键点：
//! - 我们使用 `AppSpec` 定义一个带有 artifact 工具的单 Agent 应用；
//! - `default_tool_registry(Some(store))` 会自动注册
//!   `save_text_artifact` / `load_text_artifact` / `list_artifacts` 工具；
//! - `AppSpec.plugins` 中开启了 `artifact_injection` / `memory` / `basic_telemetry` 等插件；
//! - 因为 Agent 使用了 artifact 工具，`build_agent_from_spec` 会自动挂载
//!   `ArtifactHintProcessor`，在每次请求前注入一条 system 提示，指导模型调用
//!   `list_artifacts` / `load_text_artifact`；
//! - `ArtifactInjectionPlugin` + `Runner` 会在下一次调用前，把加载到的 artifact
//!   文本注入到用户输入之前，形成与 Python ADK `load_artifacts` 类似的行为。
//!
//! 运行示例（需要启用 `runtime-tokio` 特性，并配置 OPENAI_API_KEY）：
//! ```bash
//! cargo run --example spec_artifact_flow --features runtime-tokio
//! ```

use std::error::Error;
use std::sync::Arc;

use futures::StreamExt;
use rust_adk::apps::{
    AgentSpec, AppSpec, ToolRegistry, build_agent_from_spec, default_tool_registry,
};
use rust_adk::artifact::FileArtifactStore;
use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    // 加载 .env（如果存在），用于读取 OPENAI_API_KEY 等环境变量
    let _ = dotenvy::dotenv();

    // 简单的 tracing 日志，方便查看 telemetry 与 artifacts 注入行为
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rust_adk::telemetry=info".parse().unwrap_or_default()),
        )
        .try_init();

    // 构建 OpenAI 客户端（模型名可按需调整）
    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // 构建 artifact 存储（文件系统版）
    let artifact_root = std::path::PathBuf::from("./.adk_artifacts_spec_demo");
    let artifact_store: Arc<dyn ArtifactStore> = Arc::new(FileArtifactStore::new(artifact_root));

    // 构建带内置工具的 ToolRegistry（含 artifacts 相关工具）
    let registry: ToolRegistry = default_tool_registry(Some(artifact_store.clone()));

    // 定义 AppSpec：单个 Agent，具备保存/加载/list artifacts 能力
    let app_spec = AppSpec {
        app_name: "rust-adk-artifact-flow-spec".to_string(),
        root_agent: AgentSpec {
            name: "assistant".to_string(),
            description: Some(
                "Demo agent that can save and load text artifacts using built-in tools."
                    .to_string(),
            ),
            instruction: Some(
                "你是一个会使用 artifacts 工具的助手。\n\
                 - 当用户要求你“保存笔记”或“保存一段文本”时，请使用 `save_text_artifact` 工具，\
                   选择一个合适的 name（本示例中我们会要求你使用固定名称 `note1`）。\n\
                 - 当用户提到“之前保存的笔记”或指定某个 artifact 名称（例如 `note1`）时，\
                   如果需要查看其内容，请先调用 `list_artifacts` 和/或 `load_text_artifact`，\
                   再基于加载到的文本回答问题。\n\
                 - 你可以直接用中文与用户交流，并在需要时反复加载 artifacts。"
                    .to_string(),
            ),
            model: Some("gpt-4o-mini".to_string()),
            tools: vec![
                "save_text_artifact".to_string(),
                "load_text_artifact".to_string(),
                "list_artifacts".to_string(),
            ],
            sub_agents: Vec::new(),
        },
        run_config: Some(RunConfig {
            streaming_mode: StreamingMode::Events,
            max_llm_calls: Some(8),
            custom_metadata: None,
        }),
        plugins: vec![
            "basic_telemetry".to_string(),
            "memory".to_string(),
            "control".to_string(),
            "artifact_injection".to_string(),
        ],
    };

    // 像 CLI 示例一样，从 spec + registry 构建应用
    let root_agent = build_agent_from_spec(&app_spec.root_agent, &registry)?;
    let app = AdkAppBuilder::new(app_spec.app_name.clone())
        .root_agent(root_agent)
        .run_config(app_spec.run_config.clone().unwrap_or_default())
        .plugin(Arc::new(TransferToAgentPlugin)) // 虽然这里没有多 agent，但可以保留
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .plugin(Arc::new(MemoryToolPlugin))
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(ArtifactInjectionPlugin))
        .build()?;

    let user_id = "artifact-demo-user";
    let session_id = "artifact-demo-session";

    // ---------- Step 1：让模型写笔记并保存为 artifact `note1` ----------

    let prompt1 = "请先用中文写一段不少于 150 字的 Rust 学习笔记，内容可以包括所有权、借用、常见坑等。\n\
                   写完后，请使用 `save_text_artifact` 工具，把这段完整笔记保存为名称 `note1`，\n\
                   然后简要告诉我你已经保存了什么（无需重复全文）。";

    println!("=== Step 1: 生成并保存学习笔记为 artifact `note1` ===\n");
    println!(">>> 用户输入: {prompt1}\n");

    let events1 = app
        .run_stream_text(&client, user_id, session_id, prompt1)
        .collect::<Vec<_>>()
        .await;

    for evt in events1.into_iter().filter_map(|e| e.ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                // 只打印最终回答，工具调用细节可以通过 telemetry 或调试日志查看
                if evt.final_response {
                    println!("[assistant-final] {}\n", text.trim());
                }
            }
        }
    }

    // ---------- Step 2：基于之前的 artifact `note1` 进行总结 ----------

    let prompt2 = "现在请基于你之前保存为 `note1` 的 Rust 学习笔记，总结 3 条对初学者最重要的学习建议。\n\
                   如果需要，请先使用 `list_artifacts` / `load_text_artifact` 工具加载 `note1` 的内容。";

    println!("\n=== Step 2: 基于 artifact `note1` 总结学习建议 ===\n");
    println!(">>> 用户输入: {prompt2}\n");

    let events2 = app
        .run_stream_text(&client, user_id, session_id, prompt2)
        .collect::<Vec<_>>()
        .await;

    for evt in events2.into_iter().filter_map(|e| e.ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                if evt.final_response {
                    println!("[assistant-final] {}\n", text.trim());
                }
            }
        }
    }

    Ok(())
}
