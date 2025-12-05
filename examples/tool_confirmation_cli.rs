//! Demonstrates a "dangerous tool" confirmation flow built on top of
//! `request_tool_confirmation` + `ToolConfirmationPlugin` +
//! `PendingToolConfirmation` + `execute_pending_tool_confirmation`.
//!
//! 设计思路（对齐 Python ADK 中的 request_confirmation 流程，但用更简单的宿主控制）：
//! 1. 第一次调用时，Agent 只做「计划与确认」：
//!    - 根据用户输入，生成一个“拟执行的危险操作”描述；
//!    - 调用工具 `request_tool_confirmation`，声明想要执行的工具名和参数；
//!    - `ToolConfirmationPlugin` 将 `tool_confirmation_pending` 写入 `Session.state`，
//!      并标记 `awaiting_user_choice = true` / `exit_run = true`，本轮调用结束。
//! 2. 宿主读取 `Session.state["tool_confirmation_pending"]`
//!    （通过 `PendingToolConfirmation`），在 CLI 中展示 hint 和拟执行的工具调用，
//!    并让真实用户确认是否继续。
//! 3. 如果用户选择“确认执行”，宿主调用
//!    [`execute_pending_tool_confirmation`] 自动执行被保护的工具；
//!    否则直接结束或给出取消提示。
//!
//! 与 Python ADK 的差异：
//! - 没有在流水线内部自动重放 FunctionCall，而是通过宿主显式调用
//!   `execute_pending_tool_confirmation` 完成工具执行；
//! - 确认逻辑完全由宿主掌握，更符合 Rust 应用的控制/审计需求。

use std::error::Error;
use std::io::{self, Write};
use std::sync::Arc;

use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use siumai::prelude::*;

/// 模拟的“危险操作”参数：删除某个资源。
#[derive(Debug, Deserialize, JsonSchema)]
struct DangerousArgs {
    resource_id: String,
}

/// 模拟的“危险工具”：删除一条资源。
///
/// 实际上不会对真实系统做任何操作，只是打印一条描述性的结果。
rust_adk::adk_tool! {
    pub fn delete_resource(args: DangerousArgs)
        "Dangerous operation: delete a resource with the given ID. Should only be called after explicit user confirmation."
    {
        Ok(serde_json::json!({
            "ok": true,
            "message": format!("已模拟删除资源 `{}`（示例中不会真的删除）。", args.resource_id),
        }))
    }
}

/// 第一次调用的 Agent：负责生成拟删除的资源描述，并请求用户二次确认。
///
/// 这里使用 `request_tool_confirmation` 来描述“拟执行的危险工具调用”，
/// 真正的执行由宿主在用户确认后通过 `execute_pending_tool_confirmation` 完成。
fn build_planner_agent() -> LlmAgent {
    LlmAgent::builder("dangerous_planner")
        .description("帮助用户规划并确认危险操作（例如删除资源）。")
        .instruction(
            "你是一名负责执行**危险操作**的助手（例如删除用户数据）。\n\
             在本次对话中，你只能做两件事：\n\
             1. 根据用户输入，解释你将要执行的删除操作（不要真的执行）。\n\
             2. 使用工具 `request_tool_confirmation` 向宿主请求用户的明确确认。\n\
             \n\
             当你认为需要执行危险工具 `delete_resource` 时：\n\
             - 必须调用 `request_tool_confirmation`；\n\
             - tool_name 一定要设置为 \"delete_resource\"；\n\
             - tool_args 应该是形如 {\"resource_id\": \"...\"} 的 JSON；\n\
             - hint 用一两句话向用户说明风险，并提醒这是不可逆操作。\n\
             你**不能**直接调用 `delete_resource`，真正的删除由宿主在后续步骤决定。",
        )
        .tool(request_tool_confirmation())
        .tool(delete_resource())
        .build()
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    // 构建 OpenAI 客户端
    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // 规划 Agent（只做“解释 + 请求确认”）
    let planner = build_planner_agent();

    let run_config = RunConfig {
        streaming_mode: StreamingMode::None,
        max_llm_calls: Some(8),
        custom_metadata: None,
    };

    // 使用 InMemorySessionService 即可，示例中不需要持久化
    let app = AdkAppBuilder::new("rust-adk-tool-confirmation")
        .root_agent(planner)
        .run_config(run_config)
        .plugin(Arc::new(ToolConfirmationPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "demo-user";
    let session_id = "tool-confirmation-session";

    // 1. 读取用户输入的“待删除资源 ID”
    println!("=== 危险工具确认示例 ===\n");
    println!("请输入你想删除的资源 ID（示例中不会真的删除，只会打印结果）：");
    print!("resource_id = ");
    io::stdout().flush().ok();

    let mut resource_id = String::new();
    io::stdin().read_line(&mut resource_id)?;
    let resource_id = resource_id.trim().to_string();
    if resource_id.is_empty() {
        println!("\n未输入资源 ID，退出。");
        return Ok(());
    }

    // 2. 第一次调用：让 Agent 解释要删除什么，并请求用户确认
    println!("\n>>> 第一次调用：生成删除计划并请求用户确认。\n");

    let prompt = format!(
        "我打算删除资源 `{}`。请：\n\
         1. 解释你认为这个资源可能是什么；\n\
         2. 提醒删除的风险；\n\
         3. 使用工具 request_tool_confirmation，声明你想调用 `delete_resource`，并给出合适的 hint 和 tool_args。",
        resource_id
    );

    let events = app.run_text(&client, user_id, session_id, &prompt).await?;

    for evt in events.iter().filter_map(|e| e.as_ref().ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                println!("[{}] {}", evt.author, text.trim());
            }
        }
    }

    // 3. 查看 Session 中是否有待确认的危险工具调用
    let mut session = app
        .get_session(user_id, session_id)
        .await?
        .expect("session should exist after first run");

    let Some(pending) = PendingToolConfirmation::from_session(&session) else {
        println!("\n当前会话中没有待确认的工具调用（tool_confirmation_pending 为空）。");
        return Ok(());
    };

    println!("\n助手请求你确认是否执行以下危险操作：");
    println!("  工具：{}", pending.tool_name);
    if !pending.hint.is_empty() {
        println!("  提示：{}", pending.hint);
    }
    println!("  参数：{}", pending.tool_args);

    print!("\n是否确认执行该危险操作？输入 `y` 确认，其他任意键取消 [y/N]: ");
    io::stdout().flush().ok();

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let confirmed = matches!(input.trim(), "y" | "Y");

    // 4. 根据用户选择决定是否通过 ADK helper 执行危险工具
    if confirmed {
        println!(
            ">>> 用户已确认，调用 `execute_pending_tool_confirmation` 执行危险操作（示例中为模拟）。\n"
        );

        let result =
            execute_pending_tool_confirmation(app.runner().root_agent(), &mut session, None)
                .await?;

        match result {
            Some(json) => {
                println!("危险工具返回结果：{}", json);
            }
            None => {
                println!("未发现待执行的工具调用。");
            }
        }
    } else {
        println!(">>> 用户选择取消，危险操作不会被执行。");
    }

    Ok(())
}
