//! Demonstrates the `get_user_choice` control tool and how the host
//! can complete the user choice roundtrip by inspecting session state.
//!
//! Flow:
//! 1. First run: the agent calls `get_user_choice` with a list of options.
//!    - `ControlToolPlugin` marks `awaiting_user_choice = true` and stores
//!      the options under `Session.state["user_choice_pending"]`.
//!    - Runner terminates the call because `exit_run` is set.
//! 2. Host reads `user_choice_pending` from the session, prints options,
//!    and reads the user's selection from stdin.
//! 3. Second run: host sends a follow-up message including the chosen option.

use std::error::Error;
use std::io::{self, Write};
use std::sync::Arc;

use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use siumai::prelude::*;

#[derive(Debug, Deserialize, JsonSchema)]
struct ChoiceArgs {
    topic: String,
}

// A simple tool to propose three weekend activities for a given topic.
rust_adk::adk_tool! {
    pub fn propose_weekend_options(args: ChoiceArgs)
        "Propose three different weekend activity options for the given topic."
    {
        let options = vec![
            format!("在公园散步并思考 {topic}", topic = args.topic),
            format!("在咖啡馆阅读一本与你的 {topic} 相关的书", topic = args.topic),
            format!("参加一个线下沙龙或 meetup，结识对 {topic} 感兴趣的人", topic = args.topic),
        ];

        Ok(serde_json::json!({ "options": options }))
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();

    // Basic tracing for telemetry plugin
    let _ = tracing_subscriber::fmt().try_init();

    // Build OpenAI client
    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // Agent that proposes options and then asks the user to choose.
    let chooser = LlmAgent::builder("chooser")
        .description("帮助用户在多种周末活动方案中做选择。")
        .instruction(
            "你是一个助手，负责帮用户在多个周末活动中做选择。\n\
             第一步：根据用户的主题调用工具 `propose_weekend_options` 获取候选选项。\n\
             第二步：调用工具 `get_user_choice`，把这些选项传给宿主程序，请求用户选择。\n\
             工具 `get_user_choice` 的参数:\n\
             - options: 字符串数组，候选选项列表。\n\
             - prompt: 可选，给用户的一句话提示。\n\
             本轮对话结束后，宿主会在下一轮把用户的选择通过自然语言告诉你。",
        )
        .tool(propose_weekend_options())
        .tool(get_user_choice())
        .build();

    let run_config = RunConfig {
        streaming_mode: StreamingMode::None,
        max_llm_calls: Some(8),
        custom_metadata: None,
    };

    let app = AdkAppBuilder::new("rust-adk-get-user-choice")
        .root_agent(chooser)
        .run_config(run_config)
        .plugin(Arc::new(ControlToolPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    let user_id = "demo-user";
    let session_id = "get-user-choice-session";

    // ----- First run: agent generates options and calls get_user_choice -----

    let topic = "放松与学习";
    println!(">>> 第一次调用：请助手为主题 \"{topic}\" 生成周末活动选项，并请求用户选择。\n");

    let events = app
        .run_text(
            &client,
            user_id,
            session_id,
            &format!("帮我围绕主题 \"{topic}\" 设计几个周末活动方案，让我来选择一个。"),
        )
        .await?;

    // 打印模型发出的自然语言内容
    for evt in events.iter().filter_map(|e| e.as_ref().ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                println!("[{}] {}", evt.author, text.trim());
            }
        }
    }

    // 读取 Session，检查是否有待选择的选项
    let session = app
        .get_session(user_id, session_id)
        .await?
        .expect("session should exist after first run");

    let pending = session
        .state
        .get("user_choice_pending")
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    #[derive(Deserialize)]
    struct PendingChoice {
        options: Vec<String>,
        #[serde(default)]
        prompt: Option<String>,
    }

    let pending: PendingChoice = match serde_json::from_value(pending) {
        Ok(v) => v,
        Err(_) => {
            println!("\n当前会话中没有待选择的选项（user_choice_pending 为空）。");
            return Ok(());
        }
    };

    println!("\n助手请求你在以下选项中做出选择：");
    if let Some(p) = pending.prompt {
        println!("提示：{p}");
    }
    for (idx, opt) in pending.options.iter().enumerate() {
        println!("  {}. {}", idx + 1, opt);
    }

    print!("\n请输入你选择的编号（1-{}）：", pending.options.len());
    io::stdout().flush().ok();

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let raw_idx: usize = input.trim().parse().unwrap_or(1);
    let choice_idx = raw_idx
        .saturating_sub(1)
        .min(pending.options.len().saturating_sub(1));

    let chosen = pending.options[choice_idx].clone();

    println!("\n你选择了：{}\n", chosen);

    // ----- Second run: tell the agent which option the user chose -----

    let followup_prompt = format!(
        "用户已经在上一步选择了下面的周末活动方案：\"{}\"。\n\
         请基于这个选择，给出更详细的安排建议（包括时间分配和注意事项）。",
        chosen
    );

    let followup_events = app
        .run_text(&client, user_id, session_id, &followup_prompt)
        .await?;

    println!(">>> 第二次调用：根据用户的选择生成详细建议。\n");
    for evt in followup_events.iter().filter_map(|e| e.as_ref().ok()) {
        if let Some(content) = &evt.content {
            if let Some(text) = content.text() {
                println!("[{}] {}", evt.author, text.trim());
            }
        }
    }

    Ok(())
}
