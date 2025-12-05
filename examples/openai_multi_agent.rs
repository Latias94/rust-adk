//! 使用 OpenAI + rust-adk 构建一个简单的多 Agent 示例。
//!
//! 结构：
//! - entry：入口 Agent，判断是否需要规划 / 写作，并通过 `transfer_to_agent` 转移任务
//! - planner：负责拆解任务、制定计划，可把执行工作转给 writer
//! - writer：根据 planner 的说明生成最终回答

use std::error::Error;
use std::sync::Arc;

use futures::StreamExt;
use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use siumai::prelude::*;

/// 工具参数：根据学习主题返回推荐资源
#[derive(Debug, Deserialize, JsonSchema)]
struct StudyResourceArgs {
    /// 学习主题，例如 "Rust 基础"、"所有权" 等
    topic: String,
}

/// 工具参数：根据天数和每天时长给出一个简单学习清单骨架
#[derive(Debug, Deserialize, JsonSchema)]
struct StudyChecklistArgs {
    /// 学习总天数
    days: u32,
    /// 每天可用时长（小时）
    hours_per_day: u32,
}

// 根据主题推荐一组固定的学习资源（示例用，实际项目可以接入搜索或文档系统）
rust_adk::adk_tool! {
    pub fn get_study_resources(args: StudyResourceArgs) "根据学习主题返回一组推荐学习资源链接。" {
        let topic_lower = args.topic.to_lowercase();

        let mut resources = Vec::new();
        if topic_lower.contains("rust") {
            resources.push(json!({
                "title": "Rust 官方文档",
                "url": "https://doc.rust-lang.org/book/",
                "description": "系统学习 Rust 语法和核心概念的权威资料。"
            }));
            resources.push(json!({
                "title": "Rust By Example",
                "url": "https://doc.rust-lang.org/rust-by-example/",
                "description": "通过示例学习 Rust 的常用语法和模式。"
            }));
        } else {
            resources.push(json!({
                "title": "通用编程学习资源",
                "url": "https://developer.mozilla.org/",
                "description": "面向开发者的通用技术文档和教程。"
            }));
        }

        Ok(json!({
            "topic": args.topic,
            "resources": resources,
        }))
    }
}

// 构建一个非常简单的 2-5 天学习任务清单骨架，便于模型在此基础上细化
rust_adk::adk_tool! {
    pub fn build_study_checklist(args: StudyChecklistArgs) "根据天数和每天时长生成一个粗略的学习任务清单骨架。" {
        let days = args.days.clamp(1, 7);
        let hours = args.hours_per_day.clamp(1, 8);

        let mut day_plans = Vec::new();

        for day in 1..=days {
            let (focus, tasks): (&str, Vec<&str>) = match day {
                1 => (
                    "基础语法与工具链",
                    vec![
                        "安装工具链与配置开发环境",
                        "学习变量、基本类型和控制流",
                        "使用构建工具编译并运行第一个程序",
                    ],
                ),
                2 => (
                    "核心概念与所有权",
                    vec![
                        "理解所有权、借用和生命周期的直觉",
                        "编写若干小函数练习借用与切片",
                        "阅读一段现有代码并用注释解释所有权流转",
                    ],
                ),
                3 => (
                    "集合类型与错误处理",
                    vec![
                        "熟悉常用集合类型及迭代方式",
                        "练习使用 Result / Option 进行错误处理",
                        "为一个简单函数补充错误分支和测试用例",
                    ],
                ),
                _ => (
                    "综合练习与小项目",
                    vec![
                        "设计一个小工具或命令行应用的需求",
                        "分解为若干函数与模块并实现",
                        "为关键逻辑添加测试与简单文档",
                    ],
                ),
            };

            day_plans.push(json!({
                "day": day,
                "focus": focus,
                "hours": hours,
                "tasks": tasks,
            }));
        }

        Ok(json!({
            "days": day_plans,
        }))
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    // 加载 .env（如果存在），支持在项目根目录配置 OPENAI_API_KEY / 代理等
    let _ = dotenvy::dotenv();

    // 简单的 tracing 日志，方便查看 BasicTelemetryPlugin 输出
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rust_adk::telemetry=info".parse().unwrap_or_default()),
        )
        .try_init();

    // 使用 siumai 的 LlmBuilder 构建 OpenAI 客户端
    // - API Key 来自环境变量 OPENAI_API_KEY
    // - 模型使用 gpt-4o-mini，可按需调整
    let client = LlmBuilder::new().openai().model("gpt-5").build().await?;

    // Artifact store for persisting generated study plans
    let artifact_store_root = std::path::PathBuf::from("./.adk_artifacts");
    let artifact_store = Arc::new(FileArtifactStore::new(artifact_store_root));

    // ---------- 定义子 Agent ----------

    // writer：只负责根据 planner 的说明生成最终回答，可以从 memory 中读取 planner 写入的摘要
    let writer = LlmAgent::builder("writer")
        .description("根据规划好的步骤，生成给用户看的最终回答。")
        .instruction(
            "你是 writer agent，负责根据上游 agent 提供的规划结果，\
             用清晰、自然的中文给出最终回答。\
             如果会话记忆中存在 key=`last_plan_summary`，你可以通过 `get_memory` 工具读取它，\
             并基于该摘要和当前输入生成最终回答。\
             不要再调用 `transfer_to_agent`，也不要修改 memory。",
        )
        .tool(get_memory())
        .build();

    // planner：负责拆解任务、制定计划，可以在完成规划后把执行任务交给 writer
    let planner = LlmAgent::builder("planner")
        .description("分析用户需求并产出详细、多步的执行计划。")
        .instruction(
            "你是 planner agent，负责：\
             1）分析用户的目标；2）拆解为若干可执行的步骤；3）给每一步写出简要说明。\
             你可以使用以下工具辅助规划：\
             - `get_study_resources`：根据学习主题获取推荐学习资源（返回 JSON）。\
             - `build_study_checklist`：根据天数和每天时长生成一个粗略的学习任务清单骨架。\
             - `set_memory`：在会话记忆中保存对当前学习计划的简要描述，方便后续轮次复用（例如 key 固定为 `last_plan_summary`）。\
             - `exit_loop`：当你认为规划已经完成且不需要继续调用工具时，可以调用该工具结束本次调用。\
             - `save_text_artifact`：在规划完成后，可以用该工具把完整的学习计划以文本形式保存为名为 `study_plan` 的文本 artifact。\
             - `list_artifacts`：如果你需要查看当前会话中已经保存了哪些 artifact，可以调用该工具获取列表。\
             - `load_text_artifact`：如果你需要重新查看之前保存的学习计划，可以调用该工具并指定 name=\"study_plan\" 加载其文本内容。\
             当你完成规划后，请先使用 `set_memory` 工具，把本次学习计划的简短总结（1-2 句）写入 key=`last_plan_summary`，\
             然后如果需要让 writer 生成最终给用户看的回答，再调用工具 `transfer_to_agent`，并设置参数：\
             - agent: 固定为 \"writer\"；\
             - input: 给 writer 的简要说明，概括你希望 writer 生成什么样的最终回答。",
        )
        // planner 下面挂 writer 子 agent，因此可以通过 transfer_to_agent 把任务交给 writer
        .tool(get_study_resources())
        .tool(build_study_checklist())
        .tool(set_memory())
        .tool(save_text_artifact_tool(artifact_store.clone()))
        .tool(list_artifacts_tool(artifact_store.clone()))
        .tool(load_text_artifact_tool(artifact_store.clone()))
        .tool(exit_loop())
        .tool(transfer_to_agent_tool())
        .sub_agent(writer)
        .build();

    // entry：入口 Agent，判断是否需要规划 / 写作，并把任务转交给合适的子 agent
    let entry = LlmAgent::builder("entry")
        .description("多 Agent 系统的入口，负责理解用户需求并在子 agent 之间路由。")
        .instruction(
            "你是系统的入口 agent。你的职责：\
             1）理解用户需求；2）决定是直接回答，还是需要 planner / writer 协作。\
             如果任务比较复杂，尤其是需要分步骤规划或长篇输出时，\
             请优先调用工具 `transfer_to_agent` 把任务交给 `planner`：\
             - agent: \"planner\"；\
             - input: 对 planner 的简要说明，概括用户的目标和约束。\
             对于非常简单的一问一答，你可以直接回答而不调用任何工具。",
        )
        // entry 下面挂 planner 子 agent
        .tool(transfer_to_agent_tool())
        .sub_agent(planner)
        .build();

    // ---------- 构建 App ----------

    let run_config = RunConfig {
        streaming_mode: StreamingMode::Events,
        // 允许更高的工具调用上限，以免示例因模型多次尝试工具而过早中止
        max_llm_calls: Some(16),
        custom_metadata: None,
    };

    let app = AdkAppBuilder::new("rust-adk-openai-example")
        .root_agent(entry)
        .run_config(run_config)
        .plugin(Arc::new(TransferToAgentPlugin))
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .plugin(Arc::new(MemoryToolPlugin))
        .plugin(Arc::new(ControlToolPlugin))
        .build()?;

    // ---------- 运行一次示例调用（流式输出） ----------

    let user_id = "demo-user";
    let session_id = "multi-agent-session";

    let prompt = "帮我规划一个 3 天的 Rust 学习计划，并给出每天的任务清单。\
         要求：每天用 2-3 小时，目标是能看懂简单的 Rust 项目。";

    println!(">>> 用户输入: {prompt}\n");

    let mut stream = app.run_stream_text(&client, user_id, session_id, prompt);

    while let Some(event_res) = stream.next().await {
        match event_res {
            Ok(event) => {
                if let Some(content) = &event.content {
                    // 如果是工具结果事件，并且工具是我们定义的业务工具，打印 JSON 结果，便于调试
                    if let MessageContent::MultiModal(parts) = content {
                        for part in parts {
                            if let ContentPart::ToolResult {
                                tool_name, output, ..
                            } = part
                            {
                                if tool_name == "get_study_resources"
                                    || tool_name == "build_study_checklist"
                                {
                                    let value = output.to_json_value();
                                    println!("[tool:{tool_name}] {value}");
                                }
                            }
                        }
                    }

                    // 仅打印有文本内容的事件，方便在终端观察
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
