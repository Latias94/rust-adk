//! Example: a FlowGraph with a simple "branch" implemented via session state.
//!
//! 设计思路：
//! - Graph 仍然是一个普通的 DAG（没有显式条件节点），但：
//!   1. 第一个节点 `assess_level` 负责判断用户的 Rust 水平，并将结果写入
//!      `Session.state["level"]`（例如 "beginner" / "intermediate" / "advanced"）。
//!   2. 后续节点的提示词中通过 `{{all_previous}}` / `{{step:...}}` 等模板引用
//!      之前步骤的输出，Agent 的系统指令则使用 `{{memory:level}}` 注入水平信息。
//!   3. 这样在不扩展 FlowGraph 核心 API 的前提下，通过 Session.state + 模板
//!      实现“行为上的分支”，与 Python ADK 中更复杂的 flow graph 思路保持一致。
//!
//! 使用方法：
//!   cargo run --example flow_graph_branch --features runtime-tokio

use std::error::Error;
use std::sync::Arc;

use rust_adk::prelude::*;
use serde::Deserialize;
use siumai::prelude::*;

/// 用于显式写入 `Session.state["level"]` 的工具参数。
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct SetLevelArgs {
    level: String,
}

/// 简单工具：把模型判断的 level 写入 Session.state。
///
/// 在真实项目里，你可以直接在 Agent 的 `output_key` + pipeline 中处理；
/// 这里用一个专门工具只是为了演示“FlowGraph + 工具 + 状态”的组合。
rust_adk::adk_tool! {
    pub fn set_level(args: SetLevelArgs)
        "Set the user's Rust level into session memory under key `level` (e.g. beginner / intermediate / advanced)."
    {
        Ok(serde_json::json!({
            "key": "level",
            "value": args.level,
        }))
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // ---------- 构建一个根据 level 自适应行为的 Agent ----------

    let agent = LlmAgent::builder("rust-tutor")
        .description("A Rust tutor that adapts explanations based on the user's level.")
        .instruction(
            "你是一名 Rust 教学助理，会根据用户的当前水平调整讲解方式。\n\
             会话状态中可能存在键 `level`，其取值为：\"beginner\" / \"intermediate\" / \"advanced\"。\n\
             请根据该值选择不同的讲解策略：\n\
             - beginner：多用类比和直观示例，避免一次给出太多细节；\n\
             - intermediate：可以适当涉及生命周期、trait 等核心概念；\n\
             - advanced：可以直接讨论内部实现、宏、unsafe 等高级话题。\n\
             如果 `level` 不存在，请先用问题澄清对方背景。",
        )
        // 允许从 Session.state 中读取 profile/level 等信息（ProfileContextProcessor 也会使用这些键）
        .tool(set_memory())
        .tool(get_memory())
        .build();

    let app = AdkAppBuilder::new("rust-adk-flow-graph-branch")
        .root_agent(agent)
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- 构建一个带“分支语义”的 FlowGraph ----------

    let builder = FlowGraphBuilder::new("rust-level-branch")
        // Step 1: 评估用户水平，并把结果写入 level。
        .add_step(
            "assess_level",
            "请根据以下自述判断我的 Rust 水平，并仅回答一个英文单词：\
             beginner / intermediate / advanced。\n\
             自述：我使用 Rust 的经验是：几乎没有经验，只写过几段入门代码。",
        )
        // Step 2: 根据上一小节的回答，调用 set_memory / set_level 工具写入 Session.state。
        //
        // 在真实系统中，可以通过 Agent 指令要求模型在回答后调用 set_level 工具，
        // 这里我们只演示“FlowGraph 结构上第二步继续执行，Session.state 得到更新”。
        .add_step(
            "confirm_level",
            "刚才你判断我的水平为某个英文单词（例如 beginner）。\n\
             请先重复该单词，并调用工具 `set_level` 把它写入会话状态。\n\
             然后用一两句话说明你是如何做出这个判断的。",
        )
        // Step 3: 给出针对该 level 的学习建议。
        .add_step(
            "recommend_plan",
            "现在假设你已经在会话状态中写入了我的水平（level）。\n\
             请结合 level 的取值以及前面步骤中的结论（{{all_previous}}），\n\
             给出一个为期一周的学习计划，并特别说明为什么这些任务适合这个水平。",
        )
        .add_edge("assess_level", "confirm_level")
        .add_edge("confirm_level", "recommend_plan");

    let graph = builder.build()?;

    let user_id = "flow-graph-branch-user";
    let session_id = "flow-graph-branch-session";

    println!(
        "Running flow graph '{}' with implicit branching...\n",
        graph.name
    );

    let results = graph.run(&app, &client, user_id, session_id).await;

    for (idx, res) in results.into_iter().enumerate() {
        match res {
            Ok(step_res) => {
                println!("=== Step {}: {} ===", idx + 1, step_res.step_name);
                if let Some(text) = step_res.final_text() {
                    println!("Final response:\n{}\n", text.trim());
                } else {
                    println!("No final text response.\n");
                }
            }
            Err(e) => {
                eprintln!("Step {} failed: {e:?}", idx + 1);
            }
        }
    }

    Ok(())
}
