//! Evaluation example with LLM-as-judge scoring.
//!
//! This builds on `examples/eval_basic.rs`:
//! - first runs a simple app over a batch of inputs using `evaluate_samples`,
//! - then uses the same LLM client as a judge via `judge_with_llm` to assign
//!   a score and reason for each sample.
//!
//! The judge is instructed (via system prompt) to return a JSON payload:
//! `{ "score": <0..1>, "reason": "<string>" }`.
//!
//! Usage (from repo root):
//!   cargo run --example eval_with_judge --features runtime-tokio

use std::error::Error;
use std::sync::Arc;

use rust_adk::prelude::*;
use siumai::prelude::*;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // ---------- Build a simple single-agent app ----------

    let agent = LlmAgent::builder("assistant")
        .description("A simple helpful assistant used for evaluation + judge demos.")
        .instruction(
            "You are a helpful assistant. Answer in concise Chinese.\n\
             When appropriate, use bullet points or short paragraphs.",
        )
        .build();

    let app = AdkAppBuilder::new("rust-adk-eval-judge-demo")
        .root_agent(agent)
        .plugin(Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- Define evaluation samples ----------

    let samples = vec![
        EvalSample::new("greeting", "用一句话介绍一下 Rust。"),
        EvalSample::new("ownership", "用简单的例子解释一下 Rust 的所有权。"),
        EvalSample::new("error-handling", "简要说明在 Rust 中如何处理错误。"),
    ];

    let user_id = "eval-user";
    let base_session_id = "eval-judge-session";

    println!("Running evaluation for {} samples...\n", samples.len());

    let run_results = evaluate_samples(&app, &client, user_id, base_session_id, &samples).await;

    // Keep only successful runs for judging.
    let mut successful_runs: Vec<EvalRunSummary> = Vec::new();
    for res in run_results {
        match res {
            Ok(summary) => successful_runs.push(summary),
            Err(e) => {
                eprintln!("Sample evaluation failed for one sample (skipping judge step): {e:?}");
            }
        }
    }

    println!("\n=== Model Responses ===\n");
    for summary in &successful_runs {
        println!(
            "--- Sample `{}` (session={}) ---",
            summary.sample_id, summary.session_id
        );
        if let Some(text) = summary.final_text() {
            println!("Final response:\n{}\n", text.trim());
        } else {
            println!("No final text response.\n");
        }
    }

    // ---------- Judge the outputs with the same client ----------

    let judge_config = EvalJudgeConfig::new(
        "你是一个严格但公正的评审，请根据以下原则对助手的回答进行 0 到 1 之间的打分：\
         1）是否准确回答了用户问题；2）解释是否清晰易懂；3）中文表达是否自然。\
         请只返回一个 JSON 对象，例如：\
         { \"score\": 0.85, \"reason\": \"回答准确，示例清晰，但可以更简洁\" }。",
    );

    println!("\nRunning LLM-as-judge over successful runs...\n");

    let judge_results = judge_with_llm(&client, &judge_config, &samples, &successful_runs).await;

    println!("\n=== Judge Results ===\n");
    for res in judge_results {
        match res {
            Ok(j) => {
                println!("Sample `{}`:", j.sample_id);
                match j.score {
                    Some(s) => println!("  score : {}", s),
                    None => println!("  score : <parse failed>"),
                }
                match j.reason {
                    Some(r) => println!("  reason: {}", r),
                    None => println!("  reason: <none or parse failed>"),
                }
                // For debugging, you can uncomment the next line:
                // println!("  raw   : {}", j.raw_text);
                println!();
            }
            Err(e) => {
                eprintln!("Judge call failed for one sample: {e:?}");
            }
        }
    }

    Ok(())
}
