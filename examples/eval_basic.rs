//! Minimal evaluation example.
//!
//! This example shows how to use the `evaluate_samples` helper to run a simple
//! app over a batch of inputs and collect the resulting events.
//!
//! The focus is on the mechanics of batch evaluation, not on scoring. You can
//! plug your own judging logic on top of the collected `EvalRunSummary` values.
//!
//! Usage (from repo root):
//!   cargo run --example eval_basic --features runtime-tokio

use std::error::Error;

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
        .description("A simple helpful assistant used for evaluation demos.")
        .instruction(
            "You are a helpful assistant. Answer in concise Chinese.\n\
             When appropriate, use bullet points or short paragraphs.",
        )
        .build();

    let app = AdkAppBuilder::new("rust-adk-eval-demo")
        .root_agent(agent)
        .plugin(std::sync::Arc::new(BasicTelemetryPlugin::new()))
        .build()?;

    // ---------- Define evaluation samples ----------

    let samples = vec![
        EvalSample::new("greeting", "用一句话介绍一下 Rust。"),
        EvalSample::new("ownership", "用简单的例子解释一下 Rust 的所有权。"),
        EvalSample::new("error-handling", "简要说明在 Rust 中如何处理错误。"),
    ];

    let user_id = "eval-user";
    let base_session_id = "eval-session";

    println!("Running evaluation for {} samples...\n", samples.len());

    let results = evaluate_samples(&app, &client, user_id, base_session_id, &samples).await;

    for res in results {
        match res {
            Ok(summary) => {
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
            Err(e) => {
                eprintln!("Sample evaluation failed: {e:?}");
            }
        }
    }

    Ok(())
}
