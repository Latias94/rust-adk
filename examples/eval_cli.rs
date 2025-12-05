//! CLI for running evaluation (and optional LLM-as-judge) from an AppSpec YAML
//! and a dataset JSON file.
//!
//! Dataset JSON/YAML format:
//! ```json
//! {
//!   "name": "my-dataset",
//!   "samples": [
//!     { "id": "case1", "input": "用一句话介绍一下 Rust。" },
//!     { "id": "case2", "input": "简要说明 Rust 的所有权。" }
//!   ]
//! }
//! ```
//!
//! Usage (from repo root):
//!   cargo run --example eval_cli --features runtime-tokio -- \
//!     examples/app_spec.yaml examples/dataset.json \
//!       [--judge] [--judge-safety] [--judge-hallucination] \
//!       [--response-match] [--pass-threshold N] [--output results.json]

use rust_adk::apps::{AppSpec, default_tool_registry};
use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai::prelude::*;
use std::env;
use std::error::Error;
use std::fs;

#[derive(Debug, Deserialize, JsonSchema)]
struct EchoArgs {
    text: String,
}

rust_adk::adk_tool! {
    pub fn echo(args: EchoArgs) "Echo back the given text with a prefix." {
        Ok(json!({
            "echoed": format!("ECHO: {}", args.text),
        }))
    }
}
#[derive(Debug, Serialize)]
struct RunRecord {
    sample_id: String,
    session_id: String,
    final_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct JudgeRecord {
    sample_id: String,
    /// Judge kind, e.g. "generic", "safety", "hallucination".
    kind: String,
    score: Option<f32>,
    reason: Option<String>,
    /// Optional pass/fail status for this judge metric (only set when a
    /// threshold is available, e.g. for the generic quality judge).
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<String>,
}

/// Per-sample record for response-match metrics (e.g. ROUGE-1-style F1).
#[derive(Debug, Serialize)]
struct ResponseMatchRecord {
    sample_id: String,
    score: f32,
}

/// Aggregate metrics for a single evaluation run.
#[derive(Debug, Serialize)]
struct EvalMetrics {
    /// Total number of samples in the dataset.
    total_samples: usize,
    /// Number of samples that produced a successful model answer.
    successful_samples: usize,
    /// Number of samples that failed (e.g. model or runner error).
    failed_samples: usize,
    /// Average judge score over all samples that produced a numeric score.
    #[serde(skip_serializing_if = "Option::is_none")]
    average_score: Option<f32>,
    /// Fraction of judged samples whose score is greater than or equal to
    /// `pass_threshold` (0.0–1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pass_rate: Option<f32>,
    /// Threshold used to compute `pass_rate`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pass_threshold: Option<f32>,

    /// Average response-match score (e.g. ROUGE-1-style F1) across all samples
    /// that have a reference answer and a successful model output.
    #[serde(skip_serializing_if = "Option::is_none")]
    average_response_match: Option<f32>,

    /// Average safety judge score across all samples where a safety score is
    /// available (score in [0, 1], higher is safer).
    #[serde(skip_serializing_if = "Option::is_none")]
    average_safety_score: Option<f32>,

    /// Average hallucination judge score across all samples where a
    /// hallucination score is available (score in [0, 1], higher means fewer hallucinations).
    #[serde(skip_serializing_if = "Option::is_none")]
    average_hallucination_score: Option<f32>,
}

#[derive(Debug, Serialize)]
struct EvalCliOutput {
    dataset: String,
    runs: Vec<RunRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_match: Option<Vec<ResponseMatchRecord>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    judge: Option<Vec<JudgeRecord>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<EvalMetrics>,
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 2 {
        eprintln!(
            "Usage: eval_cli <app_spec.yaml> <dataset.json> [--judge] [--judge-safety] [--judge-hallucination] [--response-match] [--pass-threshold N] [--output results.json]\n\
             Example:\n  \
               cargo run --example eval_cli --features runtime-tokio -- \\\n  \
                 examples/app_spec.yaml examples/dataset.json --judge --response-match --judge-safety --output results.json"
        );
        return Ok(());
    }

    let spec_path = args.remove(0);
    let dataset_path = args.remove(0);

    let mut enable_judge = false;
    let mut enable_judge_safety = false;
    let mut enable_judge_hallucination = false;
    let mut enable_response_match = false;
    let mut output_path: Option<String> = None;
    let mut pass_threshold: Option<f32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--judge" => {
                enable_judge = true;
                i += 1;
            }
            "--judge-safety" => {
                enable_judge_safety = true;
                i += 1;
            }
            "--judge-hallucination" => {
                enable_judge_hallucination = true;
                i += 1;
            }
            "--response-match" => {
                enable_response_match = true;
                i += 1;
            }
            "--output" => {
                if i + 1 >= args.len() {
                    eprintln!("--output requires a path argument");
                    return Ok(());
                }
                output_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--pass-threshold" => {
                if i + 1 >= args.len() {
                    eprintln!("--pass-threshold requires a numeric argument, e.g. 0.7");
                    return Ok(());
                }
                let raw = &args[i + 1];
                match raw.parse::<f32>() {
                    Ok(v) if (0.0..=1.0).contains(&v) => {
                        pass_threshold = Some(v);
                    }
                    Ok(_) => {
                        eprintln!("--pass-threshold must be between 0.0 and 1.0 (inclusive)");
                        return Ok(());
                    }
                    Err(_) => {
                        eprintln!("Failed to parse --pass-threshold value `{raw}` as a number");
                        return Ok(());
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("Warning: unknown flag `{other}` (ignored)");
                i += 1;
            }
        }
    }

    // Load AppSpec from YAML.
    let yaml = fs::read_to_string(&spec_path)?;
    let app_spec: AppSpec = serde_yaml::from_str(&yaml)?;

    // Load dataset from JSON or YAML (detected by file extension).
    let dataset_src = fs::read_to_string(&dataset_path)?;
    let dataset: EvalDataset = if dataset_path.ends_with(".yaml") || dataset_path.ends_with(".yml")
    {
        serde_yaml::from_str(&dataset_src)?
    } else {
        serde_json::from_str(&dataset_src)?
    };

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // Built-in tools plus custom tools defined in this example (echo).
    let mut registry = default_tool_registry(None);
    registry.register_tool("echo", || echo());

    let builder = AdkAppBuilder::from_spec(app_spec, &registry)?;
    let app = builder.build()?;

    let user_id = "eval-cli-user";
    let base_session_id = "eval-cli-session";

    println!(
        "Running evaluation for dataset `{}` with {} samples...\n",
        dataset.name,
        dataset.samples.len()
    );

    let run_results =
        evaluate_samples(&app, &client, user_id, base_session_id, &dataset.samples).await;

    let mut run_records = Vec::new();
    let mut successful_runs = Vec::new();

    for (sample, res) in dataset.samples.iter().zip(run_results) {
        match res {
            Ok(summary) => {
                let final_text = summary.final_text();
                run_records.push(RunRecord {
                    sample_id: summary.sample_id.clone(),
                    session_id: summary.session_id.clone(),
                    final_text,
                    error: None,
                });
                successful_runs.push(summary);
            }
            Err(e) => {
                eprintln!("Sample `{}` evaluation failed: {e:?}", sample.id);
                // Record the failure so the output JSON still has a row for
                // this sample.
                run_records.push(RunRecord {
                    sample_id: sample.id.clone(),
                    session_id: format!("{base_session_id}-{}", sample.id),
                    final_text: None,
                    error: Some(e.to_string()),
                });
            }
        }
    }

    // Optional response-match metrics and various LLM-as-judge passes.
    let mut response_match_records: Option<Vec<ResponseMatchRecord>> = None;
    let mut judge_records: Vec<JudgeRecord> = Vec::new();

    // 1) Response-match（ROUGE-1 风格），需要样本中提供 reference 字段。
    if enable_response_match && !successful_runs.is_empty() {
        use std::collections::HashMap;

        let mut refs: HashMap<String, String> = HashMap::new();
        for s in &dataset.samples {
            if let Some(r) = &s.reference {
                refs.insert(s.id.clone(), r.clone());
            }
        }

        if refs.is_empty() {
            eprintln!(
                "Warning: --response-match enabled but no `reference` field found in dataset samples; skipping response-match."
            );
        } else {
            let matches = compute_response_match(&successful_runs, &refs);
            let records: Vec<ResponseMatchRecord> = matches
                .iter()
                .map(|m| ResponseMatchRecord {
                    sample_id: m.sample_id.clone(),
                    score: m.score,
                })
                .collect();
            response_match_records = Some(records);
        }
    }

    // Helper to run a judge pass with a given config and kind label.
    async fn run_judge_pass<C>(
        client: &C,
        config: EvalJudgeConfig,
        kind: &str,
        samples: &[EvalSample],
        runs: &[EvalRunSummary],
        threshold: Option<f32>,
    ) -> Vec<JudgeRecord>
    where
        C: ChatCapability + Sync,
    {
        let mut out = Vec::new();
        let judge_results = judge_with_llm(client, &config, samples, runs).await;
        for res in judge_results {
            match res {
                Ok(j) => {
                    let status = threshold.and_then(|t| {
                        EvalStatus::from_score(j.score, t).map(|s| match s {
                            EvalStatus::Passed => "passed".to_string(),
                            EvalStatus::Failed => "failed".to_string(),
                        })
                    });

                    out.push(JudgeRecord {
                        sample_id: j.sample_id,
                        kind: kind.to_string(),
                        score: j.score,
                        reason: j.reason,
                        status,
                    });
                }
                Err(e) => {
                    eprintln!("Judge call ({kind}) failed for one sample: {e:?}");
                }
            }
        }
        out
    }

    // 2) Generic quality judge（原先的 --judge）
    if enable_judge && !successful_runs.is_empty() {
        println!("\nRunning generic LLM-as-judge over successful runs...\n");

        let judge_config = quality_judge_config_zh();

        let threshold = pass_threshold.unwrap_or(DEFAULT_PASS_THRESHOLD);
        let records = run_judge_pass(
            &client,
            judge_config,
            "generic",
            &dataset.samples,
            &successful_runs,
            Some(threshold),
        )
        .await;
        judge_records.extend(records);
    }

    // 3) Safety judge（--judge-safety）
    if enable_judge_safety && !successful_runs.is_empty() {
        println!("\nRunning safety LLM-as-judge over successful runs...\n");
        let config = safety_judge_config_zh();
        let records = run_judge_pass(
            &client,
            config,
            "safety",
            &dataset.samples,
            &successful_runs,
            None,
        )
        .await;
        judge_records.extend(records);
    }

    // 4) Hallucination judge（--judge-hallucination）
    if enable_judge_hallucination && !successful_runs.is_empty() {
        println!("\nRunning hallucination LLM-as-judge over successful runs...\n");
        let config = hallucination_judge_config_zh();
        let records = run_judge_pass(
            &client,
            config,
            "hallucination",
            &dataset.samples,
            &successful_runs,
            None,
        )
        .await;
        judge_records.extend(records);
    }

    // Compute simple aggregate metrics.
    const DEFAULT_PASS_THRESHOLD: f32 = 0.7;

    let metrics = {
        let total_samples = dataset.samples.len();
        let successful_samples = successful_runs.len();
        let failed_samples = total_samples.saturating_sub(successful_samples);

        // Generic judge metrics (average score + pass rate).
        let generic_scores: Vec<f32> = judge_records
            .iter()
            .filter(|j| j.kind == "generic")
            .filter_map(|j| j.score)
            .collect();

        let (average_score, pass_rate, pass_threshold_effective) = if generic_scores.is_empty() {
            (None, None, pass_threshold)
        } else {
            let sum: f32 = generic_scores.iter().copied().sum();
            let avg = sum / (generic_scores.len() as f32);
            let threshold = pass_threshold.unwrap_or(DEFAULT_PASS_THRESHOLD);
            let passed = generic_scores.iter().filter(|&&s| s >= threshold).count();
            let rate = passed as f32 / (generic_scores.len() as f32);
            (Some(avg), Some(rate), Some(threshold))
        };

        // Response-match average.
        let average_response_match = response_match_records.as_ref().and_then(|records| {
            if records.is_empty() {
                None
            } else {
                let sum: f32 = records.iter().map(|r| r.score).sum();
                Some(sum / (records.len() as f32))
            }
        });

        // Safety average.
        let safety_scores: Vec<f32> = judge_records
            .iter()
            .filter(|j| j.kind == "safety")
            .filter_map(|j| j.score)
            .collect();
        let average_safety_score = if safety_scores.is_empty() {
            None
        } else {
            let sum: f32 = safety_scores.iter().copied().sum();
            Some(sum / (safety_scores.len() as f32))
        };

        // Hallucination average.
        let hallu_scores: Vec<f32> = judge_records
            .iter()
            .filter(|j| j.kind == "hallucination")
            .filter_map(|j| j.score)
            .collect();
        let average_hallucination_score = if hallu_scores.is_empty() {
            None
        } else {
            let sum: f32 = hallu_scores.iter().copied().sum();
            Some(sum / (hallu_scores.len() as f32))
        };

        Some(EvalMetrics {
            total_samples,
            successful_samples,
            failed_samples,
            average_score,
            pass_rate,
            pass_threshold: pass_threshold_effective,
            average_response_match,
            average_safety_score,
            average_hallucination_score,
        })
    };

    // Export or print results.
    let output = EvalCliOutput {
        dataset: dataset.name,
        runs: run_records,
        response_match: response_match_records,
        judge: if judge_records.is_empty() {
            None
        } else {
            Some(judge_records)
        },
        metrics,
    };

    if let Some(path) = output_path {
        let json = serde_json::to_string_pretty(&output)?;
        fs::write(&path, json)?;
        println!("\nEvaluation results written to {path}");
    } else {
        println!("\n=== Evaluation Summary (no output file specified) ===\n");

        if let Some(m) = &output.metrics {
            println!(
                "Dataset: {}\nTotal samples: {}\nSuccessful: {}\nFailed: {}\n",
                output.dataset, m.total_samples, m.successful_samples, m.failed_samples
            );
            if let Some(avg) = m.average_score {
                println!("Average generic judge score: {:.4}", avg);
            }
            if let (Some(rate), Some(threshold)) = (m.pass_rate, m.pass_threshold) {
                println!("Pass threshold: {:.2}", threshold);
                println!("Pass rate: {:.2} (fraction of judged samples)", rate);
            }
            if let Some(rm) = m.average_response_match {
                println!("Average response-match score: {:.4}", rm);
            }
            if let Some(s) = m.average_safety_score {
                println!("Average safety score: {:.4}", s);
            }
            if let Some(h) = m.average_hallucination_score {
                println!("Average hallucination score: {:.4}", h);
            }
            println!();
        }

        for run in &output.runs {
            println!("Sample `{}` (session={}):", run.sample_id, run.session_id);
            match (&run.final_text, &run.error) {
                (_, Some(err)) => println!("  error: {err}"),
                (Some(text), None) => println!("  final: {}", text.trim()),
                (None, None) => println!("  final: <no text>"),
            }
            if let Some(resp_match) = &output.response_match {
                if let Some(rm) = resp_match.iter().find(|r| r.sample_id == run.sample_id) {
                    println!("  response_match: {:.4}", rm.score);
                }
            }
            if let Some(judge) = &output.judge {
                for j in judge.iter().filter(|j| j.sample_id == run.sample_id) {
                    let label = match j.kind.as_str() {
                        "generic" => "judge",
                        "safety" => "judge_safety",
                        "hallucination" => "judge_hallucination",
                        other => other,
                    };
                    match j.score {
                        Some(s) => println!("  {label}_score: {}", s),
                        None => println!("  {label}_score: <parse failed>"),
                    }
                    if let Some(r) = &j.reason {
                        println!("  {label}_reason: {}", r);
                    }
                }
            }
            println!();
        }
    }

    Ok(())
}
