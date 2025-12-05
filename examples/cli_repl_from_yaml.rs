//! Simple REPL-style CLI that loads an `AppSpec` from a YAML file and runs
//! repeated calls against a persistent session.
//!
//! Usage (from repo root):
//!   cargo run --example cli_repl_from_yaml --features runtime-tokio -- \
//!     examples/app_spec.yaml [--stream] [--file-session]
//!
//! Commands inside the REPL:
//!   - Normal text: sent to the app as user input.
//!   - `/state`    : print current `Session.state` for the fixed user/session.
//!   - `/exit`     : exit the REPL (also `:q`).

use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

use futures::StreamExt;
use rust_adk::apps::{AppSpec, default_tool_registry};
use rust_adk::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use siumai::prelude::*;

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

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt().try_init();

    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() {
        eprintln!(
            "Usage: cli_repl_from_yaml <app_spec.yaml> [--stream] [--file-session]\n\
             Example:\n  \
               cargo run --example cli_repl_from_yaml --features runtime-tokio -- \\\n  \
                 examples/app_spec.yaml --stream --file-session"
        );
        return Ok(());
    }

    let spec_path = args.remove(0);
    let mut use_stream = false;
    let mut use_file_session = false;

    for arg in args {
        match arg.as_str() {
            "--stream" | "-s" => use_stream = true,
            "--file-session" | "--persist" => use_file_session = true,
            other => {
                eprintln!("Warning: unknown flag `{other}` (ignored)");
            }
        }
    }

    let yaml = fs::read_to_string(&spec_path)?;
    let app_spec: AppSpec = serde_yaml::from_str(&yaml)?;

    let client = LlmBuilder::new()
        .openai()
        .model("gpt-4o-mini")
        .build()
        .await?;

    // Built-in tools plus custom tools defined in this example.
    let mut registry = default_tool_registry(None);
    registry.register_tool("echo", || echo());

    // Build app with SingleFlow-style defaults for the underlying agents.
    let builder = AdkAppBuilder::from_spec_single_flow(app_spec, &registry)?;

    if use_file_session {
        let session_root = PathBuf::from(".adk").join("sessions");
        let builder_with_file = builder.with_session_service(FileSessionService::new(session_root));
        let app = builder_with_file.build()?;
        run_repl(&app, &client, true, use_stream).await?;
    } else {
        let app = builder.build()?;
        run_repl(&app, &client, false, use_stream).await?;
    }

    Ok(())
}

async fn run_repl<S, C>(
    app: &AdkApp<S>,
    client: &C,
    use_file_session: bool,
    use_stream: bool,
) -> Result<(), Box<dyn Error>>
where
    S: SessionService,
    C: ChatCapability + Sync,
{
    // Fixed user/session IDs for the REPL; change if you want multiple sessions.
    let user_id = "cli-user";
    let session_id = "cli-session";

    println!("Loaded app: {}\n", app.name());
    println!("REPL started. Type your message and press Enter.");
    println!("Special commands:");
    println!("  /state  - print current Session.state");
    println!("  /exit   - quit (also `:q`)\n");
    println!(
        "Mode: {} | Session backend: {}\n",
        if use_stream {
            "streaming"
        } else {
            "non-streaming"
        },
        if use_file_session {
            "file (.adk/sessions)"
        } else {
            "in-memory"
        },
    );

    let stdin = io::stdin();

    loop {
        print!("> ");
        io::stdout().flush()?;

        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            // EOF
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if input == "/exit" || input == ":q" {
            break;
        }
        if input == "/state" {
            match app.get_session(user_id, session_id).await {
                Ok(Some(session)) => {
                    println!("--- Session.state ---");
                    if session.state.is_empty() {
                        println!("<empty>");
                    } else {
                        for (k, v) in session.state.iter() {
                            println!("{k}: {v}");
                        }
                    }
                    println!("---------------------");
                }
                Ok(None) => {
                    println!("No session found yet for user={user_id} session={session_id}");
                }
                Err(e) => {
                    eprintln!("Failed to load session: {e:?}");
                }
            }
            continue;
        }

        if use_stream {
            let mut stream = app.run_stream_text(client, user_id, session_id, input);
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
                        eprintln!("Event error: {e:?}");
                    }
                }
            }
        } else {
            match app.run_text(client, user_id, session_id, input).await {
                Ok(events) => {
                    for evt in events.into_iter().filter_map(|e| e.ok()) {
                        if let Some(content) = &evt.content {
                            if let Some(text) = content.text() {
                                println!("[{}] {}", evt.author, text.trim());
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Run error: {e:?}");
                }
            }
        }
    }

    println!("\nBye.");
    Ok(())
}
