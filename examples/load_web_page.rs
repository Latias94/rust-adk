//! 示例：直接调用内置 `load_web_page` 工具。
//!
//! 运行方式（需要启用 `web-tools` + `runtime-tokio` feature）：
//! ```bash
//! cargo run --example load_web_page --features "web-tools,runtime-tokio" -- https://example.com
//! ```

use rust_adk::prelude::*;
use serde_json::Value as JsonValue;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 如果未启用 `web-tools`，给出友好提示并直接返回，保证编译通过。
    #[cfg(not(feature = "web-tools"))]
    {
        eprintln!(
            "This example requires the `web-tools` feature.\n\
             Run with: cargo run --example load_web_page --features \"web-tools,runtime-tokio\""
        );
        return Ok(());
    }

    #[cfg(feature = "web-tools")]
    {
        // 简单读取命令行参数中的 URL，默认使用 https://example.com
        let url = std::env::args()
            .nth(1)
            .unwrap_or_else(|| "https://example.com".to_string());

        let tool = load_web_page();

        // 构造一个最小的 ToolContext；这里不依赖真实 Session
        let session_state = serde_json::Map::new();
        let ctx = ToolContext {
            app_name: "load_web_page_example",
            user_id: "demo-user",
            session_id: "demo-session",
            agent_name: "demo-agent",
            session_state: &session_state,
        };

        let args = JsonValue::Object(
            [("url".to_string(), JsonValue::String(url.clone()))]
                .into_iter()
                .collect(),
        );

        let result = tool.invoke(&ctx, args).await?;

        println!(
            "Tool result JSON:\n{}",
            serde_json::to_string_pretty(&result)?
        );

        if let Some(text) = result.get("text").and_then(|v| v.as_str()) {
            println!(
                "\nExtracted text (first 500 chars):\n{}",
                &text.chars().take(500).collect::<String>()
            );
        }
    }

    Ok(())
}
