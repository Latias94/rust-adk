//! Web-related built-in tools.
//!
//! 当前模块提供类似 `google/adk/tools/load_web_page.py` 的内置网页抓取工具：
//! - `load_web_page`：根据 URL 抓取页面并提取纯文本内容（粗略去掉 HTML 标签，
//!   过滤极短行，方便直接喂给 LLM）。
//!
//! 该模块仅在启用 `web-tools` feature 时编译，避免默认情况下引入 HTTP 客户端依赖。

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use crate::adk_tool;

/// 参数：需要抓取的 URL。
#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadWebPageArgs {
    /// 完整的 HTTP/HTTPS URL。
    pub url: String,
}

/// 内置工具：抓取网页并返回提取后的文本内容。
///
/// 行为与 Python ADK 中的 `load_web_page` 大致对齐：
/// - 使用简单的 HTML 去标签逻辑（不是完整的 HTML 解析器）；
/// - 将 `<tag>` 部分移除，只保留可见文本；
/// - 以行分割并过滤掉“单词数 <= 3”的短行，减少噪声；
/// - 无论请求成功与否都会返回 `text` 字段，失败时包含错误信息。
///
/// 返回 JSON 结构：
/// ```json
/// {
///   "url": "<原始 URL>",
///   "status": 200,
///   "text": "<过滤后的正文文本>"
/// }
/// ```
adk_tool! {
    pub fn load_web_page(args: LoadWebPageArgs)
        "Load a web page by URL and return plain-text content with very short lines filtered out."
    {
        // 在工具内部将网络和解析错误都折叠为文本信息返回，
        // 避免因为抓取失败导致整个 Agent 调用报错。

        let url = args.url.clone();

        // 使用 reqwest 拉取页面内容
        let resp = reqwest::get(&args.url).await;

        let (status, body_text) = match resp {
            Ok(resp) => {
                let status = resp.status().as_u16();
                match resp.text().await {
                    Ok(body) => (status, body),
                    Err(e) => (
                        status,
                        format!("Failed to read response body from url {url}: {e}"),
                    ),
                }
            }
            Err(e) => (
                0,
                format!("Failed to fetch url {url}: {e}"),
            ),
        };

        // 粗略移除 HTML 标签：跳过 `<...>` 之间的内容。
        // 这不是严格的 HTML 解析，仅作为轻量级近似。
        let mut plain = String::with_capacity(body_text.len());
        let mut in_tag = false;
        for ch in body_text.chars() {
            match ch {
                '<' => {
                    in_tag = true;
                }
                '>' => {
                    if in_tag {
                        in_tag = false;
                        plain.push(' ');
                    }
                }
                _ => {
                    if !in_tag {
                        plain.push(ch);
                    }
                }
            }
        }

        // 根据空白拆分为行，过滤掉单词数 <= 3 的短行
        let filtered_lines: Vec<String> = plain
            .lines()
            .map(|line| line.trim())
            .filter(|line| {
                let word_count = line.split_whitespace().count();
                word_count > 3
            })
            .map(|s| s.to_string())
            .collect();

        let text = filtered_lines.join("\n");

        Ok(json!({
            "url": url,
            "status": status,
            "text": text,
        }))
    }
}
