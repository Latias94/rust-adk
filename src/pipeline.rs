use crate::code_executor::{CodeExecutionInput, CodeExecutor, CodeExecutorContext};
use crate::error::{AdkError, AdkResult};
use crate::invocation::InvocationContext;
use async_trait::async_trait;
use siumai::types::{ChatMessage, ChatResponse, ContentPart, MessageContent};
use std::any::Any;
use std::sync::Arc;

/// Request-level processor that can mutate the outbound message list
/// before calling the LLM.
///
/// This is roughly analogous to the Python ADK `BaseLlmRequestProcessor`:
/// it receives the current [`InvocationContext`] and a list of messages,
/// and returns a possibly transformed list.
#[async_trait]
pub trait RequestProcessor: Send + Sync + Any {
    async fn process(
        &self,
        ctx: &InvocationContext,
        messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>>;

    /// Downcasting helper so host code can recover concrete processor types
    /// from a `dyn RequestProcessor` trait object when needed.
    fn as_any(&self) -> &dyn Any;
}

/// Response-level processor that can inspect and optionally transform the
/// raw [`ChatResponse`] returned by the LLM.
///
/// 这与 Python ADK 中的 `BaseLlmResponseProcessor` 类似，但目前我们保持接口尽量简单：
/// - 仅接收一次完整的 `ChatResponse`，
/// - 返回一个（可能被修改过的）`ChatResponse`。
///
/// 另外，为了支持像代码执行这类“响应驱动的状态变更”，该 trait 额外提供了一个
/// `event_state_delta` 钩子，允许处理器在本轮响应结束后暴露一小段需要合并到
/// `EventActions.state_delta` 中的增量。默认实现返回 `None`，只有有状态处理器
/// （例如 [`CodeExecutionResponseProcessor`]）才会覆盖它。
///
/// 更复杂的响应处理（例如根据内容产生额外事件）可以结合插件或更高层逻辑来实现。
#[async_trait]
pub trait ResponseProcessor: Send + Sync + Any {
    async fn process(
        &self,
        ctx: &InvocationContext,
        response: ChatResponse,
    ) -> AdkResult<ChatResponse>;

    /// Downcasting helper so host code can recover concrete processor types
    /// (例如 [`CodeExecutionResponseProcessor`]) 并访问其额外状态。
    fn as_any(&self) -> &dyn Any;

    /// Optional hook that exposes a state delta derived from the last processed
    /// response, to be merged into `EventActions.state_delta` by the caller.
    ///
    /// 默认实现返回 `None`，表示该处理器不会对事件状态产生影响；只有像
    /// [`CodeExecutionResponseProcessor`] 这样需要把内部上下文持久化到会话中的
    /// 处理器才需要覆盖该方法。
    fn event_state_delta(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        None
    }
}

/// Identity processor: injects a simple system prompt describing the agent.
///
/// 对齐 Python ADK 中 `_IdentityLlmRequestProcessor` 的核心语义：
/// - “You are an agent. Your internal name is \"<name>\".”；
/// - 如果有描述，则追加 `The description about you is "<description>".`。
///
/// 该处理器通常作为第一个 RequestProcessor 使用，让模型对当前 Agent 的角色有基本认知。
#[derive(Clone, Debug)]
pub struct IdentityProcessor {
    text: String,
}

impl IdentityProcessor {
    /// Build an identity prompt from agent name and optional description.
    pub fn new(agent_name: &str, agent_description: &str) -> Self {
        let mut si = format!(
            "You are an agent. Your internal name is \"{}\".",
            agent_name
        );
        if !agent_description.trim().is_empty() {
            si.push_str(&format!(
                " The description about you is \"{}\".",
                agent_description
            ));
        }
        Self { text: si }
    }
}

#[async_trait]
impl RequestProcessor for IdentityProcessor {
    async fn process(
        &self,
        _ctx: &InvocationContext,
        mut messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>> {
        if messages.is_empty() {
            return Ok(messages);
        }
        messages.insert(0, ChatMessage::system(self.text.clone()).build());
        Ok(messages)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// 简单的结构化输出处理器：期望模型返回「纯 JSON 文本」，
/// 并在返回前尝试做一次 JSON 解析与规范化。
///
/// 适用场景：
/// - 你在 Agent 的系统指令中要求“严格以 JSON 格式回答，且不要输出多余文本”，
/// - 希望在事件流之前先校验/规范 JSON，避免后续解析混入额外文字。
///
/// 行为约定：
/// - 如果 `response.content_text()` 为空，则原样返回。
/// - 如果文本不是合法 JSON，则返回 `AdkError::Internal`（调用方可以决定是否兜底）。
/// - 如果是合法 JSON，则会把内容替换成规范化后的紧凑 JSON 字符串
///  （`serde_json::to_string`），保持响应的其它字段不变。
#[derive(Clone, Debug, Default)]
pub struct JsonOnlyResponseProcessor;

#[async_trait]
impl ResponseProcessor for JsonOnlyResponseProcessor {
    async fn process(
        &self,
        _ctx: &InvocationContext,
        mut response: ChatResponse,
    ) -> AdkResult<ChatResponse> {
        let Some(text) = response.content_text() else {
            // 非文本内容（例如纯工具调用）不做处理
            return Ok(response);
        };

        // 尝试解析为 JSON
        let value: serde_json::Value = serde_json::from_str(text).map_err(|e| {
            AdkError::Serialization(format!(
                "JsonOnlyResponseProcessor: failed to parse model output as JSON: {e}"
            ))
        })?;

        let normalized = serde_json::to_string(&value).map_err(|e| {
            AdkError::Serialization(format!(
                "JsonOnlyResponseProcessor: failed to serialize normalized JSON: {e}"
            ))
        })?;

        response.content = MessageContent::Text(normalized);
        Ok(response)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// 针对 Plan‑Re‑Act 风格输出的响应处理器：保留 `/*FINAL_ANSWER*/` 之后的最终答案文本，
/// 丢弃前面的规划/推理内容。
///
/// 适用场景：
/// - 你使用了 [`crate::planner::plan_react_instruction`] 之类的指令模板，
/// - 希望给用户或后续流程只暴露最终答案，而不输出带标签的中间规划/推理内容。
///
/// 行为约定：
/// - 仅在 **没有工具调用** 时生效（`response.has_tool_calls() == false`），避免破坏
///   tool calling 语义；
/// - 如果响应文本中包含 `/*FINAL_ANSWER*/`，则截取最后一次出现该标签之后的内容，
///   去掉首尾空白，并用它替换原始 `response.content`；
/// - 如果找不到该标签，或标签之后没有任何非空内容，则原样返回。
#[derive(Clone, Debug, Default)]
pub struct PlanReactFinalAnswerProcessor;

#[async_trait]
impl ResponseProcessor for PlanReactFinalAnswerProcessor {
    async fn process(
        &self,
        _ctx: &InvocationContext,
        mut response: ChatResponse,
    ) -> AdkResult<ChatResponse> {
        // 避免在带工具调用的响应上做截断处理，以免丢失 tool calls。
        if response.has_tool_calls() {
            return Ok(response);
        }

        let Some(text) = response.content_text() else {
            return Ok(response);
        };

        const FINAL_TAG: &str = "/*FINAL_ANSWER*/";

        // 查找最后一次 FINAL_ANSWER 标签
        let Some(idx) = text.rfind(FINAL_TAG) else {
            return Ok(response);
        };

        let after = &text[idx + FINAL_TAG.len()..];
        let trimmed = after.trim();

        if trimmed.is_empty() {
            // 标签后没有有效内容，保留原始响应，便于调试
            return Ok(response);
        }

        response.content = MessageContent::Text(trimmed.to_string());
        Ok(response)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// 代码执行响应处理器：在模型完整响应返回后，从文本中抽取第一段代码块，调用
/// 指定的 [`CodeExecutor`] 执行，并将执行结果以代码块形式追加到回复中。
///
/// 这是对 Python ADK `_CodeExecutionResponseProcessor` 的轻量近似版本：
/// - 仅处理完整响应（流式过程中不会触发），且仅针对纯文本内容；  
/// - 只抽取第一段代码块（根据配置的前后缀分隔符）；  
/// - 执行代码后，将结果以
///   `execution_result_delimiters` 包裹的代码块形式追加到原代码块之后；  
/// - 不生成额外 Event，仅在同一条模型响应中内联展示执行结果；
/// - 暂不支持数据文件预处理 / artifact 保存等高级特性。
#[derive(Clone)]
pub struct CodeExecutionResponseProcessor {
    executor: Arc<dyn CodeExecutor>,
    code_block_delimiters: Vec<(String, String)>,
    execution_result_delimiters: (String, String),
    /// 缓存最近一次代码执行产生的状态增量，供 Agent 在构造 Event 时合并到
    /// `EventActions.state_delta` 中。
    state_delta:
        std::sync::Arc<std::sync::Mutex<Option<serde_json::Map<String, serde_json::Value>>>>,
}

impl CodeExecutionResponseProcessor {
    /// 使用自定义分隔符和执行器构造处理器。
    pub fn new(
        executor: Arc<dyn CodeExecutor>,
        code_block_delimiters: Vec<(String, String)>,
        execution_result_delimiters: (String, String),
    ) -> Self {
        Self {
            executor,
            code_block_delimiters,
            execution_result_delimiters,
            state_delta: std::sync::Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// 使用与 Python ADK 默认相同的分隔符构造处理器：
    /// - 代码块：由 `executor.code_block_delimiters()` 提供，默认包括
    ///   ```tool_code\n ... \n``` 和 ```python\n ... \n```；
    /// - 结果块：由 `executor.execution_result_delimiters()` 提供，默认是
    ///   ```tool_output\n ... \n```。
    pub fn with_defaults(executor: Arc<dyn CodeExecutor>) -> Self {
        let code_block_delimiters = executor.code_block_delimiters();
        let execution_result_delimiters = executor.execution_result_delimiters();
        Self {
            executor,
            code_block_delimiters,
            execution_result_delimiters,
            state_delta: std::sync::Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// 读取最近一次代码执行产生的状态增量（如果有）。
    ///
    /// - 如果本轮响应未触发代码执行，或此前未执行过代码，则返回 `None`；
    /// - 返回的 `Map` 中通常包含：
    ///   - `_code_execution_context`
    ///   - `_code_executor_input_files`（如有）
    ///   - `_code_executor_error_counts`（如有）
    ///   - `_code_execution_results`（如有）
    pub fn latest_state_delta(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        match self.state_delta.lock() {
            Ok(guard) => guard.clone(),
            Err(e) => {
                // 如果锁已被 poison，我们选择以降级方式处理：记录一条警告日志，
                // 并返回 None，避免在库内部 panic 影响宿主应用。
                tracing::warn!(
                    "CodeExecutionResponseProcessor: failed to lock state_delta mutex: {e}"
                );
                None
            }
        }
    }

    /// 将内部缓存的状态增量重置为 None。
    fn clear_state_delta(&self) {
        match self.state_delta.lock() {
            Ok(mut guard) => {
                *guard = None;
            }
            Err(e) => {
                tracing::warn!(
                    "CodeExecutionResponseProcessor: failed to lock state_delta mutex for clearing: {e}"
                );
            }
        }
    }
}

/// 请求侧代码执行预处理器：在发送给 LLM 之前，对消息中的文件内容做轻量标记，以便
/// 模型知道有哪些可用的数据文件。
///
/// 这是对 Python ADK `_CodeExecutionRequestProcessor` 的简化版本：  
/// - 仅在 `executor.optimize_data_file() == true` 且消息中包含 `ContentPart::File`
///   且 `media_type` 为 `text/*` 时生效；  
/// - 不直接操作底层 `Session.state` 或 `CodeExecutorContext`，仅将文件以
///   “Available file: `name` (mime ...)” 的文本形式暴露给模型；  
/// - 文件的真实内容由宿主应用自行注入/解析（例如通过工具调用），本处理器不承担
///   文件保存与传递的职责。
#[derive(Clone)]
pub struct CodeExecutionRequestProcessor {
    executor: Arc<dyn CodeExecutor>,
}

impl CodeExecutionRequestProcessor {
    pub fn new(executor: Arc<dyn CodeExecutor>) -> Self {
        Self { executor }
    }
}

#[async_trait]
impl RequestProcessor for CodeExecutionRequestProcessor {
    async fn process(
        &self,
        _ctx: &InvocationContext,
        mut messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>> {
        // 如果执行器不希望做 data file 优化，则直接返回。
        if !self.executor.optimize_data_file() {
            return Ok(messages);
        }

        for msg in &mut messages {
            // 仅处理包含文件的 MultiModal 内容
            let parts = match &msg.content {
                MessageContent::MultiModal(parts) => parts.clone(),
                _ => continue,
            };

            let mut new_parts = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ContentPart::File {
                        source: _,
                        media_type,
                        filename,
                    } if media_type.starts_with("text/") => {
                        let name = filename.unwrap_or_else(|| "data_file".to_string());
                        let text = format!("\nAvailable file: `{}` (mime {})\n", name, media_type);
                        new_parts.push(ContentPart::Text { text });
                    }
                    other => new_parts.push(other),
                }
            }

            msg.content = MessageContent::MultiModal(new_parts);
        }

        Ok(messages)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// 在给定文本中，根据一组分隔符查找第一段代码块。
///
/// 返回值为 `(prefix, start_delim, code, end_delim)`，其中：
/// - `prefix`：代码块之前的所有文本；
/// - `start_delim` / `end_delim`：命中的分隔符本身；  
/// - `code`：分隔符中间的代码内容。
fn extract_first_code_block<'a>(
    text: &'a str,
    delimiters: &'a [(String, String)],
) -> Option<(&'a str, &'a str, &'a str, &'a str)> {
    let bytes = text.as_bytes();
    let mut best: Option<(usize, usize, usize, &str, &str)> = None;

    for (start_delim, end_delim) in delimiters {
        if start_delim.is_empty() || end_delim.is_empty() {
            continue;
        }
        let start_bytes = start_delim.as_bytes();
        let end_bytes = end_delim.as_bytes();

        let search_from = 0;
        if let Some(pos) = twoway::find_bytes(&bytes[search_from..], start_bytes) {
            let abs_start = search_from + pos;
            let code_start = abs_start + start_bytes.len();
            if let Some(end_rel) = twoway::find_bytes(&bytes[code_start..], end_bytes) {
                let abs_end = code_start + end_rel;
                if best
                    .as_ref()
                    .map(|(best_start, ..)| abs_start < *best_start)
                    .unwrap_or(true)
                {
                    best = Some((
                        abs_start,
                        code_start,
                        abs_end,
                        start_delim.as_str(),
                        end_delim.as_str(),
                    ));
                }
                // 找到当前分隔符的第一段代码后即可跳出外层循环，保留“全局最早出现”的那段。
            }
        }
    }

    if let Some((start, code_start, code_end, start_delim, end_delim)) = best {
        let prefix = &text[..start];
        let code = &text[code_start..code_end];
        let _suffix = &text[code_end + end_delim.len()..]; // 目前丢弃 suffix
        Some((prefix, start_delim, code, end_delim))
    } else {
        None
    }
}

#[async_trait]
impl ResponseProcessor for CodeExecutionResponseProcessor {
    async fn process(
        &self,
        ctx: &InvocationContext,
        mut response: ChatResponse,
    ) -> AdkResult<ChatResponse> {
        // 目前仅在无工具调用的文本响应上启用代码执行，避免与 function calling 冲突。
        if response.has_tool_calls() {
            // 当前轮未触发代码执行，清空前一轮残留的 state_delta。
            self.clear_state_delta();
            return Ok(response);
        }

        let Some(text) = response.content_text() else {
            self.clear_state_delta();
            return Ok(response);
        };

        let Some((prefix, start_delim, code, end_delim)) =
            extract_first_code_block(text, &self.code_block_delimiters)
        else {
            // 没有找到代码块，保持响应不变并清空 state_delta。
            self.clear_state_delta();
            return Ok(response);
        };

        // 为本次执行构造一个基于当前会话状态的快照。所有与代码执行相关的上下文状态
        //（如错误计数、历史执行记录等）都只在该快照上更新，再通过 state_delta 形式
        // 回写到真实的 Session.state，避免在 ResponseProcessor 中直接持有对 Session
        // 的可变引用。
        let mut state_snapshot = ctx.session_state.clone();

        // 在真正执行代码之前，根据历史错误计数和执行器的 error_retry_attempts
        // 决定是否跳过本次执行，避免陷入“坏代码无限重试”的循环。
        {
            let mut tmp_ctx = CodeExecutorContext::new(&mut state_snapshot);
            let invocation_str = ctx.invocation_id.to_string();
            let current_errors = tmp_ctx.error_count(&invocation_str);
            let max_errors = self.executor.error_retry_attempts();
            if current_errors >= max_errors {
                tracing::warn!(
                    "CodeExecutionResponseProcessor: skip code execution for invocation {} after {} consecutive errors (limit = {})",
                    invocation_str,
                    current_errors,
                    max_errors
                );
                self.clear_state_delta();
                return Ok(response);
            }
        }

        // 先读取输入文件 / 执行 ID，避免在 await 之后再访问 exec_ctx。
        let (input_files, execution_id) = {
            let mut tmp_ctx = CodeExecutorContext::new(&mut state_snapshot);
            let mut exec_id = tmp_ctx.execution_id();

            // 对于 stateful 执行器，如果尚未存在 execution_id，则以当前 Session ID
            // 作为默认的执行上下文标识，便于在多次调用之间复用执行环境。
            if exec_id.is_none() && self.executor.is_stateful() {
                let id = ctx.session_id.clone();
                tmp_ctx.set_execution_id(id.clone());
                exec_id = Some(id);
            }

            (tmp_ctx.input_files(), exec_id)
        };

        let input = CodeExecutionInput {
            code: code.to_string(),
            input_files,
            execution_id,
        };

        let exec_result = self.executor.execute_code(ctx, input).await?;

        // 在 await 之后重新创建一个基于最新 snapshot 的 CodeExecutorContext，
        // 用于更新错误计数与执行记录，并导出 state_delta（纯数据，已脱离内部指针）。
        {
            let mut exec_ctx = CodeExecutorContext::new(&mut state_snapshot);

            // 根据执行结果更新错误计数与执行记录（对齐 Python ADK 的基本语义）。
            let invocation_str = ctx.invocation_id.to_string();
            if !exec_result.stderr.is_empty() {
                exec_ctx.increment_error_count(&invocation_str);
            } else {
                exec_ctx.reset_error_count(&invocation_str);
            }
            exec_ctx.update_code_execution_result(
                &invocation_str,
                code,
                &exec_result.stdout,
                &exec_result.stderr,
            );

            // 将本轮执行产生的状态增量缓存下来，后续由 Agent 在构造 Event 时合并到
            // `EventActions.state_delta` 中。
            let delta = exec_ctx.state_delta();
            match self.state_delta.lock() {
                Ok(mut guard) => {
                    if delta.is_empty() {
                        *guard = None;
                    } else {
                        *guard = Some(delta);
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        "CodeExecutionResponseProcessor: failed to lock state_delta mutex for update: {e}"
                    );
                }
            }
        }

        // 构造结果文本（简化版 `build_code_execution_result_part` 行为）
        let mut result_text = String::new();
        if !exec_result.stderr.is_empty() {
            result_text.push_str("Code execution failed with error:\n");
            result_text.push_str(&exec_result.stderr);
            if !exec_result.stdout.trim().is_empty() {
                result_text.push_str("\n\nPartial stdout:\n");
                result_text.push_str(&exec_result.stdout);
            }
        } else if !exec_result.stdout.trim().is_empty() {
            result_text.push_str("Code execution result:\n");
            result_text.push_str(&exec_result.stdout);
        } else {
            result_text.push_str("Code execution finished with no output.");
        }

        let mut new_text = String::new();
        new_text.push_str(prefix);
        new_text.push_str(start_delim);
        new_text.push_str(code);
        new_text.push_str(end_delim);
        new_text.push_str("\n\n");
        new_text.push_str(&self.execution_result_delimiters.0);
        new_text.push_str(&result_text);
        new_text.push_str(&self.execution_result_delimiters.1);

        // 如果没有输出文件，保持与过去版本完全相同的纯文本行为；
        // 如果存在输出文件，则将文本和文件一起封装为 MultiModal 内容，方便后续插件
        // （例如将文件保存为 artifacts）进行处理。
        if exec_result.output_files.is_empty() {
            response.content = MessageContent::Text(new_text);
        } else {
            let mut parts: Vec<ContentPart> = Vec::new();
            parts.push(ContentPart::Text {
                text: new_text.clone(),
            });
            for f in &exec_result.output_files {
                // 这里假定 CodeExecutionFile.content 为 base64 编码的内容；对于非文本类
                // 文件，后续插件可以自行决定是否保存/忽略。
                parts.push(ContentPart::File {
                    source: siumai::types::MediaSource::base64(f.content.clone()),
                    media_type: f.mime_type.clone(),
                    filename: Some(f.name.clone()),
                });
            }
            response.content = MessageContent::MultiModal(parts);
        }
        Ok(response)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn event_state_delta(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        self.latest_state_delta()
    }
}

/// 基于会话档案信息（`profile:*` 键）自动拼装上下文的请求处理器。
///
/// 约定：
/// - 从 `InvocationContext.session_state` 中读取：
///   - `profile:name`
///   - `profile:goal`
///   - `profile:level`
/// - 如果至少存在一个字段，则在消息列表最前面插入一条 system 消息，简要说明：
///   - 用户称呼 / 学习目标 / 当前水平
/// - 如果这些键都不存在，则不修改消息。
///
/// 该处理器是对 Python ADK `contents` 流中“统一拼装上下文”思路的简化版本，
/// 只关注用户档案这一路信息，避免直接操作底层事件列表。
#[derive(Clone, Debug, Default)]
pub struct ProfileContextProcessor;

impl ProfileContextProcessor {
    pub fn new() -> Self {
        Self
    }
}

/// 简单的 artifacts 提示处理器：在请求前注入一条 system 消息，告诉模型：
/// - 当前应用/用户/会话可以访问哪些与 artifacts 相关的工具；
/// - 在回答“之前保存的内容 / artifacts”相关问题前，应优先调用这些工具。
///
/// 这是对 Python ADK 中 `LoadArtifactsTool._append_artifacts_to_llm_request` 行为的
/// 轻量近似版本：Rust 侧不直接访问 `ArtifactStore` 列表具体文件名，而是统一提示
/// 模型通过 `list_artifacts` / `load_text_artifact` 等工具自行获取。
#[derive(Clone, Debug, Default)]
pub struct ArtifactHintProcessor;

impl ArtifactHintProcessor {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl RequestProcessor for ArtifactHintProcessor {
    async fn process(
        &self,
        ctx: &InvocationContext,
        mut messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>> {
        if messages.is_empty() {
            return Ok(messages);
        }

        // 说明文本采用英文，便于与其它系统指令对齐；必要时宿主应用可以改用自定义版本。
        let mut text = String::new();
        text.push_str("You can access text artifacts that were previously saved for this app/user/session.\n\n");
        text.push_str("Use the following tools when needed:\n");
        text.push_str(
            "- `list_artifacts`: list all available artifact names for the current session.\n",
        );
        text.push_str(
            "- `load_text_artifact`: load the content of a specific artifact by name or URI.\n\n",
        );
        text.push_str(
            "When the user asks about artifacts or previously saved content, you should call\n",
        );
        text.push_str(
            "`list_artifacts` and/or `load_text_artifact` before answering. Do not rely solely\n",
        );
        text.push_str("on prior answers; reload artifacts when necessary.\n\n");
        text.push_str(&format!(
            "[Context: app={}, user={}, session={}]\n",
            ctx.app_name, ctx.user_id, ctx.session_id
        ));

        messages.insert(0, ChatMessage::system(text).build());
        Ok(messages)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[async_trait]
impl RequestProcessor for ProfileContextProcessor {
    async fn process(
        &self,
        ctx: &InvocationContext,
        mut messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>> {
        let name = ctx
            .session_state
            .get("profile:name")
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let goal = ctx
            .session_state
            .get("profile:goal")
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let level = ctx
            .session_state
            .get("profile:level")
            .and_then(|v| v.as_str().map(|s| s.to_string()));

        if name.is_none() && goal.is_none() && level.is_none() {
            return Ok(messages);
        }

        let mut text = String::from("以下是当前会话中关于用户的已知信息，请在回答时酌情个性化：\n");

        if let Some(n) = name {
            text.push_str(&format!("- 用户称呼：{}\n", n));
        }
        if let Some(g) = goal {
            text.push_str(&format!("- 用户长期目标：{}\n", g));
        }
        if let Some(l) = level {
            text.push_str(&format!("- 用户当前水平：{}\n", l));
        }

        text.push_str("\n在回答问题时，请结合上述背景，用对方容易理解的方式解释。");

        // 插入一条 system 消息；如果后续还有 SystemInstructionProcessor，它会把
        // agent 的静态指令插在最前面，从而形成：
        //   [agent 指令 system] -> [profile 上下文 system] -> [原始 user 消息 ...]
        messages.insert(0, ChatMessage::system(text).build());

        Ok(messages)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// 简单的 memory 预加载处理器：在每次请求前，根据用户当前输入在会话记忆中进行一次
/// 轻量检索，并将相关条目以 system 消息形式注入。
///
/// 该处理器是对 Python ADK 中 `preload_memory_tool` 行为的一个简化版本：
/// - 仅在 `InvocationContext.session_state` 中的字符串值里做子串匹配；
/// - 使用最后一条用户消息的文本作为查询；
/// - 如果没有匹配，则不修改消息列表。
#[derive(Clone, Debug, Default)]
pub struct MemoryPreloadProcessor;

impl MemoryPreloadProcessor {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl RequestProcessor for MemoryPreloadProcessor {
    async fn process(
        &self,
        ctx: &InvocationContext,
        mut messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>> {
        if messages.is_empty() {
            return Ok(messages);
        }

        // 取最后一条用户消息文本作为查询（如果不存在文本则直接返回）。
        let mut raw_query: Option<String> = None;
        for msg in messages.iter().rev() {
            if let MessageContent::Text(text) = &msg.content {
                if !text.trim().is_empty() {
                    raw_query = Some(text.clone());
                    break;
                }
            }
        }

        let raw_query = match raw_query {
            Some(q) => q,
            None => return Ok(messages),
        };
        let query_lower = raw_query.to_lowercase();

        // 优先使用外部 MemoryService（如有配置），否则回退到 session_state 的简单子串匹配。
        let mut lines = Vec::new();

        if let Some(svc) = &ctx.memory_service {
            match svc
                .search(&ctx.app_name, &ctx.user_id, &ctx.session_id, &raw_query)
                .await
            {
                Ok(entries) => {
                    for mem in entries {
                        let mut line = String::new();
                        if let Some(ts) = mem.timestamp.as_ref() {
                            line.push_str(&format!("Time: {ts}; "));
                        }
                        if let Some(author) = mem.author.as_ref() {
                            line.push_str(&format!("{}: ", author));
                        }
                        line.push_str(&mem.text);
                        lines.push(line);
                    }
                }
                Err(e) => {
                    tracing::warn!("MemoryPreloadProcessor: memory service search failed: {e:?}");
                }
            }
        } else {
            for (key, value) in ctx.session_state.iter() {
                if let Some(text) = value.as_str() {
                    if text.to_lowercase().contains(&query_lower) {
                        lines.push(format!("- [{}] {}", key, text));
                    }
                }
            }
        }

        if lines.is_empty() {
            return Ok(messages);
        }

        let mut content = String::from(
            "以下内容来自当前会话的记忆（可能来自外部 MemoryService 或 Session.state），可能有助于回答用户当前的问题：\n",
        );
        for line in lines {
            content.push_str(&line);
            content.push('\n');
        }
        content
            .push_str("\n在回答时，你可以参考这些记忆，但如与用户最新输入矛盾，请以最新输入为准。");

        messages.insert(0, ChatMessage::system(content).build());
        Ok(messages)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::invocation::InvocationContext;
    use crate::run_config::RunConfig;
    use futures::executor::block_on;

    #[test]
    fn instruction_template_replaces_memory_placeholders() {
        let mut state = serde_json::Map::new();
        state.insert("profile:name".to_string(), serde_json::json!("Alice"));
        state.insert("num".to_string(), serde_json::json!(42));

        let tpl = "Hello {{memory:profile:name}}, num={{memory:num}}, unknown={{memory:missing}}";
        let rendered = render_instruction_template(tpl, &state);

        assert!(rendered.contains("Hello Alice"));
        assert!(rendered.contains("num=42"));
        // unknown key should keep the placeholder
        assert!(rendered.contains("{{memory:missing}}"));
    }

    #[test]
    fn plan_react_final_answer_processor_keeps_only_final_answer() {
        let processor = PlanReactFinalAnswerProcessor::default();

        let text = "\
/*PLANNING*/ 先分析问题并拆解步骤。
/*REASONING*/ 根据已有信息进行推理。
/*FINAL_ANSWER*/ 这是给用户的最终答案。 ";

        let response = ChatResponse::new(MessageContent::Text(text.to_string()));

        let ctx = InvocationContext::new(
            "app".to_string(),
            "user".to_string(),
            "session".to_string(),
            uuid::Uuid::new_v4(),
            "agent".to_string(),
            RunConfig::default(),
            serde_json::Map::new(),
        );

        let processed = block_on(processor.process(&ctx, response)).unwrap();

        let out = processed.content_text().unwrap().trim();
        assert_eq!(out, "这是给用户的最终答案。");
    }

    #[test]
    fn plan_react_final_answer_processor_no_tag_noop() {
        let processor = PlanReactFinalAnswerProcessor::default();
        let text = "普通回答，没有特殊标签。";
        let response = ChatResponse::new(MessageContent::Text(text.to_string()));

        let ctx = InvocationContext::new(
            "app".to_string(),
            "user".to_string(),
            "session".to_string(),
            uuid::Uuid::new_v4(),
            "agent".to_string(),
            RunConfig::default(),
            serde_json::Map::new(),
        );

        let processed = block_on(processor.process(&ctx, response)).unwrap();
        let out = processed.content_text().unwrap();
        assert_eq!(out, text);
    }
}

/// Basic processor that injects a static system instruction at the beginning of
/// the message list.
///
/// This corresponds loosely to the "basic" processor in the Python ADK flows
/// stack, which ensures a consistent system prompt is present.
#[derive(Clone, Debug)]
pub struct SystemInstructionProcessor {
    instruction: Option<String>,
}

impl SystemInstructionProcessor {
    pub fn new(instruction: Option<String>) -> Self {
        Self { instruction }
    }
}

#[async_trait]
impl RequestProcessor for SystemInstructionProcessor {
    async fn process(
        &self,
        ctx: &InvocationContext,
        mut messages: Vec<ChatMessage>,
    ) -> AdkResult<Vec<ChatMessage>> {
        if let Some(sys) = &self.instruction {
            // 在注入系统指令前，先根据会话状态做一次简单模板替换。
            // 模板语法：
            // - `{{memory:<key>}}` 会被替换为 `ctx.session_state` 中对应键的字符串表示，
            //   例如 `{{memory:profile:name}}`。
            // - 如果键不存在，则占位符会原样保留，方便调试。
            let rendered = render_instruction_template(sys, &ctx.session_state);

            // Prepend a system message; we假定调用方传入的是「用户开头」的消息序列，
            // 因此这里直接插入到最前面。
            messages.insert(0, ChatMessage::system(rendered).build());
        }
        Ok(messages)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// 对 Agent 的系统指令做模板渲染。
///
/// 当前支持的占位符形式：
/// - `{{memory:<key>}}`：
///   - 从 `session_state[<key>]` 取值；
///   - 如果是字符串则直接使用；
///   - 否则使用 `serde_json::Value` 的序列化结果；
///   - 如果键不存在，则占位符原样保留。
fn render_instruction_template(
    template: &str,
    state: &serde_json::Map<String, serde_json::Value>,
) -> String {
    const PREFIX: &str = "{{memory:";

    let mut out = String::new();
    let mut rest = template;

    while let Some(start) = rest.find(PREFIX) {
        // 前缀之前的内容原样复制
        out.push_str(&rest[..start]);

        let after_prefix = start + PREFIX.len();
        let Some(rel_end) = rest[after_prefix..].find("}}") else {
            // 没有找到闭合的 `}}`，剩余内容整体输出并结束
            out.push_str(&rest[start..]);
            rest = "";
            break;
        };

        let end = after_prefix + rel_end;
        let key = &rest[after_prefix..end];

        if let Some(value) = state.get(key) {
            let rendered = if let Some(s) = value.as_str() {
                s.to_string()
            } else {
                value.to_string()
            };
            out.push_str(&rendered);
        } else {
            // 未找到该键，保留原始占位符
            out.push_str(&rest[start..=end + 1]);
        }

        rest = &rest[end + 2..];
    }

    out.push_str(rest);
    out
}
