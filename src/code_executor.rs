//! Rust 对 Python ADK `code_executors/` 子系统的轻量抽象。
//!
//! 目标：
//! - 先对齐核心概念：`BaseCodeExecutor` / `CodeExecutionInput` /
//!   `CodeExecutionResult`；
//! - 暂时不绑定具体执行方式（本地进程、容器、远程服务等），而是通过 trait 暴露；
//! - 后续可以在独立 crate 或宿主应用中实现具体执行器，并通过工具/插件接入 LLM 流程。

use crate::error::{AdkError, AdkResult};
use crate::invocation::InvocationContext;
use crate::memory::MemoryState;
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// 代码执行时使用的文件描述（输入或输出）。
///
/// 对齐 Python `code_execution_utils.File`：
/// - 这里只保留最常用的字段：文件名、内容、MIME 类型；
/// - `content` 使用 base64 或原始文本字符串，由调用方约定。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CodeExecutionFile {
    /// 文件名（含扩展名，例如 `data.csv`）。
    pub name: String,
    /// 文件内容（可为原始文本，或 base64 编码的二进制内容）。
    pub content: String,
    /// MIME 类型（例如 `text/plain`、`text/csv`、`image/png` 等）。
    #[serde(default)]
    pub mime_type: String,
}

/// 代码执行输入，对齐 Python `CodeExecutionInput`。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CodeExecutionInput {
    /// 待执行的代码（语言由具体执行器解释，例如 Python/Rust/bash）。
    pub code: String,
    /// 提供给代码读取的输入文件列表。
    #[serde(default)]
    pub input_files: Vec<CodeExecutionFile>,
    /// 可选的执行 ID，用于有状态执行器复用上下文（例如同一 REPL 环境）。
    #[serde(default)]
    pub execution_id: Option<String>,
}

/// 代码执行结果，对齐 Python `CodeExecutionResult`。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CodeExecutionResult {
    /// 标准输出（stdout）。
    #[serde(default)]
    pub stdout: String,
    /// 标准错误输出（stderr）。
    #[serde(default)]
    pub stderr: String,
    /// 代码执行过程中生成的输出文件列表。
    #[serde(default)]
    pub output_files: Vec<CodeExecutionFile>,
}

/// Rust 版 CodeExecutorContext，对齐 Python `CodeExecutorContext`，用于在
/// `Session.state` 中持久化与代码执行相关的上下文信息。
///
/// 约定的 key：
/// - `_code_execution_context`：用于保存执行 session_id、已处理文件名等；
/// - `_code_executor_input_files`：所有已知输入文件列表；
/// - `_code_executor_error_counts`：按 invocation_id 统计连续错误次数；
/// - `_code_execution_results`：按 invocation_id 记录历史执行记录。
///
/// 为了避免在库内部使用 `unsafe`，这里直接以带生命周期的方式持有对
/// [`MemoryState`] 的可变引用；调用方负责保证在同一时间只存在一个同源的
/// `CodeExecutorContext` 实例。
pub struct CodeExecutorContext<'a> {
    state: &'a mut MemoryState,
}

const CONTEXT_KEY: &str = "_code_execution_context";
const SESSION_ID_KEY: &str = "execution_session_id";
const PROCESSED_FILE_NAMES_KEY: &str = "processed_input_files";
const INPUT_FILE_KEY: &str = "_code_executor_input_files";
const ERROR_COUNT_KEY: &str = "_code_executor_error_counts";
const CODE_EXECUTION_RESULTS_KEY: &str = "_code_execution_results";

impl<'a> CodeExecutorContext<'a> {
    /// 从给定的会话内存状态构建一个上下文视图。
    ///
    /// - 如果 `_code_execution_context` 不存在，则会创建一个空对象；
    /// - 其它辅助 key 则按需在各方法中延迟创建。
    pub fn new(state: &'a mut MemoryState) -> Self {
        if !state.contains_key(CONTEXT_KEY) {
            state.insert(CONTEXT_KEY.to_string(), serde_json::json!({}));
        }
        CodeExecutorContext { state }
    }

    /// 内部辅助：获得对 `_code_execution_context` 对象的可变引用。
    fn context_mut(&mut self) -> &mut serde_json::Map<String, serde_json::Value> {
        // 如果 key 不存在或不是对象，则重置为一个空对象，避免因类型错误导致 panic。
        if !self.state.contains_key(CONTEXT_KEY) {
            self.state
                .insert(CONTEXT_KEY.to_string(), serde_json::json!({}));
        } else if !self
            .state
            .get(CONTEXT_KEY)
            .map(|v| v.is_object())
            .unwrap_or(false)
        {
            tracing::warn!(
                "CodeExecutorContext: reset `{}` to an empty object because the existing value was not an object",
                CONTEXT_KEY
            );
            self.state
                .insert(CONTEXT_KEY.to_string(), serde_json::json!({}));
        }

        self.state
            .get_mut(CONTEXT_KEY)
            .and_then(|v| v.as_object_mut())
            .expect("CodeExecutorContext: _code_execution_context must be an object")
    }

    /// 内部辅助：获得对底层 MemoryState 的可变引用。
    fn state_mut(&mut self) -> &mut MemoryState {
        self.state
    }

    /// 返回应应用到 Session.state 的增量。
    ///
    /// 设计说明（尽量对齐 Python `CodeExecutorContext.get_state_delta` 语义）：
    /// - Python 版本会直接在 `session_state` 上原地修改部分字段
    ///  （例如 `_code_executor_input_files`、`_code_executor_error_counts`、
    ///   `_code_execution_results`），并仅返回 `_code_execution_context` 的浅拷贝；
    /// - 在 Rust 版中，很多场景下我们只持有会话状态的「快照」（例如
    ///   [`crate::invocation::InvocationContext::session_state`]），无法就地修改真实
    ///   `Session.state`，因此需要通过「state_delta」的方式把所有相关键补写回去；
    /// - 为了方便在这两种场景中复用，本方法会：
    ///   - 总是返回 `_code_execution_context` 的浅拷贝；
    ///   - 如存在 `_code_executor_input_files` / `_code_executor_error_counts` /
    ///     `_code_execution_results` 这几个顶层键，也一并拷贝到增量中。
    ///
    /// 换句话说：你可以安全地将 `state_delta()` 结果应用到真实的 `Session.state`，
    /// 就像 Python 版本在一次调用结束后把 CodeExecutorContext 相关字段持久化一样。
    pub fn state_delta(&self) -> MemoryState {
        let mut delta = MemoryState::new();
        if let Some(ctx) = self.state.get(CONTEXT_KEY).and_then(|v| v.as_object()) {
            delta.insert(
                CONTEXT_KEY.to_string(),
                serde_json::Value::Object(ctx.clone()),
            );
        }

        // 如果存在输入文件 / 错误计数 / 执行结果，也一并加入增量，便于在持久化时
        // 一次性写回 Session.state。
        if let Some(files) = self.state.get(INPUT_FILE_KEY) {
            delta.insert(INPUT_FILE_KEY.to_string(), files.clone());
        }
        if let Some(errors) = self.state.get(ERROR_COUNT_KEY) {
            delta.insert(ERROR_COUNT_KEY.to_string(), errors.clone());
        }
        if let Some(results) = self.state.get(CODE_EXECUTION_RESULTS_KEY) {
            delta.insert(CODE_EXECUTION_RESULTS_KEY.to_string(), results.clone());
        }

        delta
    }

    /// 获取执行会话 ID（用于 stateful 执行器）。
    pub fn execution_id(&self) -> Option<String> {
        self.state
            .get(CONTEXT_KEY)
            .and_then(|v| v.as_object())
            .and_then(|ctx| ctx.get(SESSION_ID_KEY))
            .and_then(|v| v.as_str().map(|s| s.to_string()))
    }

    /// 设置执行会话 ID。
    pub fn set_execution_id(&mut self, session_id: String) {
        let ctx = self.context_mut();
        ctx.insert(
            SESSION_ID_KEY.to_string(),
            serde_json::Value::String(session_id),
        );
    }

    /// 获取所有已处理过的输入文件名列表。
    pub fn processed_file_names(&self) -> Vec<String> {
        let maybe = self
            .state
            .get(CONTEXT_KEY)
            .and_then(|v| v.as_object())
            .and_then(|ctx| ctx.get(PROCESSED_FILE_NAMES_KEY));
        match maybe {
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// 追加已处理输入文件名。
    pub fn add_processed_file_names(&mut self, names: &[String]) {
        let ctx = self.context_mut();
        let entry = ctx
            .entry(PROCESSED_FILE_NAMES_KEY.to_string())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));

        if !entry.is_array() {
            tracing::warn!(
                "CodeExecutorContext: reset `{}` to an empty array because the existing value was not an array",
                PROCESSED_FILE_NAMES_KEY
            );
            *entry = serde_json::Value::Array(Vec::new());
        }

        let arr = entry
            .as_array_mut()
            .expect("processed_input_files must be array");
        for name in names {
            arr.push(serde_json::Value::String(name.clone()));
        }
    }

    /// 读取所有输入文件（来自 `_code_executor_input_files`）。
    pub fn input_files(&self) -> Vec<CodeExecutionFile> {
        match self.state.get(INPUT_FILE_KEY) {
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| serde_json::from_value::<CodeExecutionFile>(v.clone()).ok())
                .collect(),
            _ => Vec::new(),
        }
    }

    /// 追加输入文件到上下文。
    pub fn add_input_files(&mut self, files: &[CodeExecutionFile]) {
        let state = self.state_mut();
        let entry = state
            .entry(INPUT_FILE_KEY.to_string())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));

        if !entry.is_array() {
            tracing::warn!(
                "CodeExecutorContext: reset `{}` to an empty array because the existing value was not an array",
                INPUT_FILE_KEY
            );
            *entry = serde_json::Value::Array(Vec::new());
        }

        let arr = entry
            .as_array_mut()
            .expect("_code_executor_input_files must be array");
        for f in files {
            let v = serde_json::to_value(f).expect("CodeExecutionFile must be serializable");
            arr.push(v);
        }
    }

    /// 清除所有输入文件和已处理文件名。
    pub fn clear_input_files(&mut self) {
        let state = self.state_mut();
        state.insert(
            INPUT_FILE_KEY.to_string(),
            serde_json::Value::Array(Vec::new()),
        );
        let ctx = self.context_mut();
        ctx.insert(
            PROCESSED_FILE_NAMES_KEY.to_string(),
            serde_json::Value::Array(Vec::new()),
        );
    }

    /// 获取指定 invocation 的错误次数。
    pub fn error_count(&self, invocation_id: &str) -> u32 {
        match self.state.get(ERROR_COUNT_KEY) {
            Some(serde_json::Value::Object(map)) => {
                map.get(invocation_id).and_then(|v| v.as_u64()).unwrap_or(0) as u32
            }
            _ => 0,
        }
    }

    /// 将指定 invocation 的错误次数加一。
    pub fn increment_error_count(&mut self, invocation_id: &str) {
        let state = self.state_mut();
        let entry = state
            .entry(ERROR_COUNT_KEY.to_string())
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if !entry.is_object() {
            tracing::warn!(
                "CodeExecutorContext: reset `{}` to an empty object because the existing value was not an object",
                ERROR_COUNT_KEY
            );
            *entry = serde_json::Value::Object(serde_json::Map::new());
        }

        let map = entry
            .as_object_mut()
            .expect("_code_executor_error_counts must be object");
        let current = map.get(invocation_id).and_then(|v| v.as_u64()).unwrap_or(0);
        map.insert(
            invocation_id.to_string(),
            serde_json::Value::Number((current + 1).into()),
        );
    }

    /// 重置指定 invocation 的错误次数。
    pub fn reset_error_count(&mut self, invocation_id: &str) {
        let state = self.state_mut();
        match state.get_mut(ERROR_COUNT_KEY) {
            Some(serde_json::Value::Object(map)) => {
                map.remove(invocation_id);
            }
            Some(other) => {
                // 如果类型不匹配，则重置为一个新的空对象，避免后续操作 panic。
                tracing::warn!(
                    "CodeExecutorContext: reset `{}` to an empty object because the existing value was not an object",
                    ERROR_COUNT_KEY
                );
                *other = serde_json::Value::Object(serde_json::Map::new());
            }
            None => {
                // 没有错误计数字段时无须处理。
            }
        }
    }

    /// 记录一次代码执行结果到 `_code_execution_results` 下。
    pub fn update_code_execution_result(
        &mut self,
        invocation_id: &str,
        code: &str,
        result_stdout: &str,
        result_stderr: &str,
    ) {
        use std::time::{SystemTime, UNIX_EPOCH};

        let state = self.state_mut();
        let entry = state
            .entry(CODE_EXECUTION_RESULTS_KEY.to_string())
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));

        if !entry.is_object() {
            tracing::warn!(
                "CodeExecutorContext: reset `{}` to an empty object because the existing value was not an object",
                CODE_EXECUTION_RESULTS_KEY
            );
            *entry = serde_json::Value::Object(serde_json::Map::new());
        }

        let map = entry
            .as_object_mut()
            .expect("_code_execution_results must be object");

        let list = map
            .entry(invocation_id.to_string())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));

        if !list.is_array() {
            tracing::warn!(
                "CodeExecutorContext: reset result list for invocation `{}` to an empty array because the existing value was not an array",
                invocation_id
            );
            *list = serde_json::Value::Array(Vec::new());
        }

        let arr = list.as_array_mut().expect("results list must be array");
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        arr.push(serde_json::json!({
            "code": code,
            "result_stdout": result_stdout,
            "result_stderr": result_stderr,
            "timestamp": timestamp,
        }));
    }
}

/// 抽象代码执行器，对齐 Python `BaseCodeExecutor.execute_code(...)`。
///
/// 该 trait 不关心具体运行环境（本机进程、容器、远程服务等），仅定义接口：
/// - 根据 `InvocationContext` 和 `CodeExecutionInput` 执行代码；
/// - 返回 `CodeExecutionResult` 或 `AdkError`。
#[async_trait]
pub trait CodeExecutor: Send + Sync {
    /// Whether this executor should try to optimize inline data files
    /// (e.g. CSV) by extracting them from the request and passing as
    /// separate input files.
    ///
    /// 对齐 Python `BaseCodeExecutor.optimize_data_file` 字段。
    fn optimize_data_file(&self) -> bool {
        false
    }

    /// Whether this executor maintains state across executions.
    ///
    /// 对齐 Python `BaseCodeExecutor.stateful` 字段。
    fn is_stateful(&self) -> bool {
        false
    }

    /// Maximum number of consecutive error retries before giving up.
    ///
    /// 对齐 Python `BaseCodeExecutor.error_retry_attempts` 字段。
    fn error_retry_attempts(&self) -> u32 {
        2
    }

    /// Delimiters used to detect code blocks in model output.
    ///
    /// Corresponds to `BaseCodeExecutor.code_block_delimiters`.
    fn code_block_delimiters(&self) -> Vec<(String, String)> {
        vec![
            // 理想格式：代码块起始单独一行
            ("```tool_code\n".to_string(), "\n```".to_string()),
            ("```python\n".to_string(), "\n```".to_string()),
            // 兼容更多实际输出：起始分隔符后直接跟内容（没有换行），
            // 只要后面最终出现 ``` 结束即可。
            ("```tool_code".to_string(), "```".to_string()),
            ("```python".to_string(), "```".to_string()),
        ]
    }

    /// Delimiters used to format code execution results.
    ///
    /// Corresponds to `BaseCodeExecutor.execution_result_delimiters`.
    fn execution_result_delimiters(&self) -> (String, String) {
        ("```tool_output\n".to_string(), "\n```".to_string())
    }

    async fn execute_code(
        &self,
        ctx: &InvocationContext,
        input: CodeExecutionInput,
    ) -> AdkResult<CodeExecutionResult>;
}

/// 一个简单的本地命令执行器，类似于 Python ADK 中的
/// `unsafe_local_code_executor.py`。
///
/// 注意：
/// - 该执行器会直接在宿主机上启动外部进程，安全性取决于宿主如何限制输入；
/// - 出于安全考虑，它只在启用 `runtime-tokio` feature 时可用；
/// - 当前实现仅通过标准输入传入 `CodeExecutionInput.code`，忽略 `input_files` /
///   `execution_id` 等高级特性（后续可按需扩展）。
#[cfg(feature = "runtime-tokio")]
#[derive(Debug, Clone)]
pub struct LocalCommandCodeExecutor {
    /// 要执行的程序名，例如 `"python3"`、`"bash"`。
    pub program: String,
    /// 启动程序时附加的固定参数（例如 `["-u"]`）。
    pub args: Vec<String>,
}

#[cfg(feature = "runtime-tokio")]
impl LocalCommandCodeExecutor {
    pub fn new(program: impl Into<String>, args: impl Into<Vec<String>>) -> Arc<Self> {
        Arc::new(Self {
            program: program.into(),
            args: args.into(),
        })
    }
}

#[cfg(feature = "runtime-tokio")]
#[async_trait]
impl CodeExecutor for LocalCommandCodeExecutor {
    fn optimize_data_file(&self) -> bool {
        false
    }

    fn is_stateful(&self) -> bool {
        false
    }

    async fn execute_code(
        &self,
        _ctx: &InvocationContext,
        input: CodeExecutionInput,
    ) -> AdkResult<CodeExecutionResult> {
        use std::process::Stdio;
        use tokio::io::AsyncWriteExt;
        use tokio::process::Command;

        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            AdkError::Storage(format!(
                "failed to spawn local code executor `{}`: {e}",
                self.program
            ))
        })?;

        // 将代码写入子进程 stdin
        if let Some(stdin) = child.stdin.as_mut() {
            stdin
                .write_all(input.code.as_bytes())
                .await
                .map_err(|e| AdkError::Storage(format!("failed to write code to stdin: {e}")))?;
        }

        let output = child
            .wait_with_output()
            .await
            .map_err(|e| AdkError::Storage(format!("failed to wait for child process: {e}")))?;

        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();

        Ok(CodeExecutionResult {
            stdout,
            stderr,
            output_files: Vec::new(),
        })
    }
}
