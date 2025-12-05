use crate::error::{AdkError, AdkResult};
use crate::memory::{Memory, MemoryEntry};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::json;
use siumai::types::Tool as SiumaiTool;
use std::sync::Arc;

/// 工具调用上下文
///
/// 当前阶段暴露 app / user / session 以及 agent 名称和会话状态快照，
/// 方便工具访问必要的上下文信息（例如 artifact 存储、memory 等）。
#[derive(Clone)]
pub struct ToolContext<'a> {
    /// Application name (from InvocationContext)
    pub app_name: &'a str,
    /// User id for the current invocation
    pub user_id: &'a str,
    /// Session id for the current invocation
    pub session_id: &'a str,
    pub agent_name: &'a str,
    /// 会话状态快照（只读），方便工具读取 memory
    pub session_state: &'a serde_json::Map<String, serde_json::Value>,
    /// Optional external memory service, if configured on the runner/app.
    pub memory_service: Option<std::sync::Arc<dyn crate::memory::MemoryService>>,
}

impl<'a> ToolContext<'a> {
    /// Read a typed value from the session memory snapshot by key.
    ///
    /// - Returns `Ok(Some(value))` if the key exists and deserializes;
    /// - Returns `Ok(None)` if the key does not exist;
    /// - Returns `Err` if deserialization fails.
    pub fn memory_get<T>(&self, key: &str) -> AdkResult<Option<T>>
    where
        T: DeserializeOwned,
    {
        Memory::get(self.session_state, key)
    }

    /// Convenience helper: search external memory service (if configured) using
    /// the given query text.
    ///
    /// 行为与 Python ADK `ToolContext.search_memory` 类似：
    /// - 如果未配置外部 MemoryService，则返回 `AdkError::Config`；
    /// - 否则调用底层 `MemoryService::search`，以当前 app/user/session 为作用域。
    pub async fn search_memory(&self, query: &str) -> AdkResult<Vec<MemoryEntry>> {
        let svc = self.memory_service.as_ref().ok_or_else(|| {
            AdkError::Config("Memory service is not available for this tool".to_string())
        })?;

        svc.search(self.app_name, self.user_id, self.session_id, query)
            .await
    }
}

/// ADK 内部的工具抽象
///
/// - 提供元数据（名称、描述、参数模式）
/// - 提供到 siumai Tool 的转换（用于 function calling）
/// - 提供实际执行逻辑
#[async_trait]
pub trait Tool: Send + Sync {
    /// 工具名称（供模型调用）
    fn name(&self) -> &str;

    /// 工具用途描述
    fn description(&self) -> &str;

    /// JSON Schema 格式的参数定义
    fn parameters_schema(&self) -> serde_json::Value;

    /// 转换为 siumai 的 Tool 定义（function 类型）
    fn as_siumai_tool(&self) -> SiumaiTool {
        SiumaiTool::function(
            self.name().to_string(),
            self.description().to_string(),
            self.parameters_schema(),
        )
    }

    /// Whether this tool represents a long-running operation.
    ///
    /// 对齐 Python ADK 中 `LongRunningFunctionTool.is_long_running` 概念：
    /// - 默认返回 `false`；
    /// - 对于长耗时操作（例如需要异步回调、后台任务）的工具，可以在实现中返回 `true`，
    ///   方便上层在流式 / live 模式中做差异化处理。
    ///
    /// 当前版本核心框架尚未对该标志做特殊调度，仅作为元数据暴露给宿主应用或未来扩展。
    fn is_long_running(&self) -> bool {
        false
    }

    /// 实际执行逻辑
    ///
    /// - `args` 为由模型生成的 JSON 参数
    /// - 建议在内部做参数反序列化和校验
    async fn invoke(
        &self,
        ctx: &ToolContext<'_>,
        args: serde_json::Value,
    ) -> AdkResult<serde_json::Value>;
}

/// 通过 Rust 函数快速构建工具的封装
///
/// 设计约定（当前版本）：
/// - 为了简化泛型，这里直接以 `serde_json::Value` 作为入参，用户在回调内自行反序列化；
/// - 回调仅接收参数 JSON，不接收 [`ToolContext`]，因此**无法**直接访问
///   `app_name` / `user_id` / `session_id` / `agent_name` / `session_state` 等上下文；
/// - 如果你的工具需要访问这些上下文信息，推荐：手写一个 `impl Tool`，或者使用
///   专门支持 `ToolContext` 的宏（未来版本将提供）。
pub struct FunctionTool<F>
where
    F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
{
    name: String,
    description: String,
    schema: serde_json::Value,
    func: F,
    is_long_running: bool,
}

/// 工具函数统一返回的 Future 类型
type Fut = std::pin::Pin<
    Box<
        dyn std::future::Future<
                Output = Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>>,
            > + Send,
    >,
>;

impl<F> FunctionTool<F>
where
    F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
{
    /// 构建一个基于函数的工具
    ///
    /// - `schema` 建议使用 `schemars` 生成，这里不强依赖该库，只要求传入 JSON Schema。
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        schema: serde_json::Value,
        func: F,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            schema,
            func,
            is_long_running: false,
        }
    }

    /// Construct a function tool flagged as "long-running".
    ///
    /// 该方法对应 Python ADK 中 `LongRunningFunctionTool` 的语义：
    /// - `is_long_running = true`；
    /// - 在工具描述中追加一段提示，提醒模型这是长耗时操作，避免重复调用。
    pub fn new_long_running(
        name: impl Into<String>,
        description: impl Into<String>,
        schema: serde_json::Value,
        func: F,
    ) -> Self {
        let name_str = name.into();
        let mut desc = description.into();
        let note = "\n\nNOTE: This is a long-running operation. Do not call this tool again if it has already returned some intermediate or pending status.";
        if desc.is_empty() {
            desc = note.trim_start().to_string();
        } else {
            desc.push_str(note);
        }

        Self {
            name: name_str,
            description: desc,
            schema,
            func,
            is_long_running: true,
        }
    }
}

#[async_trait]
impl<F> Tool for FunctionTool<F>
where
    F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> serde_json::Value {
        self.schema.clone()
    }

    fn is_long_running(&self) -> bool {
        self.is_long_running
    }

    async fn invoke(
        &self,
        _ctx: &ToolContext<'_>,
        args: serde_json::Value,
    ) -> AdkResult<serde_json::Value> {
        let fut = (self.func)(args);
        let result = fut.await.map_err(|e| AdkError::Tool {
            tool_name: self.name.clone(),
            source: e,
        })?;
        Ok(result)
    }
}

/// `transfer_to_agent` 工具的参数
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct TransferToAgentArgs {
    /// 目标 Agent 名称
    pub agent: String,
    /// 可选的下一轮输入提示
    #[serde(default)]
    pub input: Option<String>,
}

/// 内置工具：用于指示将控制权转移给另一个 Agent。
///
/// 该工具本身不执行业务逻辑，只是返回结构化结果，方便插件或 Runner 读取。
pub fn transfer_to_agent_tool() -> Arc<dyn Tool> {
    // 生成 JSON Schema
    let schema = schemars::schema_for!(TransferToAgentArgs);
    let schema_value =
        serde_json::to_value(&schema.schema).expect("failed to serialize JSON schema");

    // 工具实现：反序列化参数，然后原样返回
    let func = |value: serde_json::Value| {
        Box::pin(async move {
            let args: TransferToAgentArgs = serde_json::from_value(value)?;
            Ok(json!({
                "agent": args.agent,
                "input": args.input,
            }))
        }) as Fut
    };

    Arc::new(FunctionTool::new(
        "transfer_to_agent",
        "Transfer control to another agent in the agent tree.",
        schema_value,
        func,
    ))
}

/// Build a `set_model_response` tool for structured final answers.
///
/// 设计目的（对齐 Python ADK `SetModelResponseTool` + `_OutputSchemaRequestProcessor`）：  
/// - 当同时使用“工具 + 结构化输出”时，模型可以通过调用此工具来提交最终的结构化结果；  
/// - 工具的参数模式由类型 `T` 的 JSON Schema 决定；  
/// - 工具本身只是对参数做一次反序列化校验，然后原样返回为 JSON。
///
/// 典型用法：
/// ```rust
/// #[derive(serde::Deserialize, schemars::JsonSchema)]
/// struct MyOutputSchema { /* ... */ }
///
/// let tool = set_model_response_tool::<MyOutputSchema>();
/// let agent = LlmAgent::builder("structured-agent")
///     .tool(tool)
///     .build();
/// ```
pub fn set_model_response_tool<T>() -> Arc<dyn Tool>
where
    T: serde::de::DeserializeOwned + serde::Serialize + JsonSchema + Send + Sync + 'static,
{
    // 生成 JSON Schema 作为工具参数定义
    let schema = schemars::schema_for!(T);
    let schema_value =
        serde_json::to_value(&schema.schema).expect("failed to serialize JSON schema");

    let func = |value: serde_json::Value| {
        Box::pin(async move {
            // 先按类型 T 反序列化，确保结构正确
            let payload: T = serde_json::from_value(value)?;
            // 再序列化回 JSON，这一步主要保证 payload 满足 T 的约束
            let json = serde_json::to_value(payload)?;
            Ok(json)
        }) as Fut
    };

    Arc::new(FunctionTool::new(
        "set_model_response",
        "Set your final structured response using the required output schema.",
        schema_value,
        func,
    ))
}
