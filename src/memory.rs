//! Simple helpers for working with session "memory" (state map).
//!
//! This module does **not** introduce a full memory subsystem yet. It only
//! provides small utilities around the `Session.state` map so that callers
//! can read and write typed values more ergonomically.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::agent::{Agent, LlmAgent};
use crate::error::{AdkError, AdkResult};
use crate::session::Session;
use crate::tool::{Tool, ToolContext};
use uuid::Uuid;

/// Convenience alias for the JSON map used as session memory.
pub type MemoryState = serde_json::Map<String, serde_json::Value>;

/// A single memory entry used by external [`MemoryService`] implementations.
///
/// 这是对 Python ADK 中 `MemoryEntry` 概念的简化版本，主要关注文本内容以及少量元数据。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    /// Optional unique identifier for this memory entry.
    #[serde(default)]
    pub id: Option<String>,
    /// Main textual content of the memory.
    pub text: String,
    /// Optional author of the memory (e.g. "user" / "assistant" / custom).
    #[serde(default)]
    pub author: Option<String>,
    /// Optional timestamp (ISO 8601 string or any host-defined format).
    #[serde(default)]
    pub timestamp: Option<String>,
    /// Optional metadata associated with the entry.
    #[serde(default)]
    pub metadata: serde_json::Map<String, JsonValue>,
}

/// Abstraction for external / long-term memory backends.
///
/// 类似于 Python ADK 中的 `BaseMemoryService`，用于封装向量检索、外部记忆库等实现。
/// 当前仅定义了最常用的 `search` 能力，具体的写入/更新 API 交给各自实现提供。
#[async_trait]
pub trait MemoryService: Send + Sync {
    /// Search for memory entries relevant to the given query.
    ///
    /// The host is free to define how the search is performed (vector search,
    /// keyword search, hybrid, etc.). The returned entries are used by tools
    /// such as `load_memory` and request processors like `MemoryPreloadProcessor`.
    async fn search(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        query: &str,
    ) -> AdkResult<Vec<MemoryEntry>>;
}

/// In-memory implementation of [`MemoryService`].
///
/// 适用场景：本地开发、测试或 demo，用于模拟外部记忆检索行为而不依赖真实服务。
#[derive(Default)]
pub struct InMemoryMemoryService {
    inner: Mutex<HashMap<(String, String, String), Vec<MemoryEntry>>>,
}

impl InMemoryMemoryService {
    /// Create a new empty in-memory memory service.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a memory entry for the given `(app_name, user_id, session_id)` tuple.
    ///
    /// - 如果 entry 没有 id，则自动生成一个随机 UUID。
    pub fn add_entry(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        mut entry: MemoryEntry,
    ) {
        if entry.id.is_none() {
            entry.id = Some(Uuid::new_v4().to_string());
        }
        let key = (
            app_name.to_string(),
            user_id.to_string(),
            session_id.to_string(),
        );
        let mut guard = self.inner.lock().expect(
            "InMemoryMemoryService: mutex poisoned when adding entry; this is a programming error",
        );
        guard.entry(key).or_default().push(entry);
    }
}

#[async_trait]
impl MemoryService for InMemoryMemoryService {
    async fn search(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        query: &str,
    ) -> AdkResult<Vec<MemoryEntry>> {
        let key = (
            app_name.to_string(),
            user_id.to_string(),
            session_id.to_string(),
        );
        let guard = self.inner.lock().map_err(|e| {
            AdkError::Concurrency(format!(
                "InMemoryMemoryService: mutex poisoned when reading entries: {e}"
            ))
        })?;
        let entries = match guard.get(&key) {
            Some(v) => v.clone(),
            None => return Ok(Vec::new()),
        };

        if query.trim().is_empty() {
            return Ok(entries);
        }

        let q = query.to_lowercase();
        let filtered = entries
            .into_iter()
            .filter(|e| {
                e.text.to_lowercase().contains(&q)
                    || e.metadata
                        .values()
                        .any(|v| v.to_string().to_lowercase().contains(&q))
            })
            .collect();

        Ok(filtered)
    }
}

/// Lightweight helper for reading and writing values in `MemoryState`.
pub struct Memory;

impl Memory {
    /// Read a typed value from memory by key.
    ///
    /// - Returns `Ok(Some(value))` if the key exists and deserializes.
    /// - Returns `Ok(None)` if the key does not exist.
    /// - Returns `Err` if deserialization fails.
    pub fn get<T>(state: &MemoryState, key: &str) -> AdkResult<Option<T>>
    where
        T: DeserializeOwned,
    {
        match state.get(key) {
            Some(v) => {
                let value = serde_json::from_value(v.clone()).map_err(|e| {
                    AdkError::Serialization(format!(
                        "Failed to deserialize memory key `{key}`: {e}"
                    ))
                })?;
                Ok(Some(value))
            }
            None => Ok(None),
        }
    }

    /// Get raw JSON value from memory without deserialization.
    pub fn get_raw<'a>(state: &'a MemoryState, key: &str) -> Option<&'a serde_json::Value> {
        state.get(key)
    }

    /// Write a typed value into memory.
    ///
    /// This overwrites any existing value under the same key.
    pub fn set<T>(state: &mut MemoryState, key: impl Into<String>, value: &T) -> AdkResult<()>
    where
        T: Serialize,
    {
        let key_str = key.into();
        let v = serde_json::to_value(value).map_err(|e| {
            AdkError::Serialization(format!(
                "Failed to serialize value for memory key `{}`: {e}",
                key_str
            ))
        })?;
        state.insert(key_str, v);
        Ok(())
    }

    /// Remove a value from memory and return its raw JSON representation.
    pub fn remove(state: &mut MemoryState, key: &str) -> Option<serde_json::Value> {
        state.remove(key)
    }

    /// Apply a state delta (shallow merge) to the memory state.
    ///
    /// This matches the behavior used by `Runner` when applying
    /// `EventActions.state_delta`.
    pub fn apply_delta(state: &mut MemoryState, delta: &MemoryState) {
        for (k, v) in delta {
            state.insert(k.clone(), v.clone());
        }
    }
}

/// Arguments for the built-in `load_memory` tool.
///
/// 轻量版“记忆检索”工具：在当前会话的 `Session.state` 中按字符串执行简单搜索，返回
/// 所有 value 中包含查询子串的条目（仅匹配字符串类型的值）。
#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadMemoryArgs {
    /// Query text used to search within string values in session memory.
    pub query: String,
}

/// Built-in tool: search within session memory for values containing the query
/// string and return matching entries.
///
/// 返回 JSON 形如：
/// ```json
/// {
///   "query": "rust",
///   "matches": [
///     { "key": "profile:goal", "value": "想读懂 Rust 开源项目" },
///     { "key": "notes:rust", "value": "所有权/借用是 Rust 的核心概念" }
///   ]
/// }
/// ```
pub struct LoadMemoryTool;

#[async_trait]
impl Tool for LoadMemoryTool {
    fn name(&self) -> &str {
        "load_memory"
    }

    fn description(&self) -> &str {
        "Search session memory for entries whose string value contains the given query."
    }

    fn parameters_schema(&self) -> JsonValue {
        let schema = schemars::schema_for!(LoadMemoryArgs);
        serde_json::to_value(&schema.schema)
            .expect("failed to serialize JSON schema for LoadMemoryArgs")
    }

    async fn invoke(&self, ctx: &ToolContext<'_>, args: JsonValue) -> AdkResult<JsonValue> {
        let parsed: LoadMemoryArgs = serde_json::from_value(args)
            .map_err(|e| AdkError::Config(format!("Invalid load_memory args: {e}")))?;

        // 优先使用外部 MemoryService（如有配置），否则回退到 Session.state 的简单检索。
        let matches = if let Some(svc) = &ctx.memory_service {
            let entries = svc
                .search(ctx.app_name, ctx.user_id, ctx.session_id, &parsed.query)
                .await?;

            entries
                .into_iter()
                .map(|e| {
                    json!({
                        "id": e.id,
                        "text": e.text,
                        "author": e.author,
                        "timestamp": e.timestamp,
                        "metadata": e.metadata,
                    })
                })
                .collect::<Vec<JsonValue>>()
        } else {
            let query = parsed.query.to_lowercase();
            let mut matches = Vec::new();

            // 简单子串匹配：仅在字符串类型的 value 中查找 query。
            for (key, value) in ctx.session_state.iter() {
                if let Some(text) = value.as_str() {
                    if text.to_lowercase().contains(&query) {
                        matches.push(json!({
                            "key": key,
                            "value": text,
                        }));
                    }
                }
            }

            matches
        };

        Ok(json!({
            "query": parsed.query,
            "matches": matches,
        }))
    }
}

/// Helper constructor for the `load_memory` tool.
pub fn load_memory() -> std::sync::Arc<dyn Tool> {
    std::sync::Arc::new(LoadMemoryTool)
}

/// Arguments for the built-in `set_memory` tool.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SetMemoryArgs {
    /// Memory key (application-defined namespace is recommended, e.g. "profile:name").
    pub key: String,
    /// String value to store under the given key.
    pub value: String,
}

/// Built-in tool: set a string value in session memory.
///
/// This tool does not modify memory directly; instead it returns a structured
/// payload `{ "key": ..., "value": ... }`. A dedicated plugin can then read
/// this payload and write into `event.actions.state_delta`, which the runner
/// applies to `Session.state`.
crate::adk_tool! {
    pub fn set_memory(args: SetMemoryArgs) "Set a string value in session memory under the given key." {
        Ok(json!({
            "key": args.key,
            "value": args.value,
        }))
    }
}

/// Arguments for the built-in `exit_loop` tool (no fields).
///
/// This type is currently only kept for API completeness; the actual tool
/// implementation uses a hand-written JSON schema to satisfy providers like
/// OpenAI that require an explicit object schema even for empty-arg tools.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExitLoopArgs {}

/// Built-in tool: request to exit the current invocation early.
///
/// The tool itself only returns a marker payload; the `ControlToolPlugin`
/// interprets this and sets `EventActions.exit_run = true`.
pub struct ExitLoopTool;

#[async_trait]
impl Tool for ExitLoopTool {
    fn name(&self) -> &str {
        "exit_loop"
    }

    fn description(&self) -> &str {
        "Exit the current workflow or loop when you are instructed to do so."
    }

    fn parameters_schema(&self) -> JsonValue {
        // Explicit minimal schema for a no-argument function:
        // `{ "type": "object", "properties": {} }`
        json!({
            "type": "object",
            "properties": {},
        })
    }

    async fn invoke(&self, _ctx: &ToolContext<'_>, _args: JsonValue) -> AdkResult<JsonValue> {
        Ok(json!({ "exit": true }))
    }
}

/// Helper constructor for the `exit_loop` tool.
pub fn exit_loop() -> std::sync::Arc<dyn Tool> {
    std::sync::Arc::new(ExitLoopTool)
}

/// Arguments for the built-in `escalate` tool (no fields).
///
/// 该工具用于请求外层 Loop/Flow 控制器“结束当前循环并将控制权上移”。与
/// `exit_loop` 不同的是，`exit_loop` 更强调“结束本次 Runner 调用”，而
/// `escalate` 则更适合作为 LoopAgent/上层 orchestrator 的退出信号。
#[derive(Debug, Deserialize, JsonSchema)]
pub struct EscalateArgs {}

/// Built-in tool: request to escalate from the current loop/agent.
///
/// 工具本身只返回 `{ "escalate": true }`，由 `ControlToolPlugin` 解析并设置
/// `EventActions.escalate = true`（以及可选的 `exit_run = true`）。
pub struct EscalateTool;

#[async_trait]
impl Tool for EscalateTool {
    fn name(&self) -> &str {
        "escalate"
    }

    fn description(&self) -> &str {
        "Request to stop the current loop and let the parent workflow decide what to do next."
    }

    fn parameters_schema(&self) -> JsonValue {
        json!({
            "type": "object",
            "properties": {},
        })
    }

    async fn invoke(&self, _ctx: &ToolContext<'_>, _args: JsonValue) -> AdkResult<JsonValue> {
        Ok(json!({ "escalate": true }))
    }
}

/// Helper constructor for the `escalate` tool.
pub fn escalate() -> std::sync::Arc<dyn Tool> {
    std::sync::Arc::new(EscalateTool)
}

/// Arguments for the built-in `get_memory` tool.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetMemoryArgs {
    /// Memory key to read.
    pub key: String,
}

/// Built-in tool: get a value from session memory.
///
/// The tool returns a JSON payload:
/// `{ "key": "...", "value": <json or null> }`.
pub struct GetMemoryTool;

#[async_trait]
impl Tool for GetMemoryTool {
    fn name(&self) -> &str {
        "get_memory"
    }

    fn description(&self) -> &str {
        "Get a value from session memory by key."
    }

    fn parameters_schema(&self) -> JsonValue {
        let schema = schemars::schema_for!(GetMemoryArgs);
        serde_json::to_value(&schema.schema)
            .expect("failed to serialize JSON schema for GetMemoryArgs")
    }

    async fn invoke(&self, ctx: &ToolContext<'_>, args: JsonValue) -> AdkResult<JsonValue> {
        let parsed: GetMemoryArgs = serde_json::from_value(args)
            .map_err(|e| AdkError::Config(format!("Invalid get_memory args: {e}")))?;

        let value = ctx.session_state.get(&parsed.key).cloned();

        Ok(json!({
            "key": parsed.key,
            "value": value.unwrap_or(JsonValue::Null),
        }))
    }
}

/// Helper constructor for the `get_memory` tool.
pub fn get_memory() -> std::sync::Arc<dyn Tool> {
    std::sync::Arc::new(GetMemoryTool)
}

/// High-level profile helper: arguments for `set_profile`.
///
/// This tool is a convenience wrapper around `Session.state` keys like
/// `profile:name`, `profile:goal`, and `profile:level`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SetProfileArgs {
    /// User's preferred display name or nickname.
    #[serde(default)]
    pub name: Option<String>,
    /// User's long-term goal (e.g. "read Rust open source projects").
    #[serde(default)]
    pub goal: Option<String>,
    /// User's current level or background (e.g. "Rust beginner").
    #[serde(default)]
    pub level: Option<String>,
}

/// Built-in tool: set common profile fields in session memory.
///
/// The tool does not modify memory directly. Instead it returns a payload
/// `{ "name": ..., "goal": ..., "level": ... }` which the `MemoryToolPlugin`
/// interprets and writes into `Session.state` under keys:
/// - `profile:name`
/// - `profile:goal`
/// - `profile:level`
crate::adk_tool! {
    pub fn set_profile(args: SetProfileArgs)
        "Set common user profile fields (name/goal/level) in session memory using the `profile:*` namespace."
    {
        Ok(json!({
            "name": args.name,
            "goal": args.goal,
            "level": args.level,
        }))
    }
}

/// Arguments for the built-in `get_profile` tool (no fields).
#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetProfileArgs {}

/// Built-in tool: read common profile fields from session memory.
///
/// The tool reads keys `profile:name`, `profile:goal`, and `profile:level`
/// from `ctx.session_state` and returns:
///
/// ```json
/// { "profile": { "name": "...?", "goal": "...?", "level": "...?" } }
/// ```
pub struct GetProfileTool;

#[async_trait]
impl Tool for GetProfileTool {
    fn name(&self) -> &str {
        "get_profile"
    }

    fn description(&self) -> &str {
        "Read common user profile fields (name/goal/level) from session memory."
    }

    fn parameters_schema(&self) -> JsonValue {
        // Explicit minimal empty-object schema, similar to `exit_loop`.
        json!({
            "type": "object",
            "properties": {},
        })
    }

    async fn invoke(&self, ctx: &ToolContext<'_>, _args: JsonValue) -> AdkResult<JsonValue> {
        let name = ctx
            .session_state
            .get("profile:name")
            .cloned()
            .unwrap_or(JsonValue::Null);
        let goal = ctx
            .session_state
            .get("profile:goal")
            .cloned()
            .unwrap_or(JsonValue::Null);
        let level = ctx
            .session_state
            .get("profile:level")
            .cloned()
            .unwrap_or(JsonValue::Null);

        Ok(json!({
            "profile": {
                "name": name,
                "goal": goal,
                "level": level,
            }
        }))
    }
}

/// Helper constructor for the `get_profile` tool.
pub fn get_profile() -> std::sync::Arc<dyn Tool> {
    std::sync::Arc::new(GetProfileTool)
}

/// Arguments for the built-in `get_user_choice` tool.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetUserChoiceArgs {
    /// Candidate options the user can choose from.
    pub options: Vec<String>,
    /// Optional prompt shown to the user when asking for a choice.
    #[serde(default)]
    pub prompt: Option<String>,
}

/// Built-in tool: ask the host to get a choice from the user.
///
/// The tool itself only returns `{ options, prompt }`. The `ControlToolPlugin`
/// interprets this payload and sets `awaiting_user_choice` and `user_choice_pending`
/// in the event actions / session state.
crate::adk_tool! {
    pub fn get_user_choice(args: GetUserChoiceArgs)
        "Ask the user to choose from the given options. The host will present the options and provide the chosen result in the next turn."
    {
        Ok(json!({
            "options": args.options,
            "prompt": args.prompt,
        }))
    }
}

/// Host-side helper: typed view over the `user_choice_pending` state produced
/// by the `get_user_choice` tool and `ControlToolPlugin`.
///
/// 约定（与 `ControlToolPlugin` 对齐）：当 Agent 调用 `get_user_choice` 时，
/// 插件会在当前事件中设置：
/// - `awaiting_user_choice = true`
/// - `exit_run = true`
/// - `state_delta["user_choice_pending"] = { "options": [...], "prompt": <optional> }`
///
/// 应用调用 `Runner` 或 `AdkApp` 之后，可以通过 [`PendingUserChoice::from_session`]
/// 读取该字段，从而驱动一轮“向真实用户确认选项”的交互。
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PendingUserChoice {
    /// 候选选项列表。
    pub options: Vec<String>,
    /// 可选的提示语，用于在 UI / CLI 中展示给用户。
    #[serde(default)]
    pub prompt: Option<String>,
}

impl PendingUserChoice {
    /// Parse a typed `PendingUserChoice` from a `Session`'s state.
    ///
    /// 如果当前会话中不存在 `user_choice_pending` 字段，或格式不符合预期，则返回 `None`。
    pub fn from_session(session: &crate::session::Session) -> Option<Self> {
        let value = session.state.get("user_choice_pending")?;
        serde_json::from_value(value.clone()).ok()
    }

    /// Parse from a raw memory state map (e.g. when you only have `Session.state`).
    pub fn from_state(state: &MemoryState) -> Option<Self> {
        let value = state.get("user_choice_pending")?;
        serde_json::from_value(value.clone()).ok()
    }

    /// Convenience helper: clear the `user_choice_pending` marker from memory.
    ///
    /// 这通常在你已经拿到用户真实选择并执行完相应操作后调用，防止下一轮调用误判为仍在等待选择。
    pub fn clear_from_state(state: &mut MemoryState) {
        state.remove("user_choice_pending");
    }
}

/// Arguments for the built-in `request_tool_confirmation` tool.
///
/// 该工具用于请求宿主对某个具体工具调用进行二次确认，通常配合
/// [`ToolConfirmationPlugin`] 使用：
/// - Agent 调用 `request_tool_confirmation` 并提供拟调用的工具名和参数；
/// - 插件将这些信息写入 `Session.state["tool_confirmation_pending"]`，并设置
///   `awaiting_user_choice` / `exit_run`；
/// - 宿主读取 `PendingToolConfirmation`，询问用户后再决定是否真正执行该工具。
#[derive(Debug, Deserialize, JsonSchema)]
pub struct RequestToolConfirmationArgs {
    /// Name of the tool that should be executed after confirmation.
    pub tool_name: String,
    /// Human-readable hint explaining why confirmation is required.
    #[serde(default)]
    pub hint: String,
    /// JSON arguments that will be passed to the tool if the user confirms.
    #[serde(default)]
    pub tool_args: JsonValue,
}

/// Built-in tool: request explicit user confirmation before executing a
/// specific tool call.
///
/// 工具本身只返回结构化 payload：
/// `{ "tool_name": ..., "hint": ..., "tool_args": ... }`，不直接执行任何危险操作。
/// 具体流程由宿主与插件协作完成。
crate::adk_tool! {
    pub fn request_tool_confirmation(args: RequestToolConfirmationArgs)
        "Request explicit user confirmation before executing a specific tool call. The host is responsible for actually running the tool once the user has confirmed."
    {
        Ok(json!({
            "tool_name": args.tool_name,
            "hint": args.hint,
            "tool_args": args.tool_args,
        }))
    }
}

/// Host-side helper: typed view over `tool_confirmation_pending` state.
///
/// 当 Agent 调用 `request_tool_confirmation` 且启用了 `ToolConfirmationPlugin` 时，
/// 插件会在当前事件中设置：
/// - `awaiting_user_choice = true`；
/// - `exit_run = true`；
/// - `state_delta["tool_confirmation_pending"] = { tool_name, hint, tool_args }`。
///
/// 应用可以通过该结构读取待确认的工具调用，并在向真实用户确认之后，再决定是否
/// 真实执行该工具。
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PendingToolConfirmation {
    /// Logical agent name that requested the confirmation.
    #[serde(default)]
    pub agent_name: String,
    pub tool_name: String,
    #[serde(default)]
    pub hint: String,
    #[serde(default)]
    pub tool_args: JsonValue,
}

impl PendingToolConfirmation {
    /// Parse a typed `PendingToolConfirmation` from a `Session`'s state.
    pub fn from_session(session: &crate::session::Session) -> Option<Self> {
        let value = session.state.get("tool_confirmation_pending")?;
        serde_json::from_value(value.clone()).ok()
    }

    /// Parse from a raw memory state map.
    pub fn from_state(state: &MemoryState) -> Option<Self> {
        let value = state.get("tool_confirmation_pending")?;
        serde_json::from_value(value.clone()).ok()
    }

    /// Clear the `tool_confirmation_pending` marker from memory.
    pub fn clear_from_state(state: &mut MemoryState) {
        state.remove("tool_confirmation_pending");
    }
}

/// Execute the pending tool confirmation stored in the given session, if any.
///
/// This helper is a host-side analogue of the Python ADK request_confirmation
/// flow, but with a simpler control surface:
/// - The model calls the `request_tool_confirmation` tool.
/// - [`ToolConfirmationPlugin`] writes a `tool_confirmation_pending` descriptor
///   into `Session.state` and stops the current run.
/// - The host reads [`PendingToolConfirmation`] from the session, asks the
///   real user for confirmation, and *if confirmed* calls this helper.
///
/// Behavior:
/// - If there is no pending confirmation, returns `Ok(None)`.
/// - Otherwise:
///   - locates the target agent and tool in `root_agent`;
///   - builds a [`ToolContext`] from the session metadata and state;
///   - invokes the tool with the stored `tool_args`;
///   - clears `tool_confirmation_pending` from `session.state`;
///   - returns `Ok(Some(result_json))`.
///
/// Note:
/// - This helper does **not** append a new `Event` to `session.events`; the host
///   can decide how to log or surface the tool result.
pub async fn execute_pending_tool_confirmation(
    root_agent: &dyn Agent,
    session: &mut Session,
    memory_service: Option<std::sync::Arc<dyn MemoryService>>,
) -> AdkResult<Option<JsonValue>> {
    let Some(pending) = PendingToolConfirmation::from_session(session) else {
        return Ok(None);
    };

    if pending.agent_name.trim().is_empty() {
        return Err(AdkError::Config(
            "tool_confirmation_pending.agent_name must not be empty".to_string(),
        ));
    }

    let agent_dyn = root_agent
        .find_agent_dyn(&pending.agent_name)
        .ok_or_else(|| {
            AdkError::Config(format!(
                "tool confirmation: agent `{}` not found in agent tree",
                pending.agent_name
            ))
        })?;

    // 当前仅支持在 LlmAgent 上执行工具确认；如果未来引入其它 Agent 类型，
    // 可以在这里扩展为 trait‑based 的工具查找。
    let agent_llm = agent_dyn
        .as_any()
        .downcast_ref::<LlmAgent>()
        .ok_or_else(|| {
            AdkError::Config(format!(
                "tool confirmation: agent `{}` is not a LlmAgent",
                pending.agent_name
            ))
        })?;

    let tool = agent_llm
        .tools
        .iter()
        .find(|t| t.name() == pending.tool_name)
        .ok_or_else(|| {
            AdkError::Config(format!(
                "tool confirmation: tool `{}` not found on agent `{}`",
                pending.tool_name, pending.agent_name
            ))
        })?;

    let ctx = ToolContext {
        app_name: &session.app_name,
        user_id: &session.user_id,
        session_id: &session.session_id,
        agent_name: agent_llm.name(),
        session_state: &session.state,
        memory_service,
    };

    let result = tool.invoke(&ctx, pending.tool_args.clone()).await?;

    // Best-effort cleanup in local session snapshot. The host can choose
    // whether to persist this change via its SessionService.
    PendingToolConfirmation::clear_from_state(&mut session.state);

    Ok(Some(result))
}
