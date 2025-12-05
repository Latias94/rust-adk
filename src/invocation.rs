use crate::error::{AdkError, AdkResult};
use crate::memory::MemoryService;
use crate::run_config::RunConfig;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use uuid::Uuid;

/// 单次调用的上下文信息
///
/// 主要用途：
/// - 统计 LLM 调用次数，并根据 RunConfig 限制
/// - 携带 app / user / session / agent 名称，便于日志与插件使用
#[derive(Clone, Serialize, Deserialize)]
pub struct InvocationContext {
    pub app_name: String,
    pub user_id: String,
    pub session_id: String,
    pub invocation_id: Uuid,
    pub agent_name: String,
    pub run_config: RunConfig,
    /// 会话状态快照（只读），便于工具和插件读取 memory
    pub session_state: serde_json::Map<String, serde_json::Value>,

    #[serde(skip)]
    pub llm_call_count: u32,
    /// Optional external memory service used for long-term / RAG-style memory.
    #[serde(skip)]
    pub memory_service: Option<Arc<dyn MemoryService>>,
}

impl InvocationContext {
    pub fn new(
        app_name: impl Into<String>,
        user_id: impl Into<String>,
        session_id: impl Into<String>,
        invocation_id: Uuid,
        agent_name: impl Into<String>,
        run_config: RunConfig,
        session_state: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        Self {
            app_name: app_name.into(),
            user_id: user_id.into(),
            session_id: session_id.into(),
            invocation_id,
            agent_name: agent_name.into(),
            run_config,
            session_state,
            llm_call_count: 0,
            memory_service: None,
        }
    }

    /// 增加一次 LLM 调用计数，并检查是否超过配置上限
    pub fn increment_llm_call_count(&mut self) -> AdkResult<()> {
        if let Some(max) = self.run_config.max_llm_calls {
            if max > 0 {
                self.llm_call_count += 1;
                if self.llm_call_count as i32 > max {
                    return Err(AdkError::LlmCallsLimitExceeded {
                        max,
                        actual: self.llm_call_count as i32,
                    });
                }
            }
        }
        Ok(())
    }
}
