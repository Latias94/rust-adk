use serde::{Deserialize, Serialize};

/// 模型调用的流式模式
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum StreamingMode {
    /// 不要求调用方流式消费（一次性收集事件）
    None,
    /// 事件级流式（当前实现）
    Events,
}

impl Default for StreamingMode {
    fn default() -> Self {
        StreamingMode::None
    }
}

/// 单次调用的运行配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    /// 流式模式
    pub streaming_mode: StreamingMode,
    /// 本次调用允许的最大 LLM 调用次数（None 或 <=0 表示不限）
    pub max_llm_calls: Option<i32>,
    /// 自定义元数据，方便外部系统打 tags
    pub custom_metadata: Option<serde_json::Value>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            streaming_mode: StreamingMode::None,
            max_llm_calls: None,
            custom_metadata: None,
        }
    }
}
