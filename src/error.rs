use thiserror::Error;

/// ADK 统一错误类型
#[derive(Debug, Error)]
pub enum AdkError {
    #[error("模型调用失败: {0}")]
    Model(#[from] siumai::LlmError),

    #[error("工具执行失败: {tool_name}: {source}")]
    Tool {
        tool_name: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("LLM 调用次数超出上限: 限制 {max}, 实际 {actual}")]
    LlmCallsLimitExceeded { max: i32, actual: i32 },

    #[error("未知工具: {0}")]
    UnknownTool(String),

    #[error("配置错误: {0}")]
    Config(String),

    /// 持久化/存储相关错误（文件、数据库、对象存储等）。
    #[error("持久化错误: {0}")]
    Storage(String),

    /// 序列化/反序列化相关错误（JSON、YAML 等）。
    #[error("序列化错误: {0}")]
    Serialization(String),

    /// 并发相关错误（例如互斥锁 poison）。
    #[error("并发错误: {0}")]
    Concurrency(String),

    /// 兜底的内部错误类型，用于尚未细分归类的场景。
    #[error("内部错误: {0}")]
    Internal(String),
}

pub type AdkResult<T> = Result<T, AdkError>;
