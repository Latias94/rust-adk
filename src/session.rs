use crate::error::{AdkError, AdkResult};
use crate::event::Event;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

/// 会话对象，保存整个对话历史和状态
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub app_name: String,
    pub user_id: String,
    pub session_id: String,
    pub events: Vec<Event>,
    pub state: serde_json::Map<String, serde_json::Value>,
}

impl Session {
    pub fn new(app_name: String, user_id: String, session_id: String) -> Self {
        Self {
            app_name,
            user_id,
            session_id,
            events: Vec::new(),
            state: serde_json::Map::new(),
        }
    }

    /// 读取会话状态中的某个键
    pub fn get_state(&self, key: &str) -> Option<&serde_json::Value> {
        self.state.get(key)
    }

    /// 设置会话状态中的某个键（覆盖或新增）
    pub fn set_state_value(&mut self, key: impl Into<String>, value: serde_json::Value) {
        self.state.insert(key.into(), value);
    }

    /// Return the IDs of long‑running tool calls from the latest event that
    /// marked any long‑running tools, if present.
    ///
    /// 这与 Python ADK 中基于 `Event.long_running_tool_ids` 的用法相似，方便宿主在
    /// 调用结束后快速判断“当前会话是否存在挂起的长耗时工具调用”，并做相应的
    /// 暂停/恢复逻辑。
    pub fn latest_long_running_tool_ids(&self) -> Option<Vec<String>> {
        self.events
            .iter()
            .rev()
            .find(|e| !e.long_running_tool_ids.is_empty())
            .map(|e| e.long_running_tool_ids.clone())
    }
}

/// 会话存储抽象，方便后续替换为数据库或外部存储
#[async_trait]
pub trait SessionService: Send + Sync {
    async fn get_session(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
    ) -> AdkResult<Option<Session>>;

    async fn save_session(&self, session: Session) -> AdkResult<()>;
}

/// 简单的内存版会话存储实现，适合本地开发与测试
pub struct InMemorySessionService {
    inner: Mutex<HashMap<(String, String, String), Session>>,
}

impl Default for InMemorySessionService {
    fn default() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl SessionService for InMemorySessionService {
    async fn get_session(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
    ) -> AdkResult<Option<Session>> {
        let key = (
            app_name.to_string(),
            user_id.to_string(),
            session_id.to_string(),
        );
        let guard = self.inner.lock().map_err(|e| {
            AdkError::Concurrency(format!(
                "InMemorySessionService: mutex poisoned when reading session: {e}"
            ))
        })?;
        Ok(guard.get(&key).cloned())
    }

    async fn save_session(&self, session: Session) -> AdkResult<()> {
        let key = (
            session.app_name.clone(),
            session.user_id.clone(),
            session.session_id.clone(),
        );
        let mut guard = self.inner.lock().map_err(|e| {
            AdkError::Concurrency(format!(
                "InMemorySessionService: mutex poisoned when writing session: {e}"
            ))
        })?;
        guard.insert(key, session);
        Ok(())
    }
}

/// 基于文件系统的会话存储实现。
///
/// 会话将以 JSON 形式存储在指定根目录下，布局如下：
/// `{root_dir}/{app_name}/{user_id}/{session_id}.json`
pub struct FileSessionService {
    root_dir: PathBuf,
}

impl FileSessionService {
    /// 使用给定根目录创建一个文件会话存储。
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    /// Create a file-backed session service under the conventional
    /// `.adk/sessions` directory.
    ///
    /// This is a small ergonomic helper that mirrors the layout used in the
    /// examples and is roughly analogous to the Python ADK's default local
    /// session storage conventions.
    pub fn under_dot_adk() -> Self {
        Self::new(PathBuf::from(".adk").join("sessions"))
    }

    fn session_path(&self, app_name: &str, user_id: &str, session_id: &str) -> PathBuf {
        self.root_dir
            .join(app_name)
            .join(user_id)
            .join(format!("{session_id}.json"))
    }
}

#[async_trait]
impl SessionService for FileSessionService {
    async fn get_session(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
    ) -> AdkResult<Option<Session>> {
        let path = self.session_path(app_name, user_id, session_id);
        if !path.exists() {
            return Ok(None);
        }

        let data = fs::read_to_string(&path).map_err(|e| {
            AdkError::Storage(format!(
                "failed to read session file `{}`: {e}",
                path.display()
            ))
        })?;

        let session: Session = serde_json::from_str(&data).map_err(|e| {
            AdkError::Serialization(format!(
                "failed to deserialize session file `{}`: {e}",
                path.display()
            ))
        })?;

        Ok(Some(session))
    }

    async fn save_session(&self, session: Session) -> AdkResult<()> {
        let path = self.session_path(&session.app_name, &session.user_id, &session.session_id);

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                AdkError::Storage(format!(
                    "failed to create session directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }

        let data = serde_json::to_string_pretty(&session).map_err(|e| {
            AdkError::Serialization(format!(
                "failed to serialize session `{}/{}/{}: {e}`",
                session.app_name, session.user_id, session.session_id
            ))
        })?;

        fs::write(&path, data).map_err(|e| {
            AdkError::Storage(format!(
                "failed to write session file `{}`: {e}",
                path.display()
            ))
        })?;

        Ok(())
    }
}
