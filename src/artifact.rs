//! Simple artifact storage abstraction.
//!
//! This module provides a minimal artifact store API and a filesystem-backed
//! implementation, plus a convenience tool for saving text artifacts from
//! within an agent.

use crate::error::{AdkError, AdkResult};
use crate::tool::{Tool, ToolContext};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Metadata describing a stored artifact version.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactMetadata {
    /// Logical name of the artifact (filename without path).
    pub name: String,
    /// Absolute path on disk where this artifact version is stored.
    pub path: PathBuf,
    /// Approximate size in bytes.
    pub size_bytes: u64,
    /// Unix timestamp (seconds) when this version was written.
    pub created_at: f64,
    /// Monotonically increasing version number (0-based).
    ///
    /// The first version of a given `(app, user, session, name)` combination
    /// has `version = 0`, and each subsequent successful save increments this
    /// value by 1.
    pub version: u64,
    /// Canonical URI referencing this artifact version, if available.
    ///
    /// For the built-in `FileArtifactStore` the format is:
    /// `artifact://{app_name}/{user_id}/{session_id}/{name}?v={version}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
}

/// Parsed representation of an artifact URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactUri {
    pub app_name: String,
    pub user_id: String,
    pub session_id: String,
    pub name: String,
    pub version: Option<u64>,
}

/// Build a canonical artifact URI from its components.
///
/// The format is:
/// `artifact://{app_name}/{user_id}/{session_id}/{name}?v={version}`.
pub fn build_artifact_uri(
    app_name: &str,
    user_id: &str,
    session_id: &str,
    name: &str,
    version: u64,
) -> String {
    format!(
        "artifact://{}/{}/{}/{}?v={}",
        app_name, user_id, session_id, name, version
    )
}

/// Parse a canonical artifact URI into its components.
pub fn parse_artifact_uri(uri: &str) -> Result<ArtifactUri, AdkError> {
    const PREFIX: &str = "artifact://";
    if !uri.starts_with(PREFIX) {
        return Err(AdkError::Config(format!(
            "invalid artifact URI (missing `{}` prefix): {}",
            PREFIX, uri
        )));
    }

    let remainder = &uri[PREFIX.len()..];
    let mut main_and_query = remainder.splitn(2, '?');
    let main = main_and_query
        .next()
        .ok_or_else(|| AdkError::Config(format!("invalid artifact URI: {}", uri)))?;
    let query = main_and_query.next();

    let mut parts = main.split('/');
    let app_name = parts
        .next()
        .ok_or_else(|| AdkError::Config(format!("invalid artifact URI: {}", uri)))?;
    let user_id = parts
        .next()
        .ok_or_else(|| AdkError::Config(format!("invalid artifact URI: {}", uri)))?;
    let session_id = parts
        .next()
        .ok_or_else(|| AdkError::Config(format!("invalid artifact URI: {}", uri)))?;
    let name = parts
        .next()
        .ok_or_else(|| AdkError::Config(format!("invalid artifact URI: {}", uri)))?;

    // We ignore any extra path components beyond the expected four.

    let mut version: Option<u64> = None;
    if let Some(q) = query {
        for pair in q.split('&') {
            let mut kv = pair.splitn(2, '=');
            let key = kv.next().unwrap_or_default();
            let value = kv.next().unwrap_or_default();
            if key == "v" {
                if let Ok(v) = value.parse::<u64>() {
                    version = Some(v);
                }
            }
        }
    }

    Ok(ArtifactUri {
        app_name: app_name.to_string(),
        user_id: user_id.to_string(),
        session_id: session_id.to_string(),
        name: name.to_string(),
        version,
    })
}

/// Artifact storage backend abstraction.
#[async_trait]
pub trait ArtifactStore: Send + Sync {
    /// Save a text artifact for the given app/user/session and logical name.
    async fn save_text(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
        content: &str,
    ) -> AdkResult<ArtifactMetadata>;

    /// Load the text content of an artifact, if it exists.
    async fn load_text(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
    ) -> AdkResult<Option<String>>;

    /// List all artifacts for the given app/user/session.
    async fn list(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
    ) -> AdkResult<Vec<ArtifactMetadata>>;

    /// Load the text content for a specific version of an artifact, if it exists.
    ///
    /// Default implementation ignores `version` and delegates to [`load_text`],
    /// which typically returns the latest version. Backends that support
    /// versioning (such as [`FileArtifactStore`]) should override this.
    async fn load_text_version(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
        version: Option<u64>,
    ) -> AdkResult<Option<String>> {
        let _ = version;
        self.load_text(app_name, user_id, session_id, name).await
    }
}

/// Simple filesystem-backed artifact store.
///
/// Layout:
/// - root/
///   - {app_name}/
///     - {user_id}/
///       - {session_id}/
///         - artifacts/
///           - {name}/
///             - versions/
///               - {version}/
///                 - artifact.txt
pub struct FileArtifactStore {
    root_dir: PathBuf,
}

impl FileArtifactStore {
    /// Create a new file-based artifact store rooted at the given directory.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root.into(),
        }
    }

    /// Create a file-based artifact store under the conventional
    /// `.adk/artifacts` directory.
    ///
    /// 这是一个与示例约定保持一致的便捷构造函数，类似于 Python ADK 中默认的本地
    /// artifact 存储约定：将 artifacts 存放在应用工作目录下的固定子目录中。
    pub fn under_dot_adk() -> Self {
        Self::new(PathBuf::from(".adk").join("artifacts"))
    }

    fn artifact_dir(&self, app_name: &str, user_id: &str, session_id: &str) -> PathBuf {
        self.root_dir
            .join(app_name)
            .join(user_id)
            .join(session_id)
            .join("artifacts")
    }

    fn sanitize_name(name: &str) -> Result<String, AdkError> {
        if name.is_empty() {
            return Err(AdkError::Config(
                "artifact name must not be empty".to_string(),
            ));
        }
        if name.contains('/') || name.contains('\\') {
            return Err(AdkError::Config(
                "artifact name must not contain path separators".to_string(),
            ));
        }
        Ok(name.to_string())
    }

    fn artifact_root_path(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
    ) -> Result<PathBuf, AdkError> {
        let sanitized = Self::sanitize_name(name)?;
        Ok(self
            .artifact_dir(app_name, user_id, session_id)
            .join(sanitized))
    }

    fn versions_dir(root: &PathBuf) -> PathBuf {
        root.join("versions")
    }

    fn version_dir(root: &PathBuf, version: u64) -> PathBuf {
        Self::versions_dir(root).join(version.to_string())
    }

    fn version_file(root: &PathBuf, version: u64) -> PathBuf {
        Self::version_dir(root, version).join("artifact.txt")
    }

    fn list_versions_on_disk(root: &PathBuf) -> AdkResult<Vec<u64>> {
        let versions_dir = Self::versions_dir(root);
        if !versions_dir.exists() {
            return Ok(Vec::new());
        }

        let read_dir = std::fs::read_dir(&versions_dir).map_err(|e| {
            AdkError::Storage(format!(
                "failed to list artifact versions directory `{}`: {e}",
                versions_dir.display()
            ))
        })?;

        let mut out = Vec::new();
        for entry in read_dir {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    return Err(AdkError::Storage(format!(
                        "failed to read artifact version entry: {e}"
                    )));
                }
            };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = match path.file_name().and_then(|s| s.to_str()) {
                Some(s) => s,
                None => continue,
            };
            if let Ok(v) = name.parse::<u64>() {
                out.push(v);
            }
        }

        out.sort_unstable();
        Ok(out)
    }
}

/// In-memory artifact store implementation.
///
/// 适用场景：
/// - 测试环境或短生命周期进程，不需要持久化到磁盘；
/// - 希望在同一进程内复用 artifacts，但又不想依赖文件系统。
///
/// 约定：
/// - 行为与 `FileArtifactStore` 尽量保持一致，包括版本号从 0 开始自增；
/// - `ArtifactMetadata.path` 为虚拟路径，按与 `FileArtifactStore` 相同的层级规则构造；
/// - 进程结束后所有数据都会丢失。
#[derive(Default)]
pub struct InMemoryArtifactStore {
    root_dir: PathBuf,
    inner: Mutex<HashMap<(String, String, String, String), Vec<InMemoryVersion>>>,
}

#[derive(Clone)]
struct InMemoryVersion {
    content: String,
    created_at: f64,
}

impl InMemoryArtifactStore {
    /// Create a new in-memory artifact store.
    ///
    /// `root` 仅用于构造 `ArtifactMetadata.path` 字段，不会在磁盘上创建目录。
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root.into(),
            inner: Mutex::new(HashMap::new()),
        }
    }

    fn root_for(&self, app_name: &str, user_id: &str, session_id: &str, name: &str) -> PathBuf {
        self.root_dir
            .join(app_name)
            .join(user_id)
            .join(session_id)
            .join("artifacts")
            .join(name)
    }
}

#[async_trait]
impl ArtifactStore for InMemoryArtifactStore {
    async fn save_text(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
        content: &str,
    ) -> AdkResult<ArtifactMetadata> {
        let mut guard = self.inner.lock().map_err(|e| {
            AdkError::Concurrency(format!(
                "InMemoryArtifactStore: mutex poisoned when saving text artifact: {e}"
            ))
        })?;
        let key = (
            app_name.to_string(),
            user_id.to_string(),
            session_id.to_string(),
            name.to_string(),
        );
        let versions = guard.entry(key).or_insert_with(Vec::new);

        let version = versions.len() as u64;

        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();

        versions.push(InMemoryVersion {
            content: content.to_string(),
            created_at,
        });

        let path = self
            .root_for(app_name, user_id, session_id, name)
            .join("versions")
            .join(version.to_string())
            .join("artifact.txt");

        let size_bytes = content.as_bytes().len() as u64;
        let uri = Some(build_artifact_uri(
            app_name, user_id, session_id, name, version,
        ));

        Ok(ArtifactMetadata {
            name: name.to_string(),
            path,
            size_bytes,
            created_at,
            version,
            uri,
        })
    }

    async fn load_text(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
    ) -> AdkResult<Option<String>> {
        self.load_text_version(app_name, user_id, session_id, name, None)
            .await
    }

    async fn load_text_version(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
        version: Option<u64>,
    ) -> AdkResult<Option<String>> {
        let guard = self.inner.lock().map_err(|e| {
            AdkError::Concurrency(format!(
                "InMemoryArtifactStore: mutex poisoned when loading text artifact: {e}"
            ))
        })?;
        let key = (
            app_name.to_string(),
            user_id.to_string(),
            session_id.to_string(),
            name.to_string(),
        );
        let versions = match guard.get(&key) {
            Some(v) => v,
            None => return Ok(None),
        };

        if versions.is_empty() {
            return Ok(None);
        }

        let idx = if let Some(v) = version {
            let idx = v as usize;
            if idx >= versions.len() {
                return Ok(None);
            }
            idx
        } else {
            versions.len() - 1
        };

        Ok(Some(versions[idx].content.clone()))
    }

    async fn list(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
    ) -> AdkResult<Vec<ArtifactMetadata>> {
        let guard = self.inner.lock().map_err(|e| {
            AdkError::Concurrency(format!(
                "InMemoryArtifactStore: mutex poisoned when listing artifacts: {e}"
            ))
        })?;
        let mut out = Vec::new();

        for ((a, u, s, name), versions) in guard.iter() {
            if a != app_name || u != user_id || s != session_id {
                continue;
            }

            for (idx, v) in versions.iter().enumerate() {
                let version = idx as u64;
                let path = self
                    .root_for(app_name, user_id, session_id, name)
                    .join("versions")
                    .join(version.to_string())
                    .join("artifact.txt");

                let size_bytes = v.content.as_bytes().len() as u64;
                let uri = Some(build_artifact_uri(
                    app_name, user_id, session_id, name, version,
                ));

                out.push(ArtifactMetadata {
                    name: name.clone(),
                    path,
                    size_bytes,
                    created_at: v.created_at,
                    version,
                    uri,
                });
            }
        }

        Ok(out)
    }
}

#[async_trait]
impl ArtifactStore for FileArtifactStore {
    async fn save_text(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
        content: &str,
    ) -> AdkResult<ArtifactMetadata> {
        let root = self.artifact_root_path(app_name, user_id, session_id, name)?;

        // Ensure base directories exist.
        if let Some(parent) = root.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                AdkError::Storage(format!(
                    "failed to create artifact base directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
        let versions_dir = Self::versions_dir(&root);
        std::fs::create_dir_all(&versions_dir).map_err(|e| {
            AdkError::Storage(format!(
                "failed to create artifact versions directory `{}`: {e}",
                versions_dir.display()
            ))
        })?;

        // Determine next version (0-based).
        let versions = Self::list_versions_on_disk(&root)?;
        let next_version = versions.last().copied().unwrap_or(0);
        // If there are no versions, start at 0; otherwise bump by 1.
        let version = if versions.is_empty() {
            0
        } else {
            next_version + 1
        };

        let file_path = Self::version_file(&root, version);
        if let Some(parent) = file_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                AdkError::Storage(format!(
                    "failed to create artifact version directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }

        std::fs::write(&file_path, content).map_err(|e| {
            AdkError::Storage(format!(
                "failed to write artifact `{}`: {e}",
                file_path.display()
            ))
        })?;

        let size_bytes = content.as_bytes().len() as u64;
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();

        let uri = Some(build_artifact_uri(
            app_name, user_id, session_id, name, version,
        ));

        Ok(ArtifactMetadata {
            name: Self::sanitize_name(name)?,
            path: file_path,
            size_bytes,
            created_at,
            version,
            uri,
        })
    }

    async fn load_text(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
    ) -> AdkResult<Option<String>> {
        self.load_text_version(app_name, user_id, session_id, name, None)
            .await
    }

    async fn load_text_version(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
        name: &str,
        version: Option<u64>,
    ) -> AdkResult<Option<String>> {
        let root = self.artifact_root_path(app_name, user_id, session_id, name)?;
        let versions = Self::list_versions_on_disk(&root)?;
        let target = if let Some(v) = version {
            if versions.contains(&v) {
                v
            } else {
                return Ok(None);
            }
        } else {
            let Some(&latest) = versions.last() else {
                return Ok(None);
            };
            latest
        };

        let path = Self::version_file(&root, target);
        if !path.exists() {
            return Ok(None);
        }
        let data = std::fs::read_to_string(&path).map_err(|e| {
            AdkError::Storage(format!("failed to read artifact `{}`: {e}", path.display()))
        })?;
        Ok(Some(data))
    }

    async fn list(
        &self,
        app_name: &str,
        user_id: &str,
        session_id: &str,
    ) -> AdkResult<Vec<ArtifactMetadata>> {
        let dir = self.artifact_dir(app_name, user_id, session_id);
        let mut out = Vec::new();

        if !dir.exists() {
            return Ok(out);
        }

        let read_dir = std::fs::read_dir(&dir).map_err(|e| {
            AdkError::Storage(format!(
                "failed to list artifact directory `{}`: {e}",
                dir.display()
            ))
        })?;

        for entry in read_dir {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    return Err(AdkError::Internal(format!(
                        "failed to read artifact entry: {e}"
                    )));
                }
            };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = match path.file_name().and_then(|s| s.to_str()) {
                Some(s) => s.to_string(),
                None => continue,
            };

            // For each version under this artifact root, emit one ArtifactMetadata.
            let versions = Self::list_versions_on_disk(&path)?;
            for v in versions {
                let file_path = Self::version_file(&path, v);
                if !file_path.is_file() {
                    continue;
                }

                let meta = match std::fs::metadata(&file_path) {
                    Ok(m) => m,
                    Err(e) => {
                        return Err(AdkError::Storage(format!(
                            "failed to read artifact file metadata `{}`: {e}",
                            file_path.display()
                        )));
                    }
                };
                let size_bytes = meta.len();
                let created_at = meta
                    .created()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);

                let uri = Some(build_artifact_uri(app_name, user_id, session_id, &name, v));

                out.push(ArtifactMetadata {
                    name: name.clone(),
                    path: file_path.clone(),
                    size_bytes,
                    created_at,
                    version: v,
                    uri,
                });
            }
        }

        Ok(out)
    }
}

/// Arguments for the `save_text_artifact` tool.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SaveTextArtifactArgs {
    /// Logical artifact name (will be used as filename base).
    pub name: String,
    /// Text content to persist.
    pub content: String,
}

/// Tool that saves a text artifact via an `ArtifactStore`.
pub struct SaveTextArtifactTool {
    store: Arc<dyn ArtifactStore>,
}

impl SaveTextArtifactTool {
    pub fn new(store: Arc<dyn ArtifactStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for SaveTextArtifactTool {
    fn name(&self) -> &str {
        "save_text_artifact"
    }

    fn description(&self) -> &str {
        "Save a text artifact with the given name for this app/user/session."
    }

    fn parameters_schema(&self) -> JsonValue {
        let schema = schemars::schema_for!(SaveTextArtifactArgs);
        serde_json::to_value(&schema.schema)
            .expect("failed to serialize JSON schema for SaveTextArtifactArgs")
    }

    async fn invoke(&self, ctx: &ToolContext<'_>, args: JsonValue) -> AdkResult<JsonValue> {
        let parsed: SaveTextArtifactArgs = serde_json::from_value(args)
            .map_err(|e| AdkError::Config(format!("Invalid save_text_artifact args: {e}")))?;

        let meta = self
            .store
            .save_text(
                ctx.app_name,
                ctx.user_id,
                ctx.session_id,
                &parsed.name,
                &parsed.content,
            )
            .await?;

        Ok(json!({
            "name": meta.name,
            "path": meta.path.to_string_lossy(),
            "size_bytes": meta.size_bytes,
            "created_at": meta.created_at,
            "version": meta.version,
            "uri": meta.uri,
        }))
    }
}

/// Helper to construct a `save_text_artifact` tool from any `ArtifactStore`.
pub fn save_text_artifact_tool(store: Arc<dyn ArtifactStore>) -> Arc<dyn Tool> {
    Arc::new(SaveTextArtifactTool::new(store))
}

/// Arguments for the `load_text_artifact` tool.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadTextArtifactArgs {
    /// Logical artifact name to load.
    pub name: String,
    /// Optional explicit version to load. If omitted, the latest version is
    /// loaded. If provided and not found, the tool returns `found = false`.
    #[serde(default)]
    pub version: Option<u64>,
    /// Optional canonical artifact URI. When provided, it is parsed and used to
    /// resolve `name` and `version`. The URI must match the current app/user/
    /// session, otherwise the call fails with a config error.
    #[serde(default)]
    pub uri: Option<String>,
}

/// Tool that loads a text artifact via an `ArtifactStore`.
pub struct LoadTextArtifactTool {
    store: Arc<dyn ArtifactStore>,
}

impl LoadTextArtifactTool {
    pub fn new(store: Arc<dyn ArtifactStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for LoadTextArtifactTool {
    fn name(&self) -> &str {
        "load_text_artifact"
    }

    fn description(&self) -> &str {
        "Load a text artifact with the given name for this app/user/session."
    }

    fn parameters_schema(&self) -> JsonValue {
        let schema = schemars::schema_for!(LoadTextArtifactArgs);
        serde_json::to_value(&schema.schema)
            .expect("failed to serialize JSON schema for LoadTextArtifactArgs")
    }

    async fn invoke(&self, ctx: &ToolContext<'_>, args: JsonValue) -> AdkResult<JsonValue> {
        let mut parsed: LoadTextArtifactArgs = serde_json::from_value(args)
            .map_err(|e| AdkError::Config(format!("Invalid load_text_artifact args: {e}")))?;

        // If a canonical URI is provided, use it to resolve name + version.
        if let Some(uri) = parsed.uri.as_deref() {
            let parsed_uri = parse_artifact_uri(uri)?;

            if parsed_uri.app_name != ctx.app_name
                || parsed_uri.user_id != ctx.user_id
                || parsed_uri.session_id != ctx.session_id
            {
                return Err(AdkError::Config(
                    "artifact URI does not match current app/user/session".to_string(),
                ));
            }

            parsed.name = parsed_uri.name;
            if let Some(v) = parsed_uri.version {
                parsed.version = Some(v);
            }
        }

        let content_opt = self
            .store
            .load_text_version(
                ctx.app_name,
                ctx.user_id,
                ctx.session_id,
                &parsed.name,
                parsed.version,
            )
            .await?;

        Ok(json!({
            "name": parsed.name,
            "found": content_opt.is_some(),
            "content": content_opt,
        }))
    }
}

/// Helper to construct a `load_text_artifact` tool from any `ArtifactStore`.
pub fn load_text_artifact_tool(store: Arc<dyn ArtifactStore>) -> Arc<dyn Tool> {
    Arc::new(LoadTextArtifactTool::new(store))
}

/// Arguments for the `list_artifacts` tool.
///
/// Currently empty; reserved for future filters (e.g. prefix, limit).
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ListArtifactsArgs {}

/// Tool that lists artifacts for the current app/user/session.
pub struct ListArtifactsTool {
    store: Arc<dyn ArtifactStore>,
}

impl ListArtifactsTool {
    pub fn new(store: Arc<dyn ArtifactStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for ListArtifactsTool {
    fn name(&self) -> &str {
        "list_artifacts"
    }

    fn description(&self) -> &str {
        "List all text artifacts for this app/user/session."
    }

    fn parameters_schema(&self) -> JsonValue {
        let schema = schemars::schema_for!(ListArtifactsArgs);
        serde_json::to_value(&schema.schema)
            .expect("failed to serialize JSON schema for ListArtifactsArgs")
    }

    async fn invoke(&self, ctx: &ToolContext<'_>, _args: JsonValue) -> AdkResult<JsonValue> {
        let metas = self
            .store
            .list(ctx.app_name, ctx.user_id, ctx.session_id)
            .await?;

        Ok(json!({
            "artifacts": metas,
        }))
    }
}

/// Helper to construct a `list_artifacts` tool from any `ArtifactStore`.
pub fn list_artifacts_tool(store: Arc<dyn ArtifactStore>) -> Arc<dyn Tool> {
    Arc::new(ListArtifactsTool::new(store))
}
