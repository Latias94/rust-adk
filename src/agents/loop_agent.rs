use crate::apps::AdkApp;
use crate::error::AdkResult;
use crate::event::EventList;
use crate::session::SessionService;
use siumai::traits::ChatCapability;

/// Loop-style orchestrator over a fixed list of sub-apps.
///
/// 设计目标（轻量对齐 Python ADK `LoopAgent` 的核心语义）：
/// - 顺序运行若干子 Agent（以 [`AdkApp`] 形式提供），形成一个循环工作流；
/// - 当任一子 Agent 在事件中设置 `actions.escalate == true` 时，提前结束循环；
/// - 如果配置了 `max_iterations`，超过该轮次也结束循环；
/// - 复用 Session 存储：要求所有子 App 使用相同的 `app_name` 与 `SessionService`
///   根目录，这样可以在多轮循环中共享对话事件与状态。
///
/// 与 Python 版 LoopAgent 的差异说明：
/// - Python 版是一个继承自 BaseAgent 的“真正 Agent”，在单次调用内部驱动子 Agent
///   循环；本实现则是一个“宿主侧 orchestrator”，通过多次调用子 App 复用 Session；
/// - 因此，每次子 App 调用在内部仍然是独立的 invocation_id，但在会话视角中表现为
///   一段连续的事件序列；
/// - 目前仅提供基于 `run_text` 的非流式接口，如需事件级流式控制可以在后续扩展。
pub struct LoopOrchestrator<S: SessionService> {
    name: String,
    description: String,
    sub_apps: Vec<AdkApp<S>>,
    max_iterations: Option<usize>,
}

impl<S: SessionService> LoopOrchestrator<S> {
    /// Create a new builder for a loop agent.
    pub fn builder(name: impl Into<String>) -> LoopOrchestratorBuilder<S> {
        LoopOrchestratorBuilder {
            name: name.into(),
            description: String::new(),
            sub_apps: Vec::new(),
            max_iterations: None,
        }
    }

    /// Name of this loop agent (for logging / display only).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Run the loop over sub-apps until `escalate` or max_iterations.
    ///
    /// 约定：
    /// - `user_id` / `session_id` 用于共享 Session；调用方需要确保所有 `sub_apps`
    ///   的 `app_name` 与 Session 存储配置兼容；
    /// - `initial_input` 作为“第一轮”提示传入第一个子 App；后续轮次是否继续使用
    ///   相同输入由场景决定，当前实现简单地重复使用该输入；
    /// - 返回值为“本次 Loop 调用期间所有子 App 产生的事件”的拼接列表。
    pub async fn run_text<C>(
        &self,
        client: &C,
        user_id: &str,
        session_id: &str,
        initial_input: &str,
    ) -> AdkResult<EventList>
    where
        C: ChatCapability + Sync,
    {
        let mut all_events: EventList = Vec::new();
        let mut times_looped = 0usize;

        'outer: loop {
            if let Some(max) = self.max_iterations {
                if times_looped >= max {
                    break 'outer;
                }
            }

            for app in &self.sub_apps {
                let events = app
                    .run_text(client, user_id, session_id, initial_input)
                    .await?;

                let mut saw_escalate = false;
                for ev_res in &events {
                    if let Ok(ev) = ev_res {
                        if ev.actions.escalate {
                            saw_escalate = true;
                        }
                    }
                }

                // 追加到总事件列表
                all_events.extend(events);

                if saw_escalate {
                    break 'outer;
                }
            }

            times_looped += 1;
        }

        Ok(all_events)
    }
}

/// Builder for [`LoopOrchestrator`].
pub struct LoopOrchestratorBuilder<S: SessionService> {
    name: String,
    description: String,
    sub_apps: Vec<AdkApp<S>>,
    max_iterations: Option<usize>,
}

impl<S: SessionService> LoopOrchestratorBuilder<S> {
    /// Human-readable description (for docs / logging).
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    /// Append a sub application to the loop.
    ///
    /// 建议所有子 App：
    /// - 使用相同的 `app_name`；
    /// - 共享同一个 `SessionService` 根存储（例如同一个 `FileSessionService` 目录）；
    /// 这样可以在多轮循环中共享 Session。
    pub fn sub_app(mut self, app: AdkApp<S>) -> Self {
        self.sub_apps.push(app);
        self
    }

    /// Optional maximum number of loop iterations.
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = Some(max);
        self
    }

    pub fn build(self) -> LoopOrchestrator<S> {
        LoopOrchestrator {
            name: self.name,
            description: self.description,
            sub_apps: self.sub_apps,
            max_iterations: self.max_iterations,
        }
    }
}
