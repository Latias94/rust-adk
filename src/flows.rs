//! Minimal helpers for running multi-step flows with a single app.
//!
//! This module is intentionally lightweight compared to the Python ADK `flows/`
//! system. It focuses on the common case:
//! - a fixed `AdkApp` and LLM client,
//! - a sequence of user prompts (steps),
//! - all steps sharing the same `user_id` / `session_id` so that session
//!   context accumulates over time.
//!
//! The core building blocks are:
//! - [`FlowStep`]: describes a single step (name + input template).
//! - [`FlowStepResult`]: holds the events and final text for a step.
//! - [`run_flow`]: run a slice of `FlowStep` values against an app.
//! - [`Flow`]: a small ergonomic wrapper around `run_flow` for reusable flows.
//!
//! Higher-level flow abstractions (looping, branching, parallelism) can be
//! built on top of this in host code if needed.

use crate::apps::AdkApp;
use crate::error::{AdkError, AdkResult};
use crate::event::{EventList, final_text_from_events};
use crate::session::SessionService;
use petgraph::algo::toposort;
use petgraph::prelude::NodeIndex;
use petgraph::stable_graph::StableDiGraph;
use serde::{Deserialize, Serialize};
use siumai::traits::ChatCapability;
use std::collections::{HashMap, HashSet};

/// Error-handling strategy for flow execution.
///
/// - `ContinueOnError`（默认）：当某个步骤出错时，记录错误并继续执行后续步骤；
/// - `StopOnError`：当某个步骤出错时，记录错误并提前终止整个 Flow。
#[derive(Debug, Clone, Copy)]
pub enum FlowErrorStrategy {
    ContinueOnError,
    StopOnError,
}

/// A single step in a flow.
///
/// - `name` is used for reporting / debugging and template lookup.
/// - `input` is the user text or template sent to the app for this step.
///
/// Template support (simple string substitution):
/// - `{{all_previous}}`:
///   Replaced with a concatenation of all previous steps' final text
///   (if available), each prefixed with its step name.
/// - `{{step:<name>}}`:
///   Replaced with the final text of the previous step whose `FlowStep.name`
///   equals `<name>`, if such a step exists and has a final text.
/// - `{{step_index:<n>}}`:
///   Replaced with the final text of the (1-based) step index `<n>`, if
///   available.
///
/// If a placeholder cannot be resolved, it is left unchanged.
///
/// # Example
///
/// ```ignore
/// use rust_adk::prelude::FlowStep;
///
/// let steps = vec![
///     FlowStep::new(
///         "plan",
///         "请帮我设计一个三天的 Rust 学习计划。"
///     ),
///     FlowStep::new(
///         "refine",
///         "请在上一步计划（{{step:plan}}）的基础上，补充更详细的练习建议。"
///     ),
/// ];
/// ```
#[derive(Debug, Clone)]
pub struct FlowStep {
    pub name: String,
    pub input: String,
}

impl FlowStep {
    pub fn new(name: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            input: input.into(),
        }
    }
}

/// Configuration-friendly representation of a single flow step.
///
/// This mirrors [`FlowStep`] but is designed for use in config files (YAML/JSON).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowStepSpec {
    /// Step name (must be unique within a flow).
    pub name: String,
    /// Input template for this step (same semantics as [`FlowStep::input`]).
    pub input: String,
}

impl From<FlowStepSpec> for FlowStep {
    fn from(spec: FlowStepSpec) -> Self {
        FlowStep::new(spec.name, spec.input)
    }
}

/// Specification for a reusable flow.
///
/// This is a thin configuration layer over [`Flow`], intended for use with
/// serialization formats such as YAML or JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowSpec {
    /// Human-readable flow name (for logging / debugging).
    pub name: String,
    /// Ordered list of steps in this flow.
    #[serde(default)]
    pub steps: Vec<FlowStepSpec>,
}

impl FlowSpec {
    /// Convert this spec into a concrete [`Flow`].
    pub fn to_flow(self) -> Flow {
        let steps = self
            .steps
            .into_iter()
            .map(Into::into)
            .collect::<Vec<FlowStep>>();
        Flow::with_steps(self.name, steps)
    }
}

/// Edge specification for [`FlowGraphSpec`].
///
/// This connects two named steps in a flow graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowEdgeSpec {
    /// Source step name.
    pub from: String,
    /// Target step name.
    pub to: String,
}

/// Configuration-friendly specification for a flow graph.
///
/// This is a thin config layer over [`FlowGraph`] / [`FlowGraphBuilder`], so
/// you can describe graphs in YAML/JSON:
///
/// - `name`: graph name
/// - `steps`: array of `{ name, input }` (same as [`FlowStepSpec`])
/// - `edges`: array of `{ from, to }` (step names)
/// - `entry`: optional name of the entry step (if omitted, it will be
///   inferred by [`FlowGraphBuilder`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowGraphSpec {
    pub name: String,
    #[serde(default)]
    pub steps: Vec<FlowStepSpec>,
    #[serde(default)]
    pub edges: Vec<FlowEdgeSpec>,
    #[serde(default)]
    pub entry: Option<String>,
}

impl FlowGraphSpec {
    /// Convert this spec into a concrete [`FlowGraph`].
    pub fn to_graph(self) -> AdkResult<FlowGraph> {
        let mut builder = FlowGraphBuilder::new(self.name);

        for step in self.steps {
            builder = builder.add_step(step.name, step.input);
        }

        for edge in self.edges {
            builder = builder.add_edge(edge.from, edge.to);
        }

        if let Some(entry) = self.entry {
            builder = builder.with_entry(entry);
        }

        builder.build()
    }
}

/// Internal node type for `FlowGraph`.
#[derive(Debug, Clone)]
struct FlowGraphNode {
    name: String,
    step: FlowStep,
}

/// A directed acyclic graph of flow steps.
///
/// This is a more general orchestration primitive than [`Flow`] (which is
/// strictly linear). It is currently limited to DAGs whose nodes are simple
/// [`FlowStep`] values; higher-level constructs such as conditions and loops
/// can be built on top in the future.
pub struct FlowGraph {
    /// Human-readable flow name.
    pub name: String,
    graph: StableDiGraph<FlowGraphNode, ()>,
    entry: NodeIndex,
}

/// Builder for [`FlowGraph`] using string-based node identifiers.
///
/// This is intentionally lightweight and keeps petgraph details internal.
pub struct FlowGraphBuilder {
    name: String,
    graph: StableDiGraph<FlowGraphNode, ()>,
    entry: Option<NodeIndex>,
    name_to_idx: HashMap<String, NodeIndex>,
    pending_edges: Vec<(String, String)>,
}

impl FlowGraphBuilder {
    /// Create a new, empty builder with the given flow name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            graph: StableDiGraph::new(),
            entry: None,
            name_to_idx: HashMap::new(),
            pending_edges: Vec::new(),
        }
    }

    /// Add a step node to the graph.
    ///
    /// If this is the first node, it is used as the default entry node unless
    /// explicitly overridden later.
    pub fn add_step(mut self, name: impl Into<String>, input: impl Into<String>) -> Self {
        let name_str = name.into();
        let step = FlowStep::new(name_str.clone(), input);
        let node = FlowGraphNode {
            name: name_str.clone(),
            step,
        };
        let idx = self.graph.add_node(node);
        if self.entry.is_none() {
            self.entry = Some(idx);
        }
        self.name_to_idx.insert(name_str, idx);
        self
    }

    /// Add a directed edge between two existing step nodes (by name).
    ///
    /// The actual node indices are resolved during [`build`], so the order of
    /// `add_step` / `add_edge` calls is flexible.
    pub fn add_edge(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.pending_edges.push((from.into(), to.into()));
        self
    }

    /// Explicitly mark a node (by name) as the entry point.
    ///
    /// If omitted, the first added node is used as the entry.
    pub fn with_entry(mut self, name: impl Into<String>) -> Self {
        let n = name.into();
        if let Some(&idx) = self.name_to_idx.get(&n) {
            self.entry = Some(idx);
        }
        self
    }

    /// Finalize the builder into a [`FlowGraph`], validating basic invariants:
    /// - at least one node exists,
    /// - no cycles are present (DAG only),
    /// - all edges reference valid nodes.
    pub fn build(mut self) -> AdkResult<FlowGraph> {
        if self.graph.node_count() == 0 {
            return Err(AdkError::Config(
                "FlowGraph must have at least one step".to_string(),
            ));
        }

        // Resolve pending edges.
        for (from, to) in self.pending_edges.drain(..) {
            let from_idx = self.name_to_idx.get(&from).ok_or_else(|| {
                AdkError::Config(format!("FlowGraph edge references unknown step `{from}`"))
            })?;
            let to_idx = self.name_to_idx.get(&to).ok_or_else(|| {
                AdkError::Config(format!("FlowGraph edge references unknown step `{to}`"))
            })?;
            self.graph.add_edge(*from_idx, *to_idx, ());
        }

        // Determine entry node if not explicitly set: pick the first node with
        // in-degree == 0.
        let entry = match self.entry {
            Some(idx) => idx,
            None => {
                let mut candidates = self.graph.node_indices().filter(|&idx| {
                    self.graph
                        .neighbors_directed(idx, petgraph::Direction::Incoming)
                        .next()
                        .is_none()
                });
                let first = candidates.next().ok_or_else(|| {
                    AdkError::Config(
                        "FlowGraph has no entry node (no node with zero in-degree)".to_string(),
                    )
                })?;
                first
            }
        };

        // Ensure the graph is acyclic.
        if let Err(cycle) = toposort(&self.graph, None) {
            return Err(AdkError::Config(format!(
                "FlowGraph must be acyclic (cycle detected at node {:?})",
                cycle.node_id()
            )));
        }

        Ok(FlowGraph {
            name: self.name,
            graph: self.graph,
            entry,
        })
    }
}

impl FlowGraph {
    /// Run the flow graph against an app and client.
    ///
    /// Currently this executes all step nodes in topological order; future
    /// versions may use edge conditions to drive branching logic.
    pub async fn run<S, C>(
        &self,
        app: &AdkApp<S>,
        client: &C,
        user_id: &str,
        session_id: &str,
    ) -> Vec<AdkResult<FlowStepResult>>
    where
        S: SessionService,
        C: ChatCapability + Sync,
    {
        self.run_with_strategy(
            app,
            client,
            user_id,
            session_id,
            FlowErrorStrategy::ContinueOnError,
        )
        .await
    }

    /// Run the flow graph against an app and client with an explicit error strategy.
    ///
    /// 参见 [`FlowErrorStrategy`] 文档了解两种策略的差异。默认行为等价于
    /// `FlowErrorStrategy::ContinueOnError`，即遇到错误时记录并继续执行后续节点。
    pub async fn run_with_strategy<S, C>(
        &self,
        app: &AdkApp<S>,
        client: &C,
        user_id: &str,
        session_id: &str,
        strategy: FlowErrorStrategy,
    ) -> Vec<AdkResult<FlowStepResult>>
    where
        S: SessionService,
        C: ChatCapability + Sync,
    {
        let mut out = Vec::new();
        let mut history: Vec<HistoryItem> = Vec::new();

        // First, determine the subset of nodes reachable from the configured
        // entry node. This allows callers to build larger graphs but only run
        // a specific subgraph in a given invocation.
        let mut reachable: HashSet<NodeIndex> = HashSet::new();
        let mut stack = vec![self.entry];
        reachable.insert(self.entry);
        while let Some(idx) = stack.pop() {
            for neigh in self
                .graph
                .neighbors_directed(idx, petgraph::Direction::Outgoing)
            {
                if reachable.insert(neigh) {
                    stack.push(neigh);
                }
            }
        }

        // Use a stable topological order over the whole graph, then filter to
        // the reachable set so that dependencies and naming are respected.
        let order_all = match toposort(&self.graph, None) {
            Ok(o) => o,
            Err(e) => {
                out.push(Err(AdkError::Config(format!(
                    "FlowGraph became cyclic at runtime: {:?}",
                    e.node_id()
                ))));
                return out;
            }
        };

        let order: Vec<NodeIndex> = order_all
            .into_iter()
            .filter(|idx| reachable.contains(idx))
            .collect();

        'outer: for idx in order {
            let node = &self.graph[idx];
            let resolved_input = render_input_template(&node.step.input, &history);
            let events_res = app
                .run_text(client, user_id, session_id, &resolved_input)
                .await;

            match events_res {
                Ok(events) => {
                    let final_text = final_text_from_events(&events);
                    history.push(HistoryItem {
                        step_name: node.step.name.clone(),
                        final_text,
                    });
                    out.push(Ok(FlowStepResult {
                        step_name: node.step.name.clone(),
                        events,
                    }));
                }
                Err(e) => {
                    out.push(Err(e));
                    if matches!(strategy, FlowErrorStrategy::StopOnError) {
                        break 'outer;
                    }
                }
            }
        }

        out
    }
}

/// Result of executing a single flow step.
#[derive(Debug)]
pub struct FlowStepResult {
    /// Step name, copied from [`FlowStep::name`].
    pub step_name: String,
    /// All events produced by this step (non-streaming).
    pub events: EventList,
}

impl FlowStepResult {
    /// Return the last successful event in this step, if any.
    ///
    /// 该方法会从尾部开始查找第一个 `Ok(Event)`，不区分模型/工具事件，也不关心
    /// `final_response` 标记，适合作为“本步骤最后一次成功交互”的粗粒度视图。
    pub fn final_event(&self) -> Option<&crate::event::Event> {
        self.events.iter().rev().find_map(|res| res.as_ref().ok())
    }

    /// Extract the final model text response for this step, if any.
    ///
    /// 该方法内部使用 [`crate::event::final_text_from_events`]，确保与 Evaluation
    /// 等模块在“如何定义最终回答”上保持一致（优先使用 `final_response` 标记）。
    pub fn final_text(&self) -> Option<String> {
        final_text_from_events(&self.events)
    }
}

/// History item used for template resolution.
struct HistoryItem {
    step_name: String,
    final_text: Option<String>,
}

fn render_input_template(template: &str, history: &[HistoryItem]) -> String {
    let mut out = template.to_string();

    // {{all_previous}}: concatenation of all previous step texts
    if out.contains("{{all_previous}}") {
        let mut buf = String::new();
        for item in history {
            if let Some(text) = &item.final_text {
                if !buf.is_empty() {
                    buf.push_str("\n\n");
                }
                buf.push_str(&format!("Step {}:\n{}", item.step_name, text));
            }
        }
        out = out.replace("{{all_previous}}", &buf);
    }

    // Per-step placeholders: by name and by index
    for (idx, item) in history.iter().enumerate() {
        let Some(text) = &item.final_text else {
            continue;
        };

        let name_placeholder = format!("{{{{step:{}}}}}", item.step_name);
        if out.contains(&name_placeholder) {
            out = out.replace(&name_placeholder, text);
        }

        let idx_placeholder = format!("{{{{step_index:{}}}}}", idx + 1);
        if out.contains(&idx_placeholder) {
            out = out.replace(&idx_placeholder, text);
        }
    }

    out
}

/// A reusable flow made of multiple [`FlowStep`] values.
///
/// This is a small ergonomic wrapper around [`run_flow`]. It does not add any
/// new behavior; it simply:
/// - stores a flow name (for logging / debugging),
/// - holds an ordered list of steps,
/// - exposes a convenient [`Flow::run`] method that calls [`run_flow`].
#[derive(Debug, Clone)]
pub struct Flow {
    /// Human-readable flow name (for logging / debugging).
    pub name: String,
    /// Ordered list of steps that will be executed by this flow.
    pub steps: Vec<FlowStep>,
}

impl Flow {
    /// Create a new flow with the given name and no steps.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            steps: Vec::new(),
        }
    }

    /// Create a new flow with a name and an initial list of steps.
    pub fn with_steps(name: impl Into<String>, steps: Vec<FlowStep>) -> Self {
        Self {
            name: name.into(),
            steps,
        }
    }

    /// Append a step to the end of this flow.
    pub fn push_step(&mut self, step: FlowStep) {
        self.steps.push(step);
    }

    /// Whether this flow has no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Run this flow against an app and client.
    ///
    /// This is equivalent to calling [`run_flow`] with `&self.steps`.
    pub async fn run<S, C>(
        &self,
        app: &AdkApp<S>,
        client: &C,
        user_id: &str,
        session_id: &str,
    ) -> Vec<AdkResult<FlowStepResult>>
    where
        S: SessionService,
        C: ChatCapability + Sync,
    {
        run_flow(app, client, user_id, session_id, &self.steps).await
    }

    /// Run this flow with an explicit error strategy.
    ///
    /// 默认行为等价于 [`FlowErrorStrategy::ContinueOnError`]，即某一步骤失败时继续
    /// 执行后续步骤；当你需要“出错即终止”语义时，可以传入
    /// `FlowErrorStrategy::StopOnError`。
    pub async fn run_with_strategy<S, C>(
        &self,
        app: &AdkApp<S>,
        client: &C,
        user_id: &str,
        session_id: &str,
        strategy: FlowErrorStrategy,
    ) -> Vec<AdkResult<FlowStepResult>>
    where
        S: SessionService,
        C: ChatCapability + Sync,
    {
        run_flow_with_strategy(app, client, user_id, session_id, &self.steps, strategy).await
    }
}

/// Run a sequence of flow steps against an app and client.
///
/// - All steps share the same `user_id` / `session_id`.
/// - Non-streaming API is used (`AdkApp::run_text`) so each step produces a
///   full list of events.
/// - The resulting vector preserves the order of `steps`.
pub async fn run_flow<S, C>(
    app: &AdkApp<S>,
    client: &C,
    user_id: &str,
    session_id: &str,
    steps: &[FlowStep],
) -> Vec<AdkResult<FlowStepResult>>
where
    S: SessionService,
    C: ChatCapability + Sync,
{
    run_flow_with_strategy(
        app,
        client,
        user_id,
        session_id,
        steps,
        FlowErrorStrategy::ContinueOnError,
    )
    .await
}

/// Run a sequence of flow steps with an explicit error strategy.
pub async fn run_flow_with_strategy<S, C>(
    app: &AdkApp<S>,
    client: &C,
    user_id: &str,
    session_id: &str,
    steps: &[FlowStep],
    strategy: FlowErrorStrategy,
) -> Vec<AdkResult<FlowStepResult>>
where
    S: SessionService,
    C: ChatCapability + Sync,
{
    let mut out = Vec::with_capacity(steps.len());
    let mut history: Vec<HistoryItem> = Vec::new();

    'outer: for step in steps {
        let resolved_input = render_input_template(&step.input, &history);
        let events_res = app
            .run_text(client, user_id, session_id, &resolved_input)
            .await;

        match events_res {
            Ok(events) => {
                let final_text = final_text_from_events(&events);
                history.push(HistoryItem {
                    step_name: step.name.clone(),
                    final_text,
                });
                out.push(Ok(FlowStepResult {
                    step_name: step.name.clone(),
                    events,
                }));
            }
            Err(e) => {
                out.push(Err(e));
                if matches!(strategy, FlowErrorStrategy::StopOnError) {
                    break 'outer;
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_all_previous_and_by_step() {
        let history = vec![
            HistoryItem {
                step_name: "a".to_string(),
                final_text: Some("A1".to_string()),
            },
            HistoryItem {
                step_name: "b".to_string(),
                final_text: Some("B1".to_string()),
            },
        ];

        let tpl = "Summary:\n{{all_previous}}\n\nFrom a: {{step:a}}\nFrom index2: {{step_index:2}}";
        let rendered = render_input_template(tpl, &history);

        assert!(rendered.contains("Step a:\nA1"));
        assert!(rendered.contains("Step b:\nB1"));
        assert!(rendered.contains("From a: A1"));
        assert!(rendered.contains("From index2: B1"));
    }

    #[test]
    fn template_unresolved_placeholders_are_kept() {
        let history = vec![HistoryItem {
            step_name: "only".to_string(),
            final_text: Some("X".to_string()),
        }];

        let tpl = "Unknown: {{step:missing}} and {{step_index:5}} and {{all_previous}}";
        let rendered = render_input_template(tpl, &history);

        // Known placeholder is expanded.
        assert!(rendered.contains("Step only:\nX"));
        // Unknown placeholders remain.
        assert!(rendered.contains("{{step:missing}}"));
        assert!(rendered.contains("{{step_index:5}}"));
    }
}
