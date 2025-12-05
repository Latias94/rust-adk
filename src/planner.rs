//! Lightweight helpers related to "planning" style instructions.
//!
//! 当前我们没有完整复刻 Python ADK 的 `BasePlanner` / `PlanReActPlanner`，但可以通过
//! 一些预置的指令模板，让某个 Agent 以「先规划、再行动」的方式工作。
//!
//! 本模块提供的 helper 主要用于构造这样的系统指令，而不介入底层 request/response 结构。

/// 返回一个简化版的 Plan‑Re‑Act 风格系统指令。
///
/// 该指令约束模型按照「先规划、再行动、最后给出答案」的流程来思考，并使用若干标签
/// 标记不同阶段的文本，便于人类或上层逻辑理解：
///
/// - `/*PLANNING*/`：自然语言规划内容
/// - `/*REPLANNING*/`：在需要调整计划时的重新规划
/// - `/*REASONING*/`：基于当前状态的推理与下一步建议
/// - `/*ACTION*/`：需要调用的工具或执行的操作（可选）
/// - `/*FINAL_ANSWER*/`：最终给用户的答案
///
/// 注意：
/// - 该模板仅通过提示词约束模型行为，并不依赖 provider 的内置思考/thinking 能力；
/// - Rust ADK 当前不会自动解析这些标签，它们主要用于提高回答结构化程度，
///   如有需要可以在上层通过 `ResponseProcessor` 或业务逻辑进一步解析。
pub fn plan_react_instruction() -> &'static str {
    const PLANNING_TAG: &str = "/*PLANNING*/";
    const REPLANNING_TAG: &str = "/*REPLANNING*/";
    const REASONING_TAG: &str = "/*REASONING*/";
    const ACTION_TAG: &str = "/*ACTION*/";
    const FINAL_ANSWER_TAG: &str = "/*FINAL_ANSWER*/";

    // 这里的内容参考了 Python ADK 中 `PlanReActPlanner` 的指令模板，并做了简化与中文化。
    // 为了方便维护，我们用占位符常量拼接。
    Box::leak(format!(
        concat!(
            "你是一名需要先规划再行动的智能助手。在回答用户问题时，请严格遵循下列流程：\n\n",
            "1. 在 {planning_tag} 标签下给出自然语言规划，说明你打算如何分步解决问题；\n",
            "2. 在 {action_tag} 标签下给出需要执行的操作或工具调用（如果有），可以穿插在推理之间；\n",
            "3. 在 {reasoning_tag} 标签下总结当前进展，并思考下一步应做什么；\n",
            "4. 最终在 {final_answer_tag} 标签下给出面向用户的最终答案。\n\n",
            "如果执行过程中发现原计划不可行，请在 {replanning_tag} 标签下给出重新规划，并据此继续行动。\n\n",
            "具体要求：\n",
            "- 规划部分（{planning_tag}）应覆盖用户问题的主要方面，并拆分为若干可执行的步骤；\n",
            "- 推理部分（{reasoning_tag}）应基于工具输出和当前状态，总结已知信息，并明确下一步；\n",
            "- 行动部分（{action_tag}）如需调用工具，请用清晰、可执行的方式描述调用意图（具体调用格式由宿主系统决定）；\n",
            "- 最终答案部分（{final_answer_tag}）应使用自然、简洁的中文直接回答用户问题，如无法完成，则说明原因并提出澄清问题。\n\n",
            "在任何时候，如果你需要更多信息，一定要在规划或推理中说明你需要用户补充什么。\n"
        ),
        planning_tag = PLANNING_TAG,
        replanning_tag = REPLANNING_TAG,
        reasoning_tag = REASONING_TAG,
        action_tag = ACTION_TAG,
        final_answer_tag = FINAL_ANSWER_TAG,
    ).into_boxed_str())
}
