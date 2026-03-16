"""
baselines/dyflow/templates.py
─────────────────────────────
Prompt templates for DyFlow designer, operators, and summarizer.
"""
from __future__ import annotations

# =============================================================================
# Stage Subgraph JSON Schema (for designer prompt)
# =============================================================================

STAGE_JSON_SCHEMA = """\
{{
  "stage_id": "stage_N",
  "stage_description": "One-sentence description of this stage's goal",
  "operators": [
    {{
      "operator_id": "op_N_1",
      "operator_description": "What this operator does",
      "params": {{
        "instruction_type": "OPERATOR_TYPE",
        "input_keys": ["original_problem", "act_X"],
        "output_key": "act_Y",
        "input_usage": "How to use the inputs for this task"
      }}
    }}
  ]
}}
"""

# =============================================================================
# Designer Prompt
# =============================================================================

DESIGN_STAGE_PROMPT = """\
You are a workflow stage designer for a semantic data processing system.
Your task is to design the next execution stage based on the current state.

## Problem
{problem_description}

## Available Tools (for code generation)
{tool_descriptions}

## Current State
{state_summary}

## Multi-Objective Optimization
You must optimize for THREE objectives simultaneously:
- Quality (weight={wq}): Maximize F1/accuracy on validation data
- Cost (weight={wc}): Minimize LLM API cost (scales with full dataset)
- Latency (weight={wt}): Minimize execution time

Reward formula: reward = wq*quality - wc*log(1+cost) - wt*log(1+latency)

Current best: reward={best_reward} (q={best_q}, c=${best_c}, t={best_t}s)
Cost scale: validation={val_rows} rows -> full={full_rows} rows

Optimization guidelines:
- If quality is low -> use REFINE_ANSWER to improve prompt/logic
- If cost is high -> use REFINE_ANSWER to switch to cheaper tools or batch ops
- If both quality and cost are acceptable -> use ORGANIZE_SOLUTION to finalize
- Always TEST_CODE after GENERATE_ANSWER or REFINE_ANSWER

Strict hill-climbing rule:
- If the latest TEST_CODE reward is LOWER than the previous best, you MUST use REFINE_ANSWER \
to either rollback to the previous approach or try a fundamentally different tool combination.
- Do NOT call ORGANIZE_SOLUTION unless the current best reward is satisfactory.
- "Satisfactory" means: quality >= 0.7 AND scaled cost is within reasonable budget.

## Available Operator Types
1. DECOMPOSE_PROBLEM: Break the instruction into 2-4 sub-tasks. Do not solve.
2. GENERATE_PLAN: Create a 2-4 step plan for processing the data. Do not solve.
3. GENERATE_ANSWER: Generate a complete workflow function `workflow(df, rm) -> pd.DataFrame`.
4. REFINE_ANSWER: Improve an existing workflow based on quantitative feedback (quality/cost/latency).
5. REVIEW_SOLUTION: Evaluate TEST_CODE metrics. Verdict: accept/minor_issues/major_issues/reject.
6. SELF_CONSISTENCY_ENSEMBLE: Generate multiple workflow variants and select the best by reward.
7. TEST_CODE: Execute workflow on validation data -> measure quality, cost, latency, reward.
8. ORGANIZE_SOLUTION: Finalize the best workflow code. Must be the ONLY operator in its stage. \
Triggers termination.

## Design Rules
- Include 2-4 operators per stage
- Use naming: stage_N for stage_id, op_N_M for operator_id, act_X for output_key
- Reference prior outputs via input_keys (e.g., ["original_problem", "act_0"])
- ORGANIZE_SOLUTION must be alone in its stage
- The workflow function signature: `def workflow(df: pd.DataFrame, rm) -> pd.DataFrame`
- Use `tool = rm.get("<TOOL_NAME>")` to access tools

## Output Format (JSON only, no markdown, no explanation)
{json_schema}
"""

# =============================================================================
# Operator Prompts
# =============================================================================

OPERATOR_PROMPTS = {
    "DECOMPOSE_PROBLEM": """\
You are decomposing a data processing task into sub-tasks.

Context from previous steps:
{context}

Guidance: {guidance}

Break the problem into 2-4 concrete sub-tasks. Do NOT solve them.
For each sub-task, describe what needs to be done and which tools might be useful.
""",

    "GENERATE_PLAN": """\
You are creating a step-by-step plan for a data processing workflow.

Context from previous steps:
{context}

Guidance: {guidance}

Create a 2-4 step actionable plan. Do NOT write code yet.
For each step, specify:
- What tool(s) to use
- What columns to process
- Expected output format
Consider cost efficiency: prefer cheaper/specialized tools over expensive LLM calls.
""",

    "GENERATE_ANSWER": """\
You are writing a data processing workflow function.

Context from previous steps:
{context}

Guidance: {guidance}

Write a Python function with this exact signature:
def workflow(df: pd.DataFrame, rm) -> pd.DataFrame:
    # Use rm.get("<TOOL_NAME>") to access tools
    # tool.predict_batch(pd.DataFrame(..., index=df.index)) for batch processing
    # Return a DataFrame matching the output schema
    ...

Hard rules:
- Use ONLY tools listed in the problem description (exact names).
- No imports. No files. No network. No subprocess. No eval/exec.
- Use pandas vectorized ops; DO NOT loop per-row for LLM calls.
- Prefer cheaper/specialized tools when possible.
- If this is filter-like (input schema == output schema), produce a boolean column `_keep` \
then return df[df["_keep"]].

Output ONLY the Python code. No markdown fences. No explanations.
""",

    "REFINE_ANSWER": """\
You are improving an existing data processing workflow based on quantitative feedback.

Context from previous steps (includes TEST_CODE metrics):
{context}

Guidance: {guidance}

The previous workflow's metrics are in the context. Based on these numbers:
- If quality is too low: improve the prompt, add validation steps, or use a better tool.
- If cost is too high: switch to cheaper tools, reduce per-row LLM calls, use batch operations.
- If latency is too high: simplify the pipeline, remove unnecessary steps.

Output ONLY the improved Python code (same signature: `def workflow(df, rm) -> pd.DataFrame`).
No markdown fences. No explanations.
""",

    "REVIEW_SOLUTION": """\
You are evaluating a workflow execution result based on quantitative metrics.

Context (includes TEST_CODE metrics):
{context}

Guidance: {guidance}

Evaluate the workflow based on the measured quality, cost, and latency.
Consider the cost scale factor: validation cost x scale = full dataset cost.

Provide your verdict:
- accept: all objectives are satisfactory
- minor_issues: acceptable but could be improved (specify which objective)
- major_issues: one or more objectives are far from acceptable (specify what to fix)
- reject: workflow failed or produced invalid results

Format:
Verdict: [accept/minor_issues/major_issues/reject]
Analysis: [specific feedback for each objective]
Suggestion: [concrete direction for REFINE_ANSWER if needed]
""",

    "SELF_CONSISTENCY_ENSEMBLE": """\
You are generating ONE of N parallel workflow variants for ensemble selection.

Context from previous steps:
{context}

Guidance: {guidance}

CRITICAL: Use a COMPLETELY DIFFERENT logical approach from other variants.
- Variant ideas: different tool combinations, different column strategies, \
different filtering logic, different batch sizes, symbolic vs LLM-based approaches.
- Each variant must be a complete, standalone `def workflow(df, rm) -> pd.DataFrame`.
- All variants will be executed on validation data and the one with the highest \
reward (quality/cost/latency) will be selected. This is NOT majority vote.

Output ONLY the Python code. No markdown fences. No explanations.
""",

    "TEST_CODE": """\
Execute the workflow code on validation data and measure metrics.
This operator is handled programmatically - no LLM call needed.
""",

    "ORGANIZE_SOLUTION": """\
You are finalizing the best workflow code for production use.

Context from previous steps:
{context}

Guidance: {guidance}

Review all previous workflow attempts and their metrics.
Select and output the BEST workflow code (highest reward).
If a best code already exists in context, output it as-is.

Output ONLY the final Python code. No markdown fences. No explanations.
""",

    "DEFAULT": """\
Context from previous steps:
{context}

Guidance: {guidance}

Follow the instructions carefully and produce the requested output.
""",
}

# =============================================================================
# Summarizer Prompt
# =============================================================================

SUMMARIZE_STAGE_PROMPT = """\
Summarize the following workflow stage execution for the designer.

Rules:
1. For each action: include action ID, operator type, and a ONE-LINE description of what it did.
2. For TEST_CODE results: ALWAYS include the exact metrics: \
quality, cost_usd, latency_s, reward, rows_in, rows_out, scaled_cost_estimate
3. For REVIEW_SOLUTION: include the verdict and the key suggestion.
4. OMIT all generated code - the designer does not need to see code, only metrics and verdicts.
5. For errors: include ONLY the exception type and final error message (1 line max). \
Do NOT include full tracebacks or stack traces.
6. Preserve exact IDs (act_0, act_1, ...) and all numeric values.

Stage Info:
{stage_raw_info}
"""
