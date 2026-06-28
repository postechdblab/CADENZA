## Workflow Rules
- When in doubt about scope or approach, **ask — don't guess.**
- Keep changes small and focused. **One milestone at a time.**
- Before implementing anything, check if a utility or function already exists.
- Prefer editing existing files over creating new ones.
- Always run the relevant test suite after implementation.
- **Never modify a test just because it fails.** Fix the implementation, not the test.

## Testing
```bash
# Fast tests (no model downloads)
pytest tests/ -x -q

# Integration tests (downloads HuggingFace models, slow)
pytest tests/ -x -q -m integration

# Specific module
pytest tests/adapters/ -v
pytest tests/resource/ -v
pytest tests/catalog/ -v
pytest tests/execution/ -v
pytest tests/planner/ -v
pytest tests/evaluator/ -v
pytest tests/e2e/ -v
pytest tests/baselines/ -v
pytest tests/connectors/ -v
```

## System Configuration

`CadenzaConfig` (`cadenza/common/config.py`) is the top-level config, composed of:

| Sub-config | Key fields | Purpose |
|---|---|---|
| `CommonConfig` | `log_path`, `oracle_model`, `sample_size`, `direct_exec_threshold/model` | Logging, oracle, direct-exec bypass |
| `LogicalConfig` | `planning_model`, `b_log`, `b_ref` | LLM planner seed count / refine budget |
| `PhysicalConfig` | `bo_n_trials`, `router_strategy` | BO trials, cascade router strategy |
| `ExecutionConfig` | `batch_size` | Operator batch size |

**`log_path`**: Set `common.log_path` to a directory path. Each pipeline run creates a timestamped subdirectory with `pipeline_report.txt` and `pipeline_report.json` containing full metrics (quality, cost, latency, LLM%, cascade breakdown, etc.).

## Current Milestone & Status
See `PLAN.md` for the current milestone, task breakdown, and progress.

## SemBench Experiments
For benchmark runs (Movie, Ecomm, ...) against LOTUS / Palimpzest / ThalamusDB / DocETL, see:
- `/app/docker/README.md` — `dev-gpu-sembench` compose service, one-time container setup
- `/root/sembench/CLAUDE.md` — runner architecture, CLI, Azure auth, data layout
- `/root/sembench/ENVIRONMENT_SETUP.md` — `setup_from_lock.sh` flow, lockfile regeneration rules

## Code Standards
- All code and comments must be written in **English**.
- Follow existing python patterns in the codebase.
- Do not add new dependencies without explicit discussion.

## Anti-Overfitting Rule (Critical)
When tuning cadenza's operators, prompts, or pipeline logic:
- **NEVER hardcode domain-specific knowledge** (e.g., "e-commerce", "fashion", "primary product"). The fix must work for any domain (medical images, satellite photos, wildlife, etc.).
- **Prefer general methodology** over case-specific hacks: prompt rewriting (strip column references), rejection-class injection (auto-derived from positive labels), image preprocessing (resolution normalization), etc.
- **Test generality**: if a change mentions a specific dataset or query, it's probably overfitting. The right fix should be expressible as a general rule or transformation.
- **Example (bad)**: "Add 'primary product being sold' to oracle prompt" — e-commerce specific.
- **Example (good)**: "Strip `{col_name}` placeholders from oracle instruction since data is provided via multimodal message" — applies to any column-reference-based instruction.

## Sub-Agent Critique Loop (Mandatory for non-trivial changes)
After finishing any non-trivial piece of work — a code change, a planner-rule
tweak, an oracle-sampling heuristic, a new operator, a benchmark result, a
design decision — **get a critique from a review sub-agent before declaring
it done**. Spawn a sub-agent with the Agent tool (e.g. `general-purpose`),
point it at the changed files / `git diff`, and have it answer the four
checks below. Do NOT use Codex for this — it is too slow.

What to ask the sub-agent (in one prompt, tailored to the change):

1. **Overfitting check.** "Does this fix rely on the specific query/dataset
   I tested on (Q10/ecomm/...)? Would it generalize to medical images,
   audio, or text-only queries? Point out anything that smells
   domain-specific."
2. **Better-idea check.** "Is there a cleaner or more principled approach I
   missed? Is this the right layer to fix it at (operator vs planner vs
   execution vs config)?"
3. **Risk check.** "What edge cases could break? What happens at scale, on
   empty inputs, on unusual dtypes, with adversarial labels?"
4. **Redundancy check.** "Does cadenza already have a utility that does
   this? Am I duplicating code?"

**How to apply the sub-agent's reply**:
- Treat the feedback as a **peer review**, not as orders. Integrate the
  points you agree with, push back (or ignore) on ones you don't — and note
  why.
- If it flags overfitting, try to restate the fix as a general rule
  (per the anti-overfitting section above). If you can't, revert.
- If it proposes a better idea that would take substantial extra work,
  surface it to the user rather than silently expanding scope.

**When to skip**: trivial mechanical edits (rename, comment, obvious typo
fix), restoring accidentally-deleted code, or when explicitly told to move
fast. Never skip for:
- changes to the planner prompt or operator catalog (high blast radius),
- changes to oracle/BO/sample-exec logic,
- new public orchestrator API,
- benchmark-result claims.
