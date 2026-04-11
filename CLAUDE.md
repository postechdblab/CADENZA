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
