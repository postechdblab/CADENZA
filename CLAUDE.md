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

## Current Milestone & Status
See `PLAN.md` for the current milestone, task breakdown, and progress.

## Code Standards
- All code and comments must be written in **English**.
- Follow existing python patterns in the codebase.
- Do not add new dependencies without explicit discussion.
