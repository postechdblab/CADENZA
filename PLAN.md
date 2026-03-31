# PLAN

## Completed Milestones

### 4. Data-Aware Logical Planning ✅
- SamplePolicyRegistry: modality-aware rendering (text truncate+tag, image metadata, numeric as-is)
- Orchestrator passes 3 sample rows to LLM during planning
- LLM sees data characteristics (HTML, long text, images) and plans accordingly

### 3. Binary Operator Router ✅
- Data contract includes PAIR/relationship hint for binary operators (2+ bindings)
- LLM synthesizes relationship-based features (overlap, length ratio, etc.)

### 2. Qualified Column References (output_prefix) ✅
- Every CATALOG node must have output_prefix (enforced by MISSING_PREFIX validator)
- ColumnOracle applies prefix; execution engine renames at runtime

### 1. SemFilter/SemMap/SemJoin 목표 성능 달성 ✅
- sem_filter: 100% recall, 5% LLM, Q=1.000
- sem_map: 100% accuracy, 5% LLM, Q=1.000
- sem_join: 200/400 pairs, 94% precision
- 12 issues fixed (see git history)

---

## Azure Live 테스트 현황

| 테스트 | 상태 |
|--------|------|
| test_live_sem_filter | PENDING |
| test_live_sem_map | PENDING |
| test_live_sem_join | PENDING |
| test_live_sem_extract | PASS |
| test_live_sem_agg | PASS |
| test_live_sem_topk | PASS |
| test_live_adapter_generate | PASS |
| test_live_adapter_batch | PASS |
| test_live_binary_router_synthesis | PASS |

---

## 벤치마크

```bash
python scripts/benchmark_sem_filter.py              # 두 시나리오 모두
python scripts/benchmark_sem_filter.py --scenario 1  # 배터리 (쉬움)
python scripts/benchmark_sem_filter.py --scenario 2  # 추천 의도 (어려움)
python scripts/benchmark_sem_filter.py --dry-run     # 설정 확인만
```

---

## Known Issues

### sem_map
- `_INTERNAL_MAP_COL = "map_output"`: Orchestrator가 이 컬럼명을 기대하지만 CATALOG operator는 자체 output 컬럼명 사용

### sem_join
- sem_join은 내부적으로 sem_filter를 호출 → sem_filter가 선행 조건
- `orchestrator.py`: sem_join에서 `CadenzaConfig.default()` 대신 `self.config` 사용해야 함
