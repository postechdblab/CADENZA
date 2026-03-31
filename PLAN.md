# PLAN

## Completed Milestones

### 6. Measurement Pipeline Fixes ✅
- Azure adapter: cost estimation from token counts via pricing table
- Azure adapter: estimated_latency_sec populated from per-request latencies
- Cache: per-request cost stored in _CachedResponse, replayed on hit
- BO optimizer: failed plans return cost=inf, latency=inf (not 0)
- EmbeddingAdapterResource: estimated_latency tracking added
- Pricing table extracted to shared adapters/pricing.py

### 5. sem_join Pipeline Quality ✅
- Instruction wrapping: "Each row contains a pair... Keep only rows where: {instruction}"
- Sample-based plan validation with canary row (rejects passthrough plans)
- Tunable FILTER thresholds: LLM uses ${var} + tune dict for score-based filters
- Result: Q=0.9412 (was 0.0~0.6154), cost/latency properly tracked

### 4. Data-Aware Logical Planning ✅
- SamplePolicyRegistry: modality-aware rendering (text truncate+tag, image metadata, numeric as-is)
- Orchestrator passes 3 sample rows to LLM during planning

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

---

## Azure Live 테스트 현황

| 테스트 | 상태 |
|--------|------|
| test_live_sem_filter | PENDING |
| test_live_sem_map | PENDING |
| test_live_sem_join | **PASS** (Q=0.9412) |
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
