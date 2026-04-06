# PLAN

## Current Status: Stable ✅ + SemBench 연동 완료

6개 sem_* 연산 모두 동작. SemBench 벤치마크 연동 완료.
현재 단계: SemBench 실험 실행 (큰 scale_factor).

---

## Pipeline Support

| Operation | Pipeline | Direct LLM | 비고 |
|---|---|---|---|
| sem_filter | ✅ | fallback | cascade, BO 최적화 |
| sem_map | ✅ | fallback | cascade, BO 최적화 |
| sem_join | ✅ | - | sem_filter 경유 |
| sem_extract | ✅ | fallback | 필드별 sem_map 분해, 병렬 실행 |
| sem_agg | - | ✅ only | GT 합성 = task 자체 (순환 문제) |
| sem_topk | - | ✅ only | ranking 기준 주관적, 평가 불가 |

## SemBench 연동 현황

벤치마크 repo: `/root/sembench` (github: `rntlqvnf/SemBench-CADENZA`)
cadenza는 `pip install -e /app`으로 editable 설치.

### Runner 구조 (구현 완료)

```
GenericLotusRunner (LOTUS LM + Azure AD 인증)
  ├── GenericCadenzaRunner    → LotusConnector → Cadenza pipeline
  ├── GenericAFlowRunner      → run_aflow_pipeline (MCTS 코드 탐색)
  ├── GenericDyFlowRunner     → run_dyflow_pipeline (LLM 반복 설계)
  └── GenericCoarseRunner     → 27 preset baseline (reviewer O2 대응)
```

### 테스트 결과 (movie Q1, scale_factor=20)

| System | Rows | Time | Cost |
|--------|------|------|------|
| Cadenza (LOTUS fallback, threshold=300) | 3 | 1.5s | $0.006 |
| Cadenza (pipeline, threshold=0) | 4 | 165s | $0.201 |
| DyFlow | 2 | 30s | $0.179 |
| AFlow | 7 | 140s | $0.306 |
| Coarse HHH (LLM 100%) | 3 | 2.5s | $0.006 |
| Coarse LLL (embedding 100%) | 0 | 3.3s | $0 |

### LotusConnector 수정사항 (cadenza/connectors/lotus.py)

- `cadenza.catalog.operators`로 import 수정 (registration → operators)
- `CADENZA_CATALOG` 싱글턴 사용 (빈 CadenzaCatalog() 대신)
- `ResourceManager` + `ClientRegistry`로 LLM adapter 등록 (cascade general_purpose stage용)
- `InMemoryLLMCache.clear()` 추가 (쿼리간 독립 비용 측정)
- Partial report 저장 (execution 실패 시에도)

### DyFlow/AFlow 수정사항

- `_get_latest_code_from_context` 수정: state.actions 우선 검색, metadata prefix 제거
- safety check: `\bfrom\b` → `\bfrom\s+\w+...\s+import\b` (정상 코드 차단 방지)
- `return_state=True` 옵션 추가 (pipeline 결과 + state info 반환)
- runner에서 oracle GT 합성 + index-based evaluator 설정

---

## Coarse Discrete Baseline (Reviewer O2)

27개 preset: (Quality, Latency, Cost) × (H, M, L)

- Q축 → LLM 모델: gpt-4.1 / mini / nano
- L+C축 → LLM 비율 (0~100%), 나머지는 embedding(filter/join) 또는 fallback model(map/extract)
- 실행: `python3 run.py --systems coarse --runner-args preset=HMM`

구현된 연산: sem_filter, sem_map, sem_join, sem_extract
구현된 시나리오: movie (Q1~Q10), ecomm

---

## Open Issues

### sem_agg / sem_topk 파이프라인
- sem_agg: GT 합성이 task 자체와 동일 (순환 문제). direct LLM(tree-reduce) 유지.
- sem_topk: ranking 기준이 주관적, 자동 평가 불가. direct LLM(pairwise comparison) 유지.

---

## Completed

- SemBench 연동: LotusConnector + runner 4종 + coarse baseline ✅
- sem_extract 파이프라인 (필드별 sem_map 분해, 병렬 실행) ✅
- Config 정비 (per-call PhysicalPlanner, optimization_profile API) ✅
- Legacy 정리 (bind/op_params → params 통합, expression tree only) ✅
- Symbolic Stage 동적 합성 (3-stage cascade, symbolic_mode) ✅
- Operator Model Upgrade (GLiNER, SigLIP, GroundingDINO 등 14종) ✅
- LOTUS Connector (monkey-patch, auto_wrap_lm, fallback) ✅
- Cross-Modal 지원 (OpImageTextSim, SigLIP 기반) ✅
- Logging 통합, Sample Execution Validation ✅
- Router Prompt 개선, Plan Diversity, Plan Dedup ✅
- Unified Params + Expression Tree ✅
- BO tune 수집, early-stop 제거 ✅
