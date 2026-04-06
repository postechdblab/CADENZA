# PLAN

## Current Status: Stable ✅

6개 sem_* 연산 모두 동작. 4개는 파이프라인 최적화, 2개는 direct LLM.
다음 단계: SemBench 실험.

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

## Azure Live 테스트 현황 (2026-04-05)

| 테스트 | Pass Rate | Avg Q | Avg LLM% |
|--------|-----------|-------|----------|
| sem_filter | 5/5 | 0.96 | 18% |
| sem_map | 5/5 | 0.99 | 6% |
| sem_join | 5/5 | 0.90 | 11% |
| sem_extract | 5/5 | 0.96 | 5~100% |
| sem_filter_images | 5/5 | 0.95 | 80% |
| sem_map_images | 5/5 | 0.90 | 53% |
| sem_join_images | 5/5 | 1.00 | 77% |

이미지 LLM 비율(80%, 77%)은 cross-modal 특성상 본질적으로 높음.
sem_extract LLM% 편차(5~100%)는 topic 등 주관적 태스크의 oracle GT 변동에 의한 본질적 편차.

---

## SemBench 실험

- 벤치마크 repo: `/root/sembench` (clone of `rntlqvnf/SemBench-CADENZA`)
- 5개 시나리오: Movie, E-Commerce, BioDEX, Animals, MMQA (총 25 queries)
- 비교 대상: LOTUS, Palimpzest, ThalamusDB, DocETL, AFlow 등
- 실행: `python3 src/run.py --systems cadenza --use-cases <scenario> --model azure/gpt-4.1`
- 결과: `files/{scenario}/raw_results/`, `files/{scenario}/metrics/`
- 분석: `scripts/analysis.py`, 시각화: `src/plot.py`

---

## Open Issues

### sem_agg / sem_topk 파이프라인
- sem_agg: GT 합성이 task 자체와 동일 (순환 문제). direct LLM(tree-reduce) 유지.
- sem_topk: ranking 기준이 주관적, 자동 평가 불가. direct LLM(pairwise comparison) 유지.
- 두 operation 모두 파이프라인 최적화의 실익이 불명확 — open.

---

## Completed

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
