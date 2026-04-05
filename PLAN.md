# PLAN

## Current Status: Stable ✅

6개 sem_* 연산 모두 동작. 4개는 파이프라인 최적화, 2개는 direct LLM.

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

---

## Open Issues

### sem_extract LLM% 편차 (5~100%)
- constrained field(`["battery", "camera", ...]`)에서 planner가 가끔 OpTextQA 등 부적합한 operator 선택 → LLM 100%
- OpTextCls 선택 시 LLM 5~10%, OpTextQA/OpTextSenti 선택 시 50~100%
- 방향: constrained field instruction에서 classification operator를 더 강하게 유도, 또는 operator 힌트 제공

### sem_agg / sem_topk 파이프라인
- sem_agg: GT 합성이 task 자체와 동일 (순환 문제). direct LLM(tree-reduce) 유지.
- sem_topk: ranking 기준이 주관적, 자동 평가 불가. direct LLM(pairwise comparison) 유지.
- 두 operation 모두 파이프라인 최적화의 실익이 불명확 — open.

---

## Completed

### sem_extract 파이프라인 ✅
- 필드별 독립 sem_map 파이프라인으로 분해
- API: `list` = constrained domain (cascade 활용), `str` = free-form
- Oracle 순차 합성 → pipeline 병렬 실행
- per-call PhysicalPlanner로 config 전달 정비

### Config 정비 ✅
- `_run_pipeline`에서 per-call PhysicalPlanner 생성 (shared state 제거)
- `enable_symbolic` 제거 → `planning_lm` 유무로 자동 결정
- `optimization_profile` API: quality/balanced/cost/fast preset + w_* override
- 모든 operation의 direct exec 경로에서 report 저장 지원

### Legacy 정리 ✅
- bind/op_params 필드 완전 제거 → params 통합
- FILTER legacy string path 제거 → expression tree only
- 미사용 image_classification_resource.py 제거

### Symbolic Stage 동적 합성 ✅
- 3-stage cascade: symbolic(코드) → specialized(ML) → general_purpose(LLM)
- `LogicalOpSpec.symbolic_mode`: binary / score / none
- sem_filter에서 79% rows를 코드로 처리 (cost=0)
- Router/symbolic 캐시: operator 단위 재활용, thread-safe

### Operator Model Upgrade ✅
| 연산자 | Before | After |
|---|---|---|
| OpTextNER | WikiNeural (4 types) | GLiNER (open-vocab) |
| OpTextQA | roberta-base-squad2 | deberta-v3-large-squad2 |
| OpTextKeyphrase | KBIR-Inspec | KBIR-OpenKP |
| OpTextSum | BART-large-CNN | PEGASUS-CNN/DailyMail |
| OpTextTox | ToxicBERT | RoBERTa toxicity (AUC 0.98) |
| OpTextCoref | f-coref | lingmess-coref (F1 81.4%) |
| OpTextRew | T5-base grammar | FLAN-T5-large grammar |
| OpTextRelEx/Event | REBEL-large | mREBEL-large (400 relations, 18 languages) |
| OpTextTrans | NLLB-600M | NLLB-1.3B |
| OpImageCls | CLIP ViT-B/32 | SigLIP-so400m (LLM 100%→17%) |
| OpImageSim | CLIP ViT-B/32 | SigLIP-so400m |
| OpImageEmbed | CLIP ViT-B/32 | SigLIP-so400m |
| OpImageObj | YOLOv8 (미구현) | GroundingDINO (open-vocab) |

### 이전 완료 항목
- OpImageTextSim (Cross-Modal Join) ✅
- OpImagePairScore 제거 ✅
- Enum Contract 강제 ✅
- Logging 통합 ✅
- Sample Execution Validation ✅
- Router Prompt 개선 ✅
- Reasoning-Based Plan Diversity ✅
- Unified Params + Expression Tree ✅
- All Operators Read from df Columns ✅
- BO FILTER tune 수집, early-stop 제거 ✅
- Plan signature dedup + rejection feedback ✅
