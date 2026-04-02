# PLAN

## Next: Operator Model Upgrade

### OpTextSim — Domain-Agnostic Cross-Encoder
현재: `cross-encoder/stsb-roberta-large` (STS benchmark 특화, cross-domain 약함)
변경: `BAAI/bge-reranker-v2-m3` (범용, 다국어, cross-domain 강함)

### OpTextPairScore — 제거
OpTextSim과 역할 중복. 대칭/비대칭은 모델 선택의 차이이지 별도 operator가 아님.

### OpTextRelevance — 3-Stage Cascade 확장
현재:
- Stage 0: NLI DeBERTa (criterion as hypothesis) — cross-domain에서 잘 안 됨
- Stage 1: LLM

변경:
- Stage 0 (cheap): Embedding cosine (BGE-M3) — input과 query를 embed, cosine 비교
  빠르고 저렴, "대충 관련있는가?" 판단
- Stage 1 (medium): NLI DeBERTa — "input이 query를 entail하는가?" 정밀 판단
- Stage 2 (expensive): LLM — 완전한 추론

세 stage 모두 동일 task (criterion-based relevance)를 비용순으로.

Expression params로:
- `query: "battery complaint"` → literal criterion (sem_filter)
- `query: {"col": "left_description"}` → per-row dynamic criterion (sem_join)
- `query: {"fn": "concat", ...}` → expression criterion

### 배경: 왜 Sim/PairScore/Relevance 세 개였나
- Similarity = 두 텍스트의 관계 (criterion 없음)
- PairScore = 비대칭 유사도 (Sim과 거의 동일)
- Relevance = criterion 기반 판단 (NLI/LLM)

결론: Sim + Relevance 두 개로 충분. PairScore 제거.
Sim은 cross-encoder 또는 embed+cosine plan으로 표현 가능하지만,
cross-encoder가 분해 불가한 단일 연산이므로 operator로 유지.

---

## Completed: Reasoning-Based Plan Diversity ✅

## Completed: Unified Params + Expression Tree ✅

## Completed: All Operators Read from df Columns ✅

## Recent Fixes
- BO FILTER tune 수집 (CATALOG only → 전체)
- BO early-stop 제거
- Validator expression tree 지원
- Plan signature dedup + rejection feedback
- Plan dump/load (plan_io.py)

---

## Azure Live 테스트 현황

| 테스트 | 상태 |
|--------|------|
| test_live_sem_filter | **PASS** (Q=0.95) |
| test_live_sem_map | **PASS** (Q=1.0) |
| test_live_sem_join | **PASS** (Q=0.94, 간헐적 pair-only plan 시 Q=0.0) |
| test_live_sem_filter_images | **PASS** (간헐적) |
| test_live_sem_map_images | **PASS** (Q=1.0) |
| test_live_sem_join_images | **FAIL** (cross-modal bugs) |
| test_live_sem_extract | PASS |
| test_live_sem_agg | PASS |
| test_live_sem_topk | PASS |
| test_live_adapter_generate | PASS |
| test_live_adapter_batch | PASS |
| test_live_binary_router_synthesis | PASS |
