# PLAN

## Next: Operator Model Upgrade

### OpTextSim — Domain-Agnostic Cross-Encoder
현재: `cross-encoder/stsb-roberta-large` (STS benchmark 특화, cross-domain 약함)
변경: `BAAI/bge-reranker-v2-m3` (범용, 다국어, cross-domain 강함)

### OpTextPairScore — 제거
OpTextSim과 역할 중복. 대칭/비대칭은 모델 선택의 차이이지 별도 operator가 아님.

### OpTextSim vs OpTextRelevance — 의도적 차이

**OpTextSim**: "이 두 텍스트가 얼마나 비슷한가?"
- 질문: A와 B의 의미적 거리
- 판단 기준: 텍스트 자체에 내재 (외부 criterion 없음)
- 수학적: `f(A, B) → score ∈ [0, 1]`
- params: `{left, right}`
- 예: "happy dog" ↔ "joyful puppy" → 0.92

**OpTextRelevance**: "이 텍스트가 이 기준에 해당하는가?"
- 질문: A가 criterion C를 만족하는지
- 판단 기준: 외부에서 주어진 criterion
- 수학적: `f(A | C) → relevant: bool, score ∈ [0, 1]`
- params: `{input, query}`
- 예: input="battery dies by noon" + query="battery complaint" → relevant=True

**핵심 차이**: Sim은 **비교**, Relevance는 **판단**.
Sim은 두 텍스트만 보고 답이 결정됨. Relevance는 같은 텍스트라도
criterion이 다르면 답이 달라짐.

**"두 텍스트가 특정 기준에 관해 관련있는가?"** (ternary)는
Relevance unary 두 번으로 분해:
```
OpTextRelevance(input=left, query=criterion) → relevant_left
OpTextRelevance(input=right, query=criterion) → relevant_right
FILTER(relevant_left AND relevant_right)
```

### OpTextSim — 모델 업그레이드
현재: `cross-encoder/stsb-roberta-large` (STS benchmark 특화)
변경: `BAAI/bge-reranker-v2-m3` (범용 cross-domain)

### OpTextRelevance — 3-Stage Cascade
현재: NLI DeBERTa → LLM (2-stage)
변경: Embedding cosine → NLI DeBERTa → LLM (3-stage)
- Stage 0 (cheap): BGE-M3 embedding cosine — input과 query를 embed, 빠른 proxy
- Stage 1 (medium): NLI DeBERTa — criterion as hypothesis, 정밀 판단
- Stage 2 (expensive): LLM — 완전한 추론

Expression params로 query가 유연:
- `query: "battery complaint"` → literal criterion (sem_filter)
- `query: {"col": "left_description"}` → per-row dynamic criterion (sem_join)
- `query: {"fn": "concat", ...}` → expression criterion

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
