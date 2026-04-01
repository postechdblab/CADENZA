# PLAN

## Unified Params — Implementation Status

### Completed Steps

| Step | 내용 | 상태 |
|------|------|------|
| 1 | eval_expr: ExprCol, ExprTune, 비교/논리 연산자 | ✅ |
| 2 | CatalogNode params + Engine resolution | ✅ (backward compat) |
| 3 | FILTER expression tree (dual path) | ✅ (backward compat) |
| 4 | SORT/JOIN/REDUCE 등 {"col": "X"} | ✅ (backward compat) |
| 5 | Operator execute(df, rm) 시그니처 | 미구현 (나중에) |
| 6 | Prompt + Validator 업데이트 | ✅ |
| 7 | Rules + compiler 마이그레이션 | ✅ |

### 현재 상태
- LLM이 새 format (`params` with `{"col": "X"}`) 으로 plan 생성 확인
- 모든 기존 테스트 통과 (2174개)
- Legacy `bind`/`op_params`도 계속 동작 (backward compat)
- Step 5 (operator 시그니처 변경)은 별도 세션에서 진행

### 남은 작업
- Step 5: 모든 operator `execute(df, params, rm)` → `execute(df, rm)`
- Legacy `bind`/`op_params` 필드 최종 제거
- FILTER를 pandas eval에서 expression tree로 완전 전환 (현재 dual path)

---

## Image Cross-Modal Join Bugs

test_live_sem_join_images:
1. ~~KeyError: 'answer'~~ → params 통합으로 해결
2. ~~Validator dtype 불일치~~ → params 통합의 binding 검증으로 해결
3. Router unhashable type — image 컬럼에서 hash 시도 (별도 수정 필요)

---

## Completed Milestones

### 10. Unified Params (bind + op_params → params) ✅
### 9. Image sem_map oracle fix ✅
### 8. Image Pipeline Fixes ✅
### 7. Measurement Pipeline Fixes ✅
### 6. sem_join Pipeline Quality ✅ (Q=0.94)
### 5. Data-Aware Logical Planning ✅
### 4. Binary Operator Router ✅
### 3. Qualified Column References (output_prefix) ✅
### 2. SemFilter/SemMap/SemJoin 목표 성능 달성 ✅

---

## Azure Live 테스트 현황

| 테스트 | 상태 |
|--------|------|
| test_live_sem_filter | **PASS** (Q=1.0) |
| test_live_sem_map | **PASS** (Q=0.95) |
| test_live_sem_join | **PASS** (Q=0.94) |
| test_live_sem_filter_images | **PASS** (Q=0.8) |
| test_live_sem_map_images | **PASS** (Q=1.0) |
| test_live_sem_join_images | **FAIL** (cross-modal bugs) |
| test_live_sem_extract | PASS |
| test_live_sem_agg | PASS |
| test_live_sem_topk | PASS |
| test_live_adapter_generate | PASS |
| test_live_adapter_batch | PASS |
| test_live_binary_router_synthesis | PASS |
