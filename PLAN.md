# PLAN

## Next: Unified Params (bind + op_params → params)

### Motivation
현재 `bind`(mutable, 컬럼 참조)와 `op_params`(immutable, 상수)가 분리되어 있음.
하지만 `OpImageVQA.question`처럼 행별로 달라져야 하는 파라미터가 있으면
현재 구조로 표현 불가 — LLM이 `op_params`에 `${desc}` 같은 컬럼 참조를 시도함.

### Design: 통합 params with expression support

**Plan format:**
```json
// 현재
{"bind": {"image": "left_image"}, "op_params": {"question": "What animal?"}}

// 통합 후
{"params": {"image": "left_image", "question": "What animal?"}}

// Expression 가능
{"params": {"image": "left_image", "question": {"fn": "concat", "args": ["Does ", "desc_col", " fit?"]}}}
```

**Expression 해석 규칙** (기존 `eval_expr` 재사용):
- `"col_name"` → df에 컬럼 있으면 컬럼 참조, 없으면 리터럴 문자열
- `{"fn": "concat", "args": [...]}` → ExprCall (행별 evaluate)
- `["CAT", "DOG"]`, `0.5`, `true` → 리터럴 (모든 행 동일)

**Engine 변경:**
```python
# CATALOG 실행 시
working_df = df.copy()
for slot, expr in node.params.items():
    working_df[slot] = eval_expr(df, expr)  # 전부 df 컬럼으로
op.execute(working_df, rm)  # params 인자 제거
```

리터럴도 df에 넣지만 pandas가 broadcast하므로 메모리 오버헤드 없음.

**Operator Spec:**
```python
LogicalOpSpec(
    params={
        "image": ParamSpec(dtype="image", required=True),
        "question": ParamSpec(dtype="string", required=True),
        "labels": ParamSpec(dtype="string_list", required=False),
    },
)
```
`bindings` + `const_params` → `params`로 통합.

**CatalogNode:**
```python
class CatalogNode(NodeBase):
    params: Dict[str, Any]       # expression 허용
    tune: Dict[str, TuneSpec]    # BO 파라미터는 별도 유지
    output_prefix: Optional[str]
```

**변경 범위:**
- `common/logical.py`: CatalogNode에서 bind + op_params → params
- `execution/engine.py`: CATALOG 실행 시 eval_expr로 params resolve
- `execution/plan_validator.py`: bind slot 검증 → params key 검증
- `catalog/catalog.py`: LogicalOpSpec.bindings + const_params → params
- `planner/logical/prompt.py`: operator reference 형식 변경
- `planner/physical/compiler.py`: data_contract 형식 변경
- 모든 operator: `execute(df, params, rm)` → `execute(df, rm)`
- 모든 테스트: plan JSON 형식 + operator 호출 시그니처
- MockLMAdapter: 생성하는 plan JSON 형식

---

## Current: Image Cross-Modal Join Bugs

test_live_sem_join_images 실패. 발견된 이슈:
1. ~~KeyError: 'answer'~~ → params 통합으로 근본 해결 예정
2. Validator가 binding dtype 불일치를 안 잡음 (image slot에 string 컬럼 바인딩)
3. Router unhashable type — image 컬럼에서 hash 시도

---

## Completed Milestones

### 9. Image sem_map oracle fix ✅
- Oracle prompt contamination: filter의 "true/false"가 map 응답에 섞임 → prompt_text 인자 분리
- Result: Q=0.0 → Q=1.0

### 8. Image Pipeline Fixes ✅
- Bug 1: Oracle multimodal — PIL images sent as base64 ImageContent
- Bug 2: CrossModalProxyRule — conversion node gets output_prefix
- Bug 3: Router verification — synthesized mock data with correct dtypes
- Bug 4: LLMAdapterResource auto-converts PIL Images to multimodal messages
- OpImageCls/OpImageObj label normalization to UPPER_SNAKE_CASE
- OpImageCls min 2 labels enforced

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
