# PLAN

## Next: Unified Params (bind + op_params → params)

### Motivation
현재 `bind`(mutable, 컬럼 참조)와 `op_params`(immutable, 상수)가 분리되어 있음.
하지만 `OpImageVQA.question`처럼 행별로 달라져야 하는 파라미터가 있으면
현재 구조로 표현 불가 — LLM이 `op_params`에 `${desc}` 같은 컬럼 참조를 시도함.

### Design: 통합 params with explicit expression types

**Plan format:**
```json
// 현재
{"bind": {"image": "left_image"}, "op_params": {"question": "What animal?"}}

// 통합 후 — 리터럴
{"params": {"image": {"col": "left_image"}, "question": "What animal?"}}

// 통합 후 — expression
{"params": {
  "image": {"col": "left_image"},
  "question": {"fn": "concat", "args": ["Does ", {"col": "desc"}, " fit?"]},
  "labels": ["CAT", "DOG"]
}}
```

### Expression 타입 (명시적, 모호함 없음)

| JSON 형태 | 타입 | 예시 |
|-----------|------|------|
| `{"col": "X"}` | 컬럼 참조 | `{"col": "left_image"}` |
| `{"fn": "...", "args": [...]}` | 함수 호출 | `{"fn": "concat", "args": [{"col": "desc"}, " ok?"]}` |
| `"string"` | 리터럴 문자열 | `"What animal is this?"` |
| `0.5`, `true`, `null` | 리터럴 스칼라 | `0.5` |
| `[...]` | 리터럴 리스트 | `["CAT", "DOG"]` |

**규칙:**
- 모든 plain string은 **항상 리터럴**. 컬럼 참조는 반드시 `{"col": "..."}`.
- `{"fn": "..."}` 의 args 안에서도 동일한 규칙 적용 (재귀적).
- 기존 `eval_expr`의 ExprCall/ExprLit 구조를 재사용하되, 문자열의 암시적 컬럼 참조 제거.

### LLM 프롬프트 (operator reference)

```
### OpImageVQA [MAP]
  params:
    image: image (required) — column reference: {"col": "<column_name>"}
    question: string (required) — literal string or expression
    labels: string_list (optional) — literal list
  outputs: [answer, score]

  Expression syntax:
    Column reference: {"col": "column_name"}
    Literal string:   "some text"
    Literal list:     ["A", "B", "C"]
    Function call:    {"fn": "concat", "args": ["prefix ", {"col": "col"}, " suffix"]}
    Supported fns:    concat, lower, upper, contains, replace, len, ...
```

### Engine 변경

```python
# CATALOG 실행 시
working_df = df.copy()
for slot, expr in node.params.items():
    working_df[slot] = eval_expr(df, expr)
op.execute(working_df, rm)
```

`eval_expr` 확장:
- `{"col": "X"}` → `df["X"]` (컬럼 참조)
- `"string"` → `pd.Series(["string"] * len(df))` (항상 리터럴)
- `{"fn": ..., "args": [...]}` → 재귀적 evaluate
- `[...]` → 리스트 리터럴 broadcast
- 스칼라 → broadcast

### Operator Spec

```python
LogicalOpSpec(
    params={
        "image": ParamSpec(dtype="image", required=True),
        "question": ParamSpec(dtype="string", required=True),
        "labels": ParamSpec(dtype="string_list", required=False),
    },
)
```

### CatalogNode

```python
class CatalogNode(NodeBase):
    params: Dict[str, Any]       # expression 허용
    tune: Dict[str, TuneSpec]    # BO 파라미터는 별도 유지
    output_prefix: Optional[str]
```

### Validator 변경

- params의 각 key가 operator spec에 있는지
- required params가 빠졌는지
- dtype 호환성: `{"col": "X"}`이면 X 컬럼의 dtype과 spec dtype 비교
- 리터럴이면 값 자체의 타입 확인

### 변경 범위

| 영역 | 변경 내용 |
|------|----------|
| `common/logical.py` | CatalogNode: bind + op_params → params |
| `execution/exprs.py` | eval_expr: `{"col": "X"}` 지원, 문자열은 항상 리터럴 |
| `execution/engine.py` | CATALOG 실행 시 eval_expr로 params → df 컬럼 |
| `execution/plan_validator.py` | bind + const_params 검증 → params 통합 검증 |
| `catalog/catalog.py` | LogicalOpSpec: bindings + const_params → params |
| `planner/logical/prompt.py` | operator reference + expression syntax 안내 |
| `planner/logical/parser.py` | plan JSON 파싱: bind+op_params → params |
| `planner/physical/compiler.py` | data_contract 형식 변경 |
| 모든 operator | `execute(df, params, rm)` → `execute(df, rm)` |
| 모든 테스트 | plan JSON 형식 + operator 시그니처 |
| MockLMAdapter | 생성하는 plan JSON 형식 |

---

## Current: Image Cross-Modal Join Bugs

test_live_sem_join_images 실패. 발견된 이슈:
1. ~~KeyError: 'answer'~~ → params 통합으로 근본 해결 예정
2. Validator가 binding dtype 불일치를 안 잡음 (image slot에 string 컬럼 바인딩)
3. Router unhashable type — image 컬럼에서 hash 시도

---

## Completed Milestones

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
