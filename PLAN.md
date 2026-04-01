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
- **모든 노드에서 동일 규칙 적용** — MAP, CATALOG, FILTER 전부 expression tree.

### 전면 Expression Tree 통일

현재 codebase에 4가지 컬럼 참조 방식이 공존:
- FILTER `where`: pandas eval 문자열 (`"score > 0.5"`)
- MAP `adds`: ExprCall tree (`ExprCall(fn="lower", args=["text"])`)
- CATALOG `bind`: plain 문자열 rename (`{"input": "text"}`)
- SORT/JOIN/REDUCE/PROJECT: plain 문자열 직접 참조

**전부 expression tree로 통일.**

이유:
- pandas eval 위에 이미 여러 workaround 누적 (`_normalize_eq`, `${threshold}` 치환, 함수 파서, 컬럼 추출 regex)
- pandas eval은 dtype 검증 불가, 컬럼 존재 검증도 regex 기반으로 불완전
- expression tree면 파싱 불필요, 컬럼 검증 trivial, dtype 체크 가능

**FILTER 변경:**
```json
// 현재 (pandas eval string)
{"op": "FILTER", "where": "score > 0.5 and label == 'CAT'"}

// 통합 후 (expression tree)
{"op": "FILTER", "where": {"fn": "and", "args": [
  {"fn": "gt", "args": [{"col": "score"}, 0.5]},
  {"fn": "eq", "args": [{"col": "label"}, "CAT"]}
]}}
```

**MAP 변경:**
```json
// 현재 (암시적 컬럼 참조)
{"adds": {"low": {"fn": "lower", "args": ["text"]}}}

// 통합 후 (명시적)
{"adds": {"low": {"fn": "lower", "args": [{"col": "text"}]}}}
```

**SORT/JOIN/REDUCE/PROJECT:**
```json
// 현재
{"key": "score", "order": "DESC"}
{"left": "col_a", "right": "col_b", "cmp": "=="}

// 통합 후
{"key": {"col": "score"}, "order": "DESC"}
{"left": {"col": "col_a"}, "right": {"col": "col_b"}, "cmp": "=="}

// expression도 허용 (기술적으로 가능, eval_expr 동일)
{"key": {"fn": "abs", "args": [{"col": "score"}]}, "order": "DESC"}
{"left": {"fn": "lower", "args": [{"col": "name_a"}]}, "right": {"fn": "lower", "args": [{"col": "name_b"}]}, "cmp": "=="}
```

**허용 규칙:** 모든 노드에서 expression은 기술적으로 허용됨. `{"col": "X"}`만 쓸지 `{"fn": ...}`도 쓸지는 LLM/유저 판단. 다만 일반적으로 SORT/JOIN에서 expression이 필요하면 MAP으로 미리 컬럼을 만드는 것을 권장.

**eval_expr 확장 — 비교/논리 연산자 추가:**
- `{"fn": "gt", "args": [a, b]}` → a > b
- `{"fn": "eq", "args": [a, b]}` → a == b
- `{"fn": "and", "args": [a, b]}` → a & b
- `{"fn": "or", "args": [a, b]}` → a | b
- `{"fn": "not", "args": [a]}` → ~a

이러면 `_normalize_eq`, `${threshold}` 치환, `_FILTER_FN_SPECS` 별도 파서가 전부 불필요해짐.

**TuneSpec 변수 표현:**
```json
// 현재
{"where": "score > ${t}", "tune": {"t": {...}}}

// 통합 후
{"where": {"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]}, "tune": {"t": {...}}}
```
`{"tune": "t"}` — tune dict에서 값을 resolve하는 새 expression 타입.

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
- dtype 호환성: `{"col": "X"}`이면 X 컬럼의 upstream dtype과 spec dtype 비교
  (예: spec이 `image`인데 `{"col": "text_col"}`이면 string→image 불일치 → reject)
- 리터럴이면 값 자체의 타입 확인
- Cross-modal join bug #2 (image slot에 string 바인딩)가 이 검증으로 자연 해결됨

### 변경 범위

| 영역 | 변경 내용 |
|------|----------|
| `common/logical.py` | CatalogNode: bind + op_params → params |
| `execution/exprs.py` | eval_expr: `{"col": "X"}`, 비교/논리 fn 추가, 문자열은 항상 리터럴, `{"tune": "t"}` 지원 |
| `execution/engine.py` | CATALOG: eval_expr로 params resolve. FILTER: pandas eval → eval_expr. SORT/JOIN 등: plain string → `{"col": "X"}` |
| `execution/plan_validator.py` | bind + const_params 검증 → params 통합 검증. FILTER predicate 검증 → expression tree 검증. `_normalize_eq` 제거 |
| `catalog/catalog.py` | LogicalOpSpec: bindings + const_params → params |
| `planner/logical/prompt.py` | operator reference + expression syntax 안내 |
| `planner/logical/parser.py` | plan JSON 파싱: bind+op_params → params |
| `planner/physical/compiler.py` | data_contract 형식 변경 |
| `planner/logical/rules/cross_modal.py` | CatalogNode 생성: bind+op_params → params (21 refs) |
| `planner/logical/rules/commutative.py` | CatalogNode 변형 (6 refs) |
| `planner/logical/rules/decompose.py` | CatalogNode 변형 (10 refs) |
| 모든 operator | `execute(df, params, rm)` → `execute(df, rm)` |
| `orchestrator.py` | `_build_oracle_content` — params 통합에 따른 doc 생성 방식 변경 |
| 모든 테스트 | 아래 참조 |
| MockLMAdapter | 생성하는 plan JSON 형식 |

### 테스트 변경

**Plan JSON 형식 변경 (모든 테스트에서 CatalogNode 사용하는 곳):**
```python
# 현재
CatalogNode(id="n1", name="Op", input="n0", bind={"input": "text"}, op_params={"labels": ["A"]}, output_prefix="op_")

# 통합 후
CatalogNode(id="n1", name="Op", input="n0", params={"input": {"col": "text"}, "labels": ["A"]}, output_prefix="op_")
```

**영향받는 테스트 파일:**

CatalogNode bind/op_params → params:
- `tests/execution/test_plan_validator.py` — bind/op_params 직접 사용 + 검증 로직
- `tests/execution/test_engine_catalog.py` — CatalogNode bind/op_params 사용
- `tests/common/test_logical.py` — CatalogNode 모델 테스트
- `tests/common/test_physical.py` — CatalogNode 모델 테스트
- `tests/planner/test_physical_compiler.py` — CatalogNode 생성 2곳
- `tests/planner/test_cross_modal.py` — CatalogNode 생성/검증 9곳
- `tests/planner/test_enumerator.py` — CatalogNode 변형 5곳
- `tests/e2e/mock_lm.py` — plan JSON에 params 필드 추가

ExprCall args 암시적 컬럼 참조 → `{"col": "X"}`:
- `tests/execution/test_engine_inline.py` — MAP adds + FILTER where
- `tests/execution/test_m10_expressions.py` — expression 전체 테스트 (가장 많음)
- `tests/execution/test_oracle.py` — MAP adds ExprCall args
- `tests/execution/test_plan_validator.py` — MAP adds + FILTER where validation

FILTER where string → expression tree:
- `tests/execution/test_plan_validator.py` — FILTER predicate 검증 로직 전면 변경
- `tests/execution/test_engine_inline.py` — FILTER where 문자열 → tree
- `tests/execution/test_engine_parallel.py` — FILTER where 사용
- `tests/execution/test_engine_pipeline.py` — FILTER where 사용
- `tests/common/test_logical.py` — FilterNode 모델 테스트

execute(df, params, rm) → execute(df, rm) 시그니처:
- `tests/catalog/test_execute_contract.py` — execute 시그니처 직접 테스트
- `tests/catalog/test_physical_operator.py` — operator execute 호출
- `tests/e2e/mock_ops.py` — MockBatteryFilter 등 execute 시그니처
- `tests/e2e/test_sample_validation.py` — mock operator execute 시그니처
- `tests/execution/test_engine_parallel.py` — parallel execute 호출
- `tests/execution/test_engine_pin_unpin.py` — pin/unpin execute 호출

LogicalOpSpec bindings= → params=:
- `tests/e2e/conftest.py` — _make_catalog에서 LogicalOpSpec 생성
- `tests/e2e/test_sample_validation.py` — LogicalOpSpec bindings
- `tests/execution/conftest.py` — LogicalOpSpec 생성
- `tests/execution/test_engine_parallel.py` — LogicalOpSpec 생성
- `tests/execution/test_engine_pin_unpin.py` — LogicalOpSpec 생성
- `tests/planner/conftest.py` — LogicalOpSpec 생성
- `tests/planner/test_cross_modal.py` — LogicalOpSpec 생성
- `tests/planner/test_decompose.py` — LogicalOpSpec 생성
- `tests/planner/test_engine_router_fns.py` — LogicalOpSpec 생성
- `tests/planner/test_enumerator.py` — LogicalOpSpec 생성
- `tests/planner/test_filter_pushdown.py` — LogicalOpSpec 생성
- `tests/planner/test_physical_compiler.py` — LogicalOpSpec 생성
- `tests/planner/test_physical_planner.py` — LogicalOpSpec 생성
- `tests/planner/test_prompt.py` — LogicalOpSpec 생성 (bindings 사용)

**영향 안 받는 파일:**
- `tests/planner/test_router_factory.py` — data_contract 문자열 직접 전달, 형식 무관
- `tests/e2e/test_azure_live.py` — LLM이 plan 생성, 테스트에 직접 참조 없음

**새로 추가할 테스트:**

Expression evaluation:
- `test_eval_expr_col_ref` — `{"col": "X"}`가 컬럼 참조로 동작하는지
- `test_eval_expr_literal_string` — plain string이 항상 리터럴인지 (df에 같은 이름의 컬럼이 있어도)
- `test_eval_expr_nested` — `{"fn": "concat", "args": [{"col": "a"}, " ", {"col": "b"}]}`
- `test_eval_expr_list_literal` — `["CAT", "DOG"]`가 broadcast되는지
- `test_eval_expr_col_ref_in_fn_args` — fn args 안에서 `{"col": "X"}` 작동하는지

CATALOG params integration:
- `test_catalog_params_column_ref` — CATALOG params에서 `{"col": "X"}`가 df 컬럼으로 resolve
- `test_catalog_params_literal` — 리터럴 params가 operator에 전달
- `test_catalog_params_mixed` — 리터럴 + 컬럼참조 + expression 혼합
- `test_catalog_params_expression` — fn call이 행별로 evaluate

Validator dtype check:
- `test_validator_params_dtype_match` — image param에 image 컬럼 → 통과
- `test_validator_params_dtype_mismatch` — image param에 string 컬럼 → reject
- `test_validator_params_required_missing` — required param 누락 → reject
- `test_validator_params_literal_type_check` — string param에 int 리터럴 → reject

FILTER expression tree:
- `test_filter_expr_simple_comparison` — `{"fn": "gt", "args": [{"col": "score"}, 0.5]}`
- `test_filter_expr_equality` — `{"fn": "eq", "args": [{"col": "label"}, "CAT"]}`
- `test_filter_expr_and_or` — `{"fn": "and", "args": [expr1, expr2]}`
- `test_filter_expr_tune_ref` — `{"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]}`
- `test_filter_expr_contains` — `{"fn": "contains", "args": [{"col": "text"}, "keyword"]}`

제거할 코드/테스트:
- `_normalize_eq()` + 관련 테스트
- `${threshold}` 문자열 치환 로직
- `_FILTER_FN_SPECS` 별도 파서 (eval_expr의 fn으로 통합)
- FILTER predicate regex 기반 컬럼 추출

---

## Current: Image Cross-Modal Join Bugs

test_live_sem_join_images 실패. 발견된 이슈:
1. ~~KeyError: 'answer'~~ → params 통합으로 근본 해결 (expression으로 question에 컬럼 참조 가능)
2. ~~Validator dtype 불일치~~ → params 통합의 dtype 검증으로 자연 해결 (image slot에 string 바인딩 reject)
3. Router unhashable type — image 컬럼에서 hash 시도 (별도 수정 필요)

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
