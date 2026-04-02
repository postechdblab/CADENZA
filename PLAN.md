# PLAN

## Completed: Reasoning-Based Plan Diversity ✅

### Problem
LLM이 b_log번 plan을 생성할 때 같은 접근 방식을 반복함 (e.g., 3개 모두 pair scoring).
Operator 이름만 다르게 해도 (PairScore→Sim→NLI) 실제 reasoning이 동일.

### Key Insight
각 plan은 사용자 intent의 **implicit reasoning step을 다르게 분해한 것**.
예: "match products to tickets"
- Reasoning A: "두 텍스트의 유사도를 직접 비교" → OpTextPairScore
- Reasoning B: "ticket이 product에 대한 것인지 criterion으로 판단" → OpTextRelevance(query=...)
- Reasoning C: "product를 요약하고, 요약과 ticket을 비교" → OpTextSum → OpTextSim

다양성의 핵심은 **operator가 아니라 reasoning 방식**.

### Design: Reasoning Reflection for Diversity

**현재 흐름:**
```
for seed_idx in range(b_log):
    plan = LLM(instruction, prior_plans=[Plan1, Plan2, ...])
    seeds.append(plan)
```

prior_plans에 plan 구조만 보여주고 "다른 거 만들어" → LLM이 이름만 바꿈.

**제안 흐름:**
```
prior_reasonings = []
for seed_idx in range(b_log):
    plan, reasoning = LLM(instruction, prior_reasonings=prior_reasonings)
    # reasoning은 plan과 한 번에 생성 (추가 호출 없음)
    prior_reasonings.append(reasoning)
    seeds.append(plan)
```

**LLM Output Format (기존 plan JSON을 감싸는 형태):**
```json
{
  "reasoning": "I assume relevance can be determined by direct text-pair similarity.",
  "plan": {
    "version": "cadenza_plan_v1",
    "nodes": [...]
  }
}
```

프롬프트에 추가:
```
Output a JSON object with two keys:
  "reasoning": one sentence explaining your approach assumption
  "plan": the plan object
```

**다음 seed 생성 시 reasoning 히스토리 전달:**
```
## Previous reasoning approaches (decompose the problem DIFFERENTLY):
  1. "Measured direct text-pair similarity between description and issue."
  2. "Checked if the issue text entails the product description via NLI."

These share similar assumptions. For the next plan,
decompose the intent into different reasoning steps — assume a
fundamentally different way to solve the task.
```

### 구현 위치

**`prompt.py` — `system_prompt()`:**
Output format 변경:
```
Output a JSON object with:
  "reasoning": one sentence explaining your reasoning approach
  "plan": { "version": "cadenza_plan_v1", "nodes": [...], "output": "..." }
```

**`parser.py` — `PlanParser.parse()`:**
```python
data = json.loads(cleaned)
if "plan" in data and "reasoning" in data:
    reasoning = data["reasoning"]
    plan = Plan.model_validate(data["plan"])
    return plan, reasoning
else:
    # Backward compat: bare plan without reasoning
    return Plan.model_validate(data), ""
```

**`logical_planner.py` — `plan_candidates()`:**
```python
prior_reasonings: List[str] = []
for seed_idx in range(self._b_log):
    plan, reasoning = self._synthesize_one(...)
    if plan is not None:
        prior_reasonings.append(reasoning)
        seeds.append(plan)
```

**`prompt.py` — `user_prompt()`:**
```python
if prior_reasonings:
    parts += [
        "",
        "## Previous reasoning approaches (try a DIFFERENT decomposition):",
    ]
    for i, r in enumerate(prior_reasonings, 1):
        parts.append(f'  {i}. "{r}"')
    parts.append(
        "  Decompose the problem differently — assume a fundamentally "
        "different reasoning path."
    )
```

### Expected Impact
- 같은 category의 operator 반복 → 다른 reasoning 접근
- pair scoring만 3번 → pair scoring + criterion-based + multi-step
- BO가 다양한 plan을 비교할 수 있어서 best plan 선택 확률 증가

### 비용
- 추가 LLM 호출 없음 (reasoning + plan을 한 번에 생성)
- Parser 변경 최소 (wrapper JSON 처리)

---

## Unified Params — Implementation Status

### Completed Steps

| Step | 내용 | 상태 |
|------|------|------|
| 1 | eval_expr: ExprCol, ExprTune, 비교/논리 연산자 | ✅ |
| 2 | CatalogNode params + Engine resolution | ✅ |
| 3 | FILTER expression tree (dual path) | ✅ |
| 4 | SORT/JOIN/REDUCE 등 {"col": "X"} | ✅ |
| 5 | Operator prepare/post → df.attrs["_params"] | ✅ |
| 6 | Prompt + Validator + capability 업데이트 | ✅ |
| 7 | Rules + compiler 마이그레이션 | ✅ |

### 남은 작업
- Legacy `bind`/`op_params` 완전 제거 (현재 backward compat 유지 중)
- FILTER legacy string path 제거 (현재 dual path)

---

## Operator Param Analysis — Expression Support Gap

### 문제
Engine은 params에 expression을 넣으면 df 컬럼으로 resolve하지만,
operator의 prepare 함수는 `params.get("key")` (literal dict)에서만 읽음.
Expression result가 df 컬럼에 있어도 operator가 무시함.

### Operator별 const_params 현황

**Expression이 필요할 수 있는 params (행마다 달라야 하는 경우):**

| Operator | Param | 현재 | sem_join에서 필요한 것 |
|----------|-------|------|----------------------|
| OpTextRelevance | `query` | const (전체 고정) | `{"fn": "concat", "args": ["about: ", {"col": "left_desc"}]}` → 행마다 다른 query |
| OpTextQA | `question` | const | 행마다 다른 question (VQA도 동일) |
| OpImageVQA | `question` | const | 동일 |
| OpImageEdit | `instruction` | const | 가능하지만 드문 case |
| OpTextRew | `instruction` | const | 동일 |

**Expression이 불필요한 params (전체 고정이 맞는 경우):**

| Operator | Param | 이유 |
|----------|-------|------|
| OpTextCls | `labels` | 분류 카테고리는 전체 동일 |
| OpImageCls | `labels` | 동일 |
| OpTextSenti | `granularity` | 설정 |
| OpTextTrans | `target_lang` | 설정 |
| OpTextSplit | `strategy` | 설정 |
| OpAudioASR | `lang` | 설정 |

### 해결 방향
`query`, `question`, `instruction` 같은 **의미적 파라미터**는 df 컬럼 우선, params dict fallback.
`labels`, `lang`, `strategy` 같은 **설정 파라미터**는 params dict 그대로.

수정 패턴:
```python
# Before
query = params.get("query", "")

# After
query = df["query"] if "query" in df.columns else params.get("query", "")
```

영향받는 operator: OpTextRelevance, OpTextQA, OpImageVQA, OpImageEdit, OpTextRew (5개)

---

## Recent Fixes

- BO가 FILTER tune (${t}) 수집 안 하던 버그 수정 → Q=0.0 → Q=0.6+
- BO early-stop 제거 (LLM cache가 있어서 불필요)
- Warmup에서 non-router tune params 다양화 (low/mid/high)
- FILTER/MAP/CATALOG 프롬프트를 expression tree 형식으로 전환
- Validator/rules에서 expression tree 지원 (string 가정 제거)
- Plan diversity: used operators 표시 + 재사용 금지
- Plan dump/load (plan_io.py) + per-run 로그 디렉토리

---

## Azure Live 테스트 현황

| 테스트 | 상태 |
|--------|------|
| test_live_sem_filter | **PASS** (Q=0.95) |
| test_live_sem_map | **PASS** (Q=1.0) |
| test_live_sem_join | **PASS** (Q=0.94, expression params enabled OpTextRelevance) |
| test_live_sem_filter_images | **PASS** (간헐적 실패) |
| test_live_sem_map_images | **PASS** (Q=1.0) |
| test_live_sem_join_images | **FAIL** (cross-modal bugs) |
| test_live_sem_extract | PASS |
| test_live_sem_agg | PASS |
| test_live_sem_topk | PASS |
| test_live_adapter_generate | PASS |
| test_live_adapter_batch | PASS |
| test_live_binary_router_synthesis | PASS |
