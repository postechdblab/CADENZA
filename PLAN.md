# PLAN

## Next: Reasoning-Based Plan Diversity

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
    plan = LLM(instruction, prior_reasonings=prior_reasonings)
    reasoning = LLM("이 plan의 reasoning을 한 줄로 설명해", plan)
    prior_reasonings.append(reasoning)
    seeds.append(plan)
```

**Step 1**: Plan 생성 후, LLM에게 reasoning 요약 요청
```
"Your plan uses OpTextPairScore to compare left and right columns.
In one sentence, what reasoning assumption does this plan make
about how to determine if a ticket is about a product?"

→ "I assumed relevance can be determined by direct text-pair similarity."
```

**Step 2**: 다음 seed 생성 시 reasoning 히스토리 전달
```
## Previous reasoning approaches (decompose the problem DIFFERENTLY):
  1. "Measured direct text-pair similarity between description and issue."
  2. "Checked if the issue text entails the product description via NLI."

These approaches share similar assumptions. For the next plan,
decompose the intent into different reasoning steps — assume a
fundamentally different way to determine if a ticket is about a product.
```

### 구현 위치

**`logical_planner.py` — `plan_candidates()`:**
```python
prior_reasonings: List[str] = []
for seed_idx in range(self._b_log):
    plan = self._synthesize_one(
        system, intent, table_schemas, seed_idx,
        prior_reasonings=prior_reasonings,
    )
    if plan is not None:
        reasoning = self._reflect_reasoning(system, plan, intent)
        prior_reasonings.append(reasoning)
        seeds.append(plan)
```

**`logical_planner.py` — `_reflect_reasoning()` (새 메서드):**
```python
def _reflect_reasoning(self, system, plan, intent):
    ops = " → ".join(n.op for n in plan.nodes)
    prompt = (
        f"Your plan: {ops}\n"
        f"Intent: {intent}\n"
        "In one sentence, what reasoning assumption does this plan make "
        "about how to solve the task? Focus on the approach, not the operators."
    )
    return self._lm.complete(system, prompt)
```

**`prompt.py` — `user_prompt()`:**
prior_plans 대신 prior_reasonings를 보여줌:
```python
if prior_reasonings:
    parts += [
        "",
        "## Previous reasoning approaches (try a DIFFERENT decomposition):",
    ]
    for i, r in enumerate(prior_reasonings, 1):
        parts.append(f'  {i}. "{r}"')
    parts.append(
        "  These share similar assumptions. Decompose the problem "
        "differently — assume a fundamentally different reasoning path."
    )
```

### Expected Impact
- 같은 category의 operator 반복 → 다른 reasoning 접근
- pair scoring만 3번 → pair scoring + criterion-based + multi-step
- BO가 다양한 plan을 비교할 수 있어서 best plan 선택 확률 증가

### 비용
- LLM 호출 추가: plan당 1번 reflection (짧은 응답)
- b_log=3이면 3번 추가 호출 (총 6→9 정도)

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
| test_live_sem_join | **PASS** (Q=0.86, 간헐적 실패) |
| test_live_sem_filter_images | **PASS** (간헐적 실패) |
| test_live_sem_map_images | **PASS** (Q=1.0) |
| test_live_sem_join_images | **FAIL** (cross-modal bugs) |
| test_live_sem_extract | PASS |
| test_live_sem_agg | PASS |
| test_live_sem_topk | PASS |
| test_live_adapter_generate | PASS |
| test_live_adapter_batch | PASS |
| test_live_binary_router_synthesis | PASS |
