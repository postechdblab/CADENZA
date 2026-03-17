# Current Milestone: Azure Live Pipeline 정상화 (sem_filter 우선)

## Goal
Azure OpenAI 실제 연동 시 full pipeline (LogicalPlanner → PlanValidator → PhysicalPlanner → CadenzaEngine + CATALOG operators)이 정상 동작하도록 수정.
궁극적 목표: 실험 세팅 (1.0, 0.4, 0.3), BO 20 rounds, Logical Planning 3 retries에서 정확도 >= 0.9, 낮은 latency/cost.

## Status: In Progress — sem_filter 디버깅 중

---

## 현재 상태 (8개 Azure Live 테스트)

| 테스트 | 상태 | 경로 |
|--------|------|------|
| test_live_sem_filter | FAIL | full pipeline |
| test_live_sem_map | FAIL | full pipeline |
| test_live_sem_join | FAIL | full pipeline (내부적으로 sem_filter 사용) |
| test_live_sem_extract | PASS | direct LLM |
| test_live_sem_agg | PASS | direct LLM |
| test_live_sem_topk | PASS | direct LLM |
| test_live_adapter_generate | PASS | raw adapter |
| test_live_adapter_batch | PASS | raw adapter |

- direct LLM 경로 (extract, agg, topk)는 문제 없음
- full pipeline 경로 (filter, map, join)에서 실패

---

## sem_filter 디버깅 분석

### Pipeline 흐름
```
Intent: "keep only reviews that complain about battery life"
Table: reviews (id, text) — 6 rows
```

1. **LogicalPlanner** (LLM) → Plan JSON 생성
2. **PlanValidator** → 컬럼/카탈로그/capability 검증
3. **PhysicalPlanner** → tune 파라미터 최적화 (BO)
4. **CadenzaEngine** → Plan 실행 (SCAN → CATALOG → FILTER)

### LLM이 생성하는 Plan (수정 전 실제 관찰)
```json
{
  "nodes": [
    {"id": "n0", "op": "SCAN", "table": "input"},
    {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
     "input": "n0", "bind": {"input": "text"},
     "op_params": {"labels": ["battery", "negative"]}},
    {"id": "n2", "op": "FILTER", "input": "n1",
     "where": "cls_label = 'battery'"}
  ],
  "output": "n2"
}
```

### 발견된 문제점 & 수정 상태

#### Issue 1: `=` vs `==` (FILTER predicate)
- **증상**: `df.eval("label = 'battery'")` → pandas SyntaxError
- **원인**: LLM이 SQL-style `=`를 생성하지만 pandas eval은 `==` 필요
- **수정**: `exprs.py`의 `_apply_filter()`에 `_normalize_eq()` 추가
  - Regex: `(?<![=!<>])=(?!=)` → `==` 변환
  - `>=`, `<=`, `!=`, `==` 는 건드리지 않음
- **상태**: ✅ 수정 완료

#### Issue 2: 잘못된 컬럼명 참조 (FILTER → CATALOG output)
- **증상**: FILTER에서 `cls_label` 참조하지만 OpTextCls 출력은 `label`
- **원인 분석**:
  - OpTextCls outputs: `label` (string), `score` (float)
  - `output_prefix` 없으면: upstream 컬럼 = `[id, text, label, score]`
  - `output_prefix='cls_'` 있으면: upstream 컬럼 = `[id, text, cls_label, cls_score]`
  - LLM이 `cls_label`을 쓰면서 `output_prefix`를 생략 → 컬럼 불일치
- **수정 1**: PlanValidator stage 2에 FILTER 컬럼 검증 추가
  - `_extract_filter_columns()`: where 절에서 비교 연산자 주변의 식별자 추출
  - 잘못된 컬럼 참조 시 에러 메시지에 available columns 포함 → retry loop에서 LLM이 수정 가능
- **수정 2**: `prompt.py` Rules에 컬럼 명명 규칙 추가
  - "CATALOG output columns are named exactly as listed in 'outputs'"
  - "output_prefix='cls_' + output 'label' → column 'cls_label'"
  - "FILTER 'where' must use '==' for equality (not '=')"
- **상태**: ✅ 수정 완료 (Validator + Prompt)

#### Issue 3: Cascade stage failure handling
- **증상**: 첫 번째 stage (BartZeroShot 로컬 모델 없음) 실패 시 전체 operator 실패
- **원인**: `physical_operator.py`에서 stage exception이 전파됨
- **수정**: non-last stage exception catch + cascade to next stage
  - Last stage 실패는 여전히 raise (fallback 없으므로)
- **상태**: ✅ 수정 완료 (이전 커밋 5c04490)

#### Issue 4: LLM Bridge가 prompt/system_message 미지원
- **증상**: Operator가 `prompt`, `system_message` 컬럼 생성하지만 Bridge가 `text`만 처리
- **수정**: `LLMResourceInput`에 `prompt`, `system_message` 필드 추가, `_predict_batch_impl`에서 우선 사용
- **상태**: ✅ 수정 완료 (이전 커밋 5c04490)

#### Issue 5: LLM이 FILTER를 semantic task에 사용
- **증상**: "keep reviews about battery" → `FILTER(where="contains(text, 'battery')")` (의미 기반이 아닌 literal match)
- **수정**: prompt.py에 규칙 추가 — semantic task는 반드시 CATALOG operator 사용
- **상태**: ✅ 수정 완료 (이전 커밋 5c04490)

#### Issue 6: capability.py에 `input` 필드 문서 누락
- **증상**: LLM이 FILTER, MAP 등에서 `input` 필드 생략
- **수정**: FILTER, MAP, FLAT_MAP, PROJECT, REDUCE, DISTINCT, SORT, TOPK, LIMIT syntax_rules에 `input` 필드 추가
- **상태**: ✅ 수정 완료 (이전 커밋 5c04490)

---

## 아직 확인 필요한 사항

### sem_filter 잔여 이슈
- [ ] LLM retry loop이 validator 에러를 받고 실제로 수정된 plan을 생성하는지 확인
- [ ] OpTextCls GP stage (LLM JSON classification)가 정상 동작하는지 확인
- [ ] FILTER 실행이 올바른 행을 필터링하는지 확인
- [ ] 전체 e2e 테스트 통과 여부 확인 (Azure 연결 시)

### sem_map 예상 이슈
- `_INTERNAL_MAP_COL = "map_output"`: Orchestrator가 이 컬럼명을 기대하지만 CATALOG operator는 자체 output 컬럼명 사용
- Orchestrator의 결과 처리 로직이 CATALOG output 컬럼과 매핑되어야 함

### sem_join 예상 이슈
- sem_join은 내부적으로 sem_filter를 호출 → sem_filter 수정이 선행 조건
- `orchestrator.py` line 387: `CadenzaConfig.default()` 대신 `self.config` 사용해야 함 (테스트에서 우회)

---

## 수정된 파일 목록 (이번 세션)

| 파일 | 변경 내용 |
|------|-----------|
| `cadenza/execution/exprs.py` | `_normalize_eq()` 추가 — `=` → `==` 변환 |
| `cadenza/execution/plan_validator.py` | FILTER 컬럼 검증 추가 (`_extract_filter_columns`) |
| `cadenza/planner/logical/prompt.py` | CATALOG output 컬럼 명명 규칙 + `==` 사용 규칙 추가 |

## 이전 커밋 (5c04490) 수정 파일

| 파일 | 변경 내용 |
|------|-----------|
| `cadenza/execution/capability.py` | 모든 단일 입력 노드에 `input` syntax rule 추가 |
| `cadenza/catalog/physical_operator.py` | Stage cascade failure handling |
| `cadenza/resource/bridges.py` | `prompt`, `system_message` 지원 |
| `cadenza/planner/logical/prompt.py` | Semantic task → CATALOG 규칙 |
| `tests/e2e/test_azure_live.py` | Azure live e2e 테스트 8개 |
| `pyproject.toml` | `azure` pytest marker |

---

## Next Steps
1. Azure 연결 후 `pytest tests/e2e/test_azure_live.py::test_live_sem_filter -v -m azure` 실행
2. 실패 시 로그 분석 → 추가 수정
3. sem_filter 통과 후 → sem_map 수정
4. sem_map 통과 후 → sem_join 수정
5. 8/8 통과 후 → 정확도/latency/cost 최적화
