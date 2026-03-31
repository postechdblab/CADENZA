# Current Milestone: Binary Operator Router (Relationship-Based Routing)

## Previous Milestone: Qualified Column References in Plan Format ✅

### Achieved
- Prompt rule: mandatory output_prefix documented in system prompt
- Validator: MISSING_PREFIX error rejects CATALOG without output_prefix
- ColumnOracle: schema_after() applies prefix to output columns
- All tests use output_prefix; dedicated MISSING_PREFIX error test added
- Execution engine applies prefix at runtime

## Status: Planning Phase

---

## Problem

When a plan has two CATALOG nodes producing the same output columns (e.g., two OpTextSenti
nodes each producing `polarity` and `score`), the second silently overwrites the first.
This breaks FILTER conditions that try to compare the two.

```
SCAN → CATALOG(OpTextSenti, bind=review_x) → CATALOG(OpTextSenti, bind=review_y) → FILTER
                 ↓ polarity, score                    ↓ polarity, score (OVERWRITES!)
```

Current workaround: `output_prefix`. But LLM must remember to use it — fragile.

## Design: Mandatory output_prefix Rule

Like SQL requires table aliases for self-joins, every CATALOG node must have an
`output_prefix`. This is a **plan generation rule** that the LLM follows, making
column name collisions impossible by construction.

```json
// RULE: every CATALOG node MUST have output_prefix
{"op": "CATALOG", "name": "OpTextSenti", "output_prefix": "left_",
 "bind": {"input": "review_x"}, "op_params": {"granularity": "binary"}},
{"op": "CATALOG", "name": "OpTextSenti", "output_prefix": "right_",
 "bind": {"input": "review_y"}, "op_params": {"granularity": "binary"}},
{"op": "FILTER", "where": "left_polarity == right_polarity"}
```

Output columns are always `{prefix}{output_name}`:
- `left_polarity`, `left_score` (from first CATALOG)
- `right_polarity`, `right_score` (from second CATALOG)

No ambiguity, no collision, no compiler magic needed.

## Implementation Plan

### Step 1: Prompt rule — mandatory output_prefix
**File**: `cadenza/planner/logical/prompt.py`
- Add to Rules section:
  "Every CATALOG node MUST include 'output_prefix' (a short unique string ending in '_').
   Output columns become prefix+output_name (e.g., output_prefix='cls_' + output 'label'
   → column 'cls_label'). Downstream FILTER/MAP/PROJECT must reference the prefixed names."
- This is already partially documented but not enforced as mandatory.

### Step 2: Validator — reject CATALOG without output_prefix
**File**: `cadenza/execution/plan_validator.py`
- In `_stage3_catalog` or `_stage2_columns`:
  if CATALOG node has no `output_prefix` → ValidationError("MISSING_PREFIX")
  with detail: "CATALOG node '{name}' must have output_prefix. Outputs {outputs}
  will be named {prefix}{output_name}."
- Remove the OUTPUT_COLLISION check (unnecessary when prefix is mandatory)

### Step 3: ColumnOracle — always apply prefix
**File**: `cadenza/execution/oracle.py`
- `schema_after(CATALOG)` must apply output_prefix when computing downstream columns
- Verify this already works correctly

### Step 4: Test updates
**Files to update**:
- `test_par_04_serial_chain_no_overlap`: add output_prefix to both CATALOG nodes
- `test_catalog_bind_source_missing`: add output_prefix
- `test_pipeline_scan_catalog_filter_project`: add output_prefix
- All tests with CatalogNode: add output_prefix
- Grep: `CatalogNode.*name=` in tests/ to find all instances

### Step 5: Existing plan generation
- LogicalPlanner-generated plans won't have output_prefix initially
- Validator will reject → LLM retries with prefix
- Alternatively: compiler can auto-assign prefix if missing (safety net)
  But the primary mechanism is the LLM rule.

---

## Upcoming: Binary Operator Router (Relationship-Based Routing)

### Goal
Binary operator (OpTextNLI, OpTextSim, OpImgSim 등)의 router가 **두 입력 간의 관계**를 기반으로 routing하도록 확장.

### Problem
현재 router는 unary operator 기준으로 설계됨 — 단일 입력의 속성(길이, 복잡도 등)으로 난이도를 판단.
Binary operator에서는 **두 입력 간의 관계**(overlap, embedding distance, containment)가 난이도를 결정하지만, 현재 router feature 추출이 이를 명시적으로 지원하지 않음.

### Design

**Unary vs Binary Router Feature 차이:**

```python
# Unary: 입력 자체의 속성
def unary_router_fn(row):
    text = row[bind["input"]]
    return f(len(text), has_keyword(text), complexity(text))

# Binary: 두 입력 간의 관계
def binary_router_fn(row):
    left = row[bind["left"]]
    right = row[bind["right"]]
    return f(overlap(left, right), contains(left, right), emb_dist(left, right))
```

**핵심: 구조는 동일 (`router_fn(row) → score`), feature 추출 로직만 다름.**

Binary router가 활용할 수 있는 relationship features:
- `lexical_overlap`: 단어 겹침 비율
- `contains`: 한쪽이 다른쪽에 포함되는지
- `edit_distance`: 편집 거리
- `embedding_cosine`: 사전 계산된 임베딩 유사도 (저렴한 proxy)
- `length_ratio`: 두 입력의 길이 비율

### Implementation Steps

1. **Router feature spec 확장**
   - `cadenza/planner/physical/router/router_factory.py`
   - Operator의 binding 개수가 2개 이상이면 relationship feature 모드 활성화
   - Feature 후보 자동 생성: overlap, contains, emb_dist 등

2. **RouterFn 생성 시 binary 분기**
   - `cadenza/planner/physical/router/` 내 feature extractor
   - Unary: `extract_features(row[bind_key])` → 단일 입력 feature
   - Binary: `extract_relationship_features(row[bind_left], row[bind_right])` → 관계 feature

3. **BO 파라미터 호환**
   - Binary router도 동일한 `router_p` (softmax logits) + `cascade_t` 구조 사용
   - Feature가 달라질 뿐 threshold 튜닝 방식은 동일

4. **테스트**
   - OpTextNLI에 binary router 적용
   - 높은 overlap 쌍 → string match, 낮은 overlap → DeBERTa/GPT-4 확인
   - SemJoin 시나리오에서 binary routing 효과 측정

### Expected Impact
- SemJoin/cross-product 시나리오에서 대부분의 쌍이 저렴한 backend로 처리됨
- 예: 125M keyphrase×caption 쌍 중 90%+ 가 string match/contains로 즉시 판정
- LLM 호출 비용 대폭 절감

---

## Upcoming: Data-Aware Logical Planning (Few-Shot with Data Samples)

### Goal
Logical Planner가 few-shot example에 **실제 데이터 샘플**을 포함하여, 데이터 특성(HTML 노이즈, 긴 텍스트, 혼합 콘텐츠 등)을 인지하고 적절한 플랜을 생성하도록 개선.

### Problem
현재 Logical Planner는 **스키마(컬럼 이름)만** 보고 플랜을 생성함.
데이터 값을 보지 않으므로, `productDescriptors`가 HTML인지 plain text인지 알 수 없음.
→ 데이터 특성에 맞지 않는 플랜 생성 위험 (예: HTML 텍스트에 직접 임베딩 → 성능 저하)

### Design

**1. ExamplePlan에 data_sample 필드 추가**

**File**: `cadenza/planner/logical/examples.py`

```python
@dataclass
class ExamplePlan:
    pattern: str
    intent: str
    plan: Plan
    data_sample: Optional[Dict[str, List[Dict[str, str]]]] = None  # {table: [row1, row2, ...]}
```

**2. PromptBuilder에서 data sample 포함**

**File**: `cadenza/planner/logical/prompt.py`

- `user_prompt()`에 `data_samples` 파라미터 추가
- `_format_schemas()`를 확장하여 스키마 + 샘플 데이터 함께 표시:
```
## Tables
  StyleDetails: [id, productDisplayName, brandName, articleType, baseColour, price, productDescriptors]
  Sample rows:
    Row 1: {id: "10102", productDisplayName: "Reebok Verona Supreme 2", productDescriptors: "<p>The reebok Verona Supreme 2 is a running shoe..."}
    Row 2: {id: "10579", productDisplayName: "Puma Men Black Polo", productDescriptors: "<p><strong>Composition</strong><br/>..."}
```

**3. LogicalPlanner에서 data sample 전달**

**File**: `cadenza/planner/logical/logical_planner.py`

- `plan()` 메서드에서 입력 테이블로부터 N개 샘플 추출 (N=2~3)
- `PromptBuilder.user_prompt()`에 전달

**4. Few-shot example에 data sample 포함**

```python
ExamplePlan(
    pattern="html_text_to_image_match",
    intent="Match each product description to its most fitting product image",
    data_sample={
        "StyleDetails": [
            {"productDescriptors": "<p>The reebok Verona Supreme 2 is a running shoe with a difference..."},
        ],
        "ImageMapping": [
            {"filename": "10102.jpg"},
        ],
    },
    plan=_p("""{ ... }"""),  # Plan that includes OpTextSum/OpTextKeyphrase to handle HTML
)
```

### Implementation Steps

1. `ExamplePlan` dataclass에 `data_sample` 필드 추가
2. `ExamplePlan.to_prompt_block()`에서 data sample 포맷팅
3. `PromptBuilder.user_prompt()`에 `data_samples` 파라미터 추가
4. `PromptBuilder._format_schemas()` 확장 — 스키마 + 샘플 행 출력
5. `LogicalPlanner.plan()`에서 입력 테이블로부터 샘플 추출 후 전달
6. `BUILTIN_EXAMPLES`에 data sample 포함 예시 추가
7. 테스트: HTML 포함 데이터에서 OpTextSum/OpTextKeyphrase가 포함된 플랜이 생성되는지 확인

### Expected Impact
- HTML/노이즈 데이터 → Planner가 전처리 연산자(Sum, Keyphrase, Rew) 포함 플랜 생성
- 짧은 clean 텍스트 → 직접 임베딩/비교 플랜 생성 (불필요한 전처리 생략)
- 이미지 데이터 특성 인지 → 적절한 이미지 연산자 선택

---

## Previous Milestone: SemFilter/SemMap/SemJoin 목표 성능 달성 ✅

### Achieved
- sem_filter: 100% recall, 5% LLM, Q=1.000
- sem_map: 100% accuracy, 5% LLM, Q=1.000
- sem_join: 200/400 pairs, 94% precision
- Pipeline report for all operations
- Generative router working
- Model upgrades (MoritzLaurer NLI/zero-shot)

---

## 목표 성능치 (SemFilter, 20 rows 기준)

| 지표 | 목표 | 설명 |
|------|------|------|
| **F1** | >= 0.85 | Precision × Recall 기반 |
| **Recall** | >= 0.70 | 진짜 배터리 불만이 누락되지 않도록 |
| **FP Rate** | <= 0.15 | 비배터리 리뷰가 통과하지 않도록 |
| **Latency** | <= 300s | 전체 파이프라인 wall time (oracle + 20 BO trials + final exec) |
| **LLM Call Ratio** | <= 50% | 전체 row 중 LLM으로 가는 비율 (cascade 효과) |

### BO Weights
- `w_quality = 1.0`, `w_cost = 0.4`, `w_latency = 0.3`
- 목적함수: `Score = 1.0×Q - 0.4×C_norm - 0.3×L_norm`

### 현실적 기대 범위 (스케일 업 시)

| 지표 | 20 rows | 1000 rows |
|------|---------|-----------|
| F1 | 0.85-0.93 | 0.85-0.93 |
| LLM Call Ratio | 10-30% | 10-30% |
| 비용 절감 vs 100% LLM | 70-90% | 70-90% |
| Latency 절감 | 60-80% | 60-80% |

---

## 벤치마크 스크립트

```bash
python scripts/benchmark_sem_filter.py              # 두 시나리오 모두
python scripts/benchmark_sem_filter.py --scenario 1  # 배터리만
python scripts/benchmark_sem_filter.py --scenario 2  # 추천 의도만
python scripts/benchmark_sem_filter.py --dry-run     # 설정 확인만
python scripts/benchmark_sem_filter.py -v            # 디버그 로그
```

---

## 벤치마크 시나리오

### Scenario 1: Battery Complaint (topic-based, 쉬운 편)
- **Instruction**: "keep only reviews that complain about battery life"
- **난이도**: 중 — 키워드("battery")로 어느 정도 걸러지지만, ID 6-7은 간접적
- **데이터**: 20 rows (7 positive, 3 borderline, 10 negative)

### Scenario 2: Recommendation Intent (pragmatic inference, 어려움)
- **Instruction**: "keep only reviews where the writer would recommend this restaurant to others"
- **난이도**: 상 — "recommend" 키워드 없음, 화용론적 추론 필요
- **추가 난이도**: anti-recommendation(ID 7-10)은 반드시 제외해야 함
- **데이터**: 20 rows (6 positive, 4 hard negative, 3 borderline, 7 neutral)

| 체크 | Scenario 1 | Scenario 2 |
|------|-----------|-----------|
| F1 >= 0.85 | 필수 | 필수 |
| Recall >= 0.70 | 필수 | 필수 |
| FP Rate <= 0.15 | 필수 | 필수 |
| Latency <= 60s | 필수 | 필수 |
| Hard Neg Leak = 0 | N/A | 필수 |

---

## 현재 상태 (8개 Azure Live 테스트)

| 테스트 | 상태 | 경로 |
|--------|------|------|
| test_live_sem_filter | PENDING | full pipeline (20 rows) |
| test_live_sem_map | PENDING | full pipeline (20 rows) |
| test_live_sem_join | PENDING | full pipeline |
| test_live_sem_extract | PASS | direct LLM |
| test_live_sem_agg | PASS | direct LLM |
| test_live_sem_topk | PASS | direct LLM |
| test_live_adapter_generate | PASS | raw adapter |
| test_live_adapter_batch | PASS | raw adapter |

---

## SemFilter 파이프라인 아키텍처

### 이상적인 LLM 생성 Plan
```json
{
  "nodes": [
    {"id": "n0", "op": "SCAN", "table": "input"},
    {"id": "n1", "op": "CATALOG", "name": "OpTextRelevance",
     "input": "n0", "bind": {"input": "text"},
     "op_params": {"query": "reviews that complain about battery life"}},
    {"id": "n2", "op": "FILTER", "input": "n1",
     "where": "relevant == True"}
  ],
  "output": "n2"
}
```

### Cascade 실행 흐름
```
20 rows → Router → Stage 0 (NLI DeBERTa, 로컬)
                       ├─ score >= cascade_t → ACCEPT (무료, 빠름)
                       └─ score < cascade_t  → Stage 1 (LLM, 비쌈)
                                                  └─ ACCEPT all
→ FILTER(relevant == True) → 최종 결과
```

---

## 수정 이력

### 수정 완료 (Issues 1-12)

| # | Issue | 수정 | 파일 |
|---|-------|------|------|
| 1 | `=` vs `==` FILTER | `_normalize_eq()` | `exprs.py` |
| 2 | FILTER 컬럼명 불일치 | Validator + Prompt | `plan_validator.py`, `prompt.py` |
| 3 | Cascade stage failure | non-last catch + cascade | `physical_operator.py` |
| 4 | LLM Bridge prompt 미지원 | `prompt`/`system_message` 필드 | `bridges.py` |
| 5 | Semantic FILTER 대신 literal | Prompt 규칙 추가 | `prompt.py` |
| 6 | `input` 필드 문서 누락 | syntax_rules 추가 | `capability.py` |
| 7 | `w_cost` 기본값 0.3→0.4 | Config 수정 | `physical/config.py` |
| 8 | **oracle_model 미설정 → BO가 blind** | Config에 oracle_model 추가 | `test_azure_live.py`, benchmark |
| 9 | **bo_n_trials=5 → 20** | Config 수정 | `test_azure_live.py`, benchmark |
| 10 | **auto_discover=False → cascade 무효화** | `auto_discover=True` | `test_azure_live.py`, benchmark |
| 11 | **Optimizer HV curve 인덱싱 버그** | idx로 변경 | `optimizer.py` |
| 12 | **_normalize_eq string literal 손상** | 따옴표 내부 보호 | `exprs.py` |

### Issue 8 상세 (Critical)
oracle_model이 None이면 → ground_truth_data가 생성 안 됨 → BO가 EmptyGroundTruthPenaltyEvaluator 사용
→ **행을 반환할수록 패널티 증가** → BO가 "모든 행 거부"를 최적해로 학습.
oracle_model=planning_adapter (GPT-4.1)로 설정하여 ground truth 생성 활성화.

### Issue 10 상세 (Critical)
auto_discover=False → NLI DeBERTa 미등록 → Stage 0 항상 실패 → 모든 행이 LLM으로 cascade
→ cascade 효과 없음, 비용 절감 불가. auto_discover=True로 변경하여 로컬 모델 활성화.

### sem_filter 잔여 확인 사항
- [ ] LLM이 올바른 CATALOG operator를 선택하는지
- [ ] NLI DeBERTa 모델 다운로드 + 로드 성공
- [ ] FILTER `relevant == True` 실행이 올바른 행 필터링
- [ ] BO가 cascade_t를 유의미하게 튜닝하는지 (NLI 로컬 + LLM 혼합)
- [ ] 전체 e2e 벤치마크 통과 (Azure 연결 시)
- [ ] Scenario 2 (추천 의도) 통과

### sem_map 예상 이슈
- `_INTERNAL_MAP_COL = "map_output"`: Orchestrator가 이 컬럼명을 기대하지만 CATALOG operator는 자체 output 컬럼명 사용
- Orchestrator의 결과 처리 로직이 CATALOG output 컬럼과 매핑되어야 함

### sem_join 예상 이슈
- sem_join은 내부적으로 sem_filter를 호출 → sem_filter 수정이 선행 조건
- `orchestrator.py` line 388: sem_join에서 `CadenzaConfig.default()` 대신 `self.config` 사용해야 함 (테스트에서 우회)

---

## Next Steps
1. Azure 연결 후 벤치마크 실행: `python scripts/benchmark_sem_filter.py -v`
2. 실패 시 로그 분석 → 추가 수정
3. sem_filter 목표 달성 후 → sem_map 수정
4. sem_map 통과 후 → sem_join 수정
5. 8/8 테스트 통과 + 벤치마크 all pass
