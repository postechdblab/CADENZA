# Current Milestone: SemFilter 목표 성능 달성

## Goal
Azure OpenAI 실제 연동 시 full pipeline (LogicalPlanner → PlanValidator → PhysicalPlanner → CadenzaEngine + CATALOG operators)이 정상 동작하고, **목표 성능치를 달성**하도록 수정.

핵심 가치: LLM에 데이터를 최대한 보내지 않으면서, 충분히 높은 Quality를 달성.

## Status: In Progress — sem_filter 벤치마크 준비 완료, Azure 실행 대기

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
