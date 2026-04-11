# PLAN

## Current Status: SemBench 실험 + Cadenza 업데이트 진행 중

**한 줄 요약**: Movie 벤치마크 Q1~Q10 finalize 완료. Reviewer O2 대응으로 **coarse discrete baseline**을 cadenza 1급 baseline으로 재구성 중. embedding default를 text-embedding-3-small로 통일 완료.

---

## 1. Cadenza Pipeline (안정)

| Operation | Pipeline | Direct LLM | 비고 |
|---|---|---|---|
| sem_filter  | ✅ | fallback | cascade, BO 최적화 |
| sem_map     | ✅ | fallback | cascade, BO 최적화 |
| sem_join    | ✅ | -        | sem_filter 경유 |
| sem_extract | ✅ | fallback | 필드별 sem_map 분해, 병렬 |
| sem_agg     | -  | ✅ only  | GT 합성 = task 자체 (순환) |
| sem_topk    | -  | ✅ only  | ranking 기준 주관적, 평가 불가 |

### 핵심 모듈 진입점

- 설정: `cadenza/common/config.py` (`CadenzaConfig` = common + logical + physical + execution)
- Physical 프로파일: `cadenza/planner/physical/config.py` (`optimize_for: quality | balanced | efficiency`)
- Orchestrator dispatch: `cadenza/orchestrator.py:1202` 부근 (`pipeline_backend` 별 분기: `cadenza` / `aflow` / `dyflow` / `coarse`)
- Connector 후킹: `cadenza/connectors/lotus.py` (`LotusConnector.install()`이 LOTUS sem_op `__call__` 6개를 monkey-patch → orchestrator로 라우팅)

---

## 2. SemBench 실험 인프라

### 위치 / 설치
- 벤치마크: `/root/sembench` (github: `rntlqvnf/SemBench-CADENZA`)
- 실행 환경: **반드시 `/root/miniconda3/envs/sembench` 사용** (`source /root/miniconda3/etc/profile.d/conda.sh && conda activate sembench`). `/usr/bin/python`은 docetl 없고 libstdc++ CXXABI 충돌 있음.
- cadenza는 `pip install -e /app`으로 editable.

### Runner 구조

```
GenericLotusRunner (LOTUS LM + Azure AD 인증)
  ├── GenericCadenzaRunner    → LotusConnector → Cadenza pipeline (planning + BO + exec)
  ├── GenericAFlowRunner      → run_aflow_pipeline (MCTS 코드 탐색)
  ├── GenericDyFlowRunner     → run_dyflow_pipeline (LLM 반복 설계)
  └── GenericCoarseRunner     → 정리 대상 (현재 ~700줄, 27 preset 옛버전)
```

### Cadenza의 LOTUS 연결 (Connector Pattern)

**왜 이 디자인인가**: LOTUS upstream을 수정하지 않기 위함. 보통이라면 LOTUS가 Cadenza를 라이브러리로 가져다 써야 하지만, 그러려면 외부 PR 사이클을 타야 함 → 실험 iteration이 너무 느림. 그래서 의존성 방향을 뒤집어 **Cadenza가 LOTUS를 monkey-patch로 흡수**.

**구조**:
1. `GenericCadenzaRunner.__init__`이 `LotusConnector(...).install()` 호출
2. `install()`이 LOTUS의 `SemFilterDataframe.__call__` 등 6개 sem_op를 patch
3. 사용자 query 코드는 `df.sem_filter(...)` LOTUS API 그대로 사용
4. Patched 함수가 cadenza orchestrator로 라우팅 (`direct_exec_threshold` 미만이면 LOTUS 원본 fallback)
5. **공정성**: query 코드 한 벌로 lotus / cadenza / aflow / dyflow / coarse 5개 시스템 모두 평가 가능

**`AbstractConnector`**(cadenza/connectors/base.py)는 향후 docetl/palimpzest 등 다른 호스트에도 같은 패턴 확장 가능하게 설계됨 (현재는 Lotus만 구현).

### LM 어댑터: LotusLMAdapter

- `cadenza/connectors/lotus.py:50` 정의
- LOTUS `lotus.models.LM` 객체를 Cadenza의 `LLMAdapter` 프로토콜로 래핑
- `Message` ↔ dict 변환, `lm.stats.physical_usage` → `Usage` 변환
- SemBench 러너가 이미 만들어둔 LOTUS LM (Azure AD 인증 / 캐싱 / retry 포함)을 그대로 재사용 가능하게 해줌

---

## 3. Movie 벤치마크 결과 (현재 promoted)

`/root/sembench/files/movie/metrics/final/cadenza.json` — Q1~Q10 전부 채워짐.

| Q | model | cost | time | accuracy |
|---|---|---|---|---|
| Q1 | gpt-4.1-mini | $0.195 | 277s | f1=0.878 |
| Q2 | gpt-4.1-mini | $0.007 | 7s   | f1=0.833 |
| Q3 | gpt-4.1-mini | $0.004 | 9s   | f1=0.071 |
| Q4 | gpt-4.1-mini | $0.004 | 14s  | err≈0    |
| Q5 | gpt-4.1 (promoted) | $0.276 | 510s | f1=0.663 |
| Q6 | gpt-4.1 (promoted) | $0.365 | 608s | f1=0.542 |
| Q7 | gpt-4.1 (promoted) | $1.116 | 659s | f1=0.670 |
| Q8 | gpt-4.1-mini | $0.006 | 8s   | f1=0.081 |
| Q9 | gpt-4.1-mini | $0.024 | 13s  | spearman=0.726 |
| Q10| gpt-4.1 (promoted) | $0.703 | 220s | spearman=0.376 |

- Q1~Q4, Q8, Q9: planning(gpt-4.1) / execution(gpt-4.1-mini) 분리 셋업으로 재실행 완료
- Q5~Q7, Q10: 비용/시간이 커서 재실행 안 하고 이전 gpt-4.1 단일 셋업 결과 그대로 promote
- DocETL이 Q1에서 f1 0.902로 우리보다 0.024 높지만 7배 시간, 10배 비용 → Pareto 트레이드 수용 결정

---

## 4. PhysicalConfig 프로파일 정비 (방금 완료)

`cadenza/planner/physical/config.py` — 기존 4개(quality/balanced/cost/fast) → 3개로 단순화:

```python
_PROFILES = {
    "quality":    (1.0, 0.1, 0.1),   # w_quality, w_cost, w_latency
    "balanced":   (1.0, 0.4, 0.3),   # 기존 promoted Q1~Q10 보존 위해 유지
    "efficiency": (0.3, 1.0, 1.0),
}
optimize_for: Literal["quality", "balanced", "efficiency"] = "balanced"
```

`README.md:390` docstring도 동기화. `cost`/`fast` 외부 참조 없음 grep 확인 완료.

---

## 5. Coarse Discrete Baseline 재구성 (진행 중)

### 배경 (Reviewer O2)
> "construct a baseline with coarse preference profiles (quality-first, balanced, efficiency-first) mapping to predeclared logical/physical policies. Compare against CADENZA under identical preference settings."

### 디자인 결정
- **Cadenza 1급 baseline**으로 분리 (aflow/dyflow와 동일 수준): `/app/cadenza/baselines/coarse/`
- **Cadenza 실행 엔진을 그대로 타되, logical/physical planning은 건너뛰고 사전 정의된 정책 사용** (사용자 명확히 지시: "DyFlow처럼 CADENZA 실행하듯 실행되는 거")
- **LM은 gpt-4.1-mini로 고정** (공정성). 프로파일 차이는 cascade 비율(filter/join)이나 mini/nano 분할(map)로만 표현.

### 프로파일 → 비율 매핑

| 프로파일 | filter/join (LLM mini 비율) | map (mini 비율, 나머지 nano) |
|---|---|---|
| quality    | 90% | 90% |
| balanced   | 50% | 50% |
| efficiency | 10% | 10% |

- filter cascade: embedding cosine similarity로 점수 매기고 **threshold(0.5)에 가장 가까운(=가장 불확실한)** 행을 LLM에 보냄. 나머지는 embedding score만으로 결정 (sim ≥ 0.5 → True).
- map: random partition (seed=0)으로 mini/nano 분할.

### 구현 파일

**`/app/cadenza/baselines/coarse/coarse.py`** — 핵심 구현 (~290줄)
- `_PROFILE_RATIOS = {"quality": 0.9, "balanced": 0.5, "efficiency": 0.1}`
- `_EMBED_THRESHOLD = 0.5`
- `_resolve_profile(config)` ← `config.physical.optimize_for` 읽음
- `_build_filter_prompt_texts` / `_build_map_prompt_texts` — orchestrator의 `_direct_filter` / `_direct_map` 프롬프트 그대로 미러 (placeholder 치환, rstrip 포함)
- `_embed_via_resource(embedder, texts)` — `pd.DataFrame({"text": texts})` → `predict_batch` → `embedding` 컬럼 회수
- `_generate_via_resource(lm, prompts, sys_msg)` — `prompt`+`system_message` 컬럼 → `predict_batch` → `response` 회수
- `_coarse_filter` / `_coarse_map` / `run_coarse_pipeline` (entry point)

**중요**: `resource_manager.get(...)`은 raw adapter가 아니라 Resource(`EmbeddingAdapterResource` / `LLMAdapterResource`)를 돌려줌. 따라서 `embedder.embed(...)` / `lm.generate(...)`을 직접 부르면 안 되고 반드시 `predict_batch(df)` 인터페이스를 사용해야 함. (이전 버전에서 이 버그가 있어서 이번에 수정함.)

**`/app/cadenza/baselines/coarse/__init__.py`** — `run_coarse_pipeline` export

### Cadenza 통합 지점

- `cadenza/common/config.py:18` — `PipelineBackend = Literal["cadenza", "aflow", "dyflow", "coarse"]`
- `cadenza/connectors/lotus.py:_baseline_mode` — `("aflow", "dyflow", "coarse")` 셋 모두 baseline 모드 (Cadenza 실패 시 LOTUS fallback 금지, raise)
- `cadenza/orchestrator.py:1202` — backend dispatch에 `elif backend == "coarse"` 분기 추가, `run_coarse_pipeline(...)` 호출

---

## 6. text-embedding-3-small을 TextEmbedding.default로 (방금 완료)

### 배경
- 논문에 `text-embedding-3-small` 명시 → cadenza의 default 임베딩을 여기에 맞춰야 함
- BGE-M3는 auto-discover로 등록만 되어 있고 movie Q1~Q10 어디에서도 호출 안 됐음 (`TextEmbedding.bge_m3` 별도 키, default로는 매핑된 적 없음). 그래서 movie 결과는 변동 없음.

### 변경 위치 — `/root/sembench/src/runner/generic_cadenza_runner/generic_cadenza_runner.py`

```python
_CADENZA_PLANNING_MODEL   = "azure/gpt-4.1"
_CADENZA_EXECUTION_MODEL  = "azure/gpt-4.1-mini"
_CADENZA_FAST_MODEL       = "azure/gpt-4.1-nano"        # NEW
_CADENZA_EMBEDDING_MODEL  = "azure/text-embedding-3-small"  # NEW
```

`__init__` 안에서:
1. `azure_common_config()`로 `AzureOpenAI` 클라이언트 생성
2. `AzureOpenAIEmbeddingAdapter(model=..., client=...)` 생성
3. 부모(`GenericLotusRunner`)가 만든 `self.helper_lm`(nano)을 `LotusLMAdapter`로 한 번 더 감싸 `fast_adapter`
4. `ClientRegistry`에 4개 등록: planning-lm / execution-lm / fast-lm / text-embedding-3-small
5. `rm.assign(...)`으로 4개 TaskSpec 명시 매핑:
   - `TextGeneration.default → execution-lm`
   - `TextGeneration.strong  → planning-lm`
   - `TextGeneration.fast    → fast-lm`
   - `TextEmbedding.default  → text-embedding-3-small`
6. `self.rm = rm`로 노출 (cost 회수용)

### Cost 회수 — `_update_token_usage`에 블록 추가

```python
emb_resource = self.rm.get(TextEmbedding.default)
emb_cost   = float(getattr(emb_resource, "_accumulated_cost_usd", 0.0))
emb_tokens = int(getattr(emb_resource, "_accumulated_prompt_tokens", 0))
metric.token_usage += emb_tokens
metric.money_cost  += emb_cost
# reset for next query
emb_resource._accumulated_cost_usd = 0.0
emb_resource._accumulated_prompt_tokens = 0
emb_resource._accumulated_completion_tokens = 0
```

### 검증 결과
- Direct adapter: `embed(['hello world', 'cadenza coarse baseline'])` → `prompt_tokens=7, cost=$0.00000014` ✅
- Resource.predict_batch (3행): `_accumulated_cost_usd=$0.00000026, _accumulated_prompt_tokens=13` ✅
- Runner 생성 후 4개 TaskSpec 모두 정상 매핑 확인 ✅

---

## 7. Pending Tasks (다음 세션 시작점)

### 7.1 GenericCoarseRunner 슬림화 (다음)
- 현재 `/root/sembench/src/runner/generic_coarse_runner/generic_coarse_runner.py` ~700줄, 옛날 27-preset 자체 구현 (LOTUS sem_filter 직접 호출 + Azure embedding 직접 셋업)
- **목표**: ~50줄로, `GenericCadenzaRunner` 상속 + `pipeline_backend="coarse"` 강제 + `--runner-args optimize_for=quality|balanced|efficiency` 받기
- 시나리오별 coarse_runner 파일들 (`scenario/movie/runner/coarse_runner/...`) 삭제
- 결과 메트릭은 `final/coarse_quality.json` / `final/coarse_balanced.json` / `final/coarse_efficiency.json` 식으로 분리할지 결정 필요

### 7.2 End-to-end sanity test
- 1개 쿼리(예: Movie Q1 또는 Q3)에서 cadenza_balanced vs coarse_balanced 비교
- coarse가 정상 동작하는지 + cost/quality가 합리적인 영역에 떨어지는지 확인
- 임베딩 cost가 metric에 잡히는지 SemBench 출력에서 확인

### 7.3 Coarse 본실험
- Movie Q1~Q10에 quality / balanced / efficiency 3개 프로파일 × cadenza vs coarse → 60개 데이터포인트
- Pareto 비교 그림으로 "intent-specific synthesis가 static preset보다 우월함" 증명

---

## 8. Open Issues (미해결, 우선순위 낮음)

- **sem_agg**: GT 합성이 task 자체와 동일 (순환). direct LLM(tree-reduce) 유지.
- **sem_topk**: ranking 기준 주관적, 자동 평가 불가. direct LLM(pairwise) 유지.

---

## 9. Completed (참조용)

- SemBench 연동: LotusConnector + runner 4종 ✅
- Movie Q1~Q10 promote (planning/exec 분리 셋업) ✅
- PhysicalConfig 프로파일 3개로 정비 (quality/balanced/efficiency) ✅
- Coarse baseline을 `cadenza/baselines/coarse/`로 1급 분리 ✅
- coarse.py를 Resource.predict_batch 인터페이스로 리팩토링 ✅
- text-embedding-3-small을 TextEmbedding.default로 등록 + cost tracking ✅
- GenericCadenzaRunner에 fast/embedding adapter 추가 등록 ✅
- DyFlow/AFlow 코드 추출 + safety check 수정 ✅
- sem_extract 파이프라인 (필드별 sem_map 분해, 병렬) ✅
- Symbolic Stage 동적 합성, 14종 operator 모델 업그레이드 ✅
- Sample Execution Validation, Plan Diversity/Dedup ✅
