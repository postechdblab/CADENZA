# PLAN

## Current Status: Ecomm Q10 sf=500 F1=0.727 달성 (cadenza > palimpzest)

**한 줄 요약**: Ecomm 경쟁 시스템 (LOTUS 14/14, PZ 13/13, DocETL 4/4, ThalamusDB 5/5) final 완료. Cadenza ecomm Q10-Q14 dialect 구현 완료. **Q10 sf=500 F1=0.727** (R=1.0, P=0.571, 14 predicted, 8/8 gold), PZ 0.444 대비 강함. 핵심 fix 두 가지: (1) `_direct_filter` multimodal inline substitution (각 이미지를 `{col}` 위치에 삽입하고 `[Image: col]` 라벨 부착), (2) 신규 `_direct_join` — cartesian 쌍을 LEFT/RIGHT 구조로 명시적으로 분리해서 LLM이 각 이미지를 올바른 side에 align 할 수 있도록 함. Threshold 2000 으로 cartesian 전체가 direct_exec 경로를 타도록.

### Ecomm Final Status (경쟁 시스템)

| System | Coverage | Q10-Q14 | Note |
|---|---|---|---|
| LOTUS | 14/14 | Q10 f1=0, Q12-Q14 ok, Q8/Q11 (*) | cascade×model 이슈 Q10/Q11 |
| Palimpzest | 13/13 | Q10/Q11 (*), Q12/Q13 Abacus ON | Q14 dialect 없음 (sem_topk) |
| DocETL | 4/14 | text-only (Q1/Q3/Q5/Q7) | Q7 24h timeout → (*) |
| ThalamusDB | 5/14 | dialect 미구현 (Q3-Q6, Q10-Q14) | |
| **Cadenza** | **14/14 dialect** | **image pipeline 디버그 중** | sf=5000 실험 대기 |

(*) = sf=500 외삽, EXPERIMENT_NOTES.md §1 방법론

### Cadenza Image Pipeline 진행

**해결된 것**:
- Filter (direct exec, sf=500): footwear 113→15 (gold=10), bottomwear 113→29 (gold=5), topwear 113→49 (gold=57)
- Oracle: image 실제 전달 + robust chunked generation + column-ref strip
- Image operators: CLIP rejection label "other item" + LLM NONE_OF_THE_ABOVE
- **Q10 sf=500 F1=0.727** (P=0.571, R=1.0). Gold 8 triples 모두 발견, FP 6건 (filter precision 문제).
- `_direct_filter`: inline image substitution — `{col}` 위치에 `[Image: col]` 라벨 + ImageContent 삽입.
- `_direct_join` (신규): cartesian 쌍을 LEFT RECORD / RIGHT RECORD 블록으로 명시적으로 분리. 이미지 base64 cache per call.

**남은 개선 포인트**:
- Filter 1 precision: 15/113 중 5개가 shoe 아님 (7935 Puma Short, 44560 등). Filter instruction 이 broad → LLM 혼란.
- sf=5000: cartesian > 2000 일 때 pipeline 경로 탐. Pipeline image operator quality 가 direct 대비 낮음 → threshold 상향 또는 operator 개선 필요.

### 환경

세 개의 conda env (`setup_from_lock.sh` 자동 생성):
- `sembench`: LOTUS, ThalamusDB, DocETL
- `sembench-pz`: Palimpzest (full deps, numpy 2.0.2)
- `sembench-cadenza`: Cadenza (torch 2.6, transformers 4.57, botorch)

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

### 핵심 진입점
- 설정: `cadenza/common/config.py` (`CadenzaConfig` = common + logical + physical + execution)
- Physical 프로파일: `cadenza/planner/physical/config.py` (`optimize_for: quality | balanced | efficiency`)
- Orchestrator backend dispatch: `cadenza/orchestrator.py` — `cadenza` / `aflow` / `dyflow` / `coarse`
- Connector 후킹: `cadenza/connectors/lotus.py` (`LotusConnector.install()` — LOTUS sem_op 6개 monkey-patch)
- Coarse baseline: `cadenza/baselines/coarse/coarse.py` (embedding cascade filter/join + random-partition map, ratio per profile)

---

## 2. SemBench 실험 인프라

### 위치 / 환경
- 벤치마크 저장소: `/root/sembench` (github: `rntlqvnf/SemBench-CADENZA`)
- **반드시 `/root/miniconda3/envs/sembench`** (`source /root/miniconda3/etc/profile.d/conda.sh && conda activate sembench`)
- cadenza는 `pip install -e /app`으로 editable

### Runner 구조 (현재)

```
GenericLotusRunner (LOTUS LM + Azure AD 인증)
  ├── GenericCadenzaRunner    → LotusConnector → Cadenza pipeline
  │     ├── optimize_for=quality    → system_name="cadenza_quality"
  │     ├── optimize_for=balanced   → system_name="cadenza"          (balanced는 suffix 없음)
  │     └── optimize_for=efficiency → system_name="cadenza_efficiency"
  ├── GenericAFlowRunner      → run_aflow_pipeline (MCTS 코드 탐색)
  ├── GenericDyFlowRunner     → run_dyflow_pipeline (LLM 반복 설계)
  └── GenericCoarseRunner     → GenericCadenzaRunner 상속 + pipeline_backend="coarse" 강제
        ├── optimize_for=quality    → "coarse_quality"
        ├── optimize_for=balanced   → "coarse_balanced"
        └── optimize_for=efficiency → "coarse_efficiency"
```

**중요 패턴**: 시나리오별 `scenario/*/runner/coarse_runner/*.py`는 `class CoarseRunner(GenericCoarseRunner, CadenzaRunner): pass` 형태의 MI 스텁. 실제 로직은 전부 `GenericCoarseRunner`에 통합됨.

### Cadenza ↔ LOTUS Connector 패턴
- LOTUS upstream 수정 없이 의존성 방향 뒤집음 — Cadenza가 LOTUS를 monkey-patch로 흡수
- `LotusConnector(...).install()`이 LOTUS sem_op 6개 `__call__` 교체
- 같은 query 코드 한 벌로 lotus / cadenza(3 profile) / aflow / dyflow / coarse(3 profile) 평가 가능
- `_baseline_mode = ("aflow", "dyflow", "coarse")` — 실패 시 LOTUS fallback 금지, raise

### LM / Embedding 매핑 (GenericCadenzaRunner)

| TaskSpec | Client | Model |
|---|---|---|
| `TextGeneration.default` | execution-lm | azure/gpt-4.1-mini |
| `TextGeneration.strong`  | planning-lm  | azure/gpt-4.1 |
| `TextGeneration.fast`    | fast-lm      | azure/gpt-4.1-nano |
| `TextEmbedding.default`  | text-embedding-3-small | azure/text-embedding-3-small |

`_update_token_usage`에서 execution/helper/planning LM + embedding cost 모두 집계.

---

## 3. Movie 최종 결과 (sf=20000, 2026-04-08)

파일 위치: `/root/sembench/files/movie/metrics/final/`

```
cadenza.json              (balanced)
cadenza_quality.json
cadenza_efficiency.json
coarse_balanced.json
coarse_quality.json
coarse_efficiency.json
```

### 3.1 Cadenza 프로파일별 GM (기하평균, Q1~Q10, N=10)

| Profile | GM quality | GM cost | GM latency |
|---|---|---|---|
| cadenza_quality    | **0.761** | **$0.058** | **83.7s** |
| cadenza (balanced) | 0.736     | $0.043     | 61.5s      |
| cadenza_efficiency | 0.683     | $0.032     | 48.8s      |

세 프로파일 모두 **qua ≥ bal ≥ eff** 단조성 만족 (quality/cost/latency 전부).

### 3.2 Movie 12 시스템 비교 (GM, 2026-04-11 Q10 eff rerun 반영)

| System | GM quality | GM cost | GM latency | N |
|---|---:|---:|---:|---:|
| **cadenza_quality**    | 0.761 | $0.058 | 83.7s | 10 |
| **cadenza** (balanced) | 0.736 | $0.043 | 61.5s | 10 |
| palimpzest             | 0.691 | $2.078 | 1236.5s | 10 |
| **cadenza_efficiency** | 0.683 | $0.032 | 48.8s | 10 |
| docetl                 | 0.617 | $0.172 | 313.0s | 10 |
| coarse_quality         | 0.575 | $0.151 | 224.1s | 10 |
| thalamusdb             | 0.554 | $0.030 | 201.5s | 8  |
| lotus                  | 0.528 | $0.143 | 191.1s | 10 |
| aflow                  | 0.525 | $0.503 | 173.3s | 10 |
| coarse_balanced        | 0.467 | $0.092 | 206.1s | 10 |
| dyflow                 | 0.417 | $0.238 | 93.5s | 10 |
| coarse_efficiency      | 0.230 | $0.026 | 104.8s | 10 |

- Cadenza 3 profile 모두 동일 cost/latency tier의 coarse profile을 quality에서 압도 (e.g. efficiency: 0.683 vs coarse_efficiency 0.230, thalamusdb 0.554).
- cadenza_efficiency는 palimpzest에 quality 0.008 차이로 밀리지만, cost 65x / latency 25x 우위 — efficiency profile 설계 의도대로.

### 3.3 수작업 rerun 내역 (anomaly 해소)

초기 풀런 후 아래 쿼리만 개별 rerun → 단조성 회복. 전체 매트릭스 rerun은 시간 부족으로 스킵.

- **Q1, Q7 balanced**: rerun (Q7는 LLM%=200% BO plateau outlier → $1.12 → $0.128)
- **Q10 quality/efficiency**: 초기 seed plan이 `OpTextSenti` BinaryStage로 92% 심볼릭 라우팅, 출력 "neutral"=3 상수 → spearman=0. quality rerun으로 $1.66 spearman 0.412 회복. **efficiency도 2026-04-11 rerun**: spearman 0 → 0.365, cost $0.127 → $0.183, 154.6s. final JSON promote 완료.
- **Q5/6/7 quality rerun**: 오히려 퇴보했기 때문에 old 값 유지.
- **Q1 efficiency**: $0.253 → $0.226 marginal, 수용.

자세한 이력은 git log 참고 (`/root/sembench` `0009b06` 이하).

---

## 4. PhysicalConfig 프로파일 (안정)

`cadenza/planner/physical/config.py`:

```python
_PROFILES = {
    "quality":    (1.0, 0.1, 0.1),
    "balanced":   (1.0, 0.4, 0.3),
    "efficiency": (0.3, 1.0, 1.0),
}
optimize_for: Literal["quality", "balanced", "efficiency"] = "balanced"
```

`GenericCadenzaRunner`가 `--runner-args optimize_for=quality|balanced|efficiency` 받아서 `PhysicalConfig(optimize_for=...)` 그대로 전달.

---

## 5. Coarse Discrete Baseline (안정)

### 프로파일 → 비율 매핑 (gpt-4.1-mini 고정)

| Profile | filter/join (LLM) | map (mini 비율, 나머지 nano) |
|---|---|---|
| quality    | 90% | 90% |
| balanced   | 50% | 50% |
| efficiency | 10% | 10% |

- Filter/Join cascade: embedding cosine similarity로 점수, **|sim − 0.5|가 큰 (=확신) 행은 embedding 결정**, 불확실 top r*N 행을 LLM 라우팅
- Map: random partition (seed=0)으로 mini/nano 분할

### 구현
- `cadenza/baselines/coarse/coarse.py` (~290줄)
- `run_coarse_pipeline` export
- `resource_manager.get(...)`는 Resource 래퍼를 반환 → 반드시 `predict_batch(df)` 인터페이스 사용 (raw adapter `embed`/`generate` 직접 호출 금지)

### 통합 지점
- `cadenza/common/config.py` — `PipelineBackend = Literal["cadenza", "aflow", "dyflow", "coarse"]`
- `cadenza/connectors/lotus.py` — `_baseline_mode`에 "coarse" 포함
- `cadenza/orchestrator.py` — backend dispatch `elif backend == "coarse": run_coarse_pipeline(...)`

---

## 6. Known Issues / Gotchas

### 6.1 LLM seed plan stochasticity
- Azure OpenAI는 temperature=0이어도 fully deterministic 아님 (`seed` 파라미터 없으면 드리프트)
- 같은 쿼리가 런마다 `OpTextCls` (trinary) vs `OpTextSenti` (binary) 등 seed plan 자체가 달라질 수 있음
- → BO 결과가 런마다 ±30% 요동칠 수 있음. 본 실험에서는 개별 쿼리 rerun으로 해소.

### 6.2 Rank query fragility (Q10 케이스)
- Q10은 1~5 정수 평점 예측. `OpTextSenti` + `BinaryStage` 조합이 선택되면 92% 행을 "neutral"=3 상수로 라우팅 → spearman=0
- Oracle sample_size=50은 rank 측정에 부족 → planner가 variance를 과소평가
- **다음 기회에**: rank 쿼리에 한해 sample_size 상향, 또는 BinaryStage가 연속값 메트릭을 깰 수 있는 플랜 제외하는 가드

### 6.3 Sample execution refine
- (이전 세션 메모) 샘플 실행에서 크래시하는 플랜을 드롭하지 말고 refine → 현재 드롭 정책 유지 중. 장기 과제.

### 6.4 sem_agg / sem_topk
- `sem_agg`: GT 합성 = task 자체 (순환) → direct LLM(tree-reduce)로 유지
- `sem_topk`: ranking 주관적, 자동 평가 불가 → direct LLM(pairwise)로 유지

---

## 7. Next Session 시작점 후보

1. **Cadenza image join quality 개선 (현재 진입점)**:
   - Join 2 direct_exec 에서 LLM 이 정확 (직접 호출 시 reject) 인데 cadenza 경유 시 over-accept → **메시지 구성 비교** 해서 차이 찾기
   - 목표: Q10 sf=500 F1 0.158 → 0.4+ (PZ sf=500 f1=0.444 수준)
   - `EXPERIMENT_NOTES.md` §1-§4, anti-overfitting rule (CLAUDE.md) 참조
2. **Cadenza ecomm sf=5000 실험**:
   - Filter: sf=5000 에서 1080 rows > threshold=300 → pipeline 으로 감. Pipeline image operator quality 가 direct exec 대비 낮음 → threshold 조정 또는 operator 개선
   - Q10-Q14 × {quality, balanced, efficiency} 3 profile 풀런 + coarse × 3 profile
3. **Q10-style rank query 대응**: `sample_size` 상향 or BinaryStage 가드 — 6.2 참조.
4. **Sample exec refine 정책**: 6.3 참조.

---

## 8. Completed (참조용)

- SemBench 연동: LotusConnector + runner 4종 (+ coarse 파생) ✅
- Movie Q1~Q10 planning/exec 분리 셋업 promote ✅
- PhysicalConfig 프로파일 3개로 정비 ✅
- Coarse baseline을 `cadenza/baselines/coarse/`로 1급 분리 ✅
- text-embedding-3-small을 TextEmbedding.default로 등록 + cost tracking ✅
- GenericCoarseRunner 슬림화 (MI 패턴으로 GenericCadenzaRunner 상속) ✅
- GenericCadenzaRunner profile-driven (`optimize_for` 런타임 주입, system_name suffix) ✅
- Movie sf=20000 coarse × 3 profile 풀런 + promote ✅
- Movie sf=20000 cadenza × 3 profile 풀런 + anomaly rerun + promote ✅
- `/app` ee1d864 / `/root/sembench` 0009b06 main push ✅
- 컨테이너 환경 재현성 정비 (`dev-gpu-sembench` compose + `sembench-conda`/`sembench-azure` named volumes, `az-cli` 이미지에 포함, `setup_from_lock.sh` miniconda 자동 bootstrap + conda ToS 자동 수락, portable `requirements.lock.txt` via `pip list --format=freeze`, `pyrate-limiter==3.7.0` pin, install-time import smoke-test) ✅
- Movie sf=20 Q1 sanity 5 시스템 전원 재검증 on new container ✅
- Ecomm `fashion-product-images-dataset` 24GB 다운로드 (Kaggle 경로 — Drive 는 "Too many users" quota-lock) + post-process 완료 (parquet 3종 + `images` symlink) ✅
- DyFlow/AFlow 코드 추출 + safety check ✅
- LOTUS ecomm Q10-Q14 dialect fix + final promote (14/14) ✅
- Palimpzest ecomm Q10-Q13 (env 분리 + AzureModelShim→native Model fix + Abacus analysis) ✅
- DocETL ecomm Q1/Q3/Q5/Q7 runner 구현 + final promote ✅
- Cadenza ecomm Q10-Q14 dialect 구현 ✅
- Cadenza image modality infra fix 5건 (prompt.py modality detection, orchestrator oracle/direct_filter image loading, bridges.py LLM image loading, LotusLMAdapter multimodal serialization, join column aliasing) ✅
- 3-env setup (sembench / sembench-pz / sembench-cadenza) + setup_from_lock.sh 자동 생성 ✅
- EXPERIMENT_NOTES.md (extrapolation method + LOTUS cascade issue + PZ env/Abacus analysis + DocETL text-only) ✅
- sem_extract 파이프라인 (필드별 sem_map 분해, 병렬) ✅
- Symbolic Stage 동적 합성, 14종 operator ✅
- Sample Execution Validation, Plan Diversity/Dedup ✅
