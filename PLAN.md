# PLAN

## Current Status: Stable ✅

6개 핵심 sem_* 연산 (filter/map/join × text/image) 모두 동작.
5회 반복 테스트 29/30 pass (97%).

---

## Completed

### Operator Model Upgrade ✅
| 연산자 | Before | After |
|---|---|---|
| OpTextNER | WikiNeural (4 types) | GLiNER (open-vocab) |
| OpTextQA | roberta-base-squad2 | deberta-v3-large-squad2 |
| OpTextKeyphrase | KBIR-Inspec | KBIR-OpenKP |
| OpTextSum | BART-large-CNN | PEGASUS-CNN/DailyMail |
| OpTextTox | ToxicBERT | RoBERTa toxicity (AUC 0.98) |
| OpTextCoref | f-coref | lingmess-coref (F1 81.4%) |
| OpTextRew | T5-base grammar | FLAN-T5-large grammar |
| OpTextRelEx/Event | REBEL-large | mREBEL-large (400 relations, 18 languages) |
| OpTextTrans | NLLB-600M | NLLB-1.3B |
| OpImageCls | CLIP ViT-B/32 | SigLIP-so400m (LLM 100%→17%) |
| OpImageSim | CLIP ViT-B/32 | SigLIP-so400m |
| OpImageEmbed | CLIP ViT-B/32 | SigLIP-so400m |
| OpImageObj | YOLOv8 (미구현) | GroundingDINO (open-vocab) |

### OpImageTextSim — Cross-Modal Join ✅
- SigLIP image-text cosine similarity
- sem_join_images 해결 (이전 FAIL → 5/5 PASS)
- bindings: `{"image": "image", "query": "string"}`

### OpImagePairScore 제거 ✅
- OpImageCls + OpImageTextSim으로 커버

### Enum Contract 강제 ✅
- open-vocab operators (GLiNER, GroundingDINO)에서 output이
  candidate labels 밖이면 drop
- `enum_from_param="labels"` 계약이 정직하게 유지됨

### Logging 통합 ✅
- PipelineReport.record_*()에서 자동 logger.info
- 노드별 실행 시간, cascade stage별 비율, BO trial별 LLM%
- orchestrator 중복 로거 제거

### Sample Execution Validation ✅
- plan candidates를 2 rows로 crash-test
- crash 시 에러를 planner에 피드백 → plan 수정 (refine_with_error)
- 원래 plan 구조 유지하면서 컬럼 참조 등만 수정

### Router Prompt 개선 ✅
- 이미지 PIL metadata feature 허용 (size, brightness, aspect ratio)
- cross-modal operators에서 text column feature 추출 허용
- 이미지 operator router: Random Router fallback → 정상 생성

### Symbolic Stage 동적 합성 ✅
- 3-stage cascade: symbolic(코드) → specialized(ML) → general_purpose(LLM)
- `LogicalOpSpec.symbolic_mode`: binary / score / none
  - binary (11): NER, Cls, Senti, Claim, RelEx, Event, NLI, Relevance, Tox, Lang, Keyphrase
  - score (2): TextSim, ImageSim
  - none (27): 생성, 임베딩, 이미지-only, 오디오
- SymbolicStageFactory: LLM이 Python 코드 생성, sample verification 후 삽입
- sem_filter에서 79% rows를 코드로 처리 (cost=0)

### 이전 완료 항목
- Reasoning-Based Plan Diversity ✅
- Unified Params + Expression Tree ✅
- All Operators Read from df Columns ✅
- BO FILTER tune 수집, early-stop 제거 ✅
- Plan signature dedup + rejection feedback ✅

---

## Azure Live 테스트 현황 (5회 반복)

| 테스트 | Pass Rate | Avg Q | Avg LLM% |
|--------|-----------|-------|----------|
| sem_filter | 5/5 | 0.96 | 18% |
| sem_map | 5/5 | 0.99 | 6% |
| sem_join | 4/5 | 0.74* | 11% |
| sem_filter_images | 5/5 | 0.95 | 80% |
| sem_map_images | 5/5 | 0.90 | 53% |
| sem_join_images | 5/5 | 1.00 | 77% |

*sem_join 1회 실패: LLM planner가 OpTextSim을 생성하지 않은 경우 (OpTextNLI/Keyphrase만 생성 → Q=0)

---

## Remaining / Future

### sem_join 텍스트 안정성 (80% → 100%)
- 원인: b_log=3 seeds 중 OpTextSim이 안 나올 때
- 방향: seed 수 증가, 또는 planner prompt에서 similarity operator 유도

### 이미지 LLM 비율 개선
- sem_filter_images: 80% LLM (OpImageSceneRel이 LLM 의존)
- sem_join_images: 77% LLM (SigLIP cascade + router 최적화 여지)
- cross-modal에서는 본질적으로 LLM 비율 높음

### Legacy 정리
- bind/op_params 필드 완전 제거 (현재 backward compat 유지)
- FILTER legacy string path 제거 (현재 dual path)
- 미사용 resource tool 파일 5개 (grounding_dino, image_classification, sam, trocr ×2)

### Symbolic Stage 고도화
- plan refine에서 structure 유지하면서 수정하는 로직 개선
- symbolic stage가 router에 의해 bypass되는 경우 최적화
