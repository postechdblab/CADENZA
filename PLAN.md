# PLAN

## Current: Image Pipeline Quality

Image sem_filter passes but Q=0.4. Remaining issues:
- Canary validation ineffective for images (CLIP classifies empty images → canary not dropped)
- L_norm=1.0 consistently — latency estimation issue for image operators
- Q=0.4 — need to investigate which plan/operator is selected and why quality is low

---

## Completed Milestones

### 8. Image Pipeline Fixes ✅
- Bug 1: Oracle multimodal — PIL images sent as base64 ImageContent
- Bug 2: CrossModalProxyRule — conversion node gets output_prefix
- Bug 3: Router verification — synthesized mock data with correct dtypes (PIL Image)
- Bug 4: LLMAdapterResource auto-converts PIL Images to multimodal messages
- COCO-based image sem_filter live test added and passing

### 7. Measurement Pipeline Fixes ✅
- Cost estimation, estimated_latency, cache cost replay, BO failure metrics

### 6. sem_join Pipeline Quality ✅
- Instruction wrapping, canary validation, tunable FILTER thresholds
- Q=0.9412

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
| test_live_sem_extract | PASS |
| test_live_sem_agg | PASS |
| test_live_sem_topk | PASS |
| test_live_adapter_generate | PASS |
| test_live_adapter_batch | PASS |
| test_live_binary_router_synthesis | PASS |
| test_live_sem_filter_images | **PASS** (Q=0.4) |
