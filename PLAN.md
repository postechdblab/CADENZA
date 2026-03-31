# PLAN

## Current: Image Pipeline Bugs

### Bug 1: Oracle JSON serialization ✅
- PIL Image를 json.dumps → 멀티모달 메시지로 변환

### Bug 2: Cross-modal enumerator missing output_prefix ✅
- conversion node (OpImageCap 등)에 output_prefix 누락 → 수정 완료

### Bug 3: Router shape mismatch on image data
- LLM이 router code 생성 시 image 컬럼에 .str 연산 시도 → shape 불일치
- Verification은 LLM이 만든 mock data (텍스트)로 검증 → 실제 PIL Image에서만 터짐
- 해결 방향: verification 시 image 컬럼에 dummy PIL Image 삽입하여 dtype mismatch 사전 차단

### Bug 4: Stage 0 cascade failure → NoneType
- 로컬 모델(CLIP/ViT) Stage 0 실패 → cascade → Stage 1 입력이 None
- cascade 로직에서 실패한 stage의 원본 df 전달 문제

---

## Completed Milestones

### 7. Image Pipeline — Oracle + Cross-modal fix ✅
- Multimodal oracle: PIL images sent as base64 ImageContent
- CrossModalProxyRule: conversion node gets output_prefix, proxy binds to prefixed column
- COCO-based image sem_filter live test added

### 6. Measurement Pipeline Fixes ✅
- Azure adapter: cost estimation via pricing table, estimated_latency_sec populated
- Cache: per-request cost stored and replayed on hit
- BO optimizer: failed plans return cost=inf, latency=inf
- Pricing table extracted to shared adapters/pricing.py

### 5. sem_join Pipeline Quality ✅
- Instruction wrapping, sample-based plan validation with canary row
- Tunable FILTER thresholds via ${var} + tune dict
- Result: Q=0.9412

### 4. Data-Aware Logical Planning ✅
- SamplePolicyRegistry: modality-aware rendering

### 3. Binary Operator Router ✅
- PAIR hint in data contract for binary operators

### 2. Qualified Column References (output_prefix) ✅
- Mandatory output_prefix enforced by validator

### 1. SemFilter/SemMap/SemJoin 목표 성능 달성 ✅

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
| test_live_sem_filter_images | **FAIL** (Bug 3, 4) |
