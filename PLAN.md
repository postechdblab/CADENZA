# Current Milestone: GPU Cache Manager

## Goal
`ResourceManager`에 Size-Aware LRU 기반 GPU 캐시 매니저를 추가하여, 다수의 로컬 ML 모델이 GPU 메모리를 초과하지 않도록 자동 관리한다.

## Status: Not Started

## Problem
- 50+ 로컬 모델이 lazy init으로 등록되지만, 한번 로드되면 수동 `unload()` 전까지 GPU에 남음
- 모델 크기 편차가 큼 (90MB ~ 4GB) — 순수 LRU로는 비효율적
- OOM 방어 로직 없음

## Design: Size-Aware LRU + Pin/Unpin

### Core Components

1. **`GpuCacheManager`** (`resource/gpu_cache.py`)
   - GPU별 독립 LRU 트래커 (멀티 GPU 대응)
   - 모델 로드 전 `torch.cuda.mem_get_info()`로 여유 메모리 체크
   - 부족 시 LRU 순서로 evict하여 메모리 확보
   - 다 내려도 부족하면 CPU fallback 또는 에러
   - `max_memory_bytes` budget 설정 가능 (기본값: GPU 전체 메모리의 90%)

2. **Pin/Unpin** — 캐스케이드 실행 중인 모델 보호
   - `pin(resource_name)` / `unpin(resource_name)` — pinned 모델은 evict 대상에서 제외
   - `CadenzaEngine.execute()` 진입 시 해당 플랜이 사용할 모델들을 pin, 완료 후 unpin

3. **`BaseResource` 연동**
   - `initialize()` 호출 시 cache manager에 등록 (메모리 사용량 기록)
   - `unload()` 호출 시 cache manager에서 제거
   - 메모리 사용량: 로드 전후 `torch.cuda.memory_allocated()` 차이로 측정

### Integration Points
- `ResourceManager.__init__()` — `GpuCacheManager` 인스턴스 생성
- `BaseResource.initialize()` — 로드 전 cache manager에 여유 메모리 확보 요청
- `BaseResource.predict_batch()` — LRU 접근 시간 갱신
- `CadenzaEngine.execute()` — pin/unpin lifecycle

## Tasks

- [ ] `GpuCacheManager` 클래스 구현 (`resource/gpu_cache.py`)
- [ ] `BaseResource`에 cache manager 연동 (initialize, unload, predict_batch)
- [ ] `ResourceManager`에 cache manager 생성 및 주입
- [ ] Pin/Unpin 메커니즘 구현
- [ ] `CadenzaEngine`에 pin/unpin lifecycle 연동
- [ ] 단위 테스트 (`tests/resource/test_gpu_cache.py`)
- [ ] 멀티 GPU 시나리오 테스트
