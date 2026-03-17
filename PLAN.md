# Current Milestone: GPU Cache Manager

## Goal
`ResourceManager`에 Size-Aware LRU 기반 GPU 캐시 매니저를 추가하여, 다수의 로컬 ML 모델이 GPU 메모리를 초과하지 않도록 자동 관리한다.

## Status: Complete

## Problem
- 50+ 로컬 모델이 lazy init으로 등록되지만, 한번 로드되면 수동 `unload()` 전까지 GPU에 남음
- 모델 크기 편차가 큼 (90MB ~ 4GB) — 순수 LRU로는 비효율적
- OOM 방어 로직 없음
- 캐스케이드 실행 중 다른 operator가 evict하면 재로드 비용 발생

## Design: Size-Aware LRU + Pin/Unpin

### 1. `GpuCacheManager` (`resource/gpu_cache.py`)

GPU 디바이스별로 로드된 모델을 추적하고, 메모리 budget 초과 시 LRU 순서로 evict한다.

```python
class GpuCacheManager:
    def __init__(self, memory_fraction: float = 0.9):
        """
        Args:
            memory_fraction: GPU 전체 메모리 중 사용할 비율 (기본 90%).
                             나머지 10%는 PyTorch 내부 fragmentation/overhead 버퍼.
        """

    # --- 핵심 API ---

    def ensure_memory(self, device: int, required_bytes: int) -> list[str]:
        """모델 로드 전 호출. device에 required_bytes만큼 여유가 없으면
        LRU 순서로 evict 대상을 선정하여 이름 리스트를 반환.
        호출자(BaseResource)가 ResourceManager.unload()로 실제 해제.
        확보 불가 시 raise MemoryError."""

    def register_loaded(self, resource_name: str, device: int, memory_bytes: int) -> None:
        """모델 로드 완료 후 호출. LRU 트래커에 등록."""

    def notify_access(self, resource_name: str) -> None:
        """predict_batch() 호출 시. LRU 순서 갱신."""

    def notify_unloaded(self, resource_name: str) -> None:
        """unload() 후 호출. 트래커에서 제거."""

    def pin(self, resource_name: str) -> None:
        """Reference count 증가. evict 대상에서 제외."""

    def unpin(self, resource_name: str) -> None:
        """Reference count 감소. 0이 되면 evict 가능."""

    def validate_plan_fits(self, specs: set[str], device: int) -> None:
        """pin 대상 모델들의 총 메모리가 GPU budget을 초과하면 경고 로그."""

    # --- 조회 ---

    def get_usage(self, device: int) -> dict:
        """{ 'total': int, 'budget': int, 'used': int, 'free': int, 'loaded_models': [...] }"""
```

**내부 구조:**
```python
@dataclass
class _CacheEntry:
    resource_name: str
    device: int
    memory_bytes: int
    last_access: float       # time.monotonic()
    pin_count: int = 0       # reference counting (0 = evictable)
```
- `_entries: dict[str, _CacheEntry]` — resource_name → entry
- `_device_budgets: dict[int, int]` — GPU별 memory budget (bytes)
- LRU 순서: `last_access` 기준 정렬. 모델 수 50~100개 수준이므로 O(N) 탐색 충분

**Pin/Unpin — Reference Counting:**

두 개의 쿼리(스레드)가 동시에 같은 모델을 사용할 경우를 대비하여 boolean이 아닌 reference count를 사용한다.

```
Query A: pin(Model_X) → count=1
Query B: pin(Model_X) → count=2
Query A 종료: unpin(Model_X) → count=1  (여전히 pinned)
Query B 종료: unpin(Model_X) → count=0  (evict 가능)
```

```python
def pin(self, resource_name: str) -> None:
    with self._lock:
        if resource_name in self._entries:
            self._entries[resource_name].pin_count += 1

def unpin(self, resource_name: str) -> None:
    with self._lock:
        if resource_name in self._entries:
            self._entries[resource_name].pin_count = max(0, self._entries[resource_name].pin_count - 1)

# eviction 조건: entry.pin_count == 0
```

**Eviction 로직 (`ensure_memory`):**

`ensure_memory`는 직접 unload하지 않고 evict 대상 리스트만 반환한다.
이를 통해 `GpuCacheManager`가 `ResourceManager`나 `BaseResource` 객체에 의존하지 않는다.

```
1. torch.cuda.empty_cache()  # PyTorch caching allocator가 쥐고 있는 여유분 먼저 반환
2. free, total = torch.cuda.mem_get_info(device)
3. if free >= required_bytes: return []  # 충분하면 pass
4. 해당 device의 unpinned (pin_count == 0) 엔트리를 last_access 오름차순 정렬
5. evict_list에 하나씩 추가 → 해당 entry의 memory_bytes를 free에 가산
6. free >= required_bytes 되면 stop → return evict_list
7. 전부 내려도 부족 → raise MemoryError("GPU {device}: need {required}B, max freeable {freeable}B")
```

> **PyTorch Caching Allocator 주의:** `torch.cuda.mem_get_info()`는 OS 관점의 여유 메모리를 반환한다.
> PyTorch는 모델 unload 후에도 메모리를 OS에 즉시 반환하지 않고 내부 캐시(Reserved)로 보유한다.
> 따라서 여유 메모리 측정 전에 반드시 `torch.cuda.empty_cache()`를 호출하여
> PyTorch 캐시를 비운 뒤 측정해야 불필요한 eviction을 방지할 수 있다.

**메모리 측정:**
```python
before = torch.cuda.memory_allocated(device)
model = self._load_model()
after = torch.cuda.memory_allocated(device)
measured = after - before
```
- CPU-only (device == -1) 모델은 cache manager에서 추적하지 않음 (GPU 메모리와 무관)

**Cold Start — 예상 크기 힌트:**

처음 로드하는 모델은 GPU 메모리 사용량을 미리 알 수 없다.
`BaseResource`에 `estimated_gpu_bytes` 속성을 추가하여 힌트를 제공한다.

```python
class BaseResource:
    estimated_gpu_bytes: int = 1 * 1024 * 1024 * 1024  # 기본 1GB

# 각 tool에서 오버라이드 가능
class BertNerResource(BaseResource):
    estimated_gpu_bytes = 400 * 1024 * 1024  # 400MB
```

- `ensure_memory` 호출 시 `estimated_gpu_bytes`를 전달
- `register_loaded` 호출 시 실제 측정값으로 보정
- 힌트가 실제보다 작아도 안전: 로드 중 OOM 발생 시 PyTorch가 예외를 던지며, retry 로직에서 추가 eviction 가능

### 2. `BaseResource` 변경 (`resource/base_resource.py`)

최소한의 변경으로 cache manager를 연동한다.

**새 속성:**
```python
estimated_gpu_bytes: int = 1 * 1024 * 1024 * 1024  # 기본 1GB, 서브클래스에서 오버라이드
_gpu_memory_bytes: int = 0  # 실측값 (register_loaded 후 갱신)
```

**`initialize()` 변경:**
```python
def initialize(self) -> None:
    if self._is_initialized:
        return

    cache_mgr = getattr(self.rm, '_gpu_cache', None) if self.rm else None

    if cache_mgr is not None and self.device >= 0:
        import torch

        # 1. 공간 확보 (예상 사이즈 기반)
        evict_targets = cache_mgr.ensure_memory(self.device, self.estimated_gpu_bytes)

        # 2. evict 대상 unload (ResourceManager를 통해 안전하게)
        for target in evict_targets:
            self.rm.unload(target)

        # 3. 모델 로드 및 실제 메모리 측정
        before = torch.cuda.memory_allocated(self.device)
        self._model = self._load_model()
        self._is_initialized = True
        after = torch.cuda.memory_allocated(self.device)

        # 4. 실제 사이즈로 캐시 매니저에 등록
        self._gpu_memory_bytes = max(after - before, 0)
        cache_mgr.register_loaded(self.name, self.device, self._gpu_memory_bytes)
    else:
        # CPU 모델 또는 cache manager 없음: 기존 동작
        self._model = self._load_model()
        self._is_initialized = True
```

**`unload()` 변경:**
```python
def unload(self) -> None:
    if self._is_initialized and self._model is not None:
        cache_mgr = getattr(self.rm, '_gpu_cache', None) if self.rm else None
        if cache_mgr is not None:
            cache_mgr.notify_unloaded(self.name)

        del self._model
        self._model = None
        self._is_initialized = False
        self._gpu_memory_bytes = 0

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        logger.info(f"Unloaded resource: {self.name}")
```

**`predict_batch()` 변경:**
```python
# lock 획득 직후, _is_initialized 체크 전에 추가:
cache_mgr = getattr(self.rm, '_gpu_cache', None) if self.rm else None
if cache_mgr is not None and self._is_initialized:
    cache_mgr.notify_access(self.name)
```

### 3. `ResourceManager` 변경 (`resource/resource_manager.py`)

```python
class ResourceManager:
    def __init__(self, ..., gpu_memory_fraction: float = 0.9):
        # ... 기존 코드 ...
        self._gpu_cache = GpuCacheManager(memory_fraction=gpu_memory_fraction)
```

- `GpuCacheManager`는 `ResourceManager` 생성 시 자동 생성
- 기존 `GpuRoundRobinAllocator`는 그대로 유지 (역할이 다름: 디바이스 배정 vs 메모리 관리)
- `unload()` 메서드는 기존 그대로 동작 (내부적으로 `BaseResource.unload()` → `cache_mgr.notify_unloaded()`)
- `print_status()`에 GPU별 메모리 사용량 표시 추가

### 4. Pin/Unpin — `CadenzaEngine` 연동 (`execution/engine.py`)

캐스케이드 실행 중 사용될 모델들을 보호한다.

**대상 파악:**
- `PhysicalOperator.stages`의 각 `Stage.backend`가 `ResourceBackend`이면 `backend.spec`이 모델 이름
- `engine.execute()` 진입 시 plan의 모든 CATALOG 노드 → operator → stages → ResourceBackend.spec 수집

**`execute()` 변경:**
```python
def execute(self, plan, tables, *, router_fns=None) -> ExecutionResult:
    self._validate_plan(plan, tables)

    # Pin: 이 plan이 사용할 모든 resource를 보호
    pinned = self._pin_plan_resources(plan)

    try:
        # ... 기존 실행 로직 ...
        return ExecutionResult(output=buffers[plan.output], stats=stats)
    finally:
        # Unpin: 항상 해제 (에러 시에도)
        self._unpin_resources(pinned)

def _pin_plan_resources(self, plan: Plan) -> set[str]:
    """plan에서 사용하는 모든 ResourceBackend.spec을 pin하고 이름 집합 반환."""
    if self.rm is None:
        return set()
    cache_mgr = getattr(self.rm, '_gpu_cache', None)
    if cache_mgr is None:
        return set()

    specs = set()
    for node in plan.nodes:
        if node.op != "CATALOG":
            continue
        operator = self.catalog.get_operator(node.name)
        if operator is None:
            continue
        for stage in operator.stages:
            if isinstance(stage.backend, ResourceBackend):
                specs.add(str(stage.backend.spec))

    # Plan-level OOM 사전 검증
    cache_mgr.validate_plan_fits(specs, device=...)

    for spec in specs:
        cache_mgr.pin(spec)
    return specs

def _unpin_resources(self, pinned: set[str]) -> None:
    cache_mgr = getattr(self.rm, '_gpu_cache', None)
    if cache_mgr is None:
        return
    for spec in pinned:
        cache_mgr.unpin(spec)
```

**Plan-level OOM 사전 검증 (`validate_plan_fits`):**

pin 대상 모델들의 총 예상 메모리가 GPU budget을 초과하면 실행 전에 warning을 로그한다.
이미 로드된 모델은 실측값, 미로드 모델은 `estimated_gpu_bytes`를 사용하여 합산한다.

```python
def validate_plan_fits(self, specs: set[str], device: int) -> None:
    total_estimated = sum(
        self._entries[s].memory_bytes if s in self._entries
        else self._default_estimate  # 미로드 모델은 기본 추정
        for s in specs
    )
    budget = self._device_budgets.get(device, 0)
    if total_estimated > budget:
        logger.warning(
            f"Plan requires ~{total_estimated/1e9:.1f}GB but GPU {device} budget is "
            f"{budget/1e9:.1f}GB. OOM may occur during execution."
        )
```

### 5. Thread Safety

- `GpuCacheManager` 내부에 `threading.Lock` 하나
- `ensure_memory`, `register_loaded`, `notify_access`, `notify_unloaded`, `pin`, `unpin` 모두 lock으로 보호
- `BaseResource`는 이미 개별 lock 보유 → cache manager lock과 이중 lock이 되지만, cache manager lock이 항상 inner lock이므로 deadlock 없음
- `_unpin_resources()`는 try/finally 안에서 호출되므로 예외 발생 시에도 reference count가 정확히 감소

### 6. torch 미설치 시 동작

- `GpuCacheManager.__init__()`: torch import 실패 → `self._disabled = True`
- disabled 모드: 모든 메서드 no-op (`ensure_memory` → `[]`, `pin`/`unpin` → pass, etc.)
- `BaseResource.initialize()`: `cache_mgr is None` 또는 `device < 0` → 기존 동작

## Task Order (TDD: 테스트 먼저)

테스트 코드를 먼저 작성하여 API 계약을 확정한 뒤, 구현을 진행한다.

- [x] **Task 0**: 테스트 코드 작성 (`tests/resource/test_gpu_cache.py`) — 37 tests
- [x] **Task 1**: `GpuCacheManager` 클래스 구현 (`resource/gpu_cache.py`) → Task 0 테스트 통과
- [x] **Task 2**: `BaseResource` 연동 (`resource/base_resource.py`) → 11 integration tests 통과
- [x] **Task 3**: `ResourceManager` 연동 (`resource/resource_manager.py`) → `gpu_memory_fraction` param 추가
- [x] **Task 4**: Pin/Unpin lifecycle (`execution/engine.py`) → 6 engine tests 통과

---

## Task 0: 테스트 설계 (`tests/resource/test_gpu_cache.py`)

### Mock 인프라

torch.cuda를 mock하여 GPU 없이도 전체 로직을 검증한다.
기존 `conftest.py`의 `DummyResource`를 재활용하고, GPU 메모리 시뮬레이터를 추가한다.

```python
# --- GPU 메모리 시뮬레이터 (Multi-GPU 지원) ---

from collections import defaultdict

class FakeGpuMemory:
    """torch.cuda를 대체하는 fake. 테스트에서 GPU 메모리 상태를 제어한다.
    디바이스별로 독립적인 메모리 상태를 추적한다."""

    def __init__(self, total_bytes: int = 8 * 1024**3, num_devices: int = 2):
        self.total = total_bytes
        self._num_devices = num_devices
        self.allocated: dict[int, int] = defaultdict(int)  # device_id → bytes
        self._empty_cache_called = False

    def mem_get_info(self, device: int = 0) -> tuple[int, int]:
        free = self.total - self.allocated[device]
        return (free, self.total)

    def memory_allocated(self, device: int = 0) -> int:
        return self.allocated[device]

    def empty_cache(self) -> None:
        self._empty_cache_called = True

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return self._num_devices

    def simulate_load(self, device: int, size_bytes: int) -> None:
        """모델 로드를 시뮬레이션. 해당 device의 allocated 증가."""
        self.allocated[device] += size_bytes

    def simulate_unload(self, device: int, size_bytes: int) -> None:
        """모델 언로드를 시뮬레이션. 해당 device의 allocated 감소."""
        self.allocated[device] = max(0, self.allocated[device] - size_bytes)


@pytest.fixture
def fake_gpu():
    return FakeGpuMemory(total_bytes=8 * 1024**3, num_devices=2)  # 8GB × 2 GPU


@pytest.fixture
def cache_mgr(fake_gpu, monkeypatch):
    """torch.cuda를 fake로 교체한 GpuCacheManager를 반환."""
    # monkeypatch로 torch.cuda 함수들을 fake로 교체
    # GpuCacheManager 내부에서 사용하는 torch.cuda.* 호출이 fake로 라우팅됨
    ...
    return GpuCacheManager(memory_fraction=0.9)
```

### 테스트 케이스

#### A. `GpuCacheManager` 단위 테스트

```python
# ─────────────────────────────────────────────────────
# A1. register_loaded / notify_unloaded — 기본 등록/해제
# ─────────────────────────────────────────────────────

class TestRegisterAndUnload:

    def test_register_loaded_adds_entry(self, cache_mgr):
        """register_loaded 후 get_usage에 모델이 나타난다."""
        cache_mgr.register_loaded("model_a", device=0, memory_bytes=500_000_000)
        usage = cache_mgr.get_usage(device=0)
        assert "model_a" in usage["loaded_models"]
        assert usage["used"] == 500_000_000

    def test_register_multiple_models(self, cache_mgr):
        """여러 모델 등록 시 used가 합산된다."""
        cache_mgr.register_loaded("model_a", device=0, memory_bytes=500_000_000)
        cache_mgr.register_loaded("model_b", device=0, memory_bytes=300_000_000)
        usage = cache_mgr.get_usage(device=0)
        assert usage["used"] == 800_000_000
        assert len(usage["loaded_models"]) == 2

    def test_notify_unloaded_removes_entry(self, cache_mgr):
        """notify_unloaded 후 get_usage에서 모델이 사라진다."""
        cache_mgr.register_loaded("model_a", device=0, memory_bytes=500_000_000)
        cache_mgr.notify_unloaded("model_a")
        usage = cache_mgr.get_usage(device=0)
        assert "model_a" not in usage["loaded_models"]
        assert usage["used"] == 0

    def test_notify_unloaded_nonexistent_is_noop(self, cache_mgr):
        """존재하지 않는 모델 unload는 에러 없이 무시된다."""
        cache_mgr.notify_unloaded("nonexistent")  # no error


# ─────────────────────────────────────────────────────
# A2. notify_access — LRU 순서 갱신
# ─────────────────────────────────────────────────────

class TestNotifyAccess:

    def test_access_updates_lru_order(self, cache_mgr):
        """notify_access 호출 시 해당 모델이 LRU 순서에서 뒤로 밀린다."""
        cache_mgr.register_loaded("old", device=0, memory_bytes=100_000_000)
        cache_mgr.register_loaded("new", device=0, memory_bytes=100_000_000)
        # old가 먼저 등록 → LRU 순서상 먼저 evict 대상
        # 하지만 old를 access하면 new가 먼저 evict 대상
        cache_mgr.notify_access("old")
        # ensure_memory로 evict 대상 확인 (아래 A3 테스트와 연동)

    def test_access_nonexistent_is_noop(self, cache_mgr):
        """존재하지 않는 모델 access는 에러 없이 무시된다."""
        cache_mgr.notify_access("nonexistent")  # no error


# ─────────────────────────────────────────────────────
# A3. ensure_memory — 핵심 eviction 로직
# ─────────────────────────────────────────────────────

class TestEnsureMemory:

    def test_sufficient_memory_returns_empty(self, cache_mgr, fake_gpu):
        """여유 메모리가 충분하면 빈 리스트를 반환한다."""
        fake_gpu.allocated = 1 * 1024**3  # 1GB 사용 중, 7GB 여유
        result = cache_mgr.ensure_memory(device=0, required_bytes=1 * 1024**3)
        assert result == []

    def test_evicts_lru_order(self, cache_mgr, fake_gpu):
        """메모리 부족 시 가장 오래 안 쓴 모델부터 evict 대상으로 반환한다."""
        # 8GB GPU, 90% budget = 7.2GB
        cache_mgr.register_loaded("oldest", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.register_loaded("middle", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.register_loaded("newest", device=0, memory_bytes=2 * 1024**3)
        fake_gpu.allocated = 6 * 1024**3  # 6GB used, 2GB free

        # 3GB 필요 → 2GB free + oldest(2GB) evict = 4GB 확보 → oldest만 evict
        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * 1024**3)
        assert result == ["oldest"]

    def test_evicts_multiple_models_if_needed(self, cache_mgr, fake_gpu):
        """한 모델 evict로 부족하면 여러 모델을 evict한다."""
        cache_mgr.register_loaded("a", device=0, memory_bytes=1 * 1024**3)
        cache_mgr.register_loaded("b", device=0, memory_bytes=1 * 1024**3)
        cache_mgr.register_loaded("c", device=0, memory_bytes=1 * 1024**3)
        fake_gpu.allocated = 7 * 1024**3  # 7GB used, 1GB free

        # 4GB 필요 → 1GB free + a(1G) + b(1G) + c(1G) = 4GB
        result = cache_mgr.ensure_memory(device=0, required_bytes=4 * 1024**3)
        assert result == ["a", "b", "c"]

    def test_skips_pinned_models(self, cache_mgr, fake_gpu):
        """pinned 모델은 evict 대상에서 제외된다."""
        cache_mgr.register_loaded("pinned_model", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.register_loaded("free_model", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.pin("pinned_model")
        fake_gpu.allocated = 6 * 1024**3  # 6GB used, 2GB free

        # 3GB 필요 → pinned_model 건너뜀, free_model(2GB) evict
        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * 1024**3)
        assert "pinned_model" not in result
        assert "free_model" in result

    def test_raises_memory_error_when_impossible(self, cache_mgr, fake_gpu):
        """모든 unpinned 모델을 내려도 부족하면 MemoryError."""
        cache_mgr.register_loaded("pinned", device=0, memory_bytes=6 * 1024**3)
        cache_mgr.pin("pinned")
        fake_gpu.allocated = 7 * 1024**3  # 7GB used, 1GB free

        # 4GB 필요, unpinned 없음 → MemoryError
        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * 1024**3)

    def test_empty_cache_called_before_measurement(self, cache_mgr, fake_gpu):
        """ensure_memory는 측정 전에 torch.cuda.empty_cache()를 호출한다."""
        fake_gpu.allocated = 7 * 1024**3
        cache_mgr.register_loaded("m", device=0, memory_bytes=1 * 1024**3)
        cache_mgr.ensure_memory(device=0, required_bytes=500_000_000)
        assert fake_gpu._empty_cache_called is True

    def test_lru_order_respects_access_time(self, cache_mgr, fake_gpu):
        """notify_access로 갱신된 모델은 evict 우선순위에서 뒤로 밀린다."""
        cache_mgr.register_loaded("a", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.register_loaded("b", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.notify_access("a")  # a를 최근 사용으로 갱신
        fake_gpu.allocated = 6 * 1024**3

        # b가 더 오래됨 → b 먼저 evict
        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * 1024**3)
        assert result == ["b"]

    def test_only_evicts_from_target_device(self, cache_mgr, fake_gpu):
        """다른 device의 모델은 evict 대상이 아니다."""
        cache_mgr.register_loaded("gpu0_model", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.register_loaded("gpu1_model", device=1, memory_bytes=2 * 1024**3)
        fake_gpu.allocated = 7 * 1024**3

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * 1024**3)
        assert "gpu1_model" not in result

    def test_cpu_device_skipped(self, cache_mgr):
        """device=-1 (CPU) 요청은 항상 빈 리스트를 반환한다."""
        result = cache_mgr.ensure_memory(device=-1, required_bytes=999_999_999)
        assert result == []

    def test_error_message_contains_debug_info(self, cache_mgr, fake_gpu):
        """MemoryError 메시지에 pinned 모델 정보가 포함된다."""
        cache_mgr.register_loaded("big_pinned", device=0, memory_bytes=4 * 1024**3)
        cache_mgr.pin("big_pinned")
        fake_gpu.allocated[0] = 7 * 1024**3

        with pytest.raises(MemoryError, match="big_pinned"):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * 1024**3)

    def test_required_exceeds_total_budget(self, cache_mgr, fake_gpu):
        """단일 모델의 required_bytes가 GPU 전체 budget보다 큰 경우 즉시 MemoryError."""
        budget = int(8 * 1024**3 * 0.9)  # 7.2GB
        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=budget + 1)


# ─────────────────────────────────────────────────────
# A4. pin / unpin — Reference Counting
# ─────────────────────────────────────────────────────

class TestPinUnpin:

    def test_pin_prevents_eviction(self, cache_mgr, fake_gpu):
        """pin된 모델은 ensure_memory에서 evict 대상이 아니다."""
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.pin("m")
        fake_gpu.allocated = 7 * 1024**3

        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * 1024**3)

    def test_unpin_allows_eviction(self, cache_mgr, fake_gpu):
        """unpin 후에는 evict 가능해진다."""
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.pin("m")
        cache_mgr.unpin("m")
        fake_gpu.allocated = 7 * 1024**3

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * 1024**3)
        assert "m" in result

    def test_reference_counting_double_pin(self, cache_mgr, fake_gpu):
        """두 번 pin하면 한 번 unpin해도 여전히 pinned."""
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.pin("m")
        cache_mgr.pin("m")
        cache_mgr.unpin("m")  # count: 2 → 1, 여전히 pinned
        fake_gpu.allocated = 7 * 1024**3

        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * 1024**3)

    def test_reference_counting_full_unpin(self, cache_mgr, fake_gpu):
        """pin 횟수만큼 unpin하면 evict 가능."""
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * 1024**3)
        cache_mgr.pin("m")
        cache_mgr.pin("m")
        cache_mgr.unpin("m")
        cache_mgr.unpin("m")  # count: 0, evictable
        fake_gpu.allocated = 7 * 1024**3

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * 1024**3)
        assert "m" in result

    def test_unpin_below_zero_clamps(self, cache_mgr):
        """pin 없이 unpin해도 에러 없음 (0 이하로 안 내려감)."""
        cache_mgr.register_loaded("m", device=0, memory_bytes=100)
        cache_mgr.unpin("m")  # no error, count stays 0
        cache_mgr.unpin("m")  # still no error

    def test_pin_nonexistent_is_noop(self, cache_mgr):
        """등록되지 않은 모델 pin/unpin은 에러 없이 무시."""
        cache_mgr.pin("nonexistent")
        cache_mgr.unpin("nonexistent")


# ─────────────────────────────────────────────────────
# A5. validate_plan_fits — Plan-level OOM 사전 검증
# ─────────────────────────────────────────────────────

class TestValidatePlanFits:

    def test_no_warning_when_fits(self, cache_mgr, caplog):
        """모델 총합이 budget 이내면 경고 없음."""
        cache_mgr.register_loaded("a", device=0, memory_bytes=1 * 1024**3)
        cache_mgr.register_loaded("b", device=0, memory_bytes=1 * 1024**3)
        cache_mgr.validate_plan_fits({"a", "b"}, device=0)
        assert "OOM" not in caplog.text

    def test_warning_when_exceeds_budget(self, cache_mgr, caplog):
        """모델 총합이 budget 초과 시 warning 로그."""
        cache_mgr.register_loaded("huge_a", device=0, memory_bytes=4 * 1024**3)
        cache_mgr.register_loaded("huge_b", device=0, memory_bytes=4 * 1024**3)
        cache_mgr.validate_plan_fits({"huge_a", "huge_b"}, device=0)
        assert "OOM" in caplog.text

    def test_uses_default_estimate_for_unloaded(self, cache_mgr, caplog):
        """미로드 모델은 기본 추정값(1GB)을 사용한다."""
        # "unknown" 모델은 register_loaded된 적 없음 → default estimate 사용
        cache_mgr.validate_plan_fits({"unknown_1", "unknown_2", "unknown_3",
                                       "unknown_4", "unknown_5", "unknown_6",
                                       "unknown_7", "unknown_8"}, device=0)
        # 8 * 1GB default = 8GB > 7.2GB budget → warning
        assert "OOM" in caplog.text


# ─────────────────────────────────────────────────────
# A6. get_usage — 상태 조회
# ─────────────────────────────────────────────────────

class TestGetUsage:

    def test_empty_device_usage(self, cache_mgr):
        """모델이 없는 device의 usage."""
        usage = cache_mgr.get_usage(device=0)
        assert usage["used"] == 0
        assert usage["loaded_models"] == []
        assert usage["budget"] > 0

    def test_usage_reflects_loaded_models(self, cache_mgr):
        """로드된 모델들이 usage에 반영된다."""
        cache_mgr.register_loaded("a", device=0, memory_bytes=1_000)
        cache_mgr.register_loaded("b", device=0, memory_bytes=2_000)
        usage = cache_mgr.get_usage(device=0)
        assert usage["used"] == 3_000
        assert set(usage["loaded_models"]) == {"a", "b"}


# ─────────────────────────────────────────────────────
# A7. torch 미설치 시 disabled 모드
# ─────────────────────────────────────────────────────

class TestDisabledMode:

    def test_ensure_memory_returns_empty_when_disabled(self, disabled_cache_mgr):
        """torch 없으면 ensure_memory는 항상 빈 리스트."""
        result = disabled_cache_mgr.ensure_memory(device=0, required_bytes=999 * 1024**3)
        assert result == []

    def test_register_is_noop_when_disabled(self, disabled_cache_mgr):
        """torch 없으면 register_loaded는 no-op."""
        disabled_cache_mgr.register_loaded("m", device=0, memory_bytes=1_000)
        # no error, but nothing tracked

    def test_pin_unpin_noop_when_disabled(self, disabled_cache_mgr):
        """torch 없으면 pin/unpin은 no-op."""
        disabled_cache_mgr.pin("m")
        disabled_cache_mgr.unpin("m")
        # no error


# ─────────────────────────────────────────────────────
# A8. Thread Safety — 동시성 테스트
# ─────────────────────────────────────────────────────

import concurrent.futures

class TestConcurrency:

    def test_concurrent_pin_unpin_reference_counting(self, cache_mgr):
        """다수의 스레드가 동시에 같은 모델을 pin/unpin해도 카운트가 정확히 유지된다."""
        cache_mgr.register_loaded("shared_model", device=0, memory_bytes=100)

        def pin_and_unpin():
            cache_mgr.pin("shared_model")
            cache_mgr.unpin("shared_model")

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(pin_and_unpin) for _ in range(100)]
            concurrent.futures.wait(futures)

        # 모두 종료된 후 pin_count는 정확히 0이어야 함
        assert cache_mgr._entries["shared_model"].pin_count == 0

    def test_concurrent_register_and_ensure_memory(self, cache_mgr, fake_gpu):
        """한 스레드가 모델을 등록하는 동안 다른 스레드가 eviction을 시도해도 예외 없이 안전."""
        fake_gpu.allocated[0] = 6 * 1024**3
        errors = []

        def register_models(start_id: int):
            try:
                for i in range(10):
                    name = f"model_{start_id}_{i}"
                    cache_mgr.register_loaded(name, device=0, memory_bytes=10_000)
            except Exception as e:
                errors.append(e)

        def ensure_repeatedly():
            try:
                for _ in range(10):
                    cache_mgr.ensure_memory(device=0, required_bytes=100_000)
            except MemoryError:
                pass  # expected in some cases
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(register_models, 0),
                executor.submit(register_models, 1),
                executor.submit(ensure_repeatedly),
                executor.submit(ensure_repeatedly),
            ]
            concurrent.futures.wait(futures)

        assert errors == [], f"Unexpected errors: {errors}"

    def test_concurrent_notify_access(self, cache_mgr):
        """다수의 스레드가 동시에 notify_access를 호출해도 에러 없이 동작."""
        for i in range(10):
            cache_mgr.register_loaded(f"m_{i}", device=0, memory_bytes=100)

        errors = []

        def access_models():
            try:
                for i in range(10):
                    cache_mgr.notify_access(f"m_{i}")
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(access_models) for _ in range(20)]
            concurrent.futures.wait(futures)

        assert errors == []
```

#### B. `BaseResource` + `GpuCacheManager` 통합 테스트

```python
# ─────────────────────────────────────────────────────
# B1. initialize → ensure_memory → register_loaded 흐름
# ─────────────────────────────────────────────────────

class TestBaseResourceCacheIntegration:

    def test_initialize_calls_ensure_memory(self, gpu_resource_with_cache):
        """GPU resource initialize 시 cache_mgr.ensure_memory가 호출된다."""
        resource, cache_mgr = gpu_resource_with_cache
        resource.initialize()
        # ensure_memory가 estimated_gpu_bytes로 호출되었는지 확인
        assert cache_mgr.ensure_memory_called_with_device == 0
        assert cache_mgr.ensure_memory_called_with_bytes == resource.estimated_gpu_bytes

    def test_initialize_registers_actual_size(self, gpu_resource_with_cache):
        """initialize 후 실측 메모리로 register_loaded가 호출된다."""
        resource, cache_mgr = gpu_resource_with_cache
        resource.initialize()
        assert resource.name in cache_mgr.registered_models
        assert cache_mgr.registered_models[resource.name]["memory_bytes"] >= 0

    def test_initialize_evicts_targets_before_load(self, gpu_resource_with_cache):
        """ensure_memory가 evict 대상을 반환하면 rm.unload()가 호출된다."""
        resource, cache_mgr = gpu_resource_with_cache
        cache_mgr.force_evict_targets = ["old_model"]  # fake: evict 필요
        resource.initialize()
        assert "old_model" in resource.rm.unloaded_names

    def test_unload_calls_notify_unloaded(self, gpu_resource_with_cache):
        """unload 시 cache_mgr.notify_unloaded가 호출된다."""
        resource, cache_mgr = gpu_resource_with_cache
        resource.initialize()
        resource.unload()
        assert resource.name in cache_mgr.unloaded_models

    def test_unload_resets_gpu_memory_bytes(self, gpu_resource_with_cache):
        """unload 후 _gpu_memory_bytes가 0으로 리셋된다."""
        resource, cache_mgr = gpu_resource_with_cache
        resource.initialize()
        resource.unload()
        assert resource._gpu_memory_bytes == 0

    def test_predict_batch_calls_notify_access(self, gpu_resource_with_cache):
        """predict_batch 호출 시 cache_mgr.notify_access가 호출된다."""
        resource, cache_mgr = gpu_resource_with_cache
        resource.initialize()
        resource.predict_batch(pd.DataFrame({"text": ["hello"]}))
        assert resource.name in cache_mgr.accessed_models

    def test_cpu_resource_skips_cache_manager(self):
        """device=-1 (CPU) resource는 cache manager를 사용하지 않는다."""
        resource, cache_mgr = make_cpu_resource_with_cache()
        resource.initialize()
        assert resource.name not in cache_mgr.registered_models

    def test_no_cache_manager_falls_back_to_original(self):
        """rm에 _gpu_cache가 없으면 기존 동작 그대로."""
        resource = DummyResource()
        resource.rm = MockRMWithoutCache()
        resource.device = 0
        resource.initialize()
        assert resource._is_initialized is True

    def test_measured_memory_zero_or_negative_clamped(self, gpu_resource_with_cache):
        """PyTorch 캐싱으로 after - before가 0 또는 음수일 때 max(..., 0)으로 보정."""
        resource, cache_mgr = gpu_resource_with_cache
        # fake_gpu를 조작하여 memory_allocated가 로드 전후 동일하게 반환되도록 설정
        # → after - before = 0
        resource.initialize()
        assert resource._gpu_memory_bytes >= 0
```

#### C. Engine Pin/Unpin 통합 테스트

```python
# ─────────────────────────────────────────────────────
# C1. execute() pin/unpin lifecycle
# ─────────────────────────────────────────────────────

class TestEnginePinUnpin:

    def test_execute_pins_catalog_resources(self, engine_with_cache):
        """execute 시 plan의 CATALOG 노드 resource가 pin된다."""
        engine, cache_mgr, plan = engine_with_cache
        engine.execute(plan, tables={"input": sample_df})
        # 실행 중 pin되었다가 완료 후 unpin됨
        assert cache_mgr.pin_history == ["model_spec_a", "model_spec_b"]
        assert cache_mgr.unpin_history == ["model_spec_a", "model_spec_b"]

    def test_execute_unpins_on_error(self, engine_with_cache):
        """execute 중 에러가 발생해도 unpin은 반드시 호출된다."""
        engine, cache_mgr, plan = engine_with_cache
        engine.force_execution_error = True
        with pytest.raises(Exception):
            engine.execute(plan, tables={"input": sample_df})
        # 에러에도 불구하고 unpin 호출됨
        assert len(cache_mgr.unpin_history) == len(cache_mgr.pin_history)

    def test_execute_no_rm_skips_pinning(self, catalog):
        """rm=None이면 pin/unpin을 건너뛴다."""
        engine = CadenzaEngine(catalog, rm=None)
        # CATALOG 노드 없는 간단한 plan으로 테스트
        # → pin/unpin 호출 없이 정상 실행
```

### Fixture 요약

| Fixture | 설명 |
|---|---|
| `fake_gpu` | `FakeGpuMemory(8GB, 2 devices)` — torch.cuda 대체, 디바이스별 독립 메모리 |
| `cache_mgr` | torch.cuda를 fake로 교체한 `GpuCacheManager(0.9)` |
| `disabled_cache_mgr` | torch import 실패를 시뮬레이션한 disabled 모드 인스턴스 |
| `gpu_resource_with_cache` | `(DummyResource, MockCacheManager)` — device=0, rm._gpu_cache 설정 |
| `engine_with_cache` | `(CadenzaEngine, MockCacheManager, Plan)` — CATALOG 노드 포함 plan |

### 테스트 커버리지 요약

| 그룹 | 클래스 수 | 케이스 수 | 검증 범위 |
|---|---|---|---|
| A. 단위 테스트 | 8 | ~30 | GpuCacheManager API 전체 |
| B. 통합 테스트 | 1 | ~10 | BaseResource ↔ GpuCacheManager 연동 |
| C. Engine 테스트 | 1 | ~3 | CadenzaEngine pin/unpin lifecycle |
| D. 동시성 테스트 | 1 (A8) | ~3 | 멀티스레드 안전성 |
| **합계** | **11** | **~46** | |
