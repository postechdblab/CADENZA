# Current Milestone: Independent CATALOG Node Parallel Execution

## Goal
DAG 내 독립적인 CATALOG 노드를 병렬 실행하여 end-to-end 지연 시간을 줄인다.

## Status: Not Started

## Problem
- 엔진이 모든 노드를 순차 실행함 — 독립적인 CATALOG 노드(서로 다른 모델/API)도 하나씩 대기
- CATALOG 노드의 실행 시간은 LLM/모델 호출이 지배적 (초 단위)
- 예: `SCAN_A → CAT_X`와 `SCAN_B → CAT_Y`가 JOIN 전에 독립적으로 존재할 때, 현재는 CAT_X 완료 후 CAT_Y 시작. 병렬이면 max(CAT_X, CAT_Y)로 단축.

## 현재 상태 분석

### 엔진 실행 루프 (`execution/engine.py`)
```python
for node_id in plan.topo():
    out_df = self._execute_node(node, buffers, tables, ...)
    buffers[node_id] = out_df
```
- 단일 스레드, 순차 실행. 병렬화 인프라 없음.

### 동시성 제약 조건
| 제약 | 상세 |
|------|------|
| **Resource Lock** | 같은 모델 인스턴스는 `threading.Lock`으로 보호 — 같은 리소스를 쓰는 노드는 어차피 직렬화됨 |
| **API Resource** | `BaseAPIResource`는 `nullcontext()` (lock 없음) — API 호출은 동시 실행 가능 |
| **GPU Cache** | `GpuCacheManager`는 이미 thread-safe (내부 `_lock`) |
| **Buffer 안전성** | 각 노드는 `buffers[node_id]`에만 쓰고, upstream 노드 완료 후에만 읽음 — 동시 쓰기 충돌 없음 |
| **Pin/Unpin** | 실행 전 일괄 pin, 실행 후 일괄 unpin — 병렬 실행과 호환됨 |
| **LLM Rate Limit** | 동시 호출 수 제한 있음 — `max_workers`로 제어 필요 |

### 기존 선례
- `planner/physical/compiler.py`에서 이미 `ThreadPoolExecutor`로 plan compilation 병렬화 중
- 같은 패턴을 엔진 실행에 적용 가능

---

## Task 1: Level-based 병렬 스케줄러 구현

**대상 파일:** `execution/engine.py`

**핵심 아이디어:** topo order를 "레벨" 단위로 그룹화. 같은 레벨의 노드는 의존성이 없으므로 동시 실행 가능.

```
Level 0: [SCAN_A, SCAN_B]          ← 병렬 (하지만 SCAN은 즉시 완료)
Level 1: [CAT_X, CAT_Y, FILTER_Z]  ← 병렬 (CAT_X, CAT_Y가 핵심)
Level 2: [JOIN]                     ← 순차 (Level 1 전체 완료 후)
```

**변경 사항:**

### 1-1. `topo_levels()` 함수 추가 (`common/logical.py`)

topo order를 레벨별 리스트로 반환. 같은 레벨 = 모든 upstream이 이전 레벨에 속함.

```python
def topo_levels(id_map: Dict[str, Any]) -> List[List[str]]:
    """Return node IDs grouped by dependency level.

    Level 0: nodes with no inputs (SCAN).
    Level k: nodes whose inputs are all in levels < k.
    Nodes within the same level have no mutual dependencies.
    """
    depth: Dict[str, int] = {}

    def _depth(nid: str) -> int:
        if nid in depth:
            return depth[nid]
        node = id_map[nid]
        parents = node_inputs(node)
        d = 0 if not parents else max(_depth(p) for p in parents if p in id_map) + 1
        depth[nid] = d
        return d

    for nid in id_map:
        _depth(nid)

    max_d = max(depth.values(), default=-1)
    levels: List[List[str]] = [[] for _ in range(max_d + 1)]
    for nid, d in depth.items():
        levels[d].append(nid)
    return levels
```

### 1-2. `execute()` 메서드에 병렬 실행 로직 추가

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

class CadenzaEngine:
    def __init__(self, catalog, rm=None, strict=True, max_workers=4):
        # ... existing ...
        self._max_workers = max_workers

    def execute(self, plan, tables, *, router_fns=None):
        self._validate_plan(plan, tables)
        pinned = self._pin_plan_resources(plan)
        try:
            node_map = plan.to_id_map()
            buffers = {}
            stats = []

            levels = topo_levels(node_map)
            for level in levels:
                if len(level) == 1:
                    # 단일 노드: 오버헤드 없이 직접 실행
                    self._exec_single(level[0], node_map, buffers, tables,
                                      router_fns, stats)
                else:
                    # 복수 노드: ThreadPoolExecutor로 병렬 실행
                    self._exec_parallel(level, node_map, buffers, tables,
                                        router_fns, stats)

            return ExecutionResult(output=buffers[plan.output], stats=stats)
        finally:
            self._unpin_resources(pinned)
```

### 1-3. `_exec_single()` / `_exec_parallel()` 구현

```python
def _exec_single(self, node_id, node_map, buffers, tables, router_fns, stats):
    """Single node execution (no thread overhead)."""
    node = node_map[node_id]
    rows_in = self._rows_in(node, buffers, tables)
    t0 = time.perf_counter()
    out_df = self._execute_node(node, buffers, tables, router_fns=router_fns)
    stats.append(NodeStat(
        node_id=node_id, op=node.op,
        rows_in=rows_in, rows_out=len(out_df),
        wall_sec=time.perf_counter() - t0,
    ))
    buffers[node_id] = out_df

def _exec_parallel(self, node_ids, node_map, buffers, tables, router_fns, stats):
    """Execute independent nodes concurrently."""
    results = {}
    with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
        futures = {}
        for node_id in node_ids:
            node = node_map[node_id]
            rows_in = self._rows_in(node, buffers, tables)
            fut = pool.submit(
                self._execute_node_timed,
                node, node_id, rows_in, buffers, tables, router_fns,
            )
            futures[fut] = node_id

        for fut in as_completed(futures):
            nid = futures[fut]
            out_df, stat = fut.result()  # propagate exceptions
            results[nid] = out_df
            stats.append(stat)

    # Write all results to buffers after all threads complete
    for nid, out_df in results.items():
        buffers[nid] = out_df

def _execute_node_timed(self, node, node_id, rows_in, buffers, tables, router_fns):
    """Execute a single node and return (out_df, NodeStat)."""
    t0 = time.perf_counter()
    out_df = self._execute_node(node, buffers, tables, router_fns=router_fns)
    stat = NodeStat(
        node_id=node_id, op=node.op,
        rows_in=rows_in, rows_out=len(out_df),
        wall_sec=time.perf_counter() - t0,
    )
    return out_df, stat
```

**Thread Safety 보장:**
- `buffers` 읽기: 같은 레벨 노드는 서로를 참조하지 않음 (이전 레벨만 참조). 이전 레벨은 이미 완료. 읽기만 하므로 안전.
- `buffers` 쓰기: 병렬 실행 중에는 `results` dict에 임시 저장, 모든 스레드 완료 후 일괄 `buffers`에 반영.
- `stats` 리스트: `as_completed` 루프에서 순차적으로 `append` — 스레드 간 충돌 없음.

**주의 — `max_workers` 기본값:**
- 너무 크면 LLM API rate limit에 걸림
- 너무 작으면 병렬화 효과 감소
- 기본값 `4`: 대부분의 API rate limit (RPM) 내에서 안전. 생성자 파라미터로 조정 가능.

**테스트:**
- 독립 CATALOG 2개 → 병렬 실행 확인 (wall time이 순차보다 짧은지)
- 의존 CATALOG 2개 (직렬 체인) → 순차 실행 확인
- 단일 노드 레벨 → `_exec_single` 경로 확인
- 에러 시 exception propagation 확인
- `max_workers=1` → 순차와 동일한 결과 확인

---

## Task 2: `topo_levels()` 유닛 테스트

**대상 파일:** `tests/common/test_logical.py` — 기존 `TestTopoOrder` 클래스 아래에 `TestTopoLevels` 추가

```python
class TestTopoLevels:

    def test_linear_chain(self):
        """A → B → C: 3 levels, 1 node each."""
        id_map = {
            "n0": ScanNode(id="n0", table="t"),
            "n1": FilterNode(id="n1", input="n0", where="x > 1"),
            "n2": LimitNode(id="n2", input="n1", n=10),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 3
        assert levels[0] == ["n0"]
        assert levels[1] == ["n1"]
        assert levels[2] == ["n2"]

    def test_diamond(self):
        """
        SCAN_L ──┐
                  ├── JOIN
        SCAN_R ──┘
        두 SCAN이 level 0, JOIN이 level 1.
        """
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "l": ScanNode(id="l", table="a"),
            "r": ScanNode(id="r", table="b"),
            "j": JoinNode(id="j", left="l", right="r", on=on),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 2
        assert set(levels[0]) == {"l", "r"}
        assert levels[1] == ["j"]

    def test_independent_branches_before_join(self):
        """
        SCAN_A → FILTER_A ──┐
                             ├── JOIN
        SCAN_B → FILTER_B ──┘

        Level 0: [SCAN_A, SCAN_B]
        Level 1: [FILTER_A, FILTER_B]  ← 병렬 대상
        Level 2: [JOIN]
        """
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "sa": ScanNode(id="sa", table="a"),
            "sb": ScanNode(id="sb", table="b"),
            "fa": FilterNode(id="fa", input="sa", where="x > 1"),
            "fb": FilterNode(id="fb", input="sb", where="y > 2"),
            "j":  JoinNode(id="j", left="fa", right="fb", on=on),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 3
        assert set(levels[0]) == {"sa", "sb"}
        assert set(levels[1]) == {"fa", "fb"}
        assert levels[2] == ["j"]

    def test_single_node(self):
        """Single SCAN: 1 level."""
        id_map = {"n0": ScanNode(id="n0", table="t")}
        levels = topo_levels(id_map)
        assert levels == [["n0"]]

    def test_wide_fan_out(self):
        """
        SCAN → [FILTER_A, FILTER_B, FILTER_C, FILTER_D]
        Level 0: [SCAN], Level 1: 4개 노드
        """
        id_map = {
            "s":  ScanNode(id="s", table="t"),
            "fa": FilterNode(id="fa", input="s", where="a > 1"),
            "fb": FilterNode(id="fb", input="s", where="b > 1"),
            "fc": FilterNode(id="fc", input="s", where="c > 1"),
            "fd": FilterNode(id="fd", input="s", where="d > 1"),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 2
        assert levels[0] == ["s"]
        assert set(levels[1]) == {"fa", "fb", "fc", "fd"}

    def test_asymmetric_branches(self):
        """
        SCAN_A → CAT_A ─────────────┐
                                     ├── JOIN
        SCAN_B → FILTER_B → CAT_B ──┘

        Level 0: [SCAN_A, SCAN_B]
        Level 1: [CAT_A, FILTER_B]  ← depth가 다른 브랜치
        Level 2: [CAT_B]
        Level 3: [JOIN]

        CAT_A(depth 1)와 CAT_B(depth 2)는 다른 레벨.
        """
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "sa":  ScanNode(id="sa", table="a"),
            "sb":  ScanNode(id="sb", table="b"),
            "ca":  CatalogNode(id="ca", name="OpA", input="sa"),
            "fb":  FilterNode(id="fb", input="sb", where="x > 1"),
            "cb":  CatalogNode(id="cb", name="OpB", input="fb"),
            "j":   JoinNode(id="j", left="ca", right="cb", on=on),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 4
        assert set(levels[0]) == {"sa", "sb"}
        assert set(levels[1]) == {"ca", "fb"}
        assert levels[2] == ["cb"]
        assert levels[3] == ["j"]

    def test_union_multiple_inputs(self):
        """
        SCAN_A ──┐
        SCAN_B ──┼── UNION
        SCAN_C ──┘

        Level 0: 3개 SCAN, Level 1: UNION
        """
        id_map = {
            "a": ScanNode(id="a", table="t1"),
            "b": ScanNode(id="b", table="t2"),
            "c": ScanNode(id="c", table="t3"),
            "u": UnionNode(
                id="u", inputs=["a", "b", "c"],
                schema_cols=["x"], align={"a": {}, "b": {}, "c": {}},
            ),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 2
        assert set(levels[0]) == {"a", "b", "c"}
        assert levels[1] == ["u"]

    def test_consistent_with_topo_order(self):
        """topo_levels의 flatten 순서가 topo_order의 유효한 순서와 호환되는지 확인."""
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "l": ScanNode(id="l", table="a"),
            "r": ScanNode(id="r", table="b"),
            "fl": FilterNode(id="fl", input="l", where="x > 1"),
            "j": JoinNode(id="j", left="fl", right="r", on=on),
        }
        levels = topo_levels(id_map)
        flat = [nid for level in levels for nid in level]
        # flat must be a valid topological order
        assert set(flat) == set(id_map.keys())
        pos = {nid: i for i, nid in enumerate(flat)}
        for nid, node in id_map.items():
            for parent in node_inputs(node):
                assert pos[parent] < pos[nid]
```

---

## Task 3: 병렬 실행 통합 테스트

**대상 파일:** `tests/execution/test_engine_parallel.py`

**헬퍼 — 지연 Mock Operator:**
```python
import threading
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.common.logical import (
    CatalogNode, FilterNode, JoinNode, JoinOn, Plan, ScanNode,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.execution.result import ExecutionError
from tests.execution.conftest import _MockMapOp, _make_catalog


class _SlowMockOp:
    """MAP operator that sleeps for `delay` seconds.
    Records execution thread ID and start/end times for concurrency verification.
    """
    op_type = "MAP"

    def __init__(self, delay: float = 0.2) -> None:
        self.delay = delay
        self.thread_ids: List[int] = []
        self.timings: List[tuple[float, float]] = []  # (start, end)

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        t0 = time.monotonic()
        self.thread_ids.append(threading.current_thread().ident)
        time.sleep(self.delay)
        t1 = time.monotonic()
        self.timings.append((t0, t1))
        return df.assign(out="x"), None


class _FailingMockOp:
    """MAP operator that always raises."""
    op_type = "MAP"

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        raise RuntimeError("intentional failure")
```

**헬퍼 — 다중 Operator Catalog 생성:**
```python
def _make_multi_catalog(*ops: tuple[str, Any]) -> CadenzaCatalog:
    """Register multiple operators into one catalog.
    ops: sequence of (name, operator) tuples.
    """
    catalog = CadenzaCatalog()
    for name, op in ops:
        catalog.register_logical(LogicalOpSpec(
            name=name, op_type=getattr(op, "op_type", "MAP"),
            modality="text", category="ATTRIBUTIVE",
            description=f"mock {name}",
            bindings={"input": "string"},
            outputs=[ColumnSpec(name="out", dtype="string")],
        ))
        catalog.register_physical(PhysicalImplSpec(
            impl_id=f"{name}_impl", logical_name=name,
            backend="cascade", operator=op,
        ))
    return catalog
```

---

### T-PAR-01: 독립 CATALOG 노드 병렬 실행 — 시간 단축 확인

```python
def test_parallel_independent_catalogs_faster_than_sequential():
    """
    Plan:
        SCAN_A → CAT_X (0.2s)
        SCAN_B → CAT_Y (0.2s)
        [CAT_X, CAT_Y] → JOIN

    순차: ~0.4s, 병렬: ~0.2s
    Wall time이 순차 합산(0.4s)보다 유의미하게 짧은지 확인.
    """
    op_x = _SlowMockOp(delay=0.2)
    op_y = _SlowMockOp(delay=0.2)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))
    rm = MagicMock()

    left = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    right = pd.DataFrame({"id": [2, 3], "text": ["c", "d"]})

    plan = Plan(nodes=[
        ScanNode(id="sa", table="left"),
        ScanNode(id="sb", table="right"),
        CatalogNode(id="cx", name="OpX", input="sa"),
        CatalogNode(id="cy", name="OpY", input="sb"),
        JoinNode(id="j", left="cx", right="cy",
                 on=[JoinOn(left="id", right="id")]),
    ], output="j")

    t0 = time.monotonic()
    result = CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
        plan, {"left": left, "right": right},
    )
    wall = time.monotonic() - t0

    # 결과 정합성
    assert len(result.output) == 1  # id=2만 join
    assert result.output["id"].iloc[0] == 2

    # 병렬화 확인: 0.2s + 0.2s = 0.4s 순차 대비 유의미하게 짧아야 함
    assert wall < 0.35, f"Expected parallel execution, but took {wall:.2f}s"
```

### T-PAR-02: 독립 CATALOG 실행 시간 구간 겹침 확인

```python
def test_parallel_catalogs_overlap_in_time():
    """
    _SlowMockOp의 timings를 이용해 두 operator의 실행 시간이 겹치는지 확인.
    겹침 = 실제 동시 실행 증거.
    """
    op_x = _SlowMockOp(delay=0.2)
    op_y = _SlowMockOp(delay=0.2)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))
    rm = MagicMock()

    left = pd.DataFrame({"id": [1], "text": ["a"]})
    right = pd.DataFrame({"id": [1], "text": ["b"]})

    plan = Plan(nodes=[
        ScanNode(id="sa", table="left"),
        ScanNode(id="sb", table="right"),
        CatalogNode(id="cx", name="OpX", input="sa"),
        CatalogNode(id="cy", name="OpY", input="sb"),
        JoinNode(id="j", left="cx", right="cy",
                 on=[JoinOn(left="id", right="id")]),
    ], output="j")

    CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
        plan, {"left": left, "right": right},
    )

    # 두 operator 모두 실행됨
    assert len(op_x.timings) == 1
    assert len(op_y.timings) == 1

    (x_start, x_end) = op_x.timings[0]
    (y_start, y_end) = op_y.timings[0]

    # 실행 구간이 겹침 = 병렬 실행
    overlap = min(x_end, y_end) - max(x_start, y_start)
    assert overlap > 0.05, f"Expected overlapping execution, overlap={overlap:.3f}s"
```

### T-PAR-03: 독립 CATALOG이 서로 다른 스레드에서 실행

```python
def test_parallel_catalogs_different_threads():
    """두 독립 CATALOG 노드가 서로 다른 스레드에서 실행됨을 확인."""
    op_x = _SlowMockOp(delay=0.1)
    op_y = _SlowMockOp(delay=0.1)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))
    rm = MagicMock()

    # ... (T-PAR-01과 동일한 plan 구조) ...

    CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
        plan, {"left": left, "right": right},
    )

    assert len(op_x.thread_ids) == 1
    assert len(op_y.thread_ids) == 1
    assert op_x.thread_ids[0] != op_y.thread_ids[0]
```

### T-PAR-04: 직렬 체인 — 병렬화 없음

```python
def test_serial_chain_no_parallelism():
    """
    SCAN → CAT_A → CAT_B (직렬 의존)
    모든 노드가 다른 레벨 → 병렬화 없음. 결과 정합성만 확인.
    """
    op_a = _SlowMockOp(delay=0.05)
    op_b = _SlowMockOp(delay=0.05)
    catalog = _make_multi_catalog(("OpA", op_a), ("OpB", op_b))
    rm = MagicMock()

    df = pd.DataFrame({"id": [1], "text": ["hello"]})
    plan = Plan(nodes=[
        ScanNode(id="s", table="data"),
        CatalogNode(id="ca", name="OpA", input="s"),
        CatalogNode(id="cb", name="OpB", input="ca"),
    ], output="cb")

    result = CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
        plan, {"data": df},
    )

    assert "out" in result.output.columns
    # 순차 실행이므로 thread ID가 같을 수도 있고 다를 수도 있지만
    # 시간 겹침은 없어야 함
    if op_a.timings and op_b.timings:
        assert op_a.timings[0][1] <= op_b.timings[0][0] + 0.01  # a ends before b starts
```

### T-PAR-05: 에러 전파

```python
def test_parallel_error_propagation():
    """
    독립 노드 중 하나가 실패하면 exception이 engine.execute()에서 raise됨.
    """
    ok_op = _SlowMockOp(delay=0.1)
    fail_op = _FailingMockOp()
    catalog = _make_multi_catalog(("OkOp", ok_op), ("FailOp", fail_op))
    rm = MagicMock()

    left = pd.DataFrame({"id": [1], "text": ["a"]})
    right = pd.DataFrame({"id": [1], "text": ["b"]})

    plan = Plan(nodes=[
        ScanNode(id="sa", table="left"),
        ScanNode(id="sb", table="right"),
        CatalogNode(id="ok", name="OkOp", input="sa"),
        CatalogNode(id="fail", name="FailOp", input="sb"),
        JoinNode(id="j", left="ok", right="fail",
                 on=[JoinOn(left="id", right="id")]),
    ], output="j")

    with pytest.raises((ExecutionError, RuntimeError)):
        CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
            plan, {"left": left, "right": right},
        )
```

### T-PAR-06: max_workers=1 — 순차 실행 fallback

```python
def test_max_workers_one_still_correct():
    """max_workers=1이면 ThreadPoolExecutor가 순차 실행. 결과는 동일해야 함."""
    op_x = _SlowMockOp(delay=0.05)
    op_y = _SlowMockOp(delay=0.05)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))
    rm = MagicMock()

    # ... diamond plan ...

    result = CadenzaEngine(catalog=catalog, rm=rm, max_workers=1).execute(
        plan, {"left": left, "right": right},
    )
    assert len(result.output) >= 1  # join 결과 존재
```

### T-PAR-07: 단일 노드 레벨 — `_exec_single` 경로

```python
def test_single_node_level_uses_exec_single():
    """
    모든 레벨이 1개 노드인 plan: SCAN → FILTER → LIMIT
    ThreadPoolExecutor 없이 직접 실행. 기존 동작과 동일.
    """
    engine = CadenzaEngine(catalog=CadenzaCatalog(), rm=None, max_workers=4)
    df = pd.DataFrame({"id": [1, 2, 3], "score": [0.3, 0.7, 0.9]})

    plan = Plan(nodes=[
        ScanNode(id="s", table="data"),
        FilterNode(id="f", input="s", where="score > 0.5"),
        LimitNode(id="l", input="f", n=1),
    ], output="l")

    result = engine.execute(plan, {"data": df})
    assert len(result.output) == 1
```

### T-PAR-08: 3-way 병렬 — 넓은 fan-out

```python
def test_three_way_parallel():
    """
    3개의 독립 CATALOG 노드가 동시 실행.
    SCAN → [CAT_A, CAT_B, CAT_C] → UNION
    """
    ops = [_SlowMockOp(delay=0.15) for _ in range(3)]
    catalog = _make_multi_catalog(
        ("OpA", ops[0]), ("OpB", ops[1]), ("OpC", ops[2]),
    )
    rm = MagicMock()

    df = pd.DataFrame({"id": [1], "text": ["x"]})

    plan = Plan(nodes=[
        ScanNode(id="s", table="data"),
        CatalogNode(id="ca", name="OpA", input="s"),
        CatalogNode(id="cb", name="OpB", input="s"),
        CatalogNode(id="cc", name="OpC", input="s"),
        UnionNode(id="u", inputs=["ca", "cb", "cc"],
                  schema_cols=["id", "text", "out"],
                  align={"ca": {}, "cb": {}, "cc": {}}, all=True),
    ], output="u")

    t0 = time.monotonic()
    result = CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
        plan, {"data": df},
    )
    wall = time.monotonic() - t0

    assert len(result.output) == 3  # 3개 UNION
    # 3 × 0.15 = 0.45s 순차 대비 병렬은 ~0.15s
    assert wall < 0.30, f"Expected 3-way parallel, but took {wall:.2f}s"
```

### T-PAR-09: 결과 정합성 — 병렬 vs 순차 동일 결과

```python
def test_parallel_result_matches_sequential():
    """
    동일 plan을 max_workers=1(순차)과 max_workers=4(병렬)로 실행.
    결과 DataFrame이 동일한지 확인.
    """
    op_x_seq = _MockMapOp()
    op_y_seq = _MockMapOp()
    op_x_par = _MockMapOp()
    op_y_par = _MockMapOp()

    cat_seq = _make_multi_catalog(("OpX", op_x_seq), ("OpY", op_y_seq))
    cat_par = _make_multi_catalog(("OpX", op_x_par), ("OpY", op_y_par))
    rm = MagicMock()

    left = pd.DataFrame({"id": [1, 2, 3], "text": ["a", "b", "c"]})
    right = pd.DataFrame({"id": [2, 3, 4], "text": ["d", "e", "f"]})

    plan = Plan(nodes=[
        ScanNode(id="sa", table="left"),
        ScanNode(id="sb", table="right"),
        CatalogNode(id="cx", name="OpX", input="sa"),
        CatalogNode(id="cy", name="OpY", input="sb"),
        JoinNode(id="j", left="cx", right="cy",
                 on=[JoinOn(left="id", right="id")]),
    ], output="j")

    tables = {"left": left, "right": right}
    r_seq = CadenzaEngine(catalog=cat_seq, rm=rm, max_workers=1).execute(plan, tables)
    r_par = CadenzaEngine(catalog=cat_par, rm=rm, max_workers=4).execute(plan, tables)

    pd.testing.assert_frame_equal(
        r_seq.output.sort_values("id").reset_index(drop=True),
        r_par.output.sort_values("id").reset_index(drop=True),
    )
```

### T-PAR-10: stats에 모든 노드 기록

```python
def test_parallel_stats_complete():
    """병렬 실행 후 stats에 모든 노드의 NodeStat이 포함되어야 함."""
    op_x = _MockMapOp()
    op_y = _MockMapOp()
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))
    rm = MagicMock()

    # ... diamond plan (5 nodes) ...

    result = CadenzaEngine(catalog=catalog, rm=rm, max_workers=4).execute(
        plan, tables,
    )
    stat_ids = {s.node_id for s in result.stats}
    assert stat_ids == {"sa", "sb", "cx", "cy", "j"}
```

---

## Task Order

- [ ] **Task 1**: `topo_levels()` 함수 + 엔진 병렬 실행 로직
- [ ] **Task 2**: `topo_levels()` 유닛 테스트
- [ ] **Task 3**: 병렬 실행 통합 테스트

## 이번 페이즈에서 제외한 항목

| 항목 | 제외 이유 |
|------|-----------|
| **Cascade stage 내 병렬화** | 같은 GPU 리소스를 쓰는 stage가 대부분 — resource lock에 의해 직렬화됨. 배치가 쪼개져 오히려 느려질 수 있음. |
| **DataFrame copy 최적화** | LLM 호출 대비 microsecond 수준. 체감 불가. |
| **Buffer 조기 해제** | 메모리 절약은 되나 latency 개선 아님. 별도 페이즈. |
| **Async/await 전환** | ThreadPoolExecutor로 충분. I/O-bound(API 호출)에는 thread가 효과적. 코드 복잡도 대비 이점 없음. |
