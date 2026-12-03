"""Governance primitives that keep slow-segment retries from crowding out
normal requests.

* :class:`RetryBudget` — token-bucket cap on retry attempts (global rate/burst).
* :class:`CircuitBreaker` — closed/open/half-open with a single probe; sheds
  load onto the fast fallback when stage 2 is persistently slow and enables
  automatic recovery.
* :class:`Stage2Gateway` — two isolated lanes:
  - ``normal`` lane for first attempts of interactive requests;
  - ``retry`` lane with its own small worker/semaphore budget.

  A retry can therefore never occupy the normal lane's capacity.  Every invoke
  has a hard deadline covering slot acquisition and execution; a timed-out
  call is tracked as a *late result* (the underlying real model call keeps
  running and its eventual output is used by the demo to verify the bound).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

LANE_NORMAL = "normal"
LANE_RETRY = "retry"


class GovernanceError(Exception):
    """Base class for stage-2 governance failures."""


class Stage2Timeout(GovernanceError):
    def __init__(self, elapsed_s: float, lane: str):
        super().__init__(f"stage2 timeout after {elapsed_s:.3f}s on {lane} lane")
        self.elapsed_s = elapsed_s
        self.lane = lane


class Stage2Overloaded(GovernanceError):
    def __init__(self, lane: str, waited_s: float):
        super().__init__(f"stage2 {lane} lane saturated (waited {waited_s:.3f}s)")
        self.lane = lane
        self.waited_s = waited_s


class CircuitOpen(GovernanceError):
    def __init__(self, state: str, cooldown_left_s: float):
        super().__init__(f"circuit breaker {state}; cooldown {cooldown_left_s:.3f}s")
        self.state = state
        self.cooldown_left_s = cooldown_left_s


class RetryBudget:
    """Thread-safe token bucket for retry attempts.

    ``capacity`` is the burst allowance; ``refill_per_s`` controls sustained
    retry rate.  Set ``refill_per_s=0`` for a pure fixed total budget.
    """

    def __init__(self, capacity: int = 8, refill_per_s: float = 20.0,
                 clock: Callable[[], float] = time.monotonic):
        self.capacity = max(1, int(capacity))
        self.refill_per_s = float(refill_per_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens = float(capacity)
        self._last = clock()
        self.granted = 0
        self.denied = 0

    def try_acquire(self, tokens: float = 1.0) -> bool:
        with self._lock:
            now = self._clock()
            if self.refill_per_s > 0:
                self._tokens = min(
                    float(self.capacity),
                    self._tokens + (now - self._last) * self.refill_per_s,
                )
            self._last = now
            if self._tokens >= tokens:
                self._tokens -= tokens
                self.granted += 1
                return True
            self.denied += 1
            return False

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"granted": self.granted, "denied": self.denied,
                    "remaining": int(self._tokens)}


class CircuitBreaker:
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(self, failure_threshold: int = 5, open_cooldown_s: float = 0.5,
                 clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.open_cooldown_s = open_cooldown_s
        self._clock = clock
        self._lock = threading.RLock()
        self.state = self.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_active = False
        self.opened_count = 0
        self.probe_success = 0
        self.probe_failure = 0

    def _cooldown_left(self) -> float:
        return max(0.0, self.open_cooldown_s - (self._clock() - self._opened_at))

    def allow(self) -> bool:
        """Whether a stage-2 call may be attempted now."""
        with self._lock:
            if self.state == self.CLOSED:
                return True
            if self.state == self.OPEN:
                if self._cooldown_left() <= 0:
                    self.state = self.HALF_OPEN
                    self._probe_active = True
                    return True
                return False
            # HALF_OPEN: exactly one probe at a time.
            if not self._probe_active:
                self._probe_active = True
                return True
            return False

    def on_success(self) -> None:
        with self._lock:
            if self.state == self.HALF_OPEN:
                self.probe_success += 1
            self.state = self.CLOSED
            self._failures = 0
            self._probe_active = False

    def on_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self.state == self.HALF_OPEN:
                self.probe_failure += 1
                self.state = self.OPEN
                self._opened_at = self._clock()
                self._probe_active = False
                self.opened_count += 1
                return
            if self._failures >= self.failure_threshold:
                self.state = self.OPEN
                self._opened_at = self._clock()
                self.opened_count += 1

    def reset(self) -> None:
        with self._lock:
            self.state = self.CLOSED
            self._failures = 0
            self._probe_active = False

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "failures": self._failures,
                "threshold": self.failure_threshold,
                "cooldown_left_s": round(self._cooldown_left(), 4),
                "opened_count": self.opened_count,
                "probe_success": self.probe_success,
                "probe_failure": self.probe_failure,
            }


@dataclass
class LaneMetrics:
    workers: int
    calls: int = 0
    timeouts: int = 0
    overloads: int = 0
    inflight: int = 0
    max_inflight: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def enter(self) -> None:
        with self._lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)

    def leave(self) -> None:
        with self._lock:
            self.inflight = max(0, self.inflight - 1)

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return {"workers": self.workers, "calls": self.calls,
                    "timeouts": self.timeouts, "overloads": self.overloads,
                    "inflight": self.inflight, "max_inflight": self.max_inflight}


class LateTracker:
    """Keeps futures of timed-out stage-2 calls so their real outputs can be
    reconciled with fallback bounds later."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: List[Tuple[Dict[str, Any], Future]] = []

    def add(self, fut: Future, meta: Dict[str, Any]) -> None:
        with self._lock:
            self._items.append((meta, fut))

    def pending(self) -> int:
        with self._lock:
            return sum(1 for _, f in self._items if not f.done())

    def drain(self, timeout_s: float = 2.0) -> List[Tuple[Dict[str, Any], Any, Optional[BaseException]]]:
        out: List[Tuple[Dict[str, Any], Any, Optional[BaseException]]] = []
        with self._lock:
            items = list(self._items)
        deadline = time.monotonic() + timeout_s
        for meta, fut in items:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                val = fut.result(timeout=remaining)
                out.append((meta, val, None))
            except Exception as e:  # noqa: BLE001 - reconciliation reports any
                out.append((meta, None, e))
        with self._lock:
            self._items.clear()
        return out


class Stage2Gateway:
    """Two-lane bounded executor for stage-2 invocations."""

    def __init__(self, normal_workers: int = 4, retry_workers: int = 1,
                 clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self.normal = LaneMetrics(workers=normal_workers)
        self.retry = LaneMetrics(workers=retry_workers)
        self._lanes = {
            LANE_NORMAL: (self.normal,
                          threading.BoundedSemaphore(normal_workers),
                          ThreadPoolExecutor(max_workers=normal_workers,
                                             thread_name_prefix="stage2-normal")),
            LANE_RETRY: (self.retry,
                         threading.BoundedSemaphore(retry_workers),
                         ThreadPoolExecutor(max_workers=retry_workers,
                                            thread_name_prefix="stage2-retry")),
        }
        self.late = LateTracker()
        self._closed = False

    def _lane_parts(self, lane: str):
        if lane not in self._lanes:
            raise ValueError(f"unknown lane {lane!r}")
        return self._lanes[lane]

    def invoke(self, fn: Callable[[], Any], *, timeout_s: float,
               lane: str = LANE_NORMAL, meta: Optional[Dict[str, Any]] = None) -> Any:
        metrics, sem, executor = self._lane_parts(lane)
        start = self._clock()
        deadline = start + max(0.0, timeout_s)

        # 1) bounded slot acquisition (backpressure, no unbounded queue)
        remaining = max(0.0, deadline - self._clock())
        if not sem.acquire(timeout=remaining if remaining > 0 else 0.0):
            metrics.overloads += 1
            raise Stage2Overloaded(lane, timeout_s)
        metrics.calls += 1
        metrics.enter()

        def _guarded():
            try:
                return fn()
            finally:
                metrics.leave()
                sem.release()

        fut = executor.submit(_guarded)
        try:
            remaining = max(0.0, deadline - self._clock())
            return fut.result(timeout=remaining if remaining > 0 else 0.0)
        except TimeoutError:
            # concurrent.futures.TimeoutError is the builtin TimeoutError
            # alias on Python 3.11.
            metrics.timeouts += 1
            late_meta = {"lane": lane, "started_at": start}
            if meta:
                late_meta.update(meta)
            self.late.add(fut, late_meta)
            raise Stage2Timeout(self._clock() - start, lane)
        # Any other exception from fn propagates; the guarded wrapper releases
        # the lane slot in its finally block.

    def metrics_snapshot(self) -> Dict[str, Any]:
        return {"normal": self.normal.snapshot(), "retry": self.retry.snapshot(),
                "late_pending": self.late.pending()}

    def shutdown(self, wait: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        for _, _, executor in self._lanes.values():
            executor.shutdown(wait=wait)
