"""Controllable latency / fault injection for the (normally fast) tiny models.

The real model math is executed by :class:`chain_service.models`; this controller
wraps the stage-2 call with a programmable delay so that timeout, partial
batch timeout and recovery scenarios can be demonstrated deterministically
and tested without waiting on a real remote slow model.

Modes:

* ``normal``  — small base delay (default 0);
* ``global_slow`` — every stage-2 call sleeps ``delay_s`` (slow segment);
* ``partial`` — only texts in ``slow_texts`` (or matching rules) are delayed,
  which produces *partial in-batch timeouts*;
* ``hold``    — every call blocks on a threading.Event until released, used by
  the anti-starvation governance test for deterministic occupancy control.

The controller is thread-safe and all waits honor an upper safety timeout.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Set


@dataclass
class CallContext:
    text: str
    request_id: str = ""
    attempt: int = 1
    lane: str = "normal"


class LatencyController:
    def __init__(self, base_delay_s: float = 0.0,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self._lock = threading.RLock()
        self.base_delay_s = base_delay_s
        self.global_delay_s: float = 0.0
        self.slow_texts: Set[str] = set()
        self.slow_delay_s: float = 0.6
        self._hold_event: Optional[threading.Event] = None
        self._hold_max_s: float = 5.0
        self._sleep = sleep
        self._clock = clock
        # Observability
        self.calls = 0
        self.delayed_calls = 0
        self.hold_calls = 0
        self.last_delay_s = 0.0

    # ---- configuration -------------------------------------------------
    def set_normal(self, base_delay_s: Optional[float] = None) -> None:
        with self._lock:
            self.global_delay_s = 0.0
            self.slow_texts.clear()
            self._hold_event = None
            if base_delay_s is not None:
                self.base_delay_s = base_delay_s

    def set_global_slow(self, delay_s: float) -> None:
        with self._lock:
            self.global_delay_s = max(0.0, delay_s)
            self._hold_event = None

    def set_partial_slow(self, texts, delay_s: float = 0.6) -> None:
        with self._lock:
            self.slow_texts = set(texts)
            self.slow_delay_s = max(0.0, delay_s)
            self.global_delay_s = 0.0
            self._hold_event = None

    def arm_hold(self, hold_max_s: float = 5.0) -> threading.Event:
        """Arm a blocking gate; returns the event the demo/test sets to release."""
        ev = threading.Event()
        with self._lock:
            self._hold_event = ev
            self._hold_max_s = hold_max_s
            self.global_delay_s = 0.0
            self.slow_texts.clear()
        return ev

    def release_hold(self) -> None:
        with self._lock:
            ev = self._hold_event
        if ev is not None:
            ev.set()

    def is_slow_text(self, text: str) -> bool:
        with self._lock:
            return text in self.slow_texts

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "base_delay_s": self.base_delay_s,
                "global_delay_s": self.global_delay_s,
                "slow_text_count": len(self.slow_texts),
                "slow_delay_s": self.slow_delay_s,
                "hold_armed": self._hold_event is not None and not self._hold_event.is_set(),
                "calls": self.calls,
                "delayed_calls": self.delayed_calls,
                "hold_calls": self.hold_calls,
                "last_delay_s": round(self.last_delay_s, 4),
            }

    # ---- execution wrapper --------------------------------------------
    def delay_for(self, ctx: CallContext) -> float:
        with self._lock:
            if self._hold_event is not None:
                return -1.0  # sentinel: block on gate
            delay = self.base_delay_s
            if self.global_delay_s > 0:
                delay += self.global_delay_s
            elif ctx.text in self.slow_texts:
                delay += self.slow_delay_s
            return delay

    def run(self, fn: Callable[[], object], ctx: CallContext):
        """Run ``fn`` after applying the configured latency/hold behavior."""
        with self._lock:
            self.calls += 1
        delay = self.delay_for(ctx)
        if delay < 0:
            with self._lock:
                ev = self._hold_event
                self.hold_calls += 1
            if ev is not None:
                ev.wait(timeout=self._hold_max_s)
            return fn()
        if delay > 0:
            with self._lock:
                self.delayed_calls += 1
                self.last_delay_s = delay
            self._sleep(delay)
        return fn()
