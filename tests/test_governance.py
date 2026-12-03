"""Tests for retry budget, circuit breaker and the two-lane gateway."""

import threading
import time
import unittest

from chain_service.governance import (
    CircuitBreaker,
    RetryBudget,
    Stage2Gateway,
    Stage2Overloaded,
    Stage2Timeout,
    LANE_NORMAL,
    LANE_RETRY,
)


class TestRetryBudget(unittest.TestCase):
    def test_fixed_budget_cap(self):
        b = RetryBudget(capacity=2, refill_per_s=0.0)
        self.assertTrue(b.try_acquire())
        self.assertTrue(b.try_acquire())
        self.assertFalse(b.try_acquire())
        self.assertEqual(b.stats()["denied"], 1)

    def test_token_bucket_refill(self):
        clock = [0.0]
        b = RetryBudget(capacity=2, refill_per_s=10.0, clock=lambda: clock[0])
        self.assertTrue(b.try_acquire(2))
        self.assertFalse(b.try_acquire())
        clock[0] += 0.1  # refill 1 token
        self.assertTrue(b.try_acquire())


class TestCircuitBreaker(unittest.TestCase):
    def test_open_half_open_closed_cycle(self):
        clock = [0.0]
        cb = CircuitBreaker(failure_threshold=3, open_cooldown_s=0.5,
                            clock=lambda: clock[0])
        self.assertEqual(cb.state, CircuitBreaker.CLOSED)
        for _ in range(3):
            cb.on_failure()
        self.assertEqual(cb.state, CircuitBreaker.OPEN)
        self.assertFalse(cb.allow())
        clock[0] += 0.6
        self.assertTrue(cb.allow())  # -> half-open probe
        self.assertEqual(cb.state, CircuitBreaker.HALF_OPEN)
        # only one probe in flight
        self.assertFalse(cb.allow())
        cb.on_success()
        self.assertEqual(cb.state, CircuitBreaker.CLOSED)
        self.assertTrue(cb.allow())

    def test_half_open_failure_reopens(self):
        clock = [0.0]
        cb = CircuitBreaker(failure_threshold=1, open_cooldown_s=0.2,
                            clock=lambda: clock[0])
        cb.on_failure()
        self.assertEqual(cb.state, CircuitBreaker.OPEN)
        clock[0] += 0.3
        self.assertTrue(cb.allow())
        cb.on_failure()
        self.assertEqual(cb.state, CircuitBreaker.OPEN)
        self.assertEqual(cb.opened_count, 2)


class TestStage2Gateway(unittest.TestCase):
    def test_timeout_raises_and_late_result_tracked(self):
        gw = Stage2Gateway(normal_workers=2, retry_workers=1)
        try:
            def slow():
                time.sleep(0.35)
                return "done"

            with self.assertRaises(Stage2Timeout):
                gw.invoke(slow, timeout_s=0.05, lane=LANE_NORMAL)
            self.assertEqual(gw.normal.timeouts, 1)
            self.assertEqual(gw.late.pending(), 1)
            items = gw.late.drain(timeout_s=1.5)
            self.assertEqual(len(items), 1)
            meta, value, exc = items[0]
            self.assertIsNone(exc)
            self.assertEqual(value, "done")
        finally:
            gw.shutdown(wait=True)

    def test_retry_lane_cap_isolation_from_normal(self):
        gw = Stage2Gateway(normal_workers=2, retry_workers=1)
        hold = threading.Event()
        entered = {"n": 0}
        lock = threading.Lock()

        def slow_retry():
            with lock:
                entered["n"] += 1
            hold.wait(2.0)
            return "slow"

        boxes = []

        def retry_worker():
            try:
                gw.invoke(slow_retry, timeout_s=0.25, lane=LANE_RETRY)
                boxes.append("ok")
            except Exception as e:  # noqa: BLE001
                boxes.append(type(e).__name__)

        threads = [threading.Thread(target=retry_worker) for _ in range(3)]
        for t in threads:
            t.start()
        deadline = time.time() + 2
        while time.time() < deadline and gw.retry.inflight < 1:
            time.sleep(0.01)
        for t in threads:
            t.join(timeout=1.5)
        self.assertEqual(sorted(boxes),
                         ["Stage2Overloaded", "Stage2Overloaded", "Stage2Timeout"])
        self.assertEqual(gw.retry.max_inflight, 1)
        self.assertEqual(entered["n"], 1)

        # Normal lane stays fully available while retry lane is saturated.
        t0 = time.perf_counter()
        self.assertEqual(gw.invoke(lambda: "fast", timeout_s=1.0, lane=LANE_NORMAL),
                         "fast")
        self.assertLess(time.perf_counter() - t0, 0.2)
        hold.set()
        gw.shutdown(wait=True)

    def test_unknown_lane_rejected(self):
        gw = Stage2Gateway()
        try:
            with self.assertRaises(ValueError):
                gw.invoke(lambda: 1, timeout_s=0.1, lane="bogus")
        finally:
            gw.shutdown(wait=False)

    def test_overload_when_lane_saturated(self):
        gw = Stage2Gateway(normal_workers=1, retry_workers=1)
        release = threading.Event()

        def block():
            release.wait(2.0)
            return 1

        result = {}

        def holder():
            try:
                gw.invoke(block, timeout_s=1.0, lane=LANE_NORMAL)
            except Exception as e:  # noqa: BLE001
                result["h"] = e

        t = threading.Thread(target=holder, daemon=True)
        t.start()
        deadline = time.time() + 2
        while time.time() < deadline and gw.normal.inflight < 1:
            time.sleep(0.01)
        # Second call cannot acquire the single permit within a tiny deadline.
        with self.assertRaises(Stage2Overloaded):
            gw.invoke(lambda: 2, timeout_s=0.05, lane=LANE_NORMAL)
        release.set()
        t.join(timeout=2)
        gw.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
