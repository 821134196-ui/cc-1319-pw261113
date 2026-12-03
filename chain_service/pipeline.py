"""The chained inference service: stage-1 cached encoding + governed stage-2.

Response envelope (see :meth:`InferenceResponse.to_dict`) discriminates three
return types via ``kind``:

* ``"formal"``  — exact chained model result (the only type cached);
* ``"fallback"``— fast substitute with a certified upper-bound explanation;
* ``"error"``   — typed failure for calls whose policy forbids substitution.
"""

from __future__ import annotations

import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

from .cache import ResultCache, VersionedStage1Cache
from .fallback import build_fallback
from .faults import CallContext, LatencyController
from .governance import (
    CircuitBreaker,
    CircuitOpen,
    RetryBudget,
    Stage2Gateway,
    Stage2Overloaded,
    Stage2Timeout,
    LANE_NORMAL,
    LANE_RETRY,
)
from .models import LinearRiskScorer, TinyEncoder
from .policy import DEFAULT_POLICY, FallbackPolicy
from .registry import ModelRegistry


@dataclass
class PipelineConfig:
    stage2_timeout_s: float = 0.25
    max_attempts: int = 2              # initial attempt + (max_attempts-1) retries
    retry_backoff_s: float = 0.03
    backoff_factor: float = 2.0
    batch_workers: int = 8
    retry_budget_capacity: int = 16
    retry_budget_refill_per_s: float = 30.0
    breaker_threshold: int = 5
    breaker_cooldown_s: float = 0.5
    normal_workers: int = 4
    retry_workers: int = 1


@dataclass
class Stage1Out:
    h: List[float]
    cache_hit: bool
    latency_ms: float
    encoder_key: str
    model_id: str
    version: str


@dataclass
class InferenceResponse:
    request_id: str
    kind: str
    text: str
    profile: Dict[str, str]
    stage1: Dict[str, Any]
    stage2: Dict[str, Any]
    result: Optional[Dict[str, Any]]
    error: Optional[Dict[str, Any]]
    cache: Dict[str, Any]
    policy: Dict[str, Any]
    total_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "kind": self.kind,
            "text": self.text,
            "profile": self.profile,
            "stage1": self.stage1,
            "stage2": self.stage2,
            "result": self.result,
            "error": self.error,
            "cache": self.cache,
            "policy": self.policy,
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class BatchResponse:
    batch_id: str
    results: List[InferenceResponse]
    counts: Dict[str, int]
    total_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "counts": self.counts,
            "total_ms": round(self.total_ms, 3),
            "results": [r.to_dict() for r in self.results],
        }


ItemInput = Union[str, Dict[str, Any]]


class ChainService:
    """Front door used by both the HTTP server and the demo/test harness."""

    def __init__(self,
                 registry: ModelRegistry,
                 stage1_cache: Optional[VersionedStage1Cache] = None,
                 result_cache: Optional[ResultCache] = None,
                 gateway: Optional[Stage2Gateway] = None,
                 fault: Optional[LatencyController] = None,
                 policy: Optional[FallbackPolicy] = None,
                 config: Optional[PipelineConfig] = None,
                 retry_budget: Optional[RetryBudget] = None,
                 breaker: Optional[CircuitBreaker] = None,
                 clock=time.monotonic,
                 rng_seed: int = 20261203):
        self.registry = registry
        self.stage1_cache = stage1_cache or VersionedStage1Cache()
        self.result_cache = result_cache or ResultCache()
        self.config = config or PipelineConfig()
        self.gateway = gateway or Stage2Gateway(
            normal_workers=self.config.normal_workers,
            retry_workers=self.config.retry_workers,
            clock=clock,
        )
        self.fault = fault or LatencyController()
        self.policy = policy or DEFAULT_POLICY
        self.retry_budget = retry_budget or RetryBudget(
            capacity=self.config.retry_budget_capacity,
            refill_per_s=self.config.retry_budget_refill_per_s,
            clock=clock,
        )
        self.breaker = breaker or CircuitBreaker(
            failure_threshold=self.config.breaker_threshold,
            open_cooldown_s=self.config.breaker_cooldown_s,
            clock=clock,
        )
        self._clock = clock
        self._rng = random.Random(rng_seed)

    # ------------------------------------------------------------------
    def close(self) -> None:
        self.gateway.shutdown(wait=True)

    # ---- stage 1 (cached, version-bound) ------------------------------
    def encode_stage1(self, text: str) -> Stage1Out:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        prof = self.registry.active
        enc: TinyEncoder = prof.encoder
        cached = self.stage1_cache.get(text, enc.key)
        if cached is not None:
            return Stage1Out(
                h=cached["h"], cache_hit=True, latency_ms=0.0,
                encoder_key=enc.key, model_id=enc.model_id, version=enc.version,
            )
        t0 = self._clock()
        h = enc.encode_text(text)
        ms = (self._clock() - t0) * 1000.0
        self.stage1_cache.put(text, enc.key, enc.version, enc.model_id, h)
        return Stage1Out(h=h, cache_hit=False, latency_ms=ms,
                         encoder_key=enc.key, model_id=enc.model_id,
                         version=enc.version)

    # ---- main single-call path ---------------------------------------
    def infer(self, text: str, *, fallback_allowed: Optional[bool] = None,
              strict: bool = False, request_id: Optional[str] = None) -> InferenceResponse:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        rid = request_id or uuid.uuid4().hex[:12]
        t_start = self._clock()
        allow_fb = self.policy.allows(fallback_allowed, strict=strict)
        prof = self.registry.active
        profile_info = {"profile": prof.name,
                        "stage1": prof.encoder.key,
                        "stage2": prof.scorer.key}
        policy_info = {"fallback_allowed": allow_fb, "strict": strict,
                       "policy": self.policy.describe()["default_allowed"]}

        # 0) Formal result cache (only formal records are ever stored).
        rkey = ResultCache.make_key(prof.key, text)
        cached_rec = self.result_cache.get(rkey)
        if cached_rec is not None:
            return InferenceResponse(
                request_id=rid, kind="formal", text=text, profile=profile_info,
                stage1={"model": cached_rec["profile"]["stage1"],
                        "version": cached_rec["profile"]["stage1"].split("@")[-1],
                        "cache_hit": None, "note": "served from formal result cache"},
                stage2={"model": cached_rec["profile"]["stage2"],
                        "version": cached_rec["profile"]["stage2"].split("@")[-1],
                        "status": "ok", "attempts": 0, "latency_ms": 0.0,
                        "cache_hit": True},
                result=cached_rec["result"], error=None,
                cache={"stage1_hit": None, "result_hit": True, "stored": True},
                policy=policy_info,
                total_ms=(self._clock() - t_start) * 1000.0,
            )

        # 1) Stage 1 with version-bound intermediate cache.
        s1 = self.encode_stage1(text)
        stage1_info = {"model": s1.model_id, "version": s1.version,
                       "cache_hit": s1.cache_hit, "latency_ms": round(s1.latency_ms, 3)}

        # 2) Stage 2 through the governed gateway with attempts + breaker.
        stage2_info: Dict[str, Any] = {
            "model": prof.scorer.model_id, "version": prof.scorer.version,
            "status": "timeout", "attempts": 0, "latency_ms": 0.0,
            "lanes": [],
        }
        last_err: Optional[Exception] = None
        for attempt in range(1, self.config.max_attempts + 1):
            if not self.breaker.allow():
                snap = self.breaker.snapshot()
                last_err = CircuitOpen(snap["state"], snap["cooldown_left_s"])
                stage2_info["status"] = "circuit_open"
                stage2_info["attempts"] = attempt - 1
                break
            lane = LANE_NORMAL if attempt == 1 else LANE_RETRY
            ctx = CallContext(text=text, request_id=rid, attempt=attempt, lane=lane)
            t0 = self._clock()

            def _stage2_call() -> tuple:
                # Real model forward, wrapped by the controllable latency fault.
                return self.fault.run(lambda: prof.scorer.predict(s1.h), ctx)

            try:
                label, score = self.gateway.invoke(
                    _stage2_call,
                    timeout_s=self.config.stage2_timeout_s,
                    lane=lane,
                    meta={"request_id": rid, "text": text, "attempt": attempt},
                )
                elapsed_ms = (self._clock() - t0) * 1000.0
                self.breaker.on_success()
                stage2_info.update(status="ok", attempts=attempt,
                                   latency_ms=round(elapsed_ms, 3))
                stage2_info["lanes"].append(lane)
                result = {"label": label, "score": round(float(score), 6)}
                record = {"kind": "formal", "result": result,
                          "profile": {"stage1": prof.encoder.key,
                                      "stage2": prof.scorer.key}}
                # THE cache boundary: only formal results are stored.
                self.result_cache.put(rkey, record)
                return InferenceResponse(
                    request_id=rid, kind="formal", text=text, profile=profile_info,
                    stage1=stage1_info, stage2=stage2_info, result=result,
                    error=None,
                    cache={"stage1_hit": s1.cache_hit, "result_hit": False,
                           "stored": True},
                    policy=policy_info,
                    total_ms=(self._clock() - t_start) * 1000.0,
                )
            except (Stage2Timeout, Stage2Overloaded) as e:
                last_err = e
                self.breaker.on_failure()
                stage2_info["attempts"] = attempt
                stage2_info["lanes"].append(lane)
                stage2_info["last_error"] = type(e).__name__
                if attempt < self.config.max_attempts:
                    if not self.retry_budget.try_acquire():
                        stage2_info["retry_skipped"] = "retry_budget_exhausted"
                        break
                    backoff = (self.config.retry_backoff_s
                               * (self.config.backoff_factor ** (attempt - 1)))
                    backoff += self._rng.uniform(0, self.config.retry_backoff_s * 0.5)
                    time.sleep(backoff)
                    continue
            except Exception as e:  # genuine model/runtime error: no substitute
                last_err = e
                stage2_info["status"] = "error"
                stage2_info["attempts"] = attempt
                return InferenceResponse(
                    request_id=rid, kind="error", text=text, profile=profile_info,
                    stage1=stage1_info, stage2=stage2_info, result=None,
                    error={"code": "STAGE2_ERROR", "message": f"{type(e).__name__}: {e}",
                           "retriable": False},
                    cache={"stage1_hit": s1.cache_hit, "result_hit": False, "stored": False},
                    policy=policy_info,
                    total_ms=(self._clock() - t_start) * 1000.0,
                )

        # 3) Stage 2 did not produce a formal result.
        code, retriable = self._classify_failure(last_err)
        stage2_info["status"] = code.lower()
        if allow_fb:
            fb = build_fallback(text, s1.h, prof.scorer, reason=code,
                                timeout_s=self.config.stage2_timeout_s)
            fb["certified_bound"]["bound_source"]["encoder_key"] = prof.encoder.key
            return InferenceResponse(
                request_id=rid, kind="fallback", text=text, profile=profile_info,
                stage1=stage1_info, stage2=stage2_info, result=fb, error=None,
                # Explicitly NOT stored in ResultCache.
                cache={"stage1_hit": s1.cache_hit, "result_hit": False,
                       "stored": False, "fallback_cached": False},
                policy=policy_info,
                total_ms=(self._clock() - t_start) * 1000.0,
            )
        return InferenceResponse(
            request_id=rid, kind="error", text=text, profile=profile_info,
            stage1=stage1_info, stage2=stage2_info, result=None,
            error={"code": code,
                   "message": str(last_err) if last_err else "stage2 failed",
                   "retriable": retriable},
            cache={"stage1_hit": s1.cache_hit, "result_hit": False, "stored": False},
            policy=policy_info,
            total_ms=(self._clock() - t_start) * 1000.0,
        )

    @staticmethod
    def _classify_failure(err: Optional[Exception]) -> tuple:
        if isinstance(err, Stage2Timeout):
            return "STAGE2_TIMEOUT", True
        if isinstance(err, Stage2Overloaded):
            return "STAGE2_OVERLOADED", True
        if isinstance(err, CircuitOpen):
            return "CIRCUIT_OPEN", True
        return "STAGE2_FAILED", True

    # ---- batch with per-item policy and partial outcomes --------------
    def infer_batch(self, items: Sequence[ItemInput], *,
                    fallback_allowed: Optional[bool] = None,
                    strict: bool = False,
                    batch_id: Optional[str] = None) -> BatchResponse:
        bid = batch_id or uuid.uuid4().hex[:12]
        t0 = self._clock()
        n = len(items)
        parsed: List[Dict[str, Any]] = []
        for i, item in enumerate(items):
            if isinstance(item, str):
                parsed.append({"text": item, "fallback_allowed": fallback_allowed,
                               "request_id": f"{bid}-{i:02d}"})
            elif isinstance(item, dict):
                parsed.append({
                    "text": item.get("text"),
                    "fallback_allowed": item.get("fallback_allowed", fallback_allowed),
                    "request_id": item.get("request_id", f"{bid}-{i:02d}"),
                })
            else:
                raise TypeError("batch items must be str or dict")

        results: List[Optional[InferenceResponse]] = [None] * n
        workers = max(1, min(self.config.batch_workers, n or 1))
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="batch-item") as pool:
            futs = {
                pool.submit(self._infer_safe, p): i
                for i, p in enumerate(parsed)
            }
            for fut in as_completed(futs):
                i = futs[fut]
                results[i] = fut.result()
        assert all(r is not None for r in results)
        counts = {"formal": 0, "fallback": 0, "error": 0}
        for r in results:
            counts[r.kind] = counts.get(r.kind, 0) + 1
        return BatchResponse(batch_id=bid, results=results, counts=counts,
                             total_ms=(self._clock() - t0) * 1000.0)

    def _infer_safe(self, p: Dict[str, Any]) -> InferenceResponse:
        try:
            return self.infer(p["text"], fallback_allowed=p["fallback_allowed"],
                              request_id=p["request_id"])
        except ValueError as e:
            return InferenceResponse(
                request_id=p["request_id"], kind="error", text=str(p.get("text")),
                profile={}, stage1={}, stage2={}, result=None,
                error={"code": "BAD_REQUEST", "message": str(e), "retriable": False},
                cache={}, policy={}, total_ms=0.0,
            )

    # ---- observability -------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        return {
            "active_profile": self.registry.active_name,
            "profiles": self.registry.profile_names(),
            "stage1_cache": self.stage1_cache.stats(),
            "result_cache": self.result_cache.stats(),
            "gateway": self.gateway.metrics_snapshot(),
            "retry_budget": self.retry_budget.stats(),
            "breaker": self.breaker.snapshot(),
            "fault": self.fault.snapshot(),
            "config": {k: v for k, v in self.config.__dict__.items()},
        }


def build_service(artifact_dir: Optional[str] = None,
                  config: Optional[PipelineConfig] = None,
                  fault: Optional[LatencyController] = None,
                  policy: Optional[FallbackPolicy] = None,
                  **kwargs) -> ChainService:
    """Compose a ready-to-run service from versioned artifacts."""
    registry = ModelRegistry(artifact_dir)
    return ChainService(
        registry=registry,
        config=config or PipelineConfig(),
        fault=fault or LatencyController(),
        policy=policy or DEFAULT_POLICY,
        **kwargs,
    )
