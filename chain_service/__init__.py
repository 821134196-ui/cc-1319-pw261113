"""Two-small-model chained inference service (stdlib-only).

Pipeline:

    text --[stage1: TinyEncoder (versioned, cached intermediates)]--> h
         --[stage2: LinearRiskScorer (versioned, timeout governed)]--> score/label

Key guarantees implemented here:

* Stage-1 intermediate cache keys are bound to ``(model_id, version, input)``.
* Only ``kind == "formal"`` results are allowed into the formal result cache;
  timeout fallback results (with certified upper bound) are never cached.
* Callers explicitly opt into fallback via :class:`FallbackPolicy`.
* A two-lane stage-2 gateway (normal lane / bounded retry lane), a retry budget
  and a circuit breaker keep slow-segment retries from crowding out normal
  requests.
"""

from .pipeline import ChainService, InferenceResponse, build_service
from .policy import FallbackPolicy
from .cache import VersionedStage1Cache, ResultCache
from .registry import ModelRegistry, Profile
from .governance import (
    Stage2Gateway,
    RetryBudget,
    CircuitBreaker,
    Stage2Timeout,
    Stage2Overloaded,
    CircuitOpen,
)
from .faults import LatencyController

__all__ = [
    "ChainService",
    "InferenceResponse",
    "build_service",
    "FallbackPolicy",
    "VersionedStage1Cache",
    "ResultCache",
    "ModelRegistry",
    "Profile",
    "Stage2Gateway",
    "RetryBudget",
    "CircuitBreaker",
    "Stage2Timeout",
    "Stage2Overloaded",
    "CircuitOpen",
    "LatencyController",
]

__version__ = "1.0.0"
