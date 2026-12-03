"""Fallback admission policy — explicitly defines which calls may use a
timeout substitute.

A call accepts a fallback *only* when all of the following hold:

1. The request is made through a fallback-enabled surface
   (``/v1/infer``, ``/v1/batch`` or the in-process service).  The strict
   surface (``strict=True`` / ``/v1/strict``) never accepts substitutes.
2. The per-request flag ``fallback_allowed`` is true.  Batch items inherit the
   batch-level default and may override it per item.
3. The degradation is a stage-2 timeout / overload / open-circuit condition
   (not a validation or model error).

Fallback responses are always marked ``kind="fallback"``, carry a certified
upper-bound explanation and are excluded from the formal result cache.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FallbackPolicy:
    default_allowed: bool = True
    strict_surface: bool = False  # when True, fallback is never allowed

    def allows(self, request_flag: "bool | None" = None,
                strict: bool = False) -> bool:
        """Decide fallback admission for one call.

        ``request_flag`` is the per-call opt-in (``None`` -> use default).
        ``strict`` marks a strict/audit surface that must return the exact
        model result or a typed error.
        """
        if strict or self.strict_surface:
            return False
        if request_flag is None:
            return self.default_allowed
        return bool(request_flag)

    def describe(self) -> dict:
        return {
            "default_allowed": self.default_allowed,
            "strict_surface_disables_fallback": True,
            "rules": [
                "fallback only on stage2 timeout/overload/circuit-open",
                "per-request fallback_allowed must be true "
                "(batch items may override the batch default)",
                "strict calls (strict=true / /v1/strict) always return "
                "kind=error with code STAGE2_TIMEOUT instead of a substitute",
                "fallback responses carry a certified score interval and "
                "are never written to the formal result cache",
            ],
        }


#: The single shared policy used by the default HTTP service.
DEFAULT_POLICY = FallbackPolicy(default_allowed=True)
#: Strict policy for audit / exact-output callers.
STRICT_POLICY = FallbackPolicy(default_allowed=False, strict_surface=True)
