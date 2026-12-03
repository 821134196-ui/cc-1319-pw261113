"""Return-type / invariant checker used by the demo and the test-suite.

Every response is validated against its declared ``kind`` discriminator, and
fallback certificates are cross-checked against the *real* stage-2 model score
obtained by direct evaluation (the authoritative correctness check).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

VALID_KINDS = {"formal", "fallback", "error"}
VALID_LABELS = {"risk", "safe", "uncertain"}
EPS = 1e-6


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_response(d: Dict[str, Any]) -> List[str]:
    """Return a list of violation strings (empty list == valid by type)."""
    errs: List[str] = []
    if not isinstance(d, dict):
        return [f"response is not an object: {type(d).__name__}"]

    for key in ("request_id", "kind", "text", "profile", "stage1", "stage2",
                "result", "error", "cache", "policy", "total_ms"):
        if key not in d:
            errs.append(f"missing envelope field {key!r}")
    if errs:
        return errs

    kind = d["kind"]
    if kind not in VALID_KINDS:
        errs.append(f"kind={kind!r} not in {sorted(VALID_KINDS)}")
    if not isinstance(d["request_id"], str) or not d["request_id"]:
        errs.append("request_id must be non-empty str")
    if not isinstance(d["text"], str):
        errs.append("text must be str")
    if not _is_number(d["total_ms"]) or d["total_ms"] < 0:
        errs.append("total_ms must be non-negative number")

    prof = d["profile"]
    if not isinstance(prof, dict) or not isinstance(prof.get("stage1"), str) \
            or "@" not in prof.get("stage1", "") or "@" not in prof.get("stage2", ""):
        errs.append("profile must contain stage1/stage2 'model@version' strings")

    s1 = d["stage1"]
    if not isinstance(s1, dict) or not isinstance(s1.get("version"), str):
        errs.append("stage1.version must be str")
    if "cache_hit" not in s1:
        errs.append("stage1.cache_hit missing")

    s2 = d["stage2"]
    if not isinstance(s2, dict) or not isinstance(s2.get("status"), str):
        errs.append("stage2.status must be str")
    if not isinstance(s2.get("attempts"), int):
        errs.append("stage2.attempts must be int")

    cache = d["cache"]
    if not isinstance(cache, dict) or not isinstance(cache.get("result_hit"), bool):
        errs.append("cache.result_hit must be bool")

    if kind == "formal":
        if d["error"] is not None:
            errs.append("formal response must have error=null")
        r = d["result"]
        if not isinstance(r, dict):
            errs.append("formal response requires result object")
        else:
            if r.get("label") not in {"risk", "safe"}:
                errs.append(f"formal result.label={r.get('label')!r} invalid")
            if not _is_number(r.get("score")) or not (0.0 <= r["score"] <= 1.0):
                errs.append("formal result.score must be in [0,1]")
        if s2.get("status") != "ok":
            errs.append(f"formal response but stage2.status={s2.get('status')!r}")
        if cache.get("stored") is not True:
            errs.append("fresh/cached formal response should report cache.stored=true "
                        "(or result_hit=true)")

    elif kind == "fallback":
        if d["error"] is not None:
            errs.append("fallback response must have error=null")
        r = d["result"]
        if not isinstance(r, dict):
            errs.append("fallback response requires result object")
            return errs
        if r.get("kind_detail") != "fast_substitute":
            errs.append("fallback result.kind_detail must be 'fast_substitute'")
        if r.get("label") not in VALID_LABELS:
            errs.append(f"fallback result.label={r.get('label')!r} invalid")
        if not _is_number(r.get("score")) or not (0.0 <= r["score"] <= 1.0):
            errs.append("fallback result.score must be in [0,1]")
        cb = r.get("certified_bound")
        if not isinstance(cb, dict):
            errs.append("fallback result missing certified_bound")
        else:
            lo, hi = cb.get("lower"), cb.get("upper")
            if not _is_number(lo) or not _is_number(hi):
                errs.append("bound lower/upper must be numbers")
            elif not (0.0 - EPS <= lo <= hi <= 1.0 + EPS):
                errs.append(f"bound interval invalid: [{lo}, {hi}]")
            if not isinstance(cb.get("formula"), str) or not cb["formula"]:
                errs.append("bound.formula explanation missing")
            if not isinstance(cb.get("guarantee"), str):
                errs.append("bound.guarantee statement missing")
            src = cb.get("bound_source") or {}
            if not isinstance(src.get("scorer_key"), str) or "@" not in src.get("scorer_key", ""):
                errs.append("bound.bound_source.scorer_key missing/illegal")
        if cache.get("stored") is not False or cache.get("fallback_cached") is not False:
            errs.append("fallback must report cache.stored=false/fallback_cached=false")

    elif kind == "error":
        if d["result"] is not None:
            errs.append("error response must have result=null")
        e = d["error"]
        if not isinstance(e, dict):
            errs.append("error response requires error object")
        else:
            if not isinstance(e.get("code"), str) or not e["code"]:
                errs.append("error.code must be non-empty str")
            if not isinstance(e.get("retriable"), bool):
                errs.append("error.retriable must be bool")
            if not isinstance(e.get("message"), str):
                errs.append("error.message must be str")

    return errs


def bound_contains_true_score(bound: Dict[str, Any], true_score: float,
                              eps: float = EPS) -> bool:
    """The core correctness check: certified interval vs real model output."""
    lo = float(bound["lower"])
    hi = float(bound["upper"])
    return (lo - eps) <= true_score <= (hi + eps)


def validate_batch(d: Dict[str, Any], expected_n: Optional[int] = None) -> List[str]:
    errs: List[str] = []
    if not isinstance(d, dict):
        return [f"batch is not object: {type(d).__name__}"]
    results = d.get("results")
    if not isinstance(results, list):
        return ["batch.results must be list"]
    if expected_n is not None and len(results) != expected_n:
        errs.append(f"batch length {len(results)} != expected {expected_n}")
    counts = d.get("counts")
    if not isinstance(counts, dict):
        errs.append("batch.counts missing")
    else:
        summed = sum(counts.get(k, 0) for k in ("formal", "fallback", "error"))
        if summed != len(results):
            errs.append(f"counts sum {summed} != results length {len(results)}")
    for i, r in enumerate(results):
        sub = validate_response(r)
        for e in sub:
            errs.append(f"item[{i}] {r.get('request_id') if isinstance(r, dict) else '?'}: {e}")
    return errs
