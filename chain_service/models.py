"""Real tiny neural models with versioned JSON weight artifacts.

Stage 1 — ``TinyEncoder`` (text -> 12-dim activation ``h``):
    token ids -> embedding rows -> mean pooling ``x`` (emb_dim)
              -> ``h = tanh(W @ x + b_h)`` (hidden)

Stage 2 — ``LinearRiskScorer`` (h -> risk probability):
    ``logit = b + w . h``, ``p = sigmoid(logit)``.

The stage-2 head is intentionally linear with a tanh-bounded input so that a
timeout fallback can compute a *certified* interval for the true stage-2 score
without invoking the slow stage:

    ``logit = b + Σ w_j h_j``
    ``b - Σ |w_j| |h_j| <= logit <= b + Σ |w_j| |h_j|``   (since h_j ∈ [-1,1])

Applying the monotone sigmoid gives ``[lower_p, upper_p]`` containing the exact
stage-2 output.  The fallback module uses this certificate.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .tokenizer import token_ids


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class EncoderArtifact:
    model_id: str
    version: str
    kind: str
    vocab: Dict[str, int]
    emb_dim: int
    hidden: int
    embeddings: List[List[float]]  # [vocab_size][emb_dim]
    W: List[List[float]]          # [hidden][emb_dim]
    b_h: List[float]               # [hidden]
    metrics: Dict[str, float]

    @property
    def key(self) -> str:
        return f"{self.model_id}@{self.version}"

    @classmethod
    def load(cls, path: str | Path) -> "EncoderArtifact":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            model_id=d["model_id"],
            version=d["version"],
            kind=d["kind"],
            vocab=d["vocab"],
            emb_dim=d["emb_dim"],
            hidden=d["hidden"],
            embeddings=d["embeddings"],
            W=d["W"],
            b_h=d["b_h"],
            metrics=d.get("metrics", {}),
        )


@dataclass(frozen=True)
class ScorerArtifact:
    model_id: str
    version: str
    hidden: int
    w: List[float]
    b: float
    consumes_encoder: str
    metrics: Dict[str, float]

    @property
    def key(self) -> str:
        return f"{self.model_id}@{self.version}"

    @classmethod
    def load(cls, path: str | Path) -> "ScorerArtifact":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            model_id=d["model_id"],
            version=d["version"],
            hidden=d["hidden"],
            w=d["w"],
            b=d["b"],
            consumes_encoder=d.get("consumes_encoder", ""),
            metrics=d.get("metrics", {}),
        )


class TinyEncoder:
    """Stage-1 model wrapper: deterministic forward pass."""

    def __init__(self, art: EncoderArtifact):
        self.art = art
        if len(art.W) != art.hidden:
            raise ValueError("encoder W/hidden mismatch")
        if any(len(row) != art.emb_dim for row in art.W):
            raise ValueError("encoder W emb_dim mismatch")

    @property
    def version(self) -> str:
        return self.art.version

    @property
    def model_id(self) -> str:
        return self.art.model_id

    @property
    def key(self) -> str:
        return self.art.key

    def encode_ids(self, ids: Sequence[int]) -> List[float]:
        a = self.art
        d = a.emb_dim
        pooled = [0.0] * d
        used = 0
        for tid in ids:
            row = a.embeddings[tid]
            for k in range(d):
                pooled[k] += row[k]
            used += 1
        inv = 1.0 / max(used, 1)
        x = [v * inv for v in pooled]
        h: List[float] = []
        for j in range(a.hidden):
            row = a.W[j]
            pre = a.b_h[j]
            for k in range(d):
                pre += row[k] * x[k]
            h.append(math.tanh(pre))
        return h

    def encode_text(self, text: str) -> List[float]:
        return self.encode_ids(token_ids(text, self.art.vocab))

    def param_count(self) -> int:
        a = self.art
        return len(a.embeddings) * a.emb_dim + a.hidden * a.emb_dim + a.hidden


class LinearRiskScorer:
    """Stage-2 model wrapper: linear logit + sigmoid."""

    def __init__(self, art: ScorerArtifact):
        self.art = art
        if len(art.w) != art.hidden:
            raise ValueError("scorer w/hidden mismatch")

    @property
    def version(self) -> str:
        return self.art.version

    @property
    def model_id(self) -> str:
        return self.art.model_id

    @property
    def key(self) -> str:
        return self.art.key

    def logit(self, h: Sequence[float]) -> float:
        z = self.art.b
        for wj, hj in zip(self.art.w, h):
            z += wj * hj
        return z

    def score(self, h: Sequence[float]) -> float:
        return sigmoid(self.logit(h))

    def predict(self, h: Sequence[float], threshold: float = 0.5) -> Tuple[str, float]:
        p = self.score(h)
        return ("risk" if p >= threshold else "safe", p)

    def param_count(self) -> int:
        return self.art.hidden + 1


def certified_score_interval(
    h: Sequence[float], w: Sequence[float], b: float
) -> Tuple[float, float, float, float]:
    """Return ``(logit_lower, logit_upper, p_lower, p_upper)``.

    Valid for any ``h`` produced by the tanh encoder (each coordinate in
    ``[-1, 1]``).  Uses the *actual* activation magnitudes, so it is tighter
    than the worst-case ``||w||_1`` bound while remaining a strict certificate.
    """
    margin = 0.0
    for wj, hj in zip(w, h):
        margin += abs(wj) * abs(hj)
    z_lo = b - margin
    z_hi = b + margin
    return z_lo, z_hi, sigmoid(z_lo), sigmoid(z_hi)
