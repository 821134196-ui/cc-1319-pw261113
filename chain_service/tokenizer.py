"""Deterministic tokenizer shared by training and inference.

The tokenizer is deliberately tiny and dependency-free:

* lowercase latin/digit runs become one token (``"free"``, ``"100"``);
* every CJK ideograph becomes one token (Chinese is used char-level);
* punctuation/whitespace are dropped.

Unknown tokens map to the artifact's ``<OOV>`` id, so each model version owns
its vocabulary while inference stays deterministic.
"""

from __future__ import annotations

import re
from typing import List

_TOKEN_RE = re.compile(r"[a-z0-9]+|[一-鿿]")
_WS_RE = re.compile(r"\s+")


def tokenize(text: str) -> List[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return _TOKEN_RE.findall(text.lower())


def canonical_text(text: str) -> str:
    """Normalize whitespace for cache keys / dedup."""
    return _WS_RE.sub(" ", text.strip())


def token_ids(text: str, vocab: dict) -> List[int]:
    oov = vocab.get("<OOV>", 1)
    pad = vocab.get("<PAD>", 0)
    ids = [vocab.get(tok, oov) for tok in tokenize(text)]
    if not ids:
        ids = [pad]
    return ids
