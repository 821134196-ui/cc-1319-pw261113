"""Caches with explicit version binding and strict entry typing.

* :class:`VersionedStage1Cache` caches stage-1 activations.  The lookup key is
  ``sha256(model_id + version + canonical_text)``; entries are additionally
  namespaced by ``model_id@version`` and every stored record carries its source
  version.  A v1 entry can never be served to a v2 encoder (and vice versa).

* :class:`ResultCache` caches *formal* chained results only.  Its ``put`` rejects
  any record whose ``kind != "formal"`` at the cache boundary, so a timeout
  fallback can never poison the formal result cache even if a caller bug tries.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .tokenizer import canonical_text


def input_fingerprint(text: str) -> str:
    return hashlib.sha256(canonical_text(text).encode("utf-8")).hexdigest()[:32]


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    puts: int = 0
    evictions: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "puts": self.puts,
                "evictions": self.evictions, "size": 0}


class _TTLCache:
    """Thread-safe LRU + TTL cache of arbitrary values."""

    def __init__(self, max_entries: int = 4096, ttl_s: float = 3600.0,
                 clock=time.monotonic):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.RLock()
        self._data: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self.stats = CacheStats()

    def _expired(self, ts: float) -> bool:
        return self.ttl_s > 0 and (self._clock() - ts) > self.ttl_s

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.stats.misses += 1
                return None
            ts, value = item
            if self._expired(ts):
                self._data.pop(key, None)
                self.stats.misses += 1
                return None
            self._data.move_to_end(key)
            self.stats.hits += 1
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            self.stats.puts += 1
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self.stats.evictions += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class VersionedStage1Cache:
    """Intermediate-result cache bound to the source encoder model version."""

    def __init__(self, max_entries: int = 4096, ttl_s: float = 3600.0):
        self._cache = _TTLCache(max_entries=max_entries, ttl_s=ttl_s)
        self._ns_stats: Dict[str, CacheStats] = {}
        self._lock = threading.RLock()

    @staticmethod
    def make_key(encoder_key: str, text: str) -> str:
        return f"{encoder_key}\x1f{input_fingerprint(text)}"

    def _ns(self, encoder_key: str) -> CacheStats:
        with self._lock:
            st = self._ns_stats.get(encoder_key)
            if st is None:
                st = CacheStats()
                self._ns_stats[encoder_key] = st
            return st

    def get(self, text: str, encoder_key: str) -> Optional[Dict[str, Any]]:
        key = self.make_key(encoder_key, text)
        rec = self._cache.get(key)
        ns = self._ns(encoder_key)
        if rec is None:
            ns.misses += 1
            return None
        ns.hits += 1
        # Defense in depth: the record must attest its own source version.
        if rec.get("encoder_key") != encoder_key:
            ns.misses += 1
            return None
        return rec

    def put(self, text: str, encoder_key: str, encoder_version: str,
            encoder_model_id: str, h: list) -> Dict[str, Any]:
        rec = {
            "h": list(h),
            "encoder_key": encoder_key,
            "encoder_model_id": encoder_model_id,
            "encoder_version": encoder_version,
            "fingerprint": input_fingerprint(text),
            "cached_at": time.time(),
        }
        self._cache.put(self.make_key(encoder_key, text), rec)
        self._ns(encoder_key).puts += 1
        return rec

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            namespaces = {
                ns: {"hits": s.hits, "misses": s.misses, "puts": s.puts}
                for ns, s in self._ns_stats.items()
            }
        return {
            "entries": len(self._cache),
            "hits": self._cache.stats.hits,
            "misses": self._cache.stats.misses,
            "evictions": self._cache.stats.evictions,
            "namespaces": namespaces,
        }

    def namespace_entries(self, encoder_key: str) -> int:
        prefix = encoder_key + "\x1f"
        with self._cache._lock:
            return sum(1 for k in self._cache._data if k.startswith(prefix))

    def clear(self) -> None:
        self._cache.clear()
        with self._lock:
            self._ns_stats.clear()


class ResultCache:
    """Formal chained-result cache.  Fallback records are rejected."""

    def __init__(self, max_entries: int = 4096, ttl_s: float = 3600.0):
        self._cache = _TTLCache(max_entries=max_entries, ttl_s=ttl_s)

    @staticmethod
    def make_key(profile_key: str, text: str) -> str:
        return f"result\x1f{profile_key}\x1f{input_fingerprint(text)}"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        rec = self._cache.get(key)
        if rec is not None and rec.get("kind") != "formal":
            # Never serve a non-formal record from the formal cache.
            return None
        return rec

    def put(self, key: str, record: Dict[str, Any]) -> None:
        if record.get("kind") != "formal":
            raise ValueError(
                "ResultCache only accepts kind='formal'; fallback/error "
                "results must never enter the formal result cache "
                f"(got kind={record.get('kind')!r})"
            )
        self._cache.put(key, record)

    def stats(self) -> Dict[str, int]:
        s = self._cache.stats
        return {"entries": len(self._cache), "hits": s.hits,
                "misses": s.misses, "puts": s.puts,
                "evictions": s.evictions}

    def records(self) -> List[Dict[str, Any]]:
        """Snapshot of stored records (debug / integrity checks)."""
        with self._cache._lock:
            return [dict(v) for _ts, v in self._cache._data.values()]

    def clear(self) -> None:
        self._cache.clear()
