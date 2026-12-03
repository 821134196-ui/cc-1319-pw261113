"""Tests for version-bound stage-1 cache and the formal result cache boundary."""

import time
import unittest

from chain_service.cache import ResultCache, VersionedStage1Cache, input_fingerprint


class TestVersionedStage1Cache(unittest.TestCase):
    def test_key_includes_encoder_version(self):
        c = VersionedStage1Cache()
        k1 = c.make_key("text-encoder-tiny@v1", "你好")
        k2 = c.make_key("text-encoder-tiny@v2", "你好")
        self.assertNotEqual(k1, k2)
        self.assertIn("v1", k1)
        self.assertEqual(input_fingerprint("  你好 \n"), input_fingerprint("你好"))

    def test_put_get_namespace_isolation(self):
        c = VersionedStage1Cache()
        c.put("文本A", "enc@v1", "v1", "enc", [0.1] * 3)
        self.assertIsNotNone(c.get("文本A", "enc@v1"))
        self.assertIsNone(c.get("文本A", "enc@v2"))
        rec = c.get("文本A", "enc@v1")
        self.assertEqual(rec["encoder_version"], "v1")
        self.assertEqual(rec["encoder_key"], "enc@v1")

    def test_namespace_stats_and_entries(self):
        c = VersionedStage1Cache()
        c.put("a", "enc@v1", "v1", "enc", [1.0])
        c.put("b", "enc@v1", "v1", "enc", [2.0])
        c.put("a", "enc@v2", "v2", "enc", [3.0])
        self.assertEqual(c.namespace_entries("enc@v1"), 2)
        self.assertEqual(c.namespace_entries("enc@v2"), 1)
        stats = c.stats()
        self.assertIn("enc@v1", stats["namespaces"])
        self.assertEqual(stats["entries"], 3)

    def test_lru_eviction(self):
        c = VersionedStage1Cache(max_entries=2, ttl_s=3600)
        c.put("a", "e@v1", "v1", "e", [1])
        c.put("b", "e@v1", "v1", "e", [2])
        c.get("a", "e@v1")  # touch a -> b is LRU
        c.put("c", "e@v1", "v1", "e", [3])
        self.assertIsNone(c.get("b", "e@v1"))
        self.assertIsNotNone(c.get("a", "e@v1"))
        self.assertIsNotNone(c.get("c", "e@v1"))

    def test_ttl_expiry(self):
        c = VersionedStage1Cache(max_entries=10, ttl_s=0.05)
        c.put("a", "e@v1", "v1", "e", [1])
        time.sleep(0.08)
        self.assertIsNone(c.get("a", "e@v1"))


class TestResultCacheBoundary(unittest.TestCase):
    def test_formal_record_roundtrip(self):
        rc = ResultCache()
        key = ResultCache.make_key("prof", "text")
        rc.put(key, {"kind": "formal", "result": {"label": "safe", "score": 0.1}})
        rec = rc.get(key)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["kind"], "formal")
        self.assertEqual(rc.stats()["puts"], 1)

    def test_fallback_record_rejected_at_boundary(self):
        rc = ResultCache()
        with self.assertRaises(ValueError):
            rc.put("k", {"kind": "fallback", "result": {}})
        with self.assertRaises(ValueError):
            rc.put("k2", {"kind": "error", "error": {}})
        self.assertEqual(rc.stats()["entries"], 0)

    def test_get_never_serves_non_formal(self):
        rc = ResultCache()
        # Bypass put guard to simulate a corrupt/foreign entry.
        rc._cache.put("k", {"kind": "fallback"})
        self.assertIsNone(rc.get("k"))


if __name__ == "__main__":
    unittest.main()
