"""End-to-end behaviour tests for ChainService through its public API."""

import unittest

from chain_service.faults import LatencyController
from chain_service.pipeline import PipelineConfig, build_service
from chain_service.verify import validate_batch, validate_response


RISK = "兼职刷单，日结三百，加微信详聊"
SAFE = "明天上午十点的项目例会改到三号会议室"


def make_service(fault=None, **cfg):
    config = PipelineConfig(**cfg)
    return build_service(fault=fault or LatencyController(), config=config)


class TestChainedInference(unittest.TestCase):
    def setUp(self):
        self.svc = make_service()

    def tearDown(self):
        self.svc.close()

    def test_formal_response_type_and_correctness(self):
        for text, expected_label in ((RISK, "risk"), (SAFE, "safe")):
            r = self.svc.infer(text)
            errs = validate_response(r.to_dict())
            self.assertEqual(errs, [], msg=errs)
            self.assertEqual(r.kind, "formal")
            self.assertEqual(r.result["label"], expected_label)
            prof = self.svc.registry.active
            true_score = prof.scorer.score(prof.encoder.encode_text(text))
            self.assertAlmostEqual(r.result["score"], true_score, places=5)

    def test_formal_result_cache_hit(self):
        r1 = self.svc.infer(RISK)
        r2 = self.svc.infer(RISK)
        self.assertTrue(r1.cache["stored"])
        self.assertTrue(r2.cache["result_hit"])
        self.assertEqual(r2.kind, "formal")

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            self.svc.infer("   ")


class TestVersionBindingSwitch(unittest.TestCase):
    def test_switch_isolates_stage1_cache_and_keeps_old_namespace(self):
        svc = make_service()
        self.addCleanup(svc.close)
        probe = "您的快递丢失可获赔付，请提供银行卡号和验证码"
        svc.infer(probe)  # populate v1 stage1 + result caches
        self.assertIsNotNone(svc.stage1_cache.get(probe, "text-encoder-tiny@v1"))
        self.assertIsNone(svc.stage1_cache.get(probe, "text-encoder-tiny@v2"))

        svc.registry.switch("upgraded")
        s1 = svc.encode_stage1(probe)
        self.assertFalse(s1.cache_hit)
        self.assertEqual(s1.version, "v2")
        r = svc.infer(probe)
        self.assertEqual(r.kind, "formal")
        self.assertTrue(r.profile["stage1"].endswith("@v2"))
        self.assertFalse(r.cache["result_hit"])  # profile-bound result key

        # v1 namespace survives
        self.assertIsNotNone(svc.stage1_cache.get(probe, "text-encoder-tiny@v1"))

        svc.registry.switch("stable")
        self.assertTrue(svc.encode_stage1(probe).cache_hit)
        self.assertTrue(svc.infer(probe).cache["result_hit"])


class TestFallbackPolicyAndCacheBoundary(unittest.TestCase):
    def _slow_service(self, attempts=1, timeout=0.08):
        fault = LatencyController()
        fault.set_global_slow(0.35)
        return make_service(fault=fault, stage2_timeout_s=timeout,
                            max_attempts=attempts, breaker_threshold=99,
                            breaker_cooldown_s=0.2)

    def test_allowed_call_gets_typed_fallback_with_valid_bound(self):
        svc = self._slow_service()
        self.addCleanup(svc.close)
        r = svc.infer(RISK, fallback_allowed=True)
        errs = validate_response(r.to_dict())
        self.assertEqual(errs, [], msg=errs)
        self.assertEqual(r.kind, "fallback")
        cb = r.result["certified_bound"]
        prof = svc.registry.active
        true_score = prof.scorer.score(prof.encoder.encode_text(RISK))
        self.assertTrue(cb["lower"] - 1e-6 <= true_score <= cb["upper"] + 1e-6)
        self.assertFalse(r.cache["stored"])

    def test_denied_and_strict_calls_get_typed_error(self):
        svc = self._slow_service()
        self.addCleanup(svc.close)
        r_deny = svc.infer(RISK, fallback_allowed=False)
        self.assertEqual(r_deny.kind, "error")
        self.assertEqual(r_deny.error["code"], "STAGE2_TIMEOUT")
        self.assertTrue(r_deny.error["retriable"])
        self.assertEqual(validate_response(r_deny.to_dict()), [])

        r_strict = svc.infer(RISK, strict=True)
        self.assertEqual(r_strict.kind, "error")
        self.assertEqual(r_strict.error["code"], "STAGE2_TIMEOUT")

    def test_fallback_never_cached_then_recovery_repopulates(self):
        fault = LatencyController()
        fault.set_partial_slow([RISK], delay_s=0.3)
        svc = make_service(fault=fault, stage2_timeout_s=0.08, max_attempts=1,
                           breaker_threshold=99)
        self.addCleanup(svc.close)
        r = svc.infer(RISK)
        self.assertEqual(r.kind, "fallback")
        self.assertEqual(svc.result_cache.stats()["entries"], 0)
        self.assertEqual(len(svc.result_cache.records()), 0)

        fault.set_normal()
        svc.gateway.late.drain(timeout_s=1.5)
        r_ok = svc.infer(RISK)
        self.assertEqual(r_ok.kind, "formal")
        self.assertTrue(r_ok.cache["stored"])
        r_hit = svc.infer(RISK)
        self.assertTrue(r_hit.cache["result_hit"])
        self.assertTrue(all(x["kind"] == "formal" for x in svc.result_cache.records()))


class TestBatchPartial(unittest.TestCase):
    def test_batch_mixed_outcomes_order_and_per_item_policy(self):
        slow_a = "兼职刷单，日结三百，加微信详聊"
        slow_b = "恭喜中奖，点击链接领取现金"
        fast_a = "明天项目例会改到三点会议室"
        fast_b = "代码评审通过后合并到 main"
        fault = LatencyController()
        fault.set_partial_slow([slow_a, slow_b], delay_s=0.3)
        svc = make_service(fault=fault, stage2_timeout_s=0.1, max_attempts=1,
                            batch_workers=4, breaker_threshold=99)
        self.addCleanup(svc.close)
        items = [
            slow_a,                                   # 0 fallback
            fast_a,                                   # 1 formal
            {"text": slow_b, "fallback_allowed": False},  # 2 error
            fast_b,                                   # 3 formal
        ]
        batch = svc.infer_batch(items)
        d = batch.to_dict()
        self.assertEqual(validate_batch(d, expected_n=4), [])
        self.assertEqual(batch.counts, {"formal": 2, "fallback": 1, "error": 1})
        self.assertEqual([r.kind for r in batch.results],
                         ["fallback", "formal", "error", "formal"])
        # Bound certificate verified against the real model.
        fb = batch.results[0]
        prof = svc.registry.active
        true_p = prof.scorer.score(prof.encoder.encode_text(slow_a))
        cb = fb.result["certified_bound"]
        self.assertTrue(cb["lower"] <= true_p <= cb["upper"])

    def test_batch_bad_item_becomes_per_item_error(self):
        svc = make_service()
        self.addCleanup(svc.close)
        batch = svc.infer_batch(["正常文本", "   "])
        self.assertEqual(batch.results[0].kind, "formal")
        self.assertEqual(batch.results[1].kind, "error")
        self.assertEqual(batch.results[1].error["code"], "BAD_REQUEST")


class TestCircuitBreakerIntegration(unittest.TestCase):
    def test_breaker_opens_and_fast_fails_then_recovers(self):
        fault = LatencyController()
        fault.set_global_slow(0.3)
        svc = make_service(fault=fault, stage2_timeout_s=0.06, max_attempts=2,
                           retry_backoff_s=0.01, breaker_threshold=2,
                           breaker_cooldown_s=0.2)
        self.addCleanup(svc.close)
        # Two requests * 2 attempts each => threshold trips quickly.
        svc.infer("慢段文本一：刷单返利")
        svc.infer("慢段文本二：中奖链接")
        self.assertEqual(svc.breaker.snapshot()["state"], "open")
        r = svc.infer("慢段文本三：贷款秒到")
        self.assertEqual(r.kind, "fallback")
        self.assertEqual(r.stage2["status"], "circuit_open")
        self.assertLess(r.total_ms, 80)

        import time
        time.sleep(0.3)
        fault.set_normal()
        svc.gateway.late.drain(timeout_s=1.0)
        r_ok = svc.infer("恢复探针：下午评审")
        self.assertEqual(r_ok.kind, "formal")
        self.assertEqual(svc.breaker.snapshot()["state"], "closed")


if __name__ == "__main__":
    unittest.main()
