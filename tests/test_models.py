"""Tests for the real tiny models and the certified bound math."""

import math
import unittest

from chain_service.dataset import EVAL_SAMPLES, BASE_SAMPLES, EXTRA_SAMPLES
from chain_service.models import (
    EncoderArtifact,
    LinearRiskScorer,
    ScorerArtifact,
    TinyEncoder,
    certified_score_interval,
    sigmoid,
)
from chain_service.registry import ModelRegistry
from chain_service.tokenizer import tokenize, token_ids


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = ModelRegistry()

    def test_artifacts_load_and_versions_present(self):
        self.assertEqual(self.registry.profile_names(), ["stable", "upgraded"])
        for name in ("stable", "upgraded"):
            p = self.registry.get(name)
            self.assertIn(p.encoder.version, ("v1", "v2"))
            self.assertEqual(p.encoder.art.hidden, p.scorer.art.hidden)
            self.assertEqual(len(p.scorer.art.w), p.encoder.art.hidden)
            self.assertGreater(p.encoder.param_count(), 1000)

    def test_tokenizer_deterministic_and_unknown_to_oov(self):
        self.assertEqual(tokenize("Hello, 世界!"), ["hello", "世", "界"])
        vocab = {"<PAD>": 0, "<OOV>": 1, "hello": 2}
        ids = token_ids("hello unknown", vocab)
        self.assertEqual(ids, [2, 1])

    def test_sigmoid_bounds(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertGreater(sigmoid(10), 0.9999)
        self.assertLess(sigmoid(-10), 0.0001)

    def test_forward_is_deterministic_and_bounded(self):
        p = self.registry.active
        h1 = p.encoder.encode_text("刷单兼职日结")
        h2 = p.encoder.encode_text("刷单兼职日结")
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), p.encoder.art.hidden)
        self.assertTrue(all(-1.0 <= x <= 1.0 for x in h1))
        label, score = p.scorer.predict(h1)
        self.assertIn(label, ("risk", "safe"))
        self.assertTrue(0.0 <= score <= 1.0)

    def test_certified_interval_contains_real_score_for_every_sample(self):
        # Property check across both model versions and all labelled texts.
        for name in ("stable", "upgraded"):
            prof = self.registry.get(name)
            for text, _y in BASE_SAMPLES + EXTRA_SAMPLES + EVAL_SAMPLES:
                h = prof.encoder.encode_text(text)
                true_p = prof.scorer.score(h)
                _zl, _zh, lo, hi = certified_score_interval(
                    h, prof.scorer.art.w, prof.scorer.art.b)
                self.assertLessEqual(lo - 1e-12, true_p)
                self.assertLessEqual(true_p, hi + 1e-12)
                self.assertLessEqual(lo, hi)

    def test_trained_models_beat_majority_on_eval(self):
        for name, min_acc in (("stable", 0.8), ("upgraded", 0.95)):
            prof = self.registry.get(name)
            correct = 0
            for text, y in EVAL_SAMPLES:
                pred = 1 if prof.scorer.score(prof.encoder.encode_text(text)) >= 0.5 else 0
                correct += pred == y
            acc = correct / len(EVAL_SAMPLES)
            self.assertGreaterEqual(acc, min_acc, f"{name} eval acc={acc}")


if __name__ == "__main__":
    unittest.main()
