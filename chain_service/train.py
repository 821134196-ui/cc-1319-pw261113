"""Train the two chained tiny models with pure-Python SGD and export versioned
JSON weight artifacts.

Run:  ``python3 -m chain_service.train``

The training is real gradient descent over the same architecture used at
inference (:class:`chain_service.models.TinyEncoder` +
:class:`chain_service.models.LinearRiskScorer`).  v1 is trained on
``BASE_SAMPLES``; v2 on the expanded ``BASE_SAMPLES + EXTRA_SAMPLES`` with a
different seed and more epochs, so the version switch changes weights,
vocabulary and quality — while both expose the same ``hidden=12`` activation
shape required by their paired stage-2 heads.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

from .dataset import BASE_SAMPLES, EVAL_SAMPLES, EXTRA_SAMPLES
from .tokenizer import tokenize

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"

EMB_DIM = 8
HIDDEN = 12


def build_vocab(samples) -> Dict[str, int]:
    vocab = {"<PAD>": 0, "<OOV>": 1}
    for text, _ in samples:
        for tok in tokenize(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def _xavier(rng: random.Random, fan_in: int, fan_out: int) -> List[List[float]]:
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return [[rng.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60, min(60, z))))


def _forward(params: Dict, ids: List[int]) -> Tuple[List[float], List[float], float, float]:
    """Return ``(x_pooled, h, logit, p)``."""
    vocab_size = len(params["emb"])
    d = params["emb_dim"]
    pooled = [0.0] * d
    for tid in ids:
        if tid >= vocab_size:
            tid = 1
        row = params["emb"][tid]
        for k in range(d):
            pooled[k] += row[k]
    inv = 1.0 / len(ids)
    x = [v * inv for v in pooled]
    h = [0.0] * HIDDEN
    for j in range(HIDDEN):
        pre = params["b_h"][j]
        wrow = params["W"][j]
        for k in range(d):
            pre += wrow[k] * x[k]
        h[j] = math.tanh(pre)
    z = params["b"]
    for j in range(HIDDEN):
        z += params["w"][j] * h[j]
    return x, h, z, _sigmoid(z)


def train_model(samples: List[Tuple[str, int]], *, seed: int, epochs: int,
                lr: float = 0.12, l2: float = 1e-5,
                eval_samples=EVAL_SAMPLES, verbose: bool = False
                ) -> Tuple[Dict, Dict, Dict]:
    rng = random.Random(seed)
    vocab = build_vocab(samples)
    v_size = len(vocab)
    params = {
        "emb_dim": EMB_DIM,
        "emb": [[rng.uniform(-0.15, 0.15) for _ in range(EMB_DIM)]
                for _ in range(v_size)],
        "W": _xavier(rng, EMB_DIM, HIDDEN),
        "b_h": [0.0] * HIDDEN,
        "w": [rng.uniform(-0.2, 0.2) for _ in range(HIDDEN)],
        "b": 0.0,
    }
    # Precompute token ids.
    data = []
    for text, y in samples:
        ids = [vocab.get(t, 1) for t in tokenize(text)] or [0]
        data.append((ids, y, text))

    n = len(data)
    for epoch in range(epochs):
        rng.shuffle(data)
        epoch_loss = 0.0
        cur_lr = lr / (1.0 + 0.004 * epoch)
        for ids, y, _text in data:
            x, h, z, p = _forward(params, ids)
            epoch_loss += -(y * math.log(p + 1e-12) + (1 - y) * math.log(1 - p + 1e-12))
            dz = p - y
            # --- stage 2 gradients ---
            g_w = [dz * h[j] + l2 * params["w"][j] for j in range(HIDDEN)]
            g_b = dz
            g_h = [dz * params["w"][j] for j in range(HIDDEN)]
            g_pre = [g_h[j] * (1.0 - h[j] * h[j]) for j in range(HIDDEN)]
            g_bh = list(g_pre)
            g_W = [[g_pre[j] * x[k] + l2 * params["W"][j][k]
                    for k in range(EMB_DIM)] for j in range(HIDDEN)]
            g_x = [0.0] * EMB_DIM
            for k in range(EMB_DIM):
                s = 0.0
                for j in range(HIDDEN):
                    s += g_pre[j] * params["W"][j][k]
                g_x[k] = s
            # --- pooling -> embedding gradients (mean over tokens) ---
            g_emb_acc: Dict[int, List[float]] = {}
            inv_t = 1.0 / len(ids)
            for tid in ids:
                if tid >= v_size:
                    tid = 1
                grow = g_emb_acc.get(tid)
                if grow is None:
                    grow = [0.0] * EMB_DIM
                    g_emb_acc[tid] = grow
                for k in range(EMB_DIM):
                    grow[k] += g_x[k] * inv_t
            # --- SGD updates ---
            for j in range(HIDDEN):
                params["w"][j] -= cur_lr * g_w[j]
                params["b_h"][j] -= cur_lr * g_bh[j]
                Wrow = params["W"][j]
                gWrow = g_W[j]
                for k in range(EMB_DIM):
                    Wrow[k] -= cur_lr * gWrow[k]
            params["b"] -= cur_lr * g_b
            for tid, grow in g_emb_acc.items():
                row = params["emb"][tid]
                for k in range(EMB_DIM):
                    row[k] -= cur_lr * grow[k]
        if verbose and (epoch % 25 == 0 or epoch == epochs - 1):
            print(f"  seed={seed} epoch={epoch:4d} lr={cur_lr:.4f} "
                  f"loss={epoch_loss / n:.4f}")

    train_acc = _accuracy(params, [(ids, y) for ids, y, _text in data])
    eval_data = [( [vocab.get(t, 1) for t in tokenize(text)] or [0], y)
                 for text, y in eval_samples]
    eval_acc = _accuracy(params, eval_data)
    metrics = {"samples": n, "epochs": epochs, "seed": seed,
               "train_accuracy": round(train_acc, 4),
               "eval_accuracy": round(eval_acc, 4),
               "vocab_size": v_size}

    encoder_art = {
        "model_id": "text-encoder-tiny",
        "version": None,  # filled by caller
        "kind": "tiny-meanpool-tanh-encoder",
        "vocab": vocab,
        "emb_dim": EMB_DIM,
        "hidden": HIDDEN,
        "embeddings": params["emb"],
        "W": params["W"],
        "b_h": params["b_h"],
        "metrics": metrics,
    }
    scorer_art = {
        "model_id": "risk-scorer-tiny",
        "version": None,
        "hidden": HIDDEN,
        "w": params["w"],
        "b": params["b"],
        "consumes_encoder": "text-encoder-tiny@<version>",
        "metrics": metrics,
    }
    return encoder_art, scorer_art, metrics


def _accuracy(params, data) -> float:
    correct = 0
    for ids, y in data:
        _x, h, _z, p = _forward(params, ids)
        pred = 1 if p >= 0.5 else 0
        correct += int(pred == y)
    return correct / len(data)


def train_all(out_dir: str | Path = ARTIFACT_DIR, *, verbose: bool = True) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print("[train] v1 on BASE_SAMPLES ...")
    enc1, sc1, m1 = train_model(BASE_SAMPLES, seed=7, epochs=260, verbose=verbose)
    enc1["version"] = "v1"
    sc1["version"] = "v1"
    sc1["consumes_encoder"] = "text-encoder-tiny@v1"
    (out / "encoder_v1.json").write_text(json.dumps(enc1, ensure_ascii=False), encoding="utf-8")
    (out / "scorer_v1.json").write_text(json.dumps(sc1, ensure_ascii=False), encoding="utf-8")
    print(f"[train] v1 metrics: {m1}")

    print("[train] v2 on BASE+EXTRA ...")
    enc2, sc2, m2 = train_model(BASE_SAMPLES + EXTRA_SAMPLES, seed=21, epochs=360,
                                lr=0.12, verbose=verbose)
    enc2["version"] = "v2"
    sc2["version"] = "v2"
    sc2["consumes_encoder"] = "text-encoder-tiny@v2"
    (out / "encoder_v2.json").write_text(json.dumps(enc2, ensure_ascii=False), encoding="utf-8")
    (out / "scorer_v2.json").write_text(json.dumps(sc2, ensure_ascii=False), encoding="utf-8")
    print(f"[train] v2 metrics: {m2}")

    manifest = {
        "schema": "chain-models/v1",
        "active": "stable",
        "profiles": {
            "stable": {"label": "v1 base-trained pair",
                       "encoder": "encoder_v1.json", "scorer": "scorer_v1.json"},
            "upgraded": {"label": "v2 expanded-trained pair",
                         "encoder": "encoder_v2.json", "scorer": "scorer_v2.json"},
        },
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_seconds": round(time.time() - started, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[train] artifacts written to {out} in {manifest['train_seconds']}s")


if __name__ == "__main__":
    train_all()
