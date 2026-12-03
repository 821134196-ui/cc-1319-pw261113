"""Fast fallback substitute for the slow stage-2 segment.

When stage 2 times out, the service returns immediately with:

* a **fast lexicon surrogate** point score / label (pure substring matching,
  no model call);
* a **certified bound** on what the real stage-2 model would have output,
  derived from the already-computed stage-1 activation ``h`` and the stage-2
  linear weights (see :func:`chain_service.models.certified_score_interval`).

The fallback object is tagged ``kind="fallback"`` by the pipeline and is never
passed to :class:`chain_service.cache.ResultCache`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from .models import LinearRiskScorer, certified_score_interval

#: Lightweight risk lexicon (substring on lower-cased text).  Weights are
#: hand-tuned heuristics for the surrogate only; the certified bound is what
#: pins the real model output.
RISK_PHRASES: Dict[str, float] = {
    "刷单": 1.6, "刷单日结": 2.2, "返利": 1.1, "中奖": 1.8, "领奖": 1.2,
    "点击链接": 1.4, "免费领取": 1.3, "验证码": 1.5, "银行卡": 0.9,
    "贷款": 1.2, "黑户": 1.6, "赌博": 2.0, "赌场": 2.0, "彩票": 1.8,
    "预测": 0.8, "稳赚": 2.0, "包中": 1.8, "代开发票": 2.2, "发票": 0.7,
    "办证": 1.8, "刻章": 1.6, "高薪招聘": 1.2, "日结": 1.0, "押金": 1.3,
    "保证金": 1.2, "解冻": 1.3, "冻结": 0.9, "账户异常": 1.6, "身份信息": 1.4,
    "套现": 1.8, "洗钱": 2.2, "转账": 0.8, "垫付": 1.2, "投资平台": 1.3,
    "内部渠道": 1.8, "内幕消息": 2.0, "涨停": 1.5, "加微信": 1.1, "加qq": 1.1,
    "福利群": 1.2, "红包": 0.8, "屏幕共享": 1.8, "海关": 1.2, "违禁品": 1.6,
    "win a free": 2.0, "click here": 1.2, "claim now": 1.5, "no credit check": 1.8,
    "instant approval": 1.2, "double your crypto": 2.2, "verify your": 1.3,
    "account suspended": 1.8, "gift card": 1.5, "guaranteed profit": 2.0,
    "casino bonus": 2.0, "betting tips": 1.8, "processing fee": 1.6,
    "customs fee": 1.6, "earn": 0.6, "passive income": 1.0,
}

#: Phrases that strongly indicate a normal/benign context (used to temper the
#: surrogate; e.g. security discussions about 刷单).
SAFE_PHRASES: Dict[str, float] = {
    "测试": 0.8, "训练": 0.8, "样本": 0.7, "模型": 0.6, "缓存": 0.8,
    "代码": 0.7, "会议": 0.8, "评审": 0.8, "论文": 0.8, "接口": 0.7,
    "修复": 0.7, "回归测试": 1.0, "规则": 0.6, "讨论": 0.7, "review": 0.8,
    "test": 0.8, "cache": 0.8, "model": 0.6, "meeting": 0.8,
    "pull request": 1.0, "documentation": 0.8,
}


def lexicon_surrogate(text: str) -> Tuple[float, List[Dict[str, Any]]]:
    """Return ``(point_score in [0,1], matched signals)``."""
    low = text.lower()
    risk_sum = 0.0
    safe_sum = 0.0
    signals: List[Dict[str, Any]] = []
    for phrase, w in RISK_PHRASES.items():
        if phrase in low:
            risk_sum += w
            signals.append({"phrase": phrase, "weight": w, "side": "risk"})
    for phrase, w in SAFE_PHRASES.items():
        if phrase in low:
            safe_sum += w
            signals.append({"phrase": phrase, "weight": w, "side": "safe"})
    # Squash the net evidence with a saturating function -> bounded [0,1].
    net = risk_sum - 0.7 * safe_sum
    score = 1.0 - math.exp(-max(net, 0.0) / 2.5) if net > 0 else 0.0
    # A mild floor keeps the surrogate from collapsing to exactly 0 when the
    # lexicon is silent; the certified interval remains the authoritative bound.
    if not signals:
        score = 0.15
    return round(min(max(score, 0.0), 1.0), 6), signals


def build_fallback(text: str, h: List[float], scorer: LinearRiskScorer,
                   reason: str, timeout_s: float) -> Dict[str, Any]:
    """Construct the typed fallback payload including the upper-bound cert."""
    z_lo, z_hi, p_lo, p_hi = certified_score_interval(h, scorer.art.w, scorer.art.b)
    point, signals = lexicon_surrogate(text)
    if point >= 0.5:
        label = "risk"
    else:
        label = "safe"
    # Certified decisions: the true model score is provably on one side.
    certified = "unknown"
    if p_hi < 0.5:
        certified = "certified_safe"
    elif p_lo > 0.5:
        certified = "certified_risk"
    return {
        "kind_detail": "fast_substitute",
        "strategy": "lexicon_surrogate_with_linear_bound",
        "label": label,
        "score": point,
        "matched_signals": signals[:8],
        "degraded_reason": reason,
        "stage2_timeout_s": timeout_s,
        "certified_bound": {
            "metric": "stage2_risk_score",
            "lower": round(p_lo, 6),
            "upper": round(p_hi, 6),
            "logit_lower": round(z_lo, 6),
            "logit_upper": round(z_hi, 6),
            "threshold": 0.5,
            "certified_decision": certified,
            "formula": (
                "p=sigmoid(b+sum w_j h_j); h_j=tanh(pre_j) in [-1,1]; "
                "|logit-(b+sum w_j h_j)| <= sum |w_j||h_j|; "
                "therefore lower=sigmoid(b-margin) <= true p <= "
                "upper=sigmoid(b+margin)"
            ),
            "bound_source": {
                "encoder_key": None,  # filled by pipeline
                "scorer_key": scorer.key,
            },
            "guarantee": (
                "The interval contains the exact output of the active stage-2 "
                "model for the cached stage-1 activation; it is not a guess."
            ),
        },
    }
