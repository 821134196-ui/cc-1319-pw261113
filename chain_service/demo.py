"""端到端演示：两个真实小模型串联服务的六大能力验证。

运行（零第三方依赖）::

    cd /workspace && python3 -m chain_service.demo

演示场景：
  0. 加载并评估两个版本的真实小模型（v1 / v2 训练精度）；
  1. 串联推理 + 一级中间结果缓存 / 正式结果缓存命中；
  2. 运行时版本更换：缓存按 ``model@version`` 隔离、切回旧版本仍命中；
  3. 替代策略定义：允许替代 / 拒绝替代（严格调用返回类型化错误）；
  4. 批内部分超时：5 正式 + 2 替代（带上界）+ 1 拒绝替代错误，
     并用超时后才完成的真实二段输出核对区间正确性；
  5. 慢段恢复 + 熔断打开/半开/闭合；
  6. 防挤出：双车道网关确定性对照（治理 vs 朴素单池）+ 重试风暴端到端 SLA；
  7. 汇总所有返回类型核对结果，任一失败则退出码非 0。
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from .cache import ResultCache
from .dataset import EVAL_SAMPLES
from .faults import LatencyController
from .governance import (
    CircuitBreaker,
    Stage2Gateway,
    LANE_NORMAL,
    LANE_RETRY,
)
from .pipeline import PipelineConfig, build_service
from .verify import bound_contains_true_score, validate_batch, validate_response


class Reporter:
    def __init__(self) -> None:
        self.checks: List[Tuple[str, bool, str]] = []

    def section(self, title: str) -> None:
        print("\n" + "=" * 92)
        print(title)
        print("=" * 92)

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append((name, bool(ok), detail))
        tag = "PASS" if ok else "FAIL"
        line = f"  [{tag}] {name}"
        if detail:
            line += f"  | {detail}"
        print(line, flush=True)
        return bool(ok)

    def summary(self) -> int:
        passed = sum(1 for _, ok, _ in self.checks if ok)
        total = len(self.checks)
        print("\n" + "#" * 92)
        print(f"核对汇总：{passed}/{total} 项通过")
        if passed == total:
            print("ALL DEMO CHECKS PASSED ✅ （返回类型与不变量全部核对通过）")
            return 0
        print("存在失败项 ❌")
        for name, ok, detail in self.checks:
            if not ok:
                print(f"  FAILED: {name} | {detail}")
        return 1


def direct_chain(registry, text: str) -> Tuple[List[float], str, float]:
    prof = registry.active
    h = prof.encoder.encode_text(text)
    label, score = prof.scorer.predict(h)
    return h, label, score


def eval_profile(registry, profile_name: str, samples=EVAL_SAMPLES):
    prof = registry.get(profile_name)
    correct = 0
    rows = []
    for text, y in samples:
        h = prof.encoder.encode_text(text)
        p = prof.scorer.score(h)
        pred = 1 if p >= 0.5 else 0
        correct += int(pred == y)
        rows.append((text, y, pred, p))
    return correct / len(samples), rows


# ---------------------------------------------------------------------------
def scenario_models_and_cache(rep: Reporter) -> Tuple[Any, str]:
    rep.section("场景 0/1：真实小模型加载、版本质量与两级缓存")
    svc = build_service()
    reg = svc.registry
    for name in reg.profile_names():
        prof = reg.get(name)
        acc, _ = eval_profile(reg, name)
        m1 = prof.encoder.art.metrics
        print(f"  Profile {name:9s} encoder={prof.encoder.key} "
              f"params={prof.encoder.param_count()}  scorer={prof.scorer.key} "
              f"params={prof.scorer.param_count()}")
        print(f"    训练样本={m1['samples']} epochs={m1['epochs']} seed={m1['seed']} "
              f"训练精度={m1['train_accuracy']:.3f} 留出精度={m1['eval_accuracy']:.3f} "
              f"当前留出复核={acc:.3f}")

    text_risk = "兼职刷单，日结三百，手机操作即可，加微信详聊"
    text_safe = "明天上午十点的项目例会改到三号会议室，请准时参加"

    s1a = svc.encode_stage1(text_risk)
    s1b = svc.encode_stage1(text_risk)
    rep.check("一级缓存：首次未命中、第二次命中且绑定 v1",
              s1a.cache_hit is False and s1b.cache_hit is True
              and s1b.version == "v1",
              f"first_hit={s1a.cache_hit} second_hit={s1b.cache_hit}")

    r1 = svc.infer(text_risk)
    errs = validate_response(r1.to_dict())
    _, dlabel, dscore = direct_chain(reg, text_risk)
    rep.check("串联正式结果类型正确且与直接模型计算一致",
              r1.kind == "formal" and not errs
              and r1.result["label"] == dlabel
              and abs(r1.result["score"] - dscore) < 1e-5,
              f"kind={r1.kind} label={r1.result['label']} score={r1.result['score']:.6f} "
              f"direct={dscore:.6f} schema_errors={errs}")

    r2 = svc.infer(text_risk)
    rep.check("相同请求第二次命中正式结果缓存",
              r2.kind == "formal" and r2.cache["result_hit"] is True,
              f"result_hit={r2.cache['result_hit']}")

    rs = svc.infer(text_safe)
    rep.check("安全文本端到端判定为 safe", rs.kind == "formal" and rs.result["label"] == "safe",
              f"score={rs.result['score']:.6f}")
    print("  缓存统计：", svc.stage1_cache.stats()["namespaces"],
          "| result:", svc.result_cache.stats())
    return svc, text_risk


def scenario_version_switch(rep: Reporter, svc: Any, text_risk: str) -> None:
    rep.section("场景 2：模型版本更换 —— 缓存绑定来源版本，旧命名空间保留")
    reg = svc.registry
    probe = "We have an exclusive grant for you, pay the processing fee first"
    # 先在 v1 下产生缓存与正式结果
    svc.infer(probe)
    v1_rec = svc.stage1_cache.get(probe, "text-encoder-tiny@v1")
    v2_rec_before = svc.stage1_cache.get(probe, "text-encoder-tiny@v2")
    rep.check("切换前：v1 一级缓存有记录、v2 命名空间无记录",
              v1_rec is not None and v2_rec_before is None)

    acc1, rows1 = eval_profile(reg, "stable")
    acc2, rows2 = eval_profile(reg, "upgraded")
    diff_text = None
    for (t, y, p1, s1), (_t2, _y2, p2, s2) in zip(rows1, rows2):
        if p1 != y and p2 == y:
            diff_text = t
            break
    print(f"  留出集 v1 精度={acc1:.3f} / v2 精度={acc2:.3f}；"
          f"v2 修正的样例：{diff_text or '（无）'}")

    print("  -> 管理接口切换 active profile: stable(v1) => upgraded(v2)")
    prof2 = reg.switch("upgraded")
    rep.check("注册表切换到 upgraded", reg.active_name == "upgraded"
              and prof2.encoder.version == "v2")

    s1_v2 = svc.encode_stage1(probe)
    r_v2 = svc.infer(probe)
    v2_rec = svc.stage1_cache.get(probe, "text-encoder-tiny@v2")
    rep.check("v2 下同一输入一级缓存未命中并按 v2 重新编码",
              s1_v2.cache_hit is False and s1_v2.version == "v2"
              and v2_rec is not None and v2_rec["encoder_version"] == "v2"
              and r_v2.profile["stage1"].endswith("@v2")
              and r_v2.cache["result_hit"] is False,
              f"v2 score={r_v2.result['score']:.6f} label={r_v2.result['label']}")

    # v1 记录仍在
    v1_rec_still = svc.stage1_cache.get(probe, "text-encoder-tiny@v1")
    rep.check("v1 缓存命名空间在切换后仍保留（版本隔离而非清空）",
              v1_rec_still is not None and v1_rec_still["encoder_version"] == "v1")

    print("  -> 切回 stable(v1)")
    reg.switch("stable")
    s1_back = svc.encode_stage1(probe)
    r_back = svc.infer(probe)
    rep.check("切回 v1 后一级缓存与正式结果缓存均命中",
              s1_back.cache_hit is True and r_back.cache["result_hit"] is True,
              f"stage1_hit={s1_back.cache_hit} result_hit={r_back.cache['result_hit']} "
              f"score={r_back.result['score']:.6f}")
    print("  版本命名空间缓存条目数：",
          {ns: svc.stage1_cache.namespace_entries(ns)
           for ns in ("text-encoder-tiny@v1", "text-encoder-tiny@v2")})


def scenario_policy(rep: Reporter) -> None:
    rep.section("场景 3：哪些调用接受替代 —— 策略显式定义，严格调用只返回类型化错误")
    print("  策略规则：", )
    for rule in __import__("chain_service.policy", fromlist=["DEFAULT_POLICY"]).DEFAULT_POLICY.describe()["rules"]:
        print("    -", rule)

    fault = LatencyController()
    fault.set_global_slow(0.5)
    pol_svc = build_service(
        fault=fault,
        config=PipelineConfig(stage2_timeout_s=0.12, max_attempts=1,
                              breaker_threshold=99),
    )
    text = "您的银行卡账户异常，请立即点击链接验证身份和密码"

    r_allow = pol_svc.infer(text, fallback_allowed=True)
    errs = validate_response(r_allow.to_dict())
    rep.check("显式允许替代的调用：超时返回 kind=fallback 且类型校验通过",
              r_allow.kind == "fallback" and not errs,
              f"reason={r_allow.result['degraded_reason']} "
              f"fb_label={r_allow.result['label']} fb_score={r_allow.result['score']:.3f} "
              f"bound=[{r_allow.result['certified_bound']['lower']:.4f},"
              f"{r_allow.result['certified_bound']['upper']:.4f}] errors={errs}")

    r_deny = pol_svc.infer(text, fallback_allowed=False)
    errs = validate_response(r_deny.to_dict())
    rep.check("显式拒绝替代的调用：返回 kind=error / STAGE2_TIMEOUT / retriable",
              r_deny.kind == "error" and not errs
              and r_deny.error["code"] == "STAGE2_TIMEOUT"
              and r_deny.error["retriable"] is True,
              f"code={r_deny.error and r_deny.error['code']}")

    r_strict = pol_svc.infer(text, strict=True)
    rep.check("严格面 strict=True：即使策略默认允许也不产出替代",
              r_strict.kind == "error" and r_strict.error["code"] == "STAGE2_TIMEOUT")

    rep.check("替代结果未进入正式结果缓存（缓存条目数=0）",
              pol_svc.result_cache.stats()["entries"] == 0
              and all(x["kind"] == "formal" for x in pol_svc.result_cache.records()))

    rc = ResultCache()
    rejected = False
    try:
        rc.put("k", {"kind": "fallback", "result": {}})
    except ValueError:
        rejected = True
    rep.check("ResultCache.put 在缓存边界硬拒绝 kind=fallback 记录", rejected)

    pol_svc.gateway.late.drain(timeout_s=1.5)
    pol_svc.close()


def scenario_batch_partial(rep: Reporter) -> None:
    rep.section("场景 4：批内部分超时 —— 5 正式 / 2 带界替代 / 1 拒绝替代错误，按类型核对")
    slow1 = "兼职刷单，日结三百，手机操作即可，加微信详聊"
    slow2 = "恭喜您中奖了，一等奖现金八万元，点击链接领取"
    slow3 = "Win a free iPhone, click here to claim now"
    fast = [
        "明天上午十点的项目例会改到三号会议室，请准时参加",
        "这个 bug 是因为空指针没有判断，加个保护就好",
        "周末打算在家做番茄牛腩，需要买两个番茄和牛肉",
        "The pull request is ready for review, please check the tests",
        "高铁票买好了，周六早上八点二十的车，到上海",
    ]
    items: List[Dict[str, Any]] = [
        {"text": slow1},                       # 0 slow, allow (default)
        {"text": fast[0]},                     # 1 fast
        {"text": slow2},                       # 2 slow, allow
        {"text": fast[1]},                     # 3 fast
        {"text": slow3, "fallback_allowed": False},  # 4 slow but deny -> error
        {"text": fast[2]},                     # 5 fast
        {"text": fast[3]},                     # 6 fast
        {"text": fast[4]},                     # 7 fast
    ]
    fault = LatencyController()
    fault.set_partial_slow([slow1, slow2, slow3], delay_s=0.55)
    bsvc = build_service(
        fault=fault,
        config=PipelineConfig(stage2_timeout_s=0.18, max_attempts=1,
                             batch_workers=8, breaker_threshold=99),
    )
    t0 = time.perf_counter()
    batch = bsvc.infer_batch(items)
    wall = (time.perf_counter() - t0) * 1000
    bd = batch.to_dict()
    errs = validate_batch(bd, expected_n=8)
    rep.check("批量响应结构/顺序/计数通过返回类型核对",
              not errs and batch.counts == {"formal": 5, "fallback": 2, "error": 1},
              f"counts={batch.counts} wall={wall:.0f}ms errors={errs[:3]}")

    kinds = [r.kind for r in batch.results]
    rep.check("仅被注入慢延迟的条目超时；慢条目 4 按逐项策略返回 error",
              kinds == ["fallback", "formal", "fallback", "formal", "error",
                        "formal", "formal", "formal"],
              f"kinds={kinds}")
    rep.check("批内顺序与请求下标对齐（request_id=batch-00..07）",
              [r.request_id for r in batch.results] == [f"{batch.batch_id}-{i:02d}"
                                                        for i in range(8)])

    # ---- 权威核对：等超时的真实二段调用晚到，并用直接模型计算复核 ----
    late = bsvc.gateway.late.drain(timeout_s=2.5)
    late_score: Dict[str, float] = {}
    for meta, value, exc in late:
        if exc is None and isinstance(value, tuple):
            late_score[meta["text"]] = float(value[1])
    print(f"  超时后晚到的真实二段调用：{len(late)} 个，拿到真实分数 {len(late_score)} 个")

    print("\n  逐条正确性对账（返回类型 / 标签 / 证书区间 vs 真实模型分）：")
    print("  " + "-" * 88)
    all_bound_ok = True
    all_formal_ok = True
    for i, r in enumerate(batch.results):
        text = items[i]["text"]
        _h, true_label, true_score = direct_chain(bsvc.registry, text)
        late_s = late_score.get(text)
        reconcile_score = late_s if late_s is not None else true_score
        if r.kind == "formal":
            ok = (r.result["label"] == true_label
                  and abs(r.result["score"] - true_score) < 1e-5)
            all_formal_ok &= ok
            print(f"  [{i}] formal   {r.result['label']:4s} score={r.result['score']:.4f} "
                  f"true={true_score:.4f}  {'OK' if ok else 'MISMATCH'}  {text[:22]}")
        elif r.kind == "fallback":
            cb = r.result["certified_bound"]
            holds_direct = bound_contains_true_score(cb, true_score)
            holds_late = (late_s is None) or bound_contains_true_score(cb, late_s)
            ok = holds_direct and holds_late
            all_bound_ok &= ok
            print(f"  [{i}] fallback {r.result['label']:4s} pt={r.result['score']:.3f} "
                  f"bound=[{cb['lower']:.4f},{cb['upper']:.4f}] "
                  f"true={reconcile_score:.4f}  区间{'包含' if ok else '违反!'}  {text[:20]}")
        else:
            print(f"  [{i}] error    code={r.error['code']:16s} "
                  f"true_score={true_score:.4f} (策略拒绝替代)  {text[:20]}")
    print("  " + "-" * 88)
    rep.check("5 条 formal 的标签/分数与直接模型前向完全一致", all_formal_ok)
    rep.check("2 条 fallback 的上界证书均包含真实二段输出（含晚到结果）", all_bound_ok)

    # ---- 缓存完整性 + 恢复后正式缓存重建 ----
    records = bsvc.result_cache.records()
    rep.check("批量结束后正式结果缓存仅含 5 条 formal（无 fallback/error）",
              len(records) == 5 and all(x["kind"] == "formal" for x in records),
              f"entries={bsvc.result_cache.stats()['entries']} puts={bsvc.result_cache.stats()['puts']}")

    r_again = bsvc.infer(slow1)
    rep.check("故障仍在时重复慢文本仍走替代且不命中正式缓存",
              r_again.kind == "fallback" and r_again.cache["result_hit"] is False)

    fault.set_normal()
    bsvc.gateway.late.drain(timeout_s=1.5)
    time.sleep(0.3)
    r_rec = bsvc.infer(slow1)
    r_hit = bsvc.infer(slow1)
    rep.check("慢段恢复后同一文本返回 formal、写入并再次命中正式缓存",
              r_rec.kind == "formal" and r_rec.cache["stored"] is True
              and r_hit.cache["result_hit"] is True,
              f"recovered={r_rec.kind}/{r_rec.result['label']} score={r_rec.result['score']:.4f} "
              f"second_hit={r_hit.cache['result_hit']}")
    bsvc.close()


def scenario_recovery_circuit(rep: Reporter) -> None:
    rep.section("场景 5：慢段恢复 —— 熔断打开快速降级，半开探针成功后自动闭合")
    fault = LatencyController()
    fault.set_global_slow(0.5)
    rsvc = build_service(
        fault=fault,
        config=PipelineConfig(stage2_timeout_s=0.12, max_attempts=2,
                              retry_backoff_s=0.02, breaker_threshold=3,
                              breaker_cooldown_s=0.4, retry_budget_capacity=8),
    )
    texts = ["慢段恢复演示一：刷单返利任务", "慢段恢复演示二：中奖点击链接",
             "慢段恢复演示三：无抵押贷款秒到"]
    sequence: List[str] = []
    for t in texts:
        r = rsvc.infer(t)
        sequence.append(r.kind)
        print(f"  slow phase: kind={r.kind:8s} stage2={r.stage2['status']:13s} "
              f"attempts={r.stage2['attempts']} total={r.total_ms:7.1f}ms "
              f"breaker={rsvc.breaker.snapshot()['state']}")
    rd = rsvc.infer(texts[0], fallback_allowed=False)
    print(f"  denied call: kind={rd.kind} code={rd.error['code']} "
          f"total={rd.total_ms:.1f}ms breaker={rsvc.breaker.snapshot()['state']}")
    snap = rsvc.breaker.snapshot()
    rep.check("连续超时后熔断打开，拒绝替代的调用收到 CIRCUIT_OPEN 类型错误",
              snap["state"] == "open" and rd.kind == "error"
              and rd.error["code"] == "CIRCUIT_OPEN",
              f"breaker={snap}")
    rep.check("熔断打开期间调用快速失败（<100ms，不堆积等待慢段）", rd.total_ms < 100,
              f"total_ms={rd.total_ms:.1f}")

    print("  等待冷却 0.5s，随后慢段恢复（fault -> normal）...")
    time.sleep(0.5)
    fault.set_normal()
    rsvc.gateway.late.drain(timeout_s=1.0)
    time.sleep(0.2)
    t_probe = "慢段恢复后的正式探针：下午三点模型评审"
    r_probe = rsvc.infer(t_probe)
    bs = rsvc.breaker.snapshot()
    rep.check("半开探针在恢复后的慢段上成功，熔断闭合且返回 formal",
              r_probe.kind == "formal" and bs["state"] == "closed"
              and bs["probe_success"] >= 1,
              f"probe kind={r_probe.kind} score={r_probe.result['score']:.4f} breaker={bs}")

    ok_more = True
    for t in ["恢复后请求 A：明天站会九点", "恢复后请求 B：代码评审已通过"]:
        r = rsvc.infer(t)
        errs = validate_response(r.to_dict())
        ok_more &= r.kind == "formal" and not errs
    rep.check("恢复后连续正常请求全部 formal 且类型校验通过", ok_more)

    r_fb_text = rsvc.infer(texts[0])
    r_fb_hit = rsvc.infer(texts[0])
    records = rsvc.result_cache.records()
    rep.check("慢窗口的替代结果未污染缓存；恢复后该文本 formal 并可缓存命中",
              r_fb_text.kind == "formal" and r_fb_hit.cache["result_hit"] is True
              and all(x["kind"] == "formal" for x in records),
              f"records={len(records)} all_formal=True")
    rsvc.close()


def _thread_box(target, *args) -> Tuple[threading.Thread, Dict[str, Any]]:
    box: Dict[str, Any] = {}

    def wrapper():
        try:
            box["value"] = target(*args)
        except BaseException as e:  # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=wrapper, daemon=True)
    t.start()
    return t, box


def scenario_governance(rep: Reporter) -> None:
    rep.section("场景 6：防止慢段重试把正常请求挤出 —— 双车道隔离 + 重试预算/熔断 + 风暴 SLA")

    # ---- 6a: deterministic lane isolation against a naive single pool ----
    gw = Stage2Gateway(normal_workers=2, retry_workers=1)
    hold = threading.Event()
    entered = {"n": 0}
    lk = threading.Lock()

    def slow_stage():
        with lk:
            entered["n"] += 1
        hold.wait(3.0)
        return "slow-result"

    retry_boxes: List[Dict[str, Any]] = []
    retry_threads: List[threading.Thread] = []

    def retry_worker(i: int):
        try:
            gw.invoke(slow_stage, timeout_s=0.30, lane=LANE_RETRY, meta={"i": i})
            retry_boxes.append({"i": i, "outcome": "ok"})
        except Exception as e:  # noqa: BLE001
            retry_boxes.append({"i": i, "outcome": type(e).__name__})

    for i in range(3):
        t = threading.Thread(target=retry_worker, args=(i,), daemon=True)
        t.start()
        retry_threads.append(t)
    deadline = time.time() + 2.0
    while time.time() < deadline and gw.retry.inflight < 1:
        time.sleep(0.01)
    # 保持阻塞门不放，等待 0.30s 的调用超时 / 槽位获取超时全部收敛：
    # 第 1 个重试调用在 0.30s 超时（底层慢调用仍占着唯一 retry 工人），
    # 第 2、3 个在信号量获取上超时 -> Stage2Overloaded。
    for t in retry_threads:
        t.join(timeout=1.5)
    outcomes = sorted(b["outcome"] for b in retry_boxes)
    rep.check("超额重试被有界等待/超时机制收敛（1 个超时 + 2 个过载拒绝）",
              outcomes == ["Stage2Overloaded", "Stage2Overloaded", "Stage2Timeout"],
              f"outcomes={outcomes}")
    rep.check("治理网关：3 个慢重试并发时 retry 车道实际并发峰值=1（仅 1 个进入二段）",
              gw.retry.max_inflight == 1 and entered["n"] == 1,
              f"retry_max_inflight={gw.retry.max_inflight} entered_stage={entered['n']}")

    # 此时 retry 车道仍被那个未完成的慢调用占着；normal 车道应完全不受影响。
    normal_lat: List[float] = []

    def normal_fast_worker(i: int):
        t0 = time.perf_counter()
        gw.invoke(lambda: "fast-result", timeout_s=1.0, lane=LANE_NORMAL)
        normal_lat.append(time.perf_counter() - t0)

    nthreads = [threading.Thread(target=normal_fast_worker, args=(i,), daemon=True)
                for i in range(2)]
    for t in nthreads:
        t.start()
    for t in nthreads:
        t.join(timeout=2.0)
    max_normal = max(normal_lat, default=9.0)
    rep.check("治理网关：normal 车道的快速请求不受 retry 洪峰影响（<250ms）",
              len(normal_lat) == 2 and max_normal < 0.25
              and all(not t.is_alive() for t in nthreads),
              f"normal latencies(ms)={[round(x * 1000, 1) for x in normal_lat]}")

    hold.set()  # 释放仍在底层阻塞的慢调用
    gw.shutdown(wait=True)

    # ---- naive contrast: one shared pool, retry tasks occupy all workers ----
    naive = ThreadPoolExecutor(max_workers=4, thread_name_prefix="naive-contrast")
    hold2 = threading.Event()
    entered2 = {"n": 0}
    lk2 = threading.Lock()

    def naive_slow():
        with lk2:
            entered2["n"] += 1
        hold2.wait(3.0)
        return "slow"

    blockers = [naive.submit(naive_slow) for _ in range(6)]
    deadline = time.time() + 2.0
    while time.time() < deadline and entered2["n"] < 4:
        time.sleep(0.01)
    time.sleep(0.1)
    naive_box: Dict[str, Any] = {}

    def naive_normal():
        t0 = time.perf_counter()
        fut = naive.submit(lambda: "fast")
        naive_box["value"] = fut.result(timeout=2.0)
        naive_box["lat"] = time.perf_counter() - t0

    tn = threading.Thread(target=naive_normal, daemon=True)
    tn.start()
    time.sleep(0.25)  # normal request is queued behind the blocked slow tasks
    hold2.set()
    tn.join(timeout=2.0)
    naive.shutdown(wait=True)
    naive_lat = naive_box.get("lat", 9.0)
    rep.check("朴素单池对照：正常请求被慢任务排队挤出（延迟显著更高）",
              naive_lat > 0.15 and naive_lat > max_normal,
              f"naive normal={naive_lat * 1000:.0f}ms vs governed normal={max_normal * 1000:.1f}ms")
    for b in blockers:
        b.result(timeout=1.0)

    # ---- 6b: end-to-end retry storm through the real ChainService ----
    cfg = PipelineConfig(stage2_timeout_s=0.10, max_attempts=2,
                         retry_backoff_s=0.01, normal_workers=4, retry_workers=2,
                         batch_workers=12, retry_budget_capacity=200,
                         retry_budget_refill_per_s=1000.0,
                         breaker_threshold=100, breaker_cooldown_s=1.0)
    fault = LatencyController()
    fault.set_global_slow(0.30)
    gsvc = build_service(fault=fault, config=cfg)
    storm_texts = [f"风暴负载文本{i}：刷单兼职返利点击链接领取" for i in range(10)]
    normal_texts = ["正常交互请求一：明天站会九点", "正常交互请求二：代码评审已通过",
                     "正常交互请求三：周末去图书馆", "正常交互请求四：接口文档已更新"]
    barrier = threading.Barrier(len(storm_texts))
    storm_out: List[Any] = []
    storm_lat: List[float] = []
    slock = threading.Lock()

    def storm_worker(t: str, idx: int):
        barrier.wait()
        t0 = time.perf_counter()
        r = gsvc.infer(t, request_id=f"storm-{idx}")
        with slock:
            storm_out.append(r)
            storm_lat.append(time.perf_counter() - t0)

    sthreads = [threading.Thread(target=storm_worker, args=(t, i), daemon=True)
                for i, t in enumerate(storm_texts)]
    for t in sthreads:
        t.start()
    time.sleep(0.06)
    normal_out: List[Any] = []
    normal_lat_e2e: List[float] = []

    def normal_worker(t: str, idx: int):
        t0 = time.perf_counter()
        r = gsvc.infer(t, request_id=f"normal-{idx}")
        normal_out.append(r)
        normal_lat_e2e.append(time.perf_counter() - t0)

    nthreads = [threading.Thread(target=normal_worker, args=(t, i), daemon=True)
                for i, t in enumerate(normal_texts)]
    for t in nthreads:
        t.start()
    for t in sthreads + nthreads:
        t.join(timeout=6.0)

    all_resp = storm_out + normal_out
    type_errors = []
    for r in all_resp:
        type_errors.extend(validate_response(r.to_dict()))
    max_norm = max(normal_lat_e2e, default=9.0)
    gw_snap = gsvc.gateway.metrics_snapshot()
    norm_kinds = [r.kind for r in normal_out]
    storm_kinds = [r.kind for r in storm_out]
    print(f"  风暴 cohort kinds={ {k: storm_kinds.count(k) for k in set(storm_kinds)} } "
          f"max latency={max(storm_lat):.3f}s")
    print(f"  正常 cohort kinds={ {k: norm_kinds.count(k) for k in set(norm_kinds)} } "
          f"latencies(ms)={[round(x * 1000) for x in normal_lat_e2e]}")
    print(f"  gateway={gw_snap} retry_budget={gsvc.retry_budget.stats()}")
    rep.check("风暴中 14 个响应全部通过返回类型核对", not type_errors,
              f"errors={type_errors[:3]}")
    rep.check("风暴期间正常请求在 SLA 内（<1.0s）拿到类型化结果",
              len(normal_out) == 4 and max_norm < 1.0
              and all(k in ("formal", "fallback") for k in norm_kinds),
              f"max_normal_latency={max_norm:.3f}s kinds={norm_kinds}")
    rep.check("车道并发始终被上限约束（normal<=4, retry<=2），重试无法占满正常车道",
              gw_snap["normal"]["max_inflight"] <= 4
              and gw_snap["retry"]["max_inflight"] <= 2,
              f"normal_max={gw_snap['normal']['max_inflight']} "
              f"retry_max={gw_snap['retry']['max_inflight']}")

    fault.set_normal()
    gsvc.gateway.late.drain(timeout_s=1.5)
    time.sleep(0.3)
    r_ok = gsvc.infer("治理场景恢复后的正常请求：服务已恢复")
    rep.check("风暴结束、慢段恢复后新请求回到 formal",
              r_ok.kind == "formal" and not validate_response(r_ok.to_dict()),
              f"kind={r_ok.kind} score={r_ok.result and r_ok.result['score']}")
    gsvc.close()


def main() -> int:
    rep = Reporter()
    t_start = time.time()
    svc, text_risk = scenario_models_and_cache(rep)
    try:
        scenario_version_switch(rep, svc, text_risk)
        scenario_policy(rep)
        scenario_batch_partial(rep)
        scenario_recovery_circuit(rep)
        scenario_governance(rep)
    finally:
        svc.close()
    print(f"\n演示总耗时 {time.time() - t_start:.1f}s")
    return rep.summary()


if __name__ == "__main__":
    raise SystemExit(main())
