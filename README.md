# 串联两个小模型的推理服务（版本缓存 / 超时替代上界 / 重试防挤出）

纯 Python 标准库实现（Python 3.11，**零第三方依赖**）。两个**真实训练的小模型**
串联：

```
文本 ──[Stage1: TinyEncoder 文本编码器 v1/v2，12 维 tanh 激活]──> h
     ──[Stage2: LinearRiskScorer 线性风险打分 v1/v2]──────────> risk score/label
```

- Stage1 中间结果（激活向量 `h`）进入**版本绑定**缓存；
- Stage2 受超时 / 重试预算 / 熔断 / 双车道网关治理；超时后对**允许替代**的调用
  返回快速词典替代结果，并附**严格的证书上界区间**；
- 替代结果在缓存边界被硬拒绝，**永不进入正式结果缓存**；
- 重试走独立的有界 retry 车道 + 令牌预算 + 熔断，不能挤占 normal 车道。

## 快速开始

```bash
# 1) 运行完整场景演示（35 项断言，约 5 秒，退出码 0 表示全部通过）
python3 -m chain_service.demo

# 2) 运行回归测试（38 个 unittest，约 4 秒）
python3 -m unittest discover -s tests -v

# 3) 启动 HTTP 服务
python3 -m chain_service.server --host 127.0.0.1 --port 8080
```

可选：重新训练模型制品（约 4 秒，纯 Python 梯度下降，产物写入
`chain_service/artifacts/`）：

```bash
python3 -m chain_service.train
```

或使用包装脚本：`scripts/run_demo.sh`、`scripts/run_tests.sh`、
`scripts/train_models.sh`。完整演示输出见 [`DEMO_TRANSCRIPT.txt`](DEMO_TRANSCRIPT.txt)。

## 需求 → 实现对照

| 需求 | 实现位置 | 演示/测试证据 |
|---|---|---|
| 串联两个小模型 | `chain_service/models.py`（`TinyEncoder` + `LinearRiskScorer`）、`pipeline.py` | 场景 0/1；`tests/test_models.py` |
| 第一段可缓存中间结果 | `cache.py::VersionedStage1Cache`（LRU+TTL，线程安全） | 场景 1 缓存命中；`test_cache.py` |
| 缓存绑定来源模型版本 | key = `model_id@version + sha256(规范文本)`，按版本命名空间隔离，记录内自证 `encoder_key` | 场景 2 版本更换；`test_switch_isolates_stage1_cache...` |
| 第二段超时返回带**上界说明**的快速替代 | `fallback.py`（词典代理分 + `certified_score_interval` 严格区间） | 场景 3/4 对账；`test_allowed_call_gets_typed_fallback_with_valid_bound` |
| 替代结果不能进入正式结果缓存 | `pipeline.py` 仅对 `kind=formal` 写 `ResultCache`；`ResultCache.put` 拒绝非 formal 记录 | 场景 3/4/5；`test_fallback_record_rejected_at_boundary` |
| 定义哪些调用接受替代 | `policy.py::FallbackPolicy`：请求级 `fallback_allowed`、批量逐项覆盖、`strict=True`/严格面一律拒绝 | 场景 3；HTTP 504 用例；`test_denied_and_strict_calls_get_typed_error` |
| 防止慢段重试挤出正常请求 | `governance.py`：normal/retry 双车道独立信号量与线程池、`RetryBudget` 令牌桶、`CircuitBreaker`、迟到结果跟踪 | 场景 6（治理 vs 朴素单池对照 + 14 请求风暴 SLA）；`tests/test_governance.py` |
| 实际小模型演示版本更换 | 真实训练的 v1（96 样本，留出 91.7%）/ v2（130 样本，留出 100%），运行时切换 profile | 场景 2；`test_trained_models_beat_majority_on_eval` |
| 批内部分超时 | `infer_batch` 并发、逐项超时与逐项策略，返回有序 `BatchResponse` | 场景 4（5 formal / 2 fallback / 1 error）；`test_batch_mixed_outcomes...` |
| 慢段恢复 | 故障控制器可切换 global_slow/partial/normal + 熔断 open→half-open 探针→closed | 场景 5；`test_breaker_opens_and_fast_fails_then_recovers` |
| 按返回类型核对正确性 | `verify.py` 对三种 `kind` 做 schema/类型/区间校验，并用真实二段输出复核上界 | 演示 35/35；38 个测试全绿；`tests/test_http.py` |

## 返回类型契约

所有接口返回统一信封，判别字段为 `kind`：

```jsonc
// 1) 正式结果（唯一可进入正式结果缓存的类型）
{
  "kind": "formal",
  "request_id": "…", "text": "…",
  "profile": {"profile": "stable", "stage1": "text-encoder-tiny@v1",
              "stage2": "risk-scorer-tiny@v1"},
  "stage1": {"model": "text-encoder-tiny", "version": "v1", "cache_hit": false},
  "stage2": {"model": "risk-scorer-tiny", "version": "v1", "status": "ok",
             "attempts": 1, "latency_ms": 0.4},
  "result": {"label": "risk", "score": 0.999894},
  "error": null,
  "cache": {"stage1_hit": false, "result_hit": false, "stored": true},
  "total_ms": 2.1
}

// 2) 超时替代（HTTP 200，响应头 X-Degraded: fallback；带证书上界）
{
  "kind": "fallback",
  "result": {
    "kind_detail": "fast_substitute",
    "strategy": "lexicon_surrogate_with_linear_bound",
    "label": "risk", "score": 0.772,
    "matched_signals": [{"phrase": "刷单", "weight": 1.6, "side": "risk"}],
    "certified_bound": {
      "metric": "stage2_risk_score",
      "lower": 0.0001, "upper": 0.9999,
      "formula": "p=sigmoid(b+Σ w_j h_j); h_j=tanh(...)∈[-1,1]; "
                 "|logit-(b+Σ w_j h_j)| ≤ Σ|w_j||h_j| …",
      "guarantee": "区间包含活动二段模型对已缓存一级激活的精确输出"
    }
  },
  "cache": {"stored": false, "fallback_cached": false}
}

// 3) 拒绝替代时的类型化错误（HTTP 504/503/400）
{"kind": "error", "result": null,
 "error": {"code": "STAGE2_TIMEOUT | STAGE2_OVERLOADED | CIRCUIT_OPEN | BAD_REQUEST",
           "message": "…", "retriable": true}}
```

`verify.validate_response()` / `validate_batch()` 是上述契约的可执行核对器，
演示与测试均调用它。

## 上界证书为什么是严格的

Stage2 是线性头 `logit = b + Σ w_j h_j`，而 Stage1 末层是 `tanh`，故
`h_j ∈ [-1, 1]`。对任意实际激活：

```
b - Σ |w_j|·|h_j| ≤ logit ≤ b + Σ |w_j|·|h_j|
```

`sigmoid` 单调，因此 `[sigmoid(z_lo), sigmoid(z_hi)]` 必然包含真实模型分。
替代路径只做词典匹配 + 这个 O(H) 区间计算，**不调用慢段**。演示场景 4 会等待
超时后才跑完的真实二段调用（`LateTracker`），并用晚到分数与直接前向分数双重
核对每个区间。

> 说明：本环境中的小模型本身是亚毫秒级的；超时/慢段通过
> `faults.py::LatencyController` 在二段调用边界注入可控延迟/阻塞门来确定性
> 复现（生产中把该包装器换成真实远程二段模型调用即可，治理逻辑不变）。

## HTTP API

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 服务、缓存、网关、预算、熔断、故障控制器快照 |
| `GET /v1/models` | 已注册版本化 profile |
| `GET /v1/policy` | 替代准入规则 |
| `GET /v1/cache/stats` | 两级缓存与治理指标 |
| `POST /v1/infer` | 单条推理；body：`{"text":…, "fallback_allowed":true, "strict":false}` |
| `POST /v1/strict` | 严格/审计面：等价于 `strict=true`，超时只返回类型化错误，绝不替代 |
| `POST /v1/batch` | 批量；`items` 为字符串或 `{"text":…,"fallback_allowed":…}`；逐项返回 |
| `POST /v1/admin/profile` | `{"profile":"stable|upgraded"}` 运行时换版本 |
| `POST /v1/admin/fault` | `{"mode":"normal|global_slow|partial|hold|release", "delay_s":…, "texts":[…]}` |
| `POST /v1/admin/breaker/reset` | 手动复位熔断 |

状态码：formal/fallback 均为 `200`（fallback 带 `X-Degraded: fallback` 与
`X-Bound-Upper`）；`STAGE2_TIMEOUT`→504；`STAGE2_OVERLOADED/CIRCUIT_OPEN`→503；
`BAD_REQUEST/UNKNOWN_PROFILE`→400/404。

curl 示例：

```bash
curl -s localhost:8080/v1/infer -H 'Content-Type: application/json' \
  -d '{"text":"兼职刷单，日结三百，加微信"}'

curl -s localhost:8080/v1/batch -H 'Content-Type: application/json' -d '{
  "items": ["明天十点例会", {"text":"中奖链接", "fallback_allowed": false}]}'

curl -s localhost:8080/v1/admin/fault -H 'Content-Type: application/json' \
  -d '{"mode":"partial","texts":["中奖链接"],"delay_s":0.6}'
```

## 防挤出设计要点

1. **双车道隔离**：首次尝试走 `normal` 线程池（默认 4 工人 + 4 信号量）；
   重试走独立 `retry` 池（默认 1 工人 + 1 信号量）。重试占满也无法消耗
   normal 容量。
2. **有界等待 + 硬超时**：每次 invoke 的截止时间同时覆盖槽位获取与执行；
   拿不到槽位立即 `STAGE2_OVERLOADED`，不产生无界队列。
3. **重试预算**：令牌桶限制重试速率/突发；每请求最多 `max_attempts-1` 次重试，
   带指数退避 + 抖动。
4. **熔断**：连续失败达阈值即 OPEN，后续调用零等待快速失败并走替代；
   冷却后 HALF_OPEN 只放一个探针，成功闭合、失败重新打开——对应“慢段恢复”。
5. **迟到结果对账**：超时不杀线程（也杀不掉），真实调用完成后由
   `LateTracker` 回收，用于验证替代上界。
6. 演示场景 6a 用阻塞门做确定性对照：治理网关下 3 个慢重试把 retry 车道
   压到峰值 1 时，normal 快速请求 ~0.1–0.4ms 返回；朴素单池（4 工人）下
   正常请求被 6 个慢任务排队 ~251ms。6b 再用 10 个风暴请求 + 4 个正常请求
   的真实线程负载验证正常 cohort 最大延迟 ~0.21s（SLA < 1s）。

## 代码结构

```
chain_service/
  tokenizer.py      确定性分词（中文单字 + 英文词）
  dataset.py        手写中英双语风险/安全数据集（v1 基础集 / v2 扩充集 / 留出集）
  train.py          纯 stdlib SGD 训练并导出版本化 JSON 制品
  models.py         TinyEncoder / LinearRiskScorer 前向 + 严格区间证书
  artifacts/        训练产物：encoder/scorer v1,v2 + manifest.json（真实权重）
  cache.py          VersionedStage1Cache（版本绑定）+ ResultCache（只收 formal）
  policy.py         FallbackPolicy（哪些调用接受替代）
  fallback.py       词典快速替代 + 上界证书构造
  faults.py         LatencyController（normal/global_slow/partial/hold 故障注入）
  governance.py     RetryBudget / CircuitBreaker / Stage2Gateway（双车道）/ LateTracker
  pipeline.py       ChainService：编排、尝试/重试/熔断、批量、缓存边界
  verify.py         返回类型与区间正确性核对器
  server.py         stdlib ThreadingHTTPServer + 路由
  demo.py           六大场景端到端演示（35 项断言）
tests/              38 个 unittest（模型/缓存/治理/流水线/HTTP）
scripts/            运行/测试/训练包装脚本
```

## 复现性

- 模型制品已随仓库提供，演示与测试**不需要网络、不需要安装依赖、不需要训练**；
- 所有时序场景使用显式故障控制器与同步事件，断言阈值留有充足余量；
- 若重新训练，权重会变化但结构与行为契约不变（训练脚本固定随机种子）。
