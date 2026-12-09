# 接口与数据契约规范 (`tanker_backhaul`)

## 1. 槽位输入契约 (`TankerBidSlot`)

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot_id` | `str` | 槽位唯一标识，用于规范键排序 |
| `corridor_id` | `str` | 运输走廊分片标识（如 `east-corridor`） |
| `tanker_id` | `str` | 槽罐车牌/资产编号 |
| `prev_medium` | `str` | 前序装载危化介质（如 `methanol`） |
| `target_medium` | `str` | 返程目标装载介质 |
| `wash_cert_level` | `str` | 洗罐认证等级：`STEAM_FLUSH` / `SOLVENT_PURGE` / `NITROGEN_BLANKET` / `UNWASHED` / `PAD_FILL` |
| `slot_kind` | `str` | 槽位类型：`CANDIDATE` / `PADDING` / `EMPTY_TANK` |
| `event_epoch_ms` | `int` | 运力报价事件时间戳（毫秒） |
| `deadhead_km` | `float` | 空驶调车距离（公里） |
| `payload_ton` | `float` | 可用净载重（吨） |
| `freight_rate_cny` | `float` | 返程运价（元/吨） |
| `purity_ppm` | `float` | 残余杂质指标（ppm） |
| `relevance_label` | `float` | 历史撮合成功标签（`0.0` ~ `1.0`） |
| `hazard_class` | `str` | 危化类别：`FLAMMABLE` / `CORROSIVE` / `CRYOGENIC` / `INERT` |
| `policy_version` | `int` | 提交批次所绑定的兼容策略版本号 |

## 2. HTTP API 契约

- `GET /healthz`：返回服务健康状态、当前生效 `policy_version` 与账本 `revision`。
- `GET /routes`：返回已注册端点目录。
- `GET /api/v1/tanker/state`：返回当前生效兼容策略、权重向量、偏置、累计步数、累计损失及冻结批次数。
- `POST /api/v1/tanker/batches`：提交一批运力槽位执行清洗掩码、归约、累积与安全门控提交；支持 `batch_id`、`expected_revision`、`policy_version`、`window_start_ms`、`window_end_ms` 与 `slots`。
- `POST /api/v1/tanker/segments`：向结算会话提交一段竞价分段（可乱序）；首个分段自动开启会话。字段：`session_id`、`segment_id`、`expected_segments`、`window_start_ms`、`window_end_ms`、`late_grace_ms`、`quorum_ratio`、`policy_version`、`slots`。同一 `segment_id` 相同载荷重试返回 `DEDUPLICATED`；不同载荷返回 `409`；同一 `slot_id` 运单在会话内只计分一次。
- `POST /api/v1/tanker/settlements/settle`：请求系统裁决结算时机，体为 `session_id` 与可选 `now_ms`。返回 `HOLD`（缺段且未过准入时限，或到齐率低于法定 quorum）、`PARTIAL`（过准入时限且达到 quorum，仅出临时评分、不动权重）或 `FINAL`（分段到齐，整批精确结算并提交权重）。已 `FINAL` 的会话重复请求幂等回放。
- `GET /api/v1/tanker/settlements`：列出结算会话；`?session_id=` 返回单会话分段、评分与计数详情。
- `POST /api/v1/tanker/policies/rollback`：回滚至目标 `target_version` 并冻结旧版批次与检查点，恢复最近有效权重；同事务作废未结算的旧版会话（`voided_sessions`）并撤下其评分（`withdrawn_scores`）。
- `GET /api/v1/tanker/audit`：返回近期批次提交记录与策略变更审计日志。
- 未注册路径统一返回 HTTP `404` 及 JSON 错误载荷。

## 3. 分段接续结算语义

- **会话状态机**：`OPEN` → `SETTLED_FINAL`；策略回滚将未结算的旧版会话置为 `VOIDED` 并拒绝后续提交与结算（`409`）。
- **整批一致性**：`FINAL` 结算对会话内去重后的全部在窗运单执行规范键排序的高精度 `Decimal` 整批归约，产出权重与一次性整批 `POST /api/v1/tanker/batches` 结果逐位一致，与分段到达顺序无关。
- **幂等计分**：分段摘要去重（相同重试不重复入账）+ 会话内 `slot_id` 去重（断线重试改换分段号也不重复计分）；`FINAL` 权重提交经账本幂等键防重。
- **评分生命周期**：`PROVISIONAL`（临时）→ 被新评分取代为 `SUPERSEDED`；`FINAL` 为正式评分；回滚将旧版会话评分置为 `WITHDRAWN`。超窗运单（未来泄漏/过期迟到）在接入时拒绝，永不计分。
- **出分时机由系统裁决**：未到齐且未过 `window_end_ms + late_grace_ms` 时 `HOLD`；过时限且到齐率 ≥ `quorum_ratio`（默认 `0.5`）时出临时评分 `PARTIAL`；到齐即 `FINAL`。调用方无法强制提前出正式分。

## 4. CLI 子命令契约

- `python3 -m tanker_backhaul.cli demo`：运行多批次混合场景演示并打印结构化 JSON 诊断摘要。
- `python3 -m tanker_backhaul.cli bench --items 1500 --batch-size 50`：执行可配置规模的吞吐、P95 延迟与 `tracemalloc` 峰值内存基准测试。
- `python3 -m tanker_backhaul.cli settle-bench --items 1500 --segment-size 50`：执行 1500 单乱序分段接续结算基准，输出相对线性基准的耗时/峰值内存比率；任一比率超过 `--max-ratio`（默认 `5.0`）时退出码为 `1`。
- `python3 -m tanker_backhaul.cli fault-replay`（别名 `fuzz`）：执行五态等价验证与多类边界故障回放测试。
- `python3 -m tanker_backhaul.cli serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer`。
