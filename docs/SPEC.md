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
- `POST /api/v1/tanker/policies/rollback`：回滚至目标 `target_version` 并冻结旧版批次与检查点，恢复最近有效权重。
- `GET /api/v1/tanker/audit`：返回近期批次提交记录与策略变更审计日志。
- 未注册路径统一返回 HTTP `404` 及 JSON 错误载荷。

## 3. CLI 子命令契约

- `python3 -m tanker_backhaul.cli demo`：运行多批次混合场景演示并打印结构化 JSON 诊断摘要。
- `python3 -m tanker_backhaul.cli bench --items 1500 --batch-size 50`：执行可配置规模的吞吐、P95 延迟与 `tracemalloc` 峰值内存基准测试。
- `python3 -m tanker_backhaul.cli fault-replay`（别名 `fuzz`）：执行五态等价验证与多类边界故障回放测试。
- `python3 -m tanker_backhaul.cli serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer`。
