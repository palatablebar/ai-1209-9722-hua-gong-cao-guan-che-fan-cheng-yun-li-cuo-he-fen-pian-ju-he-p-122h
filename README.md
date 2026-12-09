> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 化工槽罐车返程运力撮合与批处理数值对齐服务 (`tanker_backhaul`)

面向化工槽罐车危化介质清洗兼容约束与返程空驶运力撮合场景，提供基于纯 Python 3.11 标准库的车货匹配排序权重训练、分片/微批数值对齐与 SQLite WAL 策略版本账本服务。

## 核心能力

- **危化介质清洗硬掩码与特征对齐**：对不兼容介质、未清洗槽罐、填充槽位与哨兵异常值施加严格零贡献掩码，采用锚点平移高精度尺度归一化防止大基线偏移抵消与零方差除零。
- **路由分片精确归约与微批累积**：按规范键排序执行高精度 `Decimal` 梯度与损失归约，支持逐条、微批、整批、乱序与走廊分片五态等价计算。
- **竞价分段接续结算**：跨港返程竞价分段乱序到达时幂等入账（分段摘要 + 会话内运单双级去重，断线重试不重复计分），由系统按到齐率与准入时限裁决 `HOLD`/`PARTIAL`/`FINAL` 出分时机，到齐后整批精确结算权重与一次性整批逐位一致；规则回滚同事务作废未结算旧分段并撤下对应评分，超窗运单永不计分。
- **多版本兼容性策略账本与安全门控**：基于 SQLite WAL 实现策略版本发布、检查点快照、幂等提交、乐观锁校验、版本回滚与迟到批次撤回级联冻结。
- **可观测 CLI 与 HTTP 接口**：内置 `demo`、`bench`、`settle-bench`、`fault-replay`（别名 `fuzz`）与 `serve` 子命令及诊断 HTTP API。

## 快速运行

```bash
# 运行单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m tanker_backhaul.cli demo

# 运行五态等价与故障回放校验
PYTHONPATH=src python3 -m tanker_backhaul.cli fault-replay

# 运行线性内存与吞吐基准
PYTHONPATH=src python3 -m tanker_backhaul.cli bench --items 1500 --batch-size 50

# 运行 1500 单分段接续结算对照基准（耗时/峰值内存不超过线性基准五倍）
PYTHONPATH=src python3 -m tanker_backhaul.cli settle-bench --items 1500 --segment-size 50

# 启动 HTTP 服务（默认端口 8000，Compose 映射至 18411）
PYTHONPATH=src python3 -m tanker_backhaul.cli serve --host 0.0.0.0 --port 8000
```

## 容器运行

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18411/healthz
```
