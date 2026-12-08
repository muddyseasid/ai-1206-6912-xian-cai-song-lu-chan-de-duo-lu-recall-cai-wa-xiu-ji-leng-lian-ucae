> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# truffle_fresh_recall · 鲜采松露产地多路召回与采挖休季及冷链超温禁售联动

面向西餐行政主厨及直采供应链系统的纯标准库 Python 3.11 检索与合规调度引擎，将松露产区多路召回、采挖休季与冷链超温禁售仲裁、IPS 逆倾向重排、现货克重最大余额配额、策略版本换版联动及离线评测探针整合在同一套离线可运行工程内。

## 核心能力

- **请求词法解析（`truffle_intent_lexer`）**：处理全角/半角混杂、零宽字符、菌种拉丁名与中文俗称别名、克重单位换算（`kg`/`oz`/`lb` -> `g`），保持字符区间精确映射与缺省阈值安全兜底。
- **三路异构召回（`forage_multi_hit`）**：并行计算产地词项 Okapi BM25、8 维鲜度香气余弦相似度与主厨复购协同信号，通过 Reciprocal Rank Fusion（RRF）与 Z-Score 校准消除单路量纲放大失真。
- **休季与冷链门禁（`closed_season_gate`）**：按固定优先级（采挖休季禁采 > 冷链超温 `>4.0℃` > 温控探头缺失 > 正常放行）仲裁合规结论，支持基于 `config_hash` 的判定缓存失效。
- **IPS 去偏精排（`aroma_ips_ranker`）**：结合曝光位置逆倾向加权（IPS）、局部极大值平移 `LogSumExp`/`Softmax` 稳定概率校准与单条/拼批一致性打分。
- **现货配额分配（`lot_quota_divider`）**：采用 `Decimal` 最大余额法（Hamilton 方法）与库存上限水线再分配，严格保证各产区批次克重或盒数合计守恒。
- **按箱发运单（`box_shipment`）**：复用"词法解析→三路召回→合规门禁→IPS 香气排序"现有流程，把香气名次与各批**逐箱实际称重克重**联合用于分货；优先整箱装车，整箱组合在容差内命中厨房克重时绝不拆箱，凑不准时按香气序拆一箱补齐残差（也可 `--whole-only` 强制整箱）。发运单按各批实际装箱重量记克重；`BEGIN IMMEDIATE` 条件扣减 + 进程锁保证并发下单不透支同批库存；发单前强制校验台账哈希链，链乱序/分叉/篡改即抛 `LEDGER_CHAIN_BROKEN` 拦单且库存不动；排序后补采发现超温的批次从发运与扣库中一并排除并写拦截单。
- **休季策略注册表（`season_ban_registry`）**：基于 SQLite WAL `BEGIN IMMEDIATE` 事务乐观锁执行策略发布与回滚，生成规范 `config_hash` 并向下游三模块广播失效信号。
- **直采与拦截台账（`truffle_dispatch_log`）**：记录直采放行单与休季/超温拦截单，支持防篡改哈希链校验与 `os.replace` 原子 JSON 导出。
- **离线质量探针（`truffle_eval_probe`）**：输出 `Recall@K`、`NDCG@K`、`MRR` 与禁售拦截率，安全处理空预测、零正样本与全负样本桶。

## 快速运行

### 运行全量单元测试（零第三方依赖）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行命令行演示与退化场景演练

```bash
# 完整直采检索、门禁拦截、IPS 重排、配额分配与台账导出演示
PYTHONPATH=src python3 -m truffle_fresh_recall.cli demo

# 按箱发运单：香气排序 + 各批实际箱重分货，自动决定整箱/拆箱
PYTHONPATH=src python3 -m truffle_fresh_recall.cli ship \
  --query "Alba 白松露 250g <=4.0℃" --order-utc 2026-12-05T10:30:00Z

# 强制整箱（不拆箱）并放宽 10g 整箱匹配容差
PYTHONPATH=src python3 -m truffle_fresh_recall.cli ship \
  --query "Perigord 黑松露 300g" --whole-only --tolerance-grams 10

# 排序后补采冷链温度，某批超温则该批发运与扣库一并排除
echo '{"LOT-ALBA-2612-01": 4.7}' > /tmp/packing_telemetry.json
PYTHONPATH=src python3 -m truffle_fresh_recall.cli ship \
  --query "Alba 白松露 250g" --telemetry-file /tmp/packing_telemetry.json

# 退化与异常边界演练（极端对数分值、规则冲突、陈旧版本拒写、零正样本评测、单路千倍放大）
PYTHONPATH=src python3 -m truffle_fresh_recall.cli degraded

# 启动标准库 HTTP API（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m truffle_fresh_recall.cli serve --host 0.0.0.0 --port 8000
```

### 容器化运行（映射宿主机 19412 端口）

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19412/healthz
curl -s http://127.0.0.1:19412/routes
docker compose down --remove-orphans
```

## HTTP API 路由概览

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/healthz` | 服务健康与当前生效策略版本摘要 |
| `GET` | `/routes` | 全部可用端点清单 |
| `POST` | `/api/intent/parse` | 解析主厨原始松露检索文本与缺省参数 |
| `POST` | `/api/recall/search` | 执行三路异构召回与 RRF 融合排序 |
| `POST` | `/api/gate/check` | 休季禁采与冷链超温优先级仲裁 |
| `POST` | `/api/rank/score` | IPS 去偏与平移 Softmax 批一致打分 |
| `POST` | `/api/quota/allocate` | `Decimal` 最大余额法分配批次克重/盒数 |
| `POST` | `/api/shipment/box-order` | 基于香气排序与实际箱重出具按箱发运单（整箱/拆箱决策、并发扣库、链门禁、超温排除） |
| `GET` | `/api/shipment/orders` | 查询已生成的按箱发运单 |
| `GET` | `/api/policy/active` | 查询当前生效休季及冷链策略版本 |
| `POST` | `/api/policy/publish` | 乐观锁发布新策略并广播失效缓存 |
| `POST` | `/api/policy/rollback` | 回切历史策略版本并广播失效缓存 |
| `GET` | `/api/dispatch/receipts` | 查询直采放行与禁售拦截台账 |
| `POST` | `/api/dispatch/export` | 原子写入 JSON 导出台账文件 |
| `POST` | `/api/eval/probe` | 计算 Recall@K、NDCG@K、MRR 与禁售拦截率 |
