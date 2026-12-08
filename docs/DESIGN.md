# 鲜采松露产地多路召回与采挖休季及冷链超温禁售联动 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：纯 Python 3.11 标准库实现的松露直采多路召回、合规门禁仲裁、去偏重排与版本化台账联动服务，内置 SQLite WAL 持久化和原子文件导出机制。
- 目标场景：西餐行政主厨按菌种、产区风土、采挖时鲜与冷链温控条件检索直采松露批池，系统同步拦截采挖休季及超温变质批次，并向合规供货批次按配额分摊发货克重与盒数。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `truffle_intent_lexer` | 请求词法清洗、字符偏移对齐、克重单位换算与安全缺省填充 | `POST /api/intent/parse` | `src/truffle_fresh_recall/truffle_intent_lexer/service.py` | `tests/test_truffle_intent_lexer.py` |
| `forage_multi_hit` | 产地 BM25、鲜度香气向量与主厨复购协同三路召回及 RRF 融合 | `POST /api/recall/search` | `src/truffle_fresh_recall/forage_multi_hit/service.py` | `tests/test_forage_multi_hit.py` |
| `closed_season_gate` | 采挖休季半开窗与冷链超温优先级仲裁及配置指纹缓存 | `POST /api/gate/check` | `src/truffle_fresh_recall/closed_season_gate/service.py` | `tests/test_closed_season_gate.py` |
| `aroma_ips_ranker` | IPS 曝光逆倾向纠偏、平移 LogSumExp 校准与单批一致打分 | `POST /api/rank/score` | `src/truffle_fresh_recall/aroma_ips_ranker/service.py` | `tests/test_aroma_ips_ranker.py` |
| `lot_quota_divider` | `Decimal` 最大余额法分配现货批池克重/盒数并保障总额守恒 | `POST /api/quota/allocate` | `src/truffle_fresh_recall/lot_quota_divider/service.py` | `tests/test_lot_quota_divider.py` |
| `season_ban_registry` | SQLite WAL 乐观锁发布/回切策略版本并广播 `config_hash` 失效 | `POST /api/policy/publish` | `src/truffle_fresh_recall/season_ban_registry/service.py` | `tests/test_season_ban_registry.py` |
| `truffle_dispatch_log` | 放行/拦截台账哈希链存证、配置绑定缓存与原子 JSON 导出 | `POST /api/dispatch/export` | `src/truffle_fresh_recall/truffle_dispatch_log/service.py` | `tests/test_truffle_dispatch_log.py` |
| `truffle_eval_probe` | Recall@K、NDCG@K、MRR 与禁售拦截率离线评测及空桶安全统计 | `POST /api/eval/probe` | `src/truffle_fresh_recall/truffle_eval_probe/service.py` | `tests/test_truffle_eval_probe.py` |
| `box_shipment` | 复用既有采购流水线出具按箱发运单：香气序+逐箱实际箱重分货、整箱/拆箱决策、实际克重记账、并发扣库、台账链门禁与排序后超温排除 | `POST /api/shipment/box-order`、`GET /api/shipment/orders`、`cli ship` | `src/truffle_fresh_recall/box_shipment/{contracts,packing,inventory,service}.py` | `tests/test_box_shipment.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 多路召回量纲悬殊 | 某路分数整体放大千倍后直接覆盖其余两路 | RRF 秩次融合配合通道内 Z-Score 标准化，确保单路尺度放大不改变融合位次 | `src/truffle_fresh_recall/forage_multi_hit/service.py` | `tests/test_forage_multi_hit.py::TestForageMultiHit::test_rrf_invariant_to_channel_scaling` |
| 休季与冷链超温并发命中 | 按规则书写顺序覆盖导致主拦截原因漂移 | 设定固定优先级表并按 `(-priority, rule_id)` 排序生成确定性主原因与冲突列表 | `src/truffle_fresh_recall/closed_season_gate/service.py` | `tests/test_closed_season_gate.py::TestClosedSeasonGate::test_rule_order_independent_priority_arbitration` |
| 极端打分上溢与拼批偏差 | `±500` 分值引发 `inf/nan`，拼批统计污染单条分数 | 局部最大值平移 `LogSumExp`/`Softmax` 与单样本独立特征归约，严格隔离拼批影响 | `src/truffle_fresh_recall/aroma_ips_ranker/service.py` | `tests/test_aroma_ips_ranker.py::TestAromaIpsRanker::test_batch_invariance_single_vs_mixed_batch` |
| 现货配额舍入尾差 | 浮点比例切分四舍五入后总克重多算或漏算 | `Decimal` 整数基准配合最大余额法逐单位回补并校验物理库存上限 | `src/truffle_fresh_recall/lot_quota_divider/service.py` | `tests/test_lot_quota_divider.py::TestLotQuotaDivider::test_conservation_with_awkward_ratios_and_caps` |
| 并发换版覆盖与陈旧缓存 | 旧版本提交覆写新策略或下游继续复用旧缓存结果 | `BEGIN IMMEDIATE` 校验单调期望版本号，变更后计算 `config_hash` 并同步清理下游三模块缓存 | `src/truffle_fresh_recall/season_ban_registry/service.py` | `tests/test_end_to_end.py::TestEndToEndTrufflePipeline::test_policy_publish_and_rollback_invalidates_three_modules` |
| 评测集空命中与全负样本 | `IDCG=0` 或总正样本数为 0 时触发 `ZeroDivisionError` | 显式划分空预测、空相关集与全负桶状态码并安全返回 `0.0` | `src/truffle_fresh_recall/truffle_eval_probe/service.py` | `tests/test_truffle_eval_probe.py::TestTruffleEvalProbe::test_zero_relevant_and_empty_predictions_safe` |
| 混合箱规凑不准厨房克重 | 标称箱规 120/150/200g 与实称重量混杂，整箱子集可能无法命中目标 | 先做整箱子集 DP 并按容差判定；容差内整箱发，否则按香气序贪心并在跨残差箱上拆箱取零，禁拆时返回最近整箱与偏差 | `src/truffle_fresh_recall/box_shipment/packing.py` | `tests/test_box_shipment.py::TestPackingDecision` |
| 并发下单透支同批库存 | 多线程/多进程同时对同一批箱扣减，快照规划后提交存在竞态 | 服务级 `RLock` 串行临界区 + SQLite `BEGIN IMMEDIATE` 条件 `UPDATE ... WHERE remaining >= ?`（内存库先全量校验），失败回滚抛 `INVENTORY_OVERDRAFT` | `src/truffle_fresh_recall/box_shipment/inventory.py`、`service.py` | `tests/test_box_shipment.py::TestBoxShipmentService::test_concurrent_orders_in_memory_never_overdraw` |
| 台账链乱序/分叉仍被新单引用 | 外部直接改库造成 `prev_digest` 断链、摘要篡改或同一 `prev` 分叉 | 发单第一步执行链校验 + 重复摘要/分叉扫描，失败抛 `LEDGER_CHAIN_BROKEN` 并在任何扣库/追加之前终止；HTTP 409 | `src/truffle_fresh_recall/box_shipment/service.py` | `tests/test_box_shipment.py::TestChainGate` |
| 排序后批次冷链超温 | 初检合规的批在精排后收到超温补采读数，若仍参与分货会发出变质松露 | 发运前按 `temperatures` 补采值（否则目录温度）做严格 `> max_temp_c` 复检，超温批剔出计划与扣库并写零克重 `INTERCEPT` 单 | `src/truffle_fresh_recall/box_shipment/service.py` | `tests/test_box_shipment.py::TestPostRankThermalExclusion` |

## 4. 核心一致性与工程不变式
- **配额总量守恒不变式**：在未触及总可用库存上限时，全部分配批次的克重或盒数之和恒等于请求配额；若总需求超过现货总量，分配总量恒等于可供货总上限。
- **单条与拼批评分一致不变式**：同一批池样本作为单条请求输入与混入不同长度/含掩码填充的多样本批次输入，输出的校准前效用分与 IPS 加权分绝对误差严格低于 `1e-9`。
- **版本单调与跨模块缓存联动**：`season_ban_registry` 在 SQLite WAL `BEGIN IMMEDIATE` 事务内推进单调递增版本号并生成规范 `config_hash`，随即将失效通知派发至 `closed_season_gate`、`aroma_ips_ranker` 与 `truffle_dispatch_log`。
- **台账哈希链与原子导出**：每条放行/拦截单携带前序摘要 `prev_digest` 与自身 `entry_digest`，JSON 导出先写入同目录临时文件并执行 `fsync`，再通过 `os.replace` 原子替换目标文件。
- **按箱发运克重与库存守恒**：发运单、批次汇总与台账 `RELEASE.allocated_grams` 三处克重均来自逐箱实际称重/拆箱实取重量；每批满足 `期初箱重 = 期末余额 + 累计扣减`，任何并发提交后余额非负。链校验失败或超温排除的批次/订单不产生扣库。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，不依赖外部向量数据库、模型权重或联网词表服务。
- 已知非目标范围：未接入真实硬件冷链 IoT 传感器长连接与第三方支付清算通道，温控遥测以结构化批次报文方式输入。
