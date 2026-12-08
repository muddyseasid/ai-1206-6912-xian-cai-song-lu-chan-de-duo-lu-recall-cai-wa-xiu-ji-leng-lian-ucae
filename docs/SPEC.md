# truffle_fresh_recall 规格与数据契约文档

## 1. 核心数据契约与字段定义

### 1.1 请求解析输出（`ParsedTruffleIntent`）
| 字段 | 类型 | 单位/取值域 | 缺省兜底 | 说明 |
|---|---|---|---|---|
| `raw_query` | `str` | UTF-8 文本 | 必填 | 主厨原始输入字符串 |
| `normalized_query` | `str` | NFKC 规范化 | `""` | 剔除零宽字符并统一全半角后的规范查询串 |
| `token_spans` | `tuple[TruffleTokenSpan, ...]` | `[char_start, char_end)` | `()` | 原文字符与 UTF-8 字节区间精确映射 |
| `species_code` | `str` | `tuber_magnatum` / `tuber_melanosporum` / `tuber_uncinatum` / `tuber_aestivum` / `tuber_indicum` / `any` | `any` | 规范松露菌种编码 |
| `origin_regions` | `tuple[str, ...]` | `piedmont_alba` / `perigord` / `umbria` / `burgundy` / `yunnan_chuxiong` 等 | `()` | 目标产区集合 |
| `requested_grams` | `int` | `> 0` 整数克 | `250` | 换算统一后的采购克重（支持 `kg`/`oz`/`lb`/`g`） |
| `grade_tier` | `str` | `Extra` / `First` / `Second` / `Pieces` | `First` | 目标分级 |
| `max_temp_c` | `float` | `(-2.0, 10.0]` ℃ | `4.0` | 允许最高冷链温度阈值 |
| `order_utc` | `str` | ISO-8601 UTC | 系统当前 UTC | 采挖/下单基准时刻 |

### 1.2 多路召回融合公式（`forage_multi_hit`）
- **通道 1（产地与风土词项 BM25）**：
  $$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}, \quad k_1 = 1.5,\; b = 0.75$$
- **通道 2（8 维鲜度香气余弦相似度）**：
  $$\text{Cos}(v_q, v_d) = \frac{v_q \cdot v_d}{\max(\|v_q\|_2 \cdot \|v_d\|_2, \varepsilon)}, \quad \varepsilon = 10^{-12}$$
- **通道 3（主厨复购协同信号）**：基于历史主厨-产区/采挖人共现强度做平滑得分归一化。
- **多路融合（RRF，默认 $k_{\text{rrf}} = 60$）**：
  $$\text{RRF}(d) = \sum_{c \in \{\text{bm25}, \text{aroma}, \text{cf}\}} \frac{w_c}{k_{\text{rrf}} + \text{rank}_c(d)}$$
  仅按通道内有效排名融合，任一通道原始分整体乘以任意正数常数不改变最终排序。

### 1.3 合规门禁优先级与半开区间约定（`closed_season_gate`）
- 休季时间窗严格采用左闭右开半开区间：$[\text{ban\_start\_utc}, \text{ban\_end\_utc})$，即 `ban_start <= ts < ban_end` 判定为处于休季内。
- 规则仲裁固定优先级：
  1. `CLOSED_SEASON_BAN`（优先级 `100`）：产区与菌种落入生效休季区间；
  2. `COLD_CHAIN_OVER_TEMP`（优先级 `80`）：冷链实测温度严格大于 `max_cold_temp_c`（默认 `4.0℃`）；
  3. `SENSOR_TELEMETRY_MISSING`（优先级 `60`）：冷链探头缺失或温度为非有限数值（`NaN`/`Inf`/`None`）；
  4. `PASS_DIRECT_FORAGE`（优先级 `0`）：合规直采放行。

### 1.4 IPS 去偏与数值稳定打分（`aroma_ips_ranker`）
- 逆倾向权重：$w_{\text{ips}}(p) = \frac{1}{\max(p_{\text{propensity}}, p_{\min})}$，上限截断为 `cap_weight`（默认 `10.0`），避免极小倾向引发方差爆炸。
- 极端 Logit 稳定校准：
  $$\text{LogSumExp}(x) = m + \log \sum_i \exp(x_i - m), \quad m = \max_i x_i$$
  $$\text{Softmax}_i(x) = \frac{\exp(x_i - m)}{\sum_j \exp(x_j - m)}$$
  相对高精度 `Decimal` 参考值最大绝对误差严格满足 `< 1e-6`。
- 批不变性：单条打分（`batch=1`）与多条混合填充拼批（`batch>=2`）对同一候选输出差异 `< 1e-9`。

### 1.5 最大余额法配额守恒（`lot_quota_divider`）
- 全过程使用 `decimal.Decimal` 计算各合格批次理论配额 $q_i = Q_{\text{eff}} \cdot \frac{s_i}{\sum_j s_j}$，受单批库存上限 $c_i$ 约束。
- 对超上限批次锁定 $a_i = c_i$ 后，将剩余配额按最大余额法（整数下取整 + 小数余数降序逐单位分配，同余数按 `(-priority_rank, lot_id)` 确定性打破平局）分配至未达上限的批次。
- 不变量断言：$\sum_i a_i = \min(Q_{\text{req}}, \sum_i c_i)$，且 $0 \le a_i \le c_i$。

### 1.6 按箱发运单与整箱/拆箱决策（`box_shipment`）
- **输入**：`BoxShipmentRequest{request_id, requested_grams, ranked_lots: LotRankRef(rank_position, transit_temp_c, ...), max_temp_c=4.0, temperatures?, allow_break_box=True, whole_match_tolerance_grams=0}`；物理箱 `BoxUnit{box_id, lot_id, nominal_grams, actual_grams}`，其中 `actual_grams` 为逐箱实称装箱克重（允许与标称箱规不同）。
- **分货顺序**：候选批严格按香气 IPS 名次 `rank_position` 升序参与；箱级规划同时使用每箱实际克重。纯规划器 `plan_box_packing` 先做 0/1 子集 DP 求最优整箱组合，比较键为 `( |total - G|, Σ rank_position·actual_grams, 箱数, box_id 签名 )`，保证确定性且香气优先。
- **整箱 vs 拆箱判定**（固定优先级）：
  1. 最优整箱组合偏差 $d = |W-G| \le \tau$（`whole_match_tolerance_grams`，默认 `0`）→ `WHOLE_MATCH`，全部行 `WHOLE_BOX`，不拆箱；发运克重记整箱实称合计 $W$。
  2. 否则若 `allow_break_box=True`：按香气名次逐批、批内按 `box_id` 稳定序遍历，重量 $\le$ 剩余目标的箱整箱装入；首个重量大于剩余残差 $r$ 的箱判为 `BROKEN_BOX`，仅取 `shipped_grams=r`，订单合计严格等于 $G$，箱内剩余 `box_actual_grams - shipped_grams` 回库（已开箱后续订单按当前余额参与规划）。
  3. `allow_break_box=False`：返回最近整箱组合 `WHOLE_BEST_EFFORT`，全部 `WHOLE_BOX`，并给出 `deviation_grams/shortfall_grams/overfill_grams`。
  4. 全部可用箱重仍不足 $G$：`SHORTFALL`，装载全部可用箱，`shortfall_grams = G - shipped`。
- **克重记账不变量**：`BoxShipmentOrder.shipped_grams = Σ ShipmentBoxLine.shipped_grams = Σ ShipmentLotSummary.shipped_grams`；每批写入台账的 `RELEASE.allocated_grams` 等于该批实际发运克重（`grams_basis="actual_box_packed_grams"`），不得使用 `nominal_grams × 箱数`。
- **并发不透支**：服务实例内 `threading.RLock` 串行化"链校验→规划→提交→台账追加"临界区；SQLite 库存提交在 `BEGIN IMMEDIATE` 内执行条件更新 `UPDATE box_stock SET remaining_grams = remaining_grams - ? ... WHERE box_id=? AND remaining_grams >= ?`（`lot_stock` 同理），`rowcount != 1` 即回滚并抛 `INVENTORY_OVERDRAFT`；内存库在同一把锁内先全量校验再扣减。守恒式：对每批 `期初实重 = 期末余额 + Σ 订单扣减`，且任何余额 $\ge 0$。
- **台账链门禁**：下单前调用 `TruffleDispatchLogService.verify_chain()` 并额外扫描重复 `entry_digest` 与共享 `prev_digest` 的分叉点；链乱序（`prev_digest` 不衔接）、摘要篡改或分叉时抛 `LEDGER_CHAIN_BROKEN`（携带 `broken_slip_ids`），此时不执行任何库存扣减、不追加任何台账条目，HTTP 映射 `409 Conflict`。
- **排序后超温排除**：对 `ranked_lots` 施加发运前复检，有效温度取 `temperatures[lot_id]`（排序后补采）优先、否则取批目录 `transit_temp_c`；有限数值且严格 `> max_temp_c` 者进入 `excluded_lots`（`COLD_CHAIN_OVER_TEMP`），既不进入装箱计划/扣库，也写 `INTERCEPT`（`allocated_grams=0`）台账；等于阈值（半开严格大于约定）放行。上游门禁已拦截的批次通过 `pre_blocked_lots` 同样只写拦截单。

## 2. 退化样本与错误码表
| 状态/错误码 | 触发条件 | 处理语义 |
|---|---|---|
| `CLOSED_SEASON_BAN` | 下单/采挖时刻落入产区休季 `[start, end)` | 直接拦截禁售并写入台账，禁止进入可配额批池 |
| `COLD_CHAIN_OVER_TEMP` | 冷链实测温度 `> 4.0℃`（或策略设定上限） | 判定冷链超温变质禁售并拦截 |
| `SENSOR_TELEMETRY_MISSING` | 冷链温度字段缺失、空值或非有限数 | 拦截并提示补传冷链探头记录 |
| `STALE_POLICY_VERSION` | 策略提交的 `expected_version != active_version` | SQLite 事务回滚，HTTP 返回 `409 Conflict` |
| `EMPTY_PREDICTIONS` | 离线评测某查询推荐结果为空列表 | 指标安全返回 `0.0`，计入空预测桶 |
| `EMPTY_RELEVANT_SET` | 离线评测某查询真实正样本集合为空 | 跳过除零风险，返回 `0.0` 并标记状态码 |
| `ALL_NEGATIVE_BUCKET` | 候选池全部为负样本或无正例命中 | 区分无正例情况，避免虚高指标误导 |
| `NO_BANNED_LOTS` | 离线评测样本集不含需拦截的休季/超温批次 | 拦截率标为 `0.0` 并附带 `NO_BANNED_LOTS` 状态码 |
| `LEDGER_CHAIN_BROKEN` | 发单前台账哈希链校验失败：链接乱序、`entry_digest` 篡改、重复摘要或 `prev_digest` 分叉 | 抛出 `LedgerChainIntegrityError`（HTTP `409`），拦住新单，不扣库存、不追加台账 |
| `INVENTORY_OVERDRAFT` | 并发提交的箱/批扣减超过当前余额（条件更新 `rowcount=0` 或内存校验失败） | 事务回滚并抛 `InventoryOverdraftError`（HTTP `409`），库存保持扣减前状态 |
| `BOX_SHIPMENT_REQUEST_INVALID` | 发运请求目标克重非正或香气排名批为空 | 抛 `BoxShipmentRequestError`（HTTP `400`） |
| `BOX_WHOLE_MATCH` / `BOX_BREAK_TO_FIT` / `BOX_WHOLE_BEST_EFFORT` / `BOX_SHORTFALL` | 按箱规划的四种确定性决策结果 | 分别表示容差内整箱命中、拆一箱补齐残差、禁拆时最近整箱、总库存不足 |
