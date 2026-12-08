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
