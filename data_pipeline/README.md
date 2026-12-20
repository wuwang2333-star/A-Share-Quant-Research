# 数据时序、标签与交易日历

在信号日 t 收盘后，模型只能读取该时点已知的数据。模拟委托对应下一个交易日 t+1 的开盘。持有 H 个交易日的收益标签使用 t+1 与 t+H+1 的开盘价，直到离场日收盘后才可用于训练。

[批次与输入可见性](deep/README.md)列出各模块的训练和生效日期，以及日频、月频、财报和估值数据的可用时间。[时序实现](timing.py)以单笔订单和单个证券为例，演示以下约束。

| 环节 | 时间约束 |
|---|---|
| 训练与校准 | 训练标签须在首个校准信号日前成熟。尚未成熟或跨越边界的标签与拟合样本分开 |
| 收盘决策 | 仅纳入截至收盘已知且登记日已到的次日公司行动 |
| 委托执行 | 信号和执行对应交易日历中的相邻两个交易日 |
| 收益标签 | 入场、离场开盘价必须有效。公司行动调整区间不含入场日，包含离场日 |

[边界测试](../tests/test_timing.py)中的 `test_skipped_session_and_omitted_field` 表明，[原始年份检查](source_excerpt.py)单独运行时可能接受跳过一个交易日的订单或缺少部分截止日的记录。原程序另有交易日历与证据汇总检查。示例中的 `check_pair` 对单笔记录补充了相邻交易日、日期格式和字段完整性检查。

在仓库根目录运行以下命令。日期、价格和事件均为合成数据。

```sh
python -B -m unittest discover -s tests -p test_timing.py -v
```

## 代码来源

| 仓库实现 | 原始位置 | 保留内容与变化 |
|---|---|---|
| `source_excerpt.py` 的 `one`、`timing_ok` | `scripts/temporal_audit12/timeline.py` 第 85–94 行 | 两个原函数全文。检查批次唯一性及年界。移除了真实批次、截止日来源以及选型记录 |
| 同文件的 `Restricted`、`row` | `scripts/stage12/isolated12.py` 第 46–59 行 | 原类和函数全文。访问者只能按键读取提供的行。未包含真实输入组装及文件访问拦截逻辑 |
| `timing.py` 的 `known_events` | `scripts/stage12/isolated12.py` 的 `sealed` | 事件筛选语句原样保留，新增函数接口与返回值 |
| `check_pair`、`_calendar` | `scripts/temporal_audit12/timeline.py` 的 `clocks`、`check_actions` | 将全表检查改为单笔检查，另加日期格式与必需字段检查。未核对全表行数、每日订单数和资产状态 |
| `split`、`Split` | `scripts/temporal_audit12/refit_stock.py` 的 `prefix` | 根据原版时序复核中的选股切分改写。调用者给定起点、期限和校准长度。移除训练张量、掩码和模型分支。输出四组日期便于直接检查 |
| `gross_label`、`Quote` | `scripts/labels.py` 的 `stock_returns`、`market_labels` | 把开盘到开盘的毛收益改成单资产标量运算，以 `None` 合并无效原因。由输入提供市场端点有效性。未包含原始行情起始日期限制、横截面变换和最终训练目标 |
| `tests/test_timing.py` | 参照 `scripts/temporal_audit12/test_timeline.py`、`label_check.py` 的检查思路 | 使用合成交易日历和行情验证边界条件 |

## 关键实现

以下源码片段省略了上下文。对应的单元测试只依赖 Python 标准库。

**训练与校准边界**　选股复核程序 `refit_stock.prefix` 中，`exits` 是每个标签的离场交易日，`dates` 是对应的信号日，`cal` 是校准样本的下标。

```python
train = np.flatnonzero(exits < dates[cal[0]])
# 中间步骤略
m["labels"][len(train):cal[0]] = np.nan
m["pool_realized"][len(train):cal[0]] = np.nan
```

若标签离场日恰好等于校准首个信号日，该标签也会被隔离。按 `len(train)` 定位隔离段起点的前提是训练索引在时间轴上构成连续前缀。若先过滤缺失观测，索引可能出现空隙，样本数就不再等于下一行的索引。

**标签可用时点**　`labels.market_labels` 保留信号行，将收益可用时间记到离场日收盘后。

```python
frame["entry_date"] = dates.shift(-1)
frame["exit_date"] = dates.shift(-horizon - 1)
# 中间步骤略
frame["known_at_date"] = frame.exit_date
frame["known_at_phase"] = "after_close"
```

`labels.stock_returns` 中对公司行动调整的区间是入场日之后至离场日，含离场日。入场和离场开盘价必须有效。

```python
product = np.ones((complete, stocks))
for delta in range(2, horizon + 2):
    product *= multiplier[delta:delta + complete]
with np.errstate(divide="ignore", invalid="ignore"):
    unmasked = opening[horizon + 1:] / opening[1:1 + complete] * product - 1
np.copyto(gross[:complete], unmasked, where=(reasons[:complete] == 0))
```

离场日停牌会使历史标签失效。该信息在信号日尚不可见，若据此筛选当日证券就会引入前视偏差。`test_future_halt_cannot_change_the_visible_input` 用合成停牌记录展示了这一风险。要验证完整决策链，还需要改变未来的停牌记录，重新生成并比较过去的候选集和委托。

**订单日期**　`timeline.check_actions` 使用交易日索引，并核对无订单日。

```python
submitted = dates.get_indexer(o.signal_date)
executed = dates.get_indexer(o.execution_date)
assert submitted.min() >= 0 and executed.min() >= 1
np.testing.assert_array_equal(submitted+1, executed)
np.testing.assert_array_equal(a.orders, np.bincount(submitted,minlength=len(a)))
```

## 验证范围

- **截止时间**　年份比较假定输入为补零的 ISO 日期。`required` 独立指定必需字段，检查范围取决于是否包含训练、早停、标准化与校准的最晚时间。
- **数据对齐**　`Restricted` 限制可读取的键，无法识别行错位或预先混入的未来信息。截断信号日之后的记录并重算历史输入，可以检验历史结果是否依赖未来数据。
- **研究选型**　批次日期满足要求，仍可能在因子筛选、方案比较和阈值调整时使用了评估期信息。[回测与对照实验](../evidence/README.md)记录了相关区间。仓库未附完整训练数据、供应商发布时间记录和历史账本。
