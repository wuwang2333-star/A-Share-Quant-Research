# 从原始观察到模型输入

以下摘录覆盖日收益、波动率、截面标准化、月频数据、财务信息与模型样本切分。文件名和行号对应原始源码快照，前四节来自上游工程。代码块仅移除共同外层缩进，块间省略部分实现。原始片段依赖完整数据与框架。[标准库实现](inputs.py)用合成样例演示主要计算规则。

## 1. 公司行动和日收益

`scripts/stage03_corporate.py` 的 `security_inputs`，第 158–164、167–169 行。

```python
quote = np.isfinite(raw["close"]) & raw["close"].gt(0) & live
traded = quote & ~halted & raw["volume"].gt(0) & raw["total_turnover"].gt(0)
k = corporate.multiplier[stock]
scale = k.cumprod()
# Unknown actions start a new comparability segment. A later factor window
# may recover without deleting this security or trusting the unknown jump.
bad = corporate.bad_link[stock]
```

```python
adjusted_close = raw["close"] * scale
valid_link = quote & quote.shift(1, fill_value=False) & ~bad
r = (adjusted_close / adjusted_close.shift(1) - 1).where(valid_link & traded)
```

前一日若停牌但有可信报价，仍可能衔接复牌日。当前日需有交易，断链日的收益无效。样例 `one_day` 用当日生效倍率直接求比，省略成交量额验证、累计倍率精度和上游事件核验。

## 2. 基础波动计算

`scripts/stage03_features.py` 的 `rolling、compute_features`，第 17–22、110 行。

```python
def rolling(x, window, operation="mean", *, minimum=None):
    minimum = minimum if minimum is not None else (4 * window + 4) // 5
    obj = x.rolling(window, min_periods=minimum)
    if operation == "std":
        return obj.std(ddof=1)
    return getattr(obj, operation)()
```

```python
out[f"return_volatility_{window}"] = rolling(r, window, "std")
```

`trailing_volatility` 使用最近 20 个收益时点，根据上市历史长度、有效观测数和当前上市状态筛选。公司行动断链会减少有效观测，少于 16 个时返回 `None`。示例省略其他候选因子、异常原因码和浮点存储转换。

## 3. 按日计算稳健截面值

`scripts/build_stage03.py` 的 `normalize_block`，第 32–50 行。

```python
def normalize_block(raw, reasons, members, suspended, live, minimum_pool=50):
    valid = np.isfinite(raw)
    fit = members & ~suspended & live
    fitted = np.where(fit[:, :, None] & valid, raw, np.nan)
    count = np.isfinite(fitted).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(fitted, axis=1)
        scale = np.nanmedian(np.abs(fitted - median[:, None, :]), axis=1) * 1.4826
    good = (count >= minimum_pool) & np.isfinite(scale) & (scale > 0)
    safe_scale = np.where(good, scale, np.nan)
    scaled = np.clip((raw - median[:, None, :]) / safe_scale[:, None, :], -5, 5).astype(np.float32)
    result_reasons = reasons.copy()
    too_few = np.broadcast_to((count < minimum_pool)[:, None, :], raw.shape)
    zero_scale = np.broadcast_to(((count >= minimum_pool) & ~good)[:, None, :], raw.shape)
    result_reasons[valid & too_few] |= POOL
    result_reasons[valid & zero_scale] |= SCALE
    scaled[result_reasons != 0] = np.nan
    return scaled, result_reasons, median, scale, count
```

原函数用 `fit` 与数值有效性确定截面拟合样本，再根据 `result_reasons` 排除无效输出。两者存在差异，见[有限值与无效标记的反例](README.md)。`robust_cross_section` 只处理一天一列，用布尔值替代逐位原因码，返回零填充值与掩码。

## 4. 月频可用日的定位

`scripts/stage03_full_papers.py` 的 `expand_monthly`，第 238–241 行。

```python
indices = available.searchsorted(dates, side="right")-1
values = monthly.iloc[known[np.maximum(indices, 0)]].to_numpy(copy=True)
values[indices < 0] = np.nan
return pd.DataFrame(values, index=dates, columns=monthly.columns)
```

`available` 是生效日。`monthly_asof` 只演示单列，输入直接给出已核验的生效日，不含形成日换算及停牌过滤。

## 5. 估值、财报修订与时效

`scripts/financial_inputs.py` 的 `checked_valuations、vintages、replay_security`，第 42–43、54–59、65–66、71–81、86–89 行。

```python
return [frame[f].unstack("order_book_id").reindex(index=dates, columns=stocks)
        .shift(1).iloc[1:].to_numpy() for f in VALUE_FIELDS]
```

```python
rows["released"] = pd.to_datetime(rows.info_date).dt.normalize()
valid = rows.released.notna() & (rows.q.map(ends) <= rows.released)
# The source key is unique even before selecting the original report over
# simultaneous comparative figures. A later restatement remains a new event.
rows = rows.loc[valid].sort_values(["order_book_id", "released", "q", "if_adjusted"])
return rows.drop_duplicates(["order_book_id", "released", "q"], keep="first"), int((~valid).sum())
```

```python
events = rows.released.to_numpy(dtype="datetime64[ns]")
effective = dates.searchsorted(events, side="right")
```

```python
seed = np.flatnonzero(effective == 0)
last_row = {quarters[i]: i for i in seed}
state = {int(q): dict(zip(fields, amounts[i])) for q, i in last_row.items()}
positions = np.flatnonzero((effective > 0) & (effective < size))
releases = {}
for i in positions:
    releases.setdefault(int(effective[i]), []).append(i)
cuts = sorted({0, size, *releases})
for start, stop in zip(cuts[:-1], cuts[1:]):
    for i in releases.get(start, ()):
        state[int(quarters[i])] = dict(zip(fields, amounts[i]))
```

```python
primitive, period_end = core.point_primitives(state)
current = np.broadcast_to(primitive, (stop-start, len(primitive))).copy()
ages = (dates[start:stop] - period_end).days
current[(ages < 0) | (ages > maximum_age)] = np.nan
```

`dates` 应来自交易日历。`statement_asof` 只回放一个报告期的一项合成值。调用者需传入决策交易日。验算估值滞后时还需逐日核对缺报标记，不能直接用最近一次非空行替代前一交易日。

## 6. 选股模型的训练截断

`scripts/temporal_audit12/refit_stock.py` 的 `gru_runner（时序复核）`，第 117–119、129–130 行。

```python
only_train = {k: m[k][:len(train)].clone() for k in ("x", "c", "v", "y", "ids", "counts")}
only_train["device"] = "cuda"
sequence = seq[:len(train)+19].clone()
```

```python
with patch.object(cap, "history", lambda device: seq), patch.object(cap.original, "native", cap.native):
    calibration = cap.original.calibrate(net, m, train, cal)
```

训练步骤只接收拟合段，额外的 19 行对应首个训练日之前的预热历史。校准时切回完整序列，实际取数范围取决于校准索引和窗口上界。该片段出自原批次时序复核，后续滚动重训另有独立的切分。

## 7. 校准期的横截面权重

`scripts/stage06_fullpool_train.py` 的 `calibrate`，第 192–197 行。

```python
def calibrate(net,meta,train,cal):
    z=native(net,meta,cal).astype(float)
    y=meta["labels"][cal].astype(float);v=np.isfinite(y).all(axis=-1)
    n=meta["n"][cal]
    w=v/np.maximum(v.sum(axis=1,keepdims=True),1)
    fit=dict(market=market_model(meta,train))
```

校准预测及标签取自校准段，市场模型使用训练段。各日按有效资产数归一，全天无有效标签时权重为零。省略拟合系数、专有目标及后续映射。

## 8. 年度预测分位的参照样本

`scripts/temporal_audit12/minute_check.py` 的 `main（时序复核）`，第 69–75、79、82–83 行。

```python
y = factors.targets(daily.iloc[:n])
fit = u.usable & y.exit1.lt(previous)
cal = u.usable & (u.index.year == yr - 1) & y.exit1.lt(start)
test = x.usable & (x.index.year == yr)
assert y.exit1[fit].max() < u.index[cal].min() <= y.exit1[cal].max() < start
cv = previous_losses(u[u.index < previous], y[y.index < previous], yr)
assert y.exit1.loc[cv.index].max() < previous
```

```python
vals = np.sort(sel.apply(u[cols].to_numpy()[cal], w))
```

```python
prob = sel.apply(x[cols].to_numpy()[test], w)
scores.loc[test] = np.searchsorted(vals, prob, side='right') / len(vals)
```

`previous` 为预测年前一年元旦，`start` 为预测年元旦。`auxiliary_percentile` 从已过质量筛选的合成值重做校准和分位映射，额外要求标签结束晚于信号且预测数值有限。不含字段选择、回归训练和仓位决策。
