# 选股模型与逐日截面排名

阶段十二沿用独立训练的 GRU 和 LambdaMART，以及一组带日级门控的专家。输入随交易日更新，模型权重按批次切换。市场背景模型、仓位预测和选股主干分别遵循各自的[生效时间表](../data_pipeline/deep/README.md)。

| 环节 | 输入 | 输出与约束 |
|---|---|---|
| 样本切分 | 信号日、标签成熟日、校准起点 | 训练与校准使用互相隔离的日期 |
| 数据变换 | 市场数据、拟合日、回看长度 | 截止信号日的历史窗口与有效掩码 |
| 排序树 | 按日分组的证券特征和相关度标签 | 同一日期内比较证券 |
| GRU | 按证券标识对齐的跨日序列、当日截面与上下文 | 七个预测目标 |
| 专家与门控 | 专家各自的输入、当日状态 | 五组证券评分与当日共享的路由权重 |
| 推理 | 校准后的分数、有效证券标识 | 同日排名，填充槽位记为零 |

[模型架构与合成训练](deep/README.md)说明损失、校准和路由。[标准库实现](ranking.py)与[单元测试](../tests/test_models.py)使用虚构的序号、分值和掩码，验证日期边界与排序规则。下文摘录历史实现，文件名和行号对应源文件。各代码块保留原语句，只统一外层缩进，省略了块间上下文。最终融合规则、持仓信号和真实模型状态未包含在仓库中。

## 1. 标签成熟日与训练边界

**时序审计摘录** · `scripts/temporal_audit12/refit_stock.py` 的 `prefix`，第 44、46 行。

```python
train = np.flatnonzero(exits < dates[cal[0]])
```

```python
assert exits[train[-1]] < dates[cal[0]] and exits[cal[-1]] < np.datetime64(f"{year}-01-01")
```

`dates` 是信号日，`exits` 是对应标签的终点。训练样本只允许使用在首个校准信号之前已经成熟的标签。这里还核对了最后一个校准标签是否早于归档年份的起点。GRU 使用独立校准段，排序树沿用相同的训练区间。归档年份本身不能说明模型首次用于交易的日期。

末行断言依赖样本末行对应最晚可用日。若标签存在延迟，末行可能早于其他行成熟。`split_dates` 逐行比较实际可用日，并以首次使用日替代归档年份边界。边界测试将标签成熟日设为校准首日或首次使用日，确保这两类样本均不会进入前一段。

## 2. 标准化与历史窗口

**上游摘录** · `scripts/build_market_tree_context.py` 的 `one_fit` 第 83–84 行，`scripts/market_folds.py` 的 `_scaler` 第 122–123 行、`normalized_values` 和 `windows` 第 95–103 行。

```python
scaler = _scaler(market, train, fold, h)
scaled, valid = normalized_values(market, scaler)
```

```python
days = market.index[fit]
scaler = fit_market_scaler(market, days, permitted_end=str(days[-1].date()), name=name)
```

```python
def normalized_values(market, scaler):
    scaled = transform_market(market, scaler).to_numpy(np.float32)
    valid = np.isfinite(scaled)
    return np.where(valid, scaled, np.float32(0)), valid


def windows(values, indices, length):
    ensure(len(indices) and indices[0] >= length-1, "Window extends before available history")
    return np.ascontiguousarray(values[indices[:,None] + np.arange(1-length,1)])
```

当市场数据表覆盖拟合段以外的日期时，缩放参数的估计范围应限于 `days` 指定的行。窗口包含信号日，缺失值以零填充，依赖有效掩码区分真实零值。`windows` 只检查首个索引，前提是索引已经排序。

`scaled_window` 对单列合成数据按拟合段的中位数和四分位距缩放，拒绝无效窗口。它省略原工程的多列变换、精度转换及掩码传递。测试同时改动拟合段与窗口之间的空档和窗口之后的数据。

## 3. 排序树按交易日分组

**上游摘录** · `scripts/stage06_direction_trees.py` 的 `fold` 第 99–100、115–116、121 行。

```python
valid = np.isfinite(meta["labels"][train]).all(axis=-1)
group = valid.sum(axis=1, dtype=np.int32)
```

```python
di = np.repeat(train, group)
si = np.concatenate([rng.permutation(np.flatnonzero(row)) for row in valid])
```

```python
dset = lib.Dataset(matrix(panel, meta, di, si), label=relevance, group=group)
```

排序树把同一天的证券视为一个排序组。`di` 标记日期，`si` 给出同日证券的置换顺序。标签和特征矩阵[共用这两个索引](deep/SOURCE.md)。跨日打散后沿用原组长度会让不同日期的证券互相比较，即使总行数一致。`grouped_rows` 用标准库随机数和布尔表模拟按日置换，检查组的连续性、覆盖范围和可重复性。

## 4. GRU 序列与日期批次

**上游摘录** · `scripts/stage06_capacity_train.py` 的 `RecurrentHistory.forward` 第 55–58 行、`train_fold` 第 211–218 行。

```python
def forward(self, sequence):
    z = F.gelu(self.daily(sequence)).flatten(0, 1).contiguous()
    _, hidden = self.recurrent(z)
    return hidden[-1].reshape(*sequence.shape[:2], -1)
```

```python
for epoch in range(original.EPOCHS):
    order=order_rng.permutation(train)
    schedule.update(order.tobytes())
    total=torch.zeros((),device=m["device"])
    for start in range(0,len(order),original.BATCH):
        ids=torch.as_tensor(order[start:start+original.BATCH],device=m["device"])
        z=scores(net,m,ids)
        loss=original.training_loss(z,m["y"][ids],m["v"][ids],m["counts"][ids],pair_rng)
```

日期与证券两维临时合并，时间维保留在每条序列内部。训练循环按日期打乱样本，批内损失使用相同日期索引取标签与有效掩码。

[序列取数](deep/SOURCE.md)按全局证券标识提取历史，再按当日槽位排列。即使同一只证券在不同日期占据不同槽位，它的历史序列仍然对应同一标识。

## 5. 推理、并列和填充槽位

**推理摘录** · `scripts/stage06_outside_scores.py` 的 `forward` 第 86–90 行，原版排名复核程序 `scripts/stage08/recompute8.py` 的 `networks` 调用该函数。`recompute8.py` 中的 `ordinal` 第 90–95 行用于单模型逐日排名。

```python
def forward(net, x, context, seq, valid):
    import torch
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        return net(torch.as_tensor(x, device="cuda").float(), torch.as_tensor(context, device="cuda"),
                   torch.as_tensor(valid, device="cuda"), torch.as_tensor(seq, device="cuda")).cpu().numpy()
```

```python
def ordinal(value,ids):
    live=ids>=0
    assert np.isfinite(value[live]).all()
    sort=np.lexsort((ids,-np.where(live,value,-np.inf)),axis=1)
    result=np.argsort(sort,axis=1)+1
    return np.where(live,result,0).astype(np.int16)
```

两个片段间省去了从网络输出到可排序分数的校准与转换。调用方另行切换模型到评估模式。负标识代表填充槽位。有效项按分数降序排列，同分按标识升序，结果再写回原槽位。

填充项名次为零，重排槽位不会改变同一证券的名次。标准库版 `ordinal` 只处理单日，额外拒绝长度不符和重复有效标识。测试覆盖并列、逆序、负分、无效槽位及非有限分数。

## 运行

在仓库根目录使用 Python 3.10 或更高版本运行本模块的基础测试。

```sh
python -B -m unittest discover -s tests -p test_models.py -v
```
