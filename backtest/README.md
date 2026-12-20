# 交易账本和绩效核对

[账本模块](ledger.py)按执行日重建现金、库存、应收股息和净资产，并与每日快照逐项对账。[输入校验](guards.py)补充检查分录方向、整数股数和账期范围。两个环节针对不同的异常，测试同时覆盖正确账本与故意构造的错误记录。

在仓库根目录运行账本测试，保留 Python 断言。

```text
python -B -m unittest discover -s tests -p test_accounting.py -v
```

## 合成账户的逐日对账

[四个虚构交易日](example.py) 只有一只模拟证券。窗口成交量、费用和初始现金用于手算，和其他模块的示例相互独立。这里将给定成交记录视为输入，不调用下单器。每行金额单位为元，内部对账单位为分。股数均为整数。

| 时点 | 变动 | 现金 | 持仓市值 | 未到账股息 | 资产合计 |
|---|---|---:|---:|---:|---:|
| 初始 | 空仓 | 2,000.00 | 0.00 | 0.00 | 2,000.00 |
| 第一天 | 买 100 股，费用 0.33 | 999.67 | 1,000.00 | 0.00 | 1,999.67 |
| 第二天 | 卖单未成交，转增 10 股，确认股息 | 999.67 | 990.00 | 20.00 | 2,009.67 |
| 第三天 | 股息到账，卖单成交 40 股，费用 1.13 | 1,418.54 | 700.00 | 0.00 | 2,118.54 |

资产合计等于现金、收盘持仓市值与应收股息之和。股息到账时应收和现金此消彼长。样例没有回收债权或税款准备金，含这些科目的原账本需另外核对。测试会逐项篡改执行日、窗口量、成交价、交易费用、转增、应收和收盘资产，并验证摘录能否发现。

## 代码出处和改动

| 文件 | 原版出处 | 实现范围 |
|---|---|---|
| [ledger.py](ledger.py) | `scripts/stage12/portable12.py` 第 29、33、43、56 行 | 原样保留 `cents`、`number`、`stat`、`same` 四个函数 |
| 同文件的 `grouped`、`ledgers` | `portable12.py` 的分组函数和第 60 行起的账本复核 | 由读文件改为接收内存记录，取消固定起止日、行数及策略阈值。注入本金、费用函数和竞价比例，按分计算净值分母，返回核对计数。保留原分录、委托、持仓、应收与资产重建的主要语句 |
| [guards.py](guards.py) 的 `check_fill` | `scripts/stage12/engine12.py` 第 71 行的 `audit` 与 `scripts/stage12/audit12.py` 第 68 行起的成交检查 | 原数组运算改写为单笔成交检查，使用外部提供的样例报价及参数。新增独立窗口量比对。未包含原始行情构建、准入与日历检查 |
| 同文件的 `check_rows` | 本仓库新增，未回写原项目 | 额外拦截区间外分录、非整数数量和买卖方向冲突。与 `ledgers` 配合使用 |
| [example.py](example.py) 与 [测试](../tests/test_accounting.py) | 全部新写 | 虚构收费和交易仅用于测试数据流。原手续费日期表、模型配置、真实证券和历史账本均未引入 |

## 已知边界与异常测试

1. **行情来源**　若校验只读取成交记录自身的窗口量，错误的原始量可能同时影响成交与校验。`check_fill` 使用独立的合成报价比对窗口量。示例无法验证历史参考量的可见时点和数据来源。
2. **分录覆盖**　`ledgers` 根据委托确定增减仓方向，仅要求分录类型属于买、卖之一。如果买入被记为卖出但现金、数量和订单号未变，`posted.pop` 仍能匹配委托。另有两种异常也可能漏检，分别是 `number` 截去非整数部分，以及逐日循环遗漏区间外的孤立现金分录。[异常测试](../tests/test_accounting.py)验证 `check_rows` 能拦截上述三类记录。完整项目另有 `scripts/stage10/audit10.py` 的 `check_inventory` 和 `scripts/stage12/audit12.py` 的 `check`，这里未对其运行同组反例。
3. **短样本绩效**　离线 `stat` 接受含初值的净值序列，按 252 个交易日和样本标准差年化。只有一个收益日时标准差无定义，收益完全相同时夏普分母为零。这两种输入会使 `stat` 报错，而主引擎 `scripts/stage11/stats11.py` 中的 `metrics` 在相应位置返回缺失值。

这里展示的是离线核对函数在人工输入下的行为。仅凭这些反例，无法断定历史回测中存在对应错账或收益偏差。

## 主引擎中的两处对照

以下两段源码依赖原项目环境。第一段来自 `stats11.py` 第 38–48 行。`metrics` 接收日收益序列，第一项对应初始净值到首个收盘的变化。`ledger.stat` 则从含初值的净值序列自行计算日收益。

```python
def annual(r):
    return np.expm1(np.log1p(np.asarray(r,float)).mean()*252)
def total(r):return np.expm1(np.log1p(np.asarray(r,float)).sum())
def metrics(a):
    a=np.array(a,dtype=float)
    assert np.isfinite(a).all() and (a> -1.).all() and a.size>0
    w=np.exp(np.r_[0.,np.cumsum(np.log1p(a))])
    sig=a.std(ddof=1) if len(a)>1 else np.nan
    return dict(n=len(a),total=w[-1]-1,annual=annual(a),vol=sig*np.sqrt(252),
                sharpe=np.sqrt(252)*a.mean()/sig if sig>1.e-10 else np.nan,
                mdd=(1.-w/np.maximum.accumulate(w)).max())
```

第二段来自 `audit10.py` 的 `check_inventory` 第 75–83 行。原版的附加库存核对会独立按分录方向推导股数变化。

```python
days=pd.Index(d.date)
n=len(names)
def encode(df):return days.get_indexer(df.date)*n+names.get_indexer(df.security)
t=t[t.kind.isin(['buy','sell','share_distribution'])].copy()
delta=np.where(t.kind=='share_distribution',t.quantity_added,np.where(t.kind=='buy',t.quantity,-t.quantity))
c=encode(t)
assert min(c)>=0 and np.isfinite(delta).all()
ix=encode(h)
assert len(np.unique(ix))==len(h) and (h.quantity>=h.sellable).all() and (h.sellable>=0).all()
```

**缺失索引的反例**　若证券查找失败返回 −1，第二天的键可能与第一天最后一个证券重合。仅检查展平后的键非负无法排除这种冲突，交易分录和持仓都依赖日期、证券两个索引各自有效。历史主账户另行核对了交易日历、持仓、委托和影响股数的分录，涉及的日期与证券均能在归档面板中找到。
