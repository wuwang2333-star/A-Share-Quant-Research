# 组合风险、整手分配与成交敞口

风险日志中的 `forecast` 基于中间组合。后续仓位调整可能改变持股比例，使最终目标风险偏离日志值。开盘时，若买卖两侧成交比例不同，实际持仓还会偏离计划。以下两个示例分别展示这两类偏差。

在仓库根目录运行以下命令。演示和测试均使用合成输入。

```text
python -B -m portfolio.deep.transition
python -B -m unittest discover -s tests -p test_decisions_deep.py -v
```

## 1　主账户的运行路径

主账户的持仓调整和买卖额度分配由运行时绑定决定。下表依据原版主账户回执、选型记录和配置整理，表内涉及的阶段十二源文件已与归档清单逐项核对。历史数据沿用原回放结果。仓库不含归档清单、账户资料和策略配置。

| 入口与原文件行号 | 调用关系 | 实现边界 |
|---|---|---|
| `run12.py` 42–60、`round12.py` 22–25、40–48 | 读取第四轮定型方案，将 `engine.allocate` 和 `engine.side_budgets` 绑定为 `retention12.allocate` 和 `retention12.sides` | 主账户与消融、压力和简化对照分别统计 |
| `engine12.py` 153–176、`strategy11.py` 94–129、`tape12.py` 46–86 | 用当日收盘资产、持股、可用现金及已完成的观测更新有状态的控制器。将分配所需的当日数据和历史收益切片交给组合层 | 重置控制器、重置高水位、清空库存是三种不同干预。见[收盘循环摘录](../ORIGINAL.md) |
| `retention12.py` 31–87、`strategy12.py` 69–97、100–178 | 先调用基础分配函数，暂时关闭其波动缩放。调整旧仓保留量后再测算风险，随后生成送单前的目标和可增加标记 | 外层可覆盖同名日志字段，测算风险的中间组合与最终目标可能不同 |
| `engine12.py` 21–68、`retention12.py` 90–100、`pacing12.py` 61–77 | 先按目标和已知权益事件投影数量并预留资金。外层买卖额度函数调用常规预算函数，再按限制调整双边额度。最后按参考金额折成手数 | 参考价用于计算数量，限价用于预留资金，成交价用于记账 |
| `isolated12.py` 131、144–149 | 独立复核路径直接调用持仓分配函数，只临时替换买卖额度函数。两条路径共享核心决策代码 | 两条路径一致可检验接线和数据隔离。若两边共享相同错误，仍可能一致 |

**原版动态绑定**　`round12.py` 第 40–48 行，原样摘录。第四轮模块为 `retention12`。

```python
@contextmanager
def bind(r):
    if r==1:
        yield
        return
    impl={2:second,3:third,4:fourth,5:fifth}[r]
    with patch.multiple(engine,allocate=impl.allocate,side_budgets=impl.sides,
                        sources=lambda:version(r)):
        yield
```

**独立复核接线**　`isolated12.py` 第 144–149 行，去掉公共缩进。

```python
cash=max(0.,acc.cash-acc.tax_provision())/nav
obs=view.obs[j]
p=ctrl.step(obs,actual,dd)
c=view.close(j,p,inv,cash,short)
y,allow,log=allocate(cfg,c)
proposed=e.orders_at_close(acc,view,j,cfg,c,y,allow,log,name)
```

## 2　日志风险与最终目标风险

设当前净资产为 V，历次收盘中的最高值为 H，近期收盘最高值为 h。全期与近期回撤幅度分别为 `1 − V/H` 和 `1 − V/h`。两者都包含当日收盘。相同的期末净资产可以对应不同的回撤路径。可用现金比例为 `max(现金 − 预留税款, 0) / V`。

风险函数接收按日排列的历史收益矩阵和以净资产为分母的权重向量。原版 `strategy12.py` 第 77–82 行如下。

```python
ok = np.isfinite(r)
if not ok.all():
    counts = ok.sum(1)
    proxy = np.where(ok,r,0.).sum(1) / counts.clip(min=1)
    r = np.where(ok,r,proxy[:,None])
x = r @ w
```

缺失项用当日输入列中的有限值均值替代。即使某列权重为零，它仍可能改变其他列的替代值。整行缺失时替代值为零。随后计算组合收益的短窗口及全窗口样本标准差，较大值乘以年化系数，再与按总权重缩放的风险下限比较。[risk.py](risk.py) 用标准库改写这部分计算，窗口和风险下限由调用者传入。另加缺失行计数和输入校验，省去原版接近空仓时的提前返回。浮点累加和 NumPy 实现不保证逐位相同。

**原版测量点**　`retention12.py` 第 55–57 行。

```python
risk=trailing_risk(c.returns,full)
scale=min(1.,cfg.vol/risk) if cfg.vol and risk else 1.
ceiling=goal if scale>=1. else float(full.sum())*scale
```

原版第 83 行在同一条日志中同时记录了两个不同对象。这里仅摘录函数实参的一行。

```python
target_sum=float(y.sum()),desired=aim,ceiling=ceiling,forecast=risk*scale,pre_risk=risk,
```

`engine12.py` 第 88–89 行检查的是日志中的预测。

```python
if cfg.vol:
    assert (a.forecast<=cfg.vol+1.e-10).all()
```

相同历史收益矩阵下，所有资产等比例缩减时，原风险乘缩减系数与缩减后重测结果一致。若后续约束改变相对权重，这个等式不再有保证。

**合成反例**　[test_smaller_queued_basket_can_have_larger_risk](../../tests/test_decisions_deep.py) 构造两项方向相反、幅度相等的收益。各配置 13% 时两者互相抵消，年化风险取示例下限 0.91%。只保留其中一项后，总权重减半，重估风险却高于示例上限 9%。这两组权重由测试直接给出，无法据此推断原策略会生成该组合。

**历史复算**　[全段目标与 7 天成交对账](../../evidence/deep/README.md)分别使用目标、整手拟单、实际申报和模拟成交股数估算风险。2,656 个信号日中，日志超限 0 天，最终目标重估超限 11 天。其中 7 天在排除相关事件和陈旧报价后可按成交股数进一步对账。该比较固定了信号日价格和净资产，未计入开盘价格变化及费用对分母的影响，无法推算全期成交后超限频率。

## 3　从已预留金额到实际库存

原引擎将买卖需求从参考金额转为净资产占比。分配额度后再换回金额，按整手或可清仓余量缩减数量。已分配的卖单可影响换仓空间，买单预留仍受收盘可用现金限制，卖出款在实际成交前不计入可用现金。

**原版委托接口**　以下三段来自 `engine12.py` 第 53–54、56、60–61 行。省略了队列和预算配置。

```python
sd, bd = amount(sells),amount(buys)
sb, bb = side_budgets(cfg,log,sd/nav,bd/nav,float(c.current.sum()))
```

```python
sale = bk.sd.ap.quantities(sells,'sell',min(sd,sb*nav),*args)
```

```python
purchase = bk.sd.ap.quantities(buys,'buy',min(bd,bb*nav,room),*args)
orders = sale+purchase
```

[lots.py](lots.py) 保留 `scripts/stage09/apportion9.py` 第 43–78 行完整函数 `quantities`。来源通过 `books10`、`continuity9`、`shadow_check9`、`shadow_day9` 的导入关系追到 `apportion9`，并核对其文件摘要与阶段十二输入登记一致。函数接收外给顺序，单侧预算和参考价都按元计。测试覆盖预算不足一手、恰好一手、两轮分配及交换输入顺序。未附真实队列构造器、规则表、流动性或买卖额度函数。

[transition.py](transition.py) 用外给的虚构额度将[初始投影](../../execution/orders.py)、原整手分配器和[开盘撮合](../../execution/auction.py) 连起来。初始净资产 5,300 元，现有股票价值 3,000 元。按每股 10 元分别拟买、拟卖各 200 股。外给的两侧额度都只够一手，实际提交各 100 股。开盘后仍按每股 10 元估值，并计入滑点和费用。

| 虚构情形 | 计划敞口 | 卖出股数 | 买入股数 | 剩余现金（元） | 成交后敞口 |
|---|---:|---:|---:|---:|---:|
| 两侧均成交 | 56.60% | 100 | 100 | 2,387.48 | 56.74% |
| 卖侧停牌 | 56.60% | 0 | 100 | 1,393.99 | 75.56% |

卖侧停牌时，原有 300 股全部保留，新买 100 股仍能足额支付。合计持仓从计划的 3,000 元变为 4,000 元，成交后股票占比高于计划约 19 个百分点。现金充足并不保证成交后敞口符合计划。

## 4　示例覆盖范围

- 示例覆盖风险计算、通用整手分配、资金约束和买卖两侧成交不对称的情形。原版调用顺序和风险测量点由上文代码摘录说明。
- [测试](../../tests/test_decisions_deep.py) 和两个示例驱动均为新写。合成条件不支持推断真实收益或历史异常频次。订单类型、模拟板块和费用的改动见[交易说明](../../execution/README.md)。
- 仓库未包含上游排序、准入和退出判定、留仓规则、实际额度与队列、状态转移细节及最终参数。示例无法独立验证这些分支的正确性或触发频率。
