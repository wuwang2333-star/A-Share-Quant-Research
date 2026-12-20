# 主账户的收盘决策与次日执行

主账户在收盘后生成并冻结委托，下一交易日开盘模拟成交。引擎在运行时替换持仓分配和买卖额度两个函数，具体实现见[分配函数与风险测量点](deep/README.md)。

下列源码按原文件中的完整行摘录，仅去除公共缩进。片段之间有省略，不能独立运行。仓库不包含信号生成、具体预算分配和优先级实现。

## 1　先读取收盘状态，随后推进一个交易日

引擎先更新账户高水位与回撤，再读取库存和扣除预留税款后的可用现金。控制器根据市场状态和实际仓位生成决策，组合层据此计算目标。原版在订单构造中调整预算。[基础演示](../execution/example.py)仅运行初始数量投影和开盘撮合，[整手分配演示](deep/transition.py)另加入合成预算。

**engine12.py · L153–163**

```python
day,execution = t.days[j:j+2]
assert day==str(acc.date.date())
nav = acc.daily[-1]['NAV']
peak = max(peak,nav)
window.append(nav)
dd, short_dd = 1.-nav/peak, 1.-nav/max(window)
inv = bk.sd.Single.current_weights(acc,acc.held_securities(),nav)
available = max(0.,acc.cash-acc.tax_provision())/nav
actual = sum(inv.values())
x = t.obs[j]
decision = control.step(x,actual,dd)
```


**engine12.py · L165–167**

```python
c = t.close(j,decision,inv,available,short_dd)
target,permitted,log = allocate(cfg,c)
pending = orders_at_close(acc,t,j,cfg,c,target,permitted,log,name)
```


**engine12.py · L172–176**

```python
hints = {o.security:o.limit_price for o in pending}
outcomes = bk.lq.simulate_day(acc,t.m,t.start+j+1,pending,execute,scenario)
for row in outcomes:
    row['signal_limit_hint'] = hints[row['security']]
records.extend(outcomes)
```

## 2　开盘事件可见性与两处资金检查

`references` 仅接受披露日和登记日均不晚于信号日的权益事件。库存来自单独的 `known_ex_holdings` 接口，其时点约束依赖上游实现。预算校验分别限制双边委托总金额和买入金额。

**tape12.py · L82–86**

```python
def references(self,j,closes):
    day,execution = self.days[j:j+2]
    disclosed = [v for v in self.m.ex.get(execution,())
                 if v['known_date']<=day and v['record_date']<=day]
    return bk.sd.ResearchMarket.known_references(SimpleNamespace(ex={execution:disclosed}),execution,day,closes)
```


**engine12.py · L36–38**

```python
pending,rows = orders_from_targets(acc,weights,close,nxt,candidates=cand,
    buy_allowed=allowed,known_ex_references=refs,known_ex_holdings=acc.known_ex_holdings(nxt),
    st_asof={s:bool(m.st[i,pos[s]]) for s in c.names},run_id=run_id)
```


**engine12.py · L62–65**

```python
sell,buy = amount(sale),amount(purchase)
assert sell+buy<=log['pace']*nav+.005 and buy<=max(0.,log['signal_cash'])+.005
assert all(o.security in allowed and weights[o.security]<=cfg.stock+1.e-9 for o in purchase)
assert all(o.signal_date==day and o.execution_date==execution and o.quantity>0 for o in orders)
```

## 3　原主方案的持仓上限检查

单股约束允许保留原有超限仓位，但限制继续增加。行业约束在当前持仓上只累加计划增持额，假设卖单均未成交。这里约束的是目标权重。实际收盘权重还取决于成交数量、价格和净资产变化。

**retention12.py · L76–80**

```python
assert (y<=np.maximum(w,cfg.stock)+1.e-9).all() and y.sum()<=1.+1.e-9
assert not ((y>w+1.e-10)&~can).any()
held_group=np.bincount(group,w)
after=held_group+np.bincount(group,np.maximum(0.,y-w))
assert (after<=np.maximum(cfg.sector,held_group)+1.e-10).all()
```

## 4　原回放完成后的账本断言

回放结束后，引擎核对账户日期、收盘敞口、回撤、净收益与预算。每只证券在同一执行日最多有一笔委托，成交量不超过申报量与竞价参与上限。手续费按执行日合计后与日账比对。独立的[账本核对](../backtest/README.md)进一步从分录重建现金和持仓。

**engine12.py · L73–87**

```python
assert len(d)==j1-j0+1 and len(a)==j1-j0
np.testing.assert_array_equal(d.date,t.days[j0:j1+1])
np.testing.assert_array_equal(d.date.iloc[:-1],a.date)
np.testing.assert_array_equal(d.date.iloc[1:],a.execution)
assert d.cash.min()>=0 and d.NAV.min()>0 and d.NAV.iloc[0]==d.cash.iloc[0]
assert d.formal_eligible.all() and not d.blocker_count.any() and not d.recovery_claim_value.any()
assert d.equity_risk_exposure.between(0,1.000000001).all()
np.testing.assert_allclose(a.actual,d.equity_risk_exposure.iloc[:-1],rtol=0,atol=2.e-10)
np.testing.assert_allclose(a.dd,(1.-d.NAV/d.NAV.cummax()).iloc[:-1],rtol=0,atol=1.e-12)
np.testing.assert_allclose(d.net_return.iloc[1:],d.NAV.pct_change().iloc[1:],rtol=0,atol=2.e-12)
assert (a.signal<=a.old_ceiling+1.e-10).all() and (a.gross<=a.pace+1.e-9).all()
assert (a.goal.between(0,1.) & a.target_sum.between(0,1.000000001)).all()
assert (a.planned_stock<=cfg.stock+1.e-9).all()
assert (a.buy_industry<=np.maximum(cfg.sector,a.peak_industry)+1.e-9).all()
assert (a.buy<=a.signal_cash.clip(lower=0.)+.005).all()
```


**engine12.py · L90–96**

```python
assert o.order_id.is_unique and not o.duplicated(['execution_date','security']).any()
assert (o.execution_date>o.signal_date).all() and len(o)==a.orders.sum()
assert (o.quantity>=o.sent_quantity).all() and (o.sent_quantity>=o.filled_quantity).all()
assert (o.filled_quantity>=0).all() and not (o.reason=='invalid_order_quantity').any()
aid = pd.Index(a.date).get_indexer(o.signal_date)
assert aid.min()>=0
np.testing.assert_array_equal(a.execution.to_numpy()[aid],o.execution_date)
```


**engine12.py · L103–105**

```python
f = o[o.filled_quantity>0]
assert (f.window_status==1).all() and (f.filled_quantity<=f.window_quantity*part//100).all()
assert (f.raw_daily_open-f.window_vwap).abs().max()<1.e-7
```


**engine12.py · L110–114**

```python
proof['fee_error'] = audit10.check_fee(f)
proof['inventory_error'] = audit10.check_inventory(h,p,d,pd.Index(t.m.stocks))
assert proof['inventory_error']<.005
np.testing.assert_allclose(f.cash_fee.groupby(f.execution_date).sum().reindex(d.date,fill_value=0),
                           d.transaction_fees,rtol=0,atol=.005)
```
