"""原竞价量限制适配代码及合成单日入口。"""
from dataclasses import replace
from decimal import Decimal
import math
from . import matching as native
from .rules import tick_price

# 代替原版动态绑定与历史行情起始日，此处始终走样例的窗口路径。
OLD = native.execute_open
START = "1900-01-01"


def fraction(k):
    n,d=Decimal(str(k)).as_integer_ratio()
    assert 0<n<=d
    return n,d


def reference(a,i,j,b,mode,n,d):
    code=int(a['observed'][i,j])
    if code!=1:return 0.,0,0
    if not b.live or b.suspended:return 0.,0,0
    v=int(a['shares'][i,j])
    x=float(a['reference'][i,j])
    assert math.isfinite(x) and x>0 and v>0 and v<=b.daily_volume
    if mode in ('auction','checked'):
        assert x==b.open or abs(x-b.open)<1.e-7
        x=b.open
    if not b.verified_no_limit and not b.limit_down-1.e-7<=x<=b.limit_up+1.e-7:
        return 0.,0,0
    return x,v,v*n//d


def require(v,msg):
    if not v:raise ValueError(msg)


def reprice(bar,order,scenario,ref,max_units):
    """Preserve or tighten the old notional ceiling, without changing size
    submitted, legal price band, tax, fees, original ADV or reservation logic.
    """
    if max_units<=0:return replace(bar,daily_volume=0.)
    require(ref>0 and scenario.capacity_fraction>0,"Invalid positive-volume reference")
    z=1 if order.side=="buy" else -1
    effective=tick_price(ref*(1+z*scenario.slippage_bps/10000),side=order.side)
    # One order per symbol. An intermediate half-share in the equivalent
    # notional limit protects the integer floor from binary rounding.
    require(effective>0,"Nonpositive modeled price")
    max_adv=(max_units+.5)*effective/scenario.capacity_fraction
    if not (math.isfinite(bar.adv20_yuan) and bar.adv20_yuan>0):max_adv=bar.adv20_yuan
    else:max_adv=min(bar.adv20_yuan,max_adv)
    return replace(bar,open=ref,adv20_yuan=max_adv)


def execution(kind,quote):
    def execute(account,orders,bars,*,scenario):
        day=str(account.date.date())
        if day<START or not orders:return OLD(account,orders,bars,scenario=scenario)
        # The *same* cash and risk reservations must have been determined
        # independently of any observed window data.
        _,before=native.prefund_orders(account,orders,bars)
        require(len({o.security for o in orders})==len(orders),"Multiple orders for one name in one window")
        changed=dict(bars)
        seen={}
        for o in orders:
            s=o.security
            b=bars[s]
            require(o.signal_date<day and o.execution_date==day,"Order not frozen before observation")
            if kind=="parity":ref,volume,cap=b.open,None,o.quantity
            else:ref,volume,cap=quote(day,s,b)
            seen[s]=(ref,volume,cap,b)
            if kind=="parity" and (b.suspended or not b.live or not math.isfinite(b.open) or b.open<=0):continue
            changed[s]=reprice(b,o,scenario,ref,cap)
        out=OLD(account,orders,changed,scenario=scenario)
        for r in out:
            s=r["security"]
            ref,v,ceil,b=seen[s]
            for k,value in before[r["order_id"]].items():require(value==r[k],"Post-decision data altered prefunding")
            q=r["filled_quantity"]
            require(q<=ceil and q<=r["sent_quantity"],"Volume or reservation exceeded")
            if q:
                require(q*r["fill_price"]<=scenario.capacity_fraction*b.adv20_yuan+.005,"ADV exceeded")
            if kind=="parity":continue
            r.update(window_quantity=v,window_share_cap=ceil,window_vwap=ref if v else None,raw_daily_open=b.open,
                     opening_capacity_observed=kind=="auction",fill_model=kind+"_volume_proxy")
            if q:
                sign=1. if r["side"]=="buy" else -1.
                slip=r["slippage_yuan_vs_open"]
                require(abs(slip-q*sign*(r["fill_price"]-ref))<=.00501,"Window cost mismatch")
                r.update(slippage_yuan_vs_window=slip,slippage_yuan_vs_open=round(q*sign*(r["fill_price"]-b.open),2))
            if ceil==0 and r["reason"]=="ex_post_zero_or_unknown_daily_volume":
                r["reason"]="zero_window_volume" if v==0 else "participation_below_one_share"
        return out
    return execute


def fill_auction(account, orders, bars, scenario, observations, participation):
    """新增单日适配器。observations 的值为状态、股数、竞价价格。"""
    if not __debug__:
        raise RuntimeError("Use normal Python, assertions are required")
    n, d = fraction(participation)

    def quote(date, name, bar):
        status, shares, price = observations[name]
        tape = {"observed": {(date, name): status}, "shares": {(date, name): shares},
                "reference": {(date, name): price}}
        return reference(tape, date, name, bar, "checked", n, d)

    return execution("auction", quote)(account, orders, bars, scenario=scenario)
