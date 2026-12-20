"""Original apportion9.quantities. No production sort, market, rule table or side allocator."""
from dataclasses import replace
import math

from execution.rules import quantity_rule, round_order_quantity

if not __debug__:
    raise RuntimeError("Assertions are required for the original quantity checks")


def quantities(orders,side,room,quotes,held,day,nav,typical,rule):
    assert side in ('buy','sell') and room>=0
    assert len(set(o.security for o in orders))==len(orders)
    start=room
    requests=sum(o.quantity*quotes[o.security] for o in orders)
    assert room<=requests+.005
    existing={o.security:0 for o in orders}
    limits={o.security:quantity_rule(o.security,day) for o in orders}
    side_flag=1 if side=='sell' else 2
    for stage in ([0,1] if rule['sides']&side_flag else [1]):
        for o in orders:
            assert o.side==side
            name=o.security
            px=quotes[name]
            qty=existing[name]
            ceiling=o.quantity*px
            if stage==0:
                low=limits[name].minimum*px
                if rule.get('trailing',0)>0 and typical[name]>0:
                    ceiling=min(ceiling,max(low,rule['trailing']*typical[name]))
                if rule.get('weight',0)>0:ceiling=min(ceiling,max(low,rule['weight']*nav))
                if rule.get('prorate',0)>0 and requests>0:
                    ceiling=min(ceiling,max(low,rule['prorate']*start*o.quantity*px/requests))
            budget=min(ceiling,qty*px+max(0.,room))
            proposal=min(o.quantity,math.floor((budget+1.e-7)/px))
            units=round_order_quantity(proposal,side,limits[name],held[name])
            if units>qty:
                room-=(units-qty)*px
                existing[name]=units
                if room<-.005:raise ValueError('Aggregate budget exceeded')
    for o in orders:
        q=existing[o.security]
        assert 0<=q<=o.quantity
        assert not q or round_order_quantity(q,side,limits[o.security],held[o.security])==q
    assert abs(room+sum(q*quotes[s] for s,q in existing.items())-start)<.005
    return [replace(o,quantity=existing[o.security]) for o in orders if existing[o.security]]
