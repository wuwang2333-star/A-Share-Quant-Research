"""New test double for a single transition. No external data, broker or trained policy."""
from dataclasses import dataclass
from datetime import datetime
from .auction import fill_auction
from .matching import OpeningBar, Scenario
from .orders import orders_from_targets
from .rules import day, money

BUY, OLD = "MAIN_BLUE", "MAIN_AMBER"
SIGNAL, NEXT, LATER = "2031-04-11", "2031-04-14", "2031-04-15"


class Calendar(tuple):
    get_loc = tuple.index


@dataclass
class Lot:
    security: str
    quantity: int
    available_date: datetime
    delivered: bool = True


class ExampleAccount:
    """Two old lots, a liability and an external list of synthetic close targets.

    Only these test conventions are supported. No revaluation or tax lifecycle.
    """
    calendar = Calendar(map(day, (SIGNAL, NEXT, LATER)))

    def __init__(self, cash=2400., provision=100.):
        self.cash = cash
        self.provision = provision
        self.date = self.calendar[0]
        self.lots = [Lot(OLD, 200, day(NEXT)), Lot(OLD, 100, day(LATER))]
        self.price = {OLD: 10., BUY: 10.}
        self.share_claims = []

    def next_session(self):
        return self.calendar[self.calendar.index(self.date) + 1]

    def tax_provision(self):
        return self.provision

    def quantity(self, name):
        return sum(lot.quantity for lot in self.lots if lot.security == name)

    def sellable(self, name):
        return sum(lot.quantity for lot in self.lots if lot.security == name
                   and lot.delivered and lot.available_date <= self.date)

    def nav(self):
        mark = sum(lot.quantity * self.price[lot.security] for lot in self.lots)
        return {"NAV": self.cash + mark - self.provision}

    def open_session(self):
        self.date = self.next_session()
        self.auction_cash = self.cash

    def buy(self, name, quantity, price, fees, order_id):
        self.cash = money(self.cash - money(quantity * price) - fees.total)
        if self.cash < self.provision:
            raise ValueError("liability reserve breached")
        self.lots.append(Lot(name, quantity, self.next_session()))

    def sell(self, name, quantity, price, fees, order_id):
        if quantity > self.sellable(name):
            raise ValueError("frozen shares")
        self.cash = money(self.cash + money(quantity * price) - fees.total)
        for lot in self.lots:
            if lot.security == name and lot.delivered and lot.available_date <= self.date:
                take = min(lot.quantity, quantity)
                lot.quantity -= take
                quantity -= take


def plan(account):
    # External request, deliberately larger than available purchase cash.
    return orders_from_targets(account, {BUY: 0.75}, account.price, NEXT, candidates=[BUY])


def demo(shares=1875, status=1, opening=10., suspended=False, adv=2_000_000.):
    """The decision is frozen before any auction record is constructed."""
    account = ExampleAccount()
    orders, diagnostics = plan(account)
    account.open_session()
    bars = {BUY: OpeningBar(opening, 11., 9., adv, suspended=suspended, daily_volume=50000),
            OLD: OpeningBar(10., 11., 9., 2_000_000., daily_volume=50000)}
    prints = {BUY: (status, shares, opening), OLD: (1, 6000, 10.)}
    scenario = Scenario(slippage_bps=7., capacity_fraction=0.02)
    outcomes = fill_auction(account, orders, bars, scenario, prints, participation=0.08)
    return account, diagnostics, {r["security"]: r for r in outcomes}


if __name__ == "__main__":
    account, details, fills = demo()
    for name, row in fills.items():
        print(name, row["side"], "sent", row["sent_quantity"], "filled", row["filled_quantity"],
              "cancelled", row["cancelled_quantity"], "price", row["fill_price"],
              "fees", row["cash_fee"], row["reason"])
    print("cash", account.cash, "new shares available today", account.sellable(BUY))
