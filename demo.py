"""Small optional walkthrough. No model or historical orders are loaded."""
if not __debug__:
    raise SystemExit("请关闭 Python 优化模式，保留断言。")

from copy import deepcopy
from backtest.example import toy_book
from backtest.guards import check_rows
from backtest.ledger import ledgers
from data_pipeline.timing import check_pair
from execution.example import BUY, OLD, demo
from models.ranking import ordinal
from portfolio.constraints import Line, validate


def main():
    print("阶段十二 · 合成演示 | 独立示例，不生成策略业绩")
    sessions = ("2031-04-10", "2031-04-11", "2031-04-14")
    evidence = {"fit": "2030-09-30", "calibration": "2030-11-29"}
    check_pair(sessions, sessions[1], sessions[2], evidence, ("fit", "calibration"))
    print("1  交易日历   周五收盘 → 下个交易日周一，样例截止日检查通过")

    ranks = ordinal([.4, .4, 999., -.3], [8, 3, -1, 1])
    assert ranks == [2, 1, 0, 3]
    print("2  排名       ", ranks, " 同分按匿名标识排序，0 为无效槽位", sep="")

    limits = validate([Line("X", "one", .22, 0., False), Line("Y", "one", .10, .15, True)],
                      single=.28, sector=.38)
    print(f"3  组合       假设旧仓未卖出，同一行业占比 {limits['one']:.0%}")

    acc, _, fills = demo()
    stopped, _, less = demo(status=0, shares=0)
    assert fills[BUY]["reservation"] == less[BUY]["reservation"]
    assert fills[OLD]["filled_quantity"] == 200
    assert (fills[BUY]["filled_quantity"], less[BUY]["filled_quantity"]) == (150, 0)
    assert acc.cash == 2885.46 and stopped.quantity(BUY) == 0
    print(f"4  成交       买单 200 股，成交 150 股。竞价不可验证时成交 0 股，预留相同。基准例现金 {acc.cash:.2f}")

    book = toy_book()
    check_rows(book)
    counts = ledgers(**book)
    assert counts == (3, 2, 4)
    print("5  独立账本   三笔委托，两笔有成交，含初值共四个快照，现金与持仓核对一致")
    altered = deepcopy(book)
    altered["events"][0]["kind"] = "sell"
    assert ledgers(**altered) == counts
    try:
        check_rows(altered)
    except ValueError as err:
        assert "direction" in str(err)
        print("6  异常演示   仅反转分录方向，离线摘录未发现，补充检查已拦截")
    else:
        raise AssertionError("Expected direction mismatch")


if __name__ == "__main__":
    main()
