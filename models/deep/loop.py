"""CPU training, calibration and inference on synthetic sessions."""
from math import isfinite

import torch
from torch import nn

from .calibration import Observation, fit_slope
from .networks import Specialists, StockNetwork, specialist_losses, stock_losses


def split(days, known, calibration, evaluation):
    """Remove cross-boundary labels from both training and calibration."""
    if not torch.all(known > days):
        raise ValueError("Labels must mature after their signals")
    fit = days[known < calibration]
    cal = days[(days >= calibration) & (known < evaluation)]
    test = days[days >= evaluation]
    if min(len(fit), len(cal), len(test)) < 2:
        raise ValueError("Insufficient sessions")
    return fit, cal, test


def select(args, dates):
    return tuple(a.index_select(0, dates) for a in args)


def update(model, optimizer, parts):
    loss = torch.stack(parts).sum()  # Equal weights are for this demonstration.
    if not torch.isfinite(loss):
        raise ArithmeticError("Non-finite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if any(p.grad is None for p in model.parameters() if p.requires_grad):
        raise ArithmeticError("Disconnected parameter")
    nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Non-finite update")


def run():
    torch.set_num_threads(1)
    torch.manual_seed(433)
    order = torch.Generator().manual_seed(434)
    pairs = torch.Generator().manual_seed(435)
    d, s = 31, 10
    days = torch.arange(d)
    known = days + 2
    fit, cal, test = split(days, known, calibration=17, evaluation=25)
    counts = s - days % 3
    live = torch.arange(s) < counts[:, None]
    valid = live & (torch.rand(d, s) > 0.1)
    stock_inputs = (torch.randn(d, s, 7, 3), torch.randn(d, s, 2), torch.randn(d, s, 5, 6))
    expert_inputs = (torch.randn(d, 5, s, 3), torch.randn(d, 6), live)
    target = torch.randn(d, s, 7)
    target[..., 4:6] = (target[..., 4:6] > 0).float()
    target[..., 6] = target[..., 6].relu()
    utility = torch.randn(d, s)
    stock = StockNetwork((2, 2, 3), 3, 2, 6, 5, 4, 9)
    experts = Specialists(5, 3, 4, 6, 3)
    opt_stock = torch.optim.AdamW(stock.parameters())
    opt_experts = torch.optim.AdamW(experts.parameters())
    steps = 0
    for _ in range(3):
        stock.train()
        experts.train()
        shuffled = fit[torch.randperm(len(fit), generator=order)]
        for ix in shuffled.split(4):
            z = stock(*select(stock_inputs, ix))
            parts = stock_losses(z, target[ix], valid[ix], counts[ix],
                                 bins=2, pairs=7, generator=pairs)
            update(stock, opt_stock, parts)
            output = experts(*select(expert_inputs, ix))
            update(experts, opt_experts, specialist_losses(output, valid[ix], utility[ix]))
            steps += 1

    stock.eval()
    experts.eval()
    with torch.inference_mode():
        raw = stock(*select(stock_inputs, cal))[..., 0]
        rows = [Observation(day, int(known[day]), 0, float(raw[i, slot]),
                            float(target[day, slot, 0]))
                for i, day in enumerate(cal.tolist())
                for slot in torch.where(valid[day])[0].tolist()]
        slope = fit_slope(rows, first_day=int(cal[0]), first_use=int(test[0]),
                          peer_relative=False, prior=0.0, penalty=0.1)
        if not isfinite(slope):
            raise ArithmeticError("Invalid calibrator")

        def infer():
            mask = live[test]
            pred = stock(*select(stock_inputs, test))[..., 0]
            mu = (pred * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
            score = (pred - mu) * mask * slope
            mix, _, route, _ = experts(*select(expert_inputs, test))
            if route.shape != (len(test), 5) or (route < 0).any():
                raise ValueError("Expected a distribution per session")
            torch.testing.assert_close(route.sum(1), torch.ones(len(test)))
            for out in (score, mix):
                if not torch.isfinite(out).all() or out[~mask].count_nonzero():
                    raise ValueError("Invalid prediction or padding")
            return score, mix, route

        before = infer()
        for field in (*stock_inputs, *expert_inputs[:2]):
            field[-1].add_(17)
        for a, b in zip(before, infer()):
            torch.testing.assert_close(a[:-1], b[:-1])
    print(f"Synthetic CPU checks passed. {steps} updates per model, "
          f"{len(fit)} fit, {len(cal)} calibration and {len(test)} evaluation sessions.")


if __name__ == "__main__":
    run()
