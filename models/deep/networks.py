"""PyTorch stock and specialist networks. All smoke-test settings are synthetic."""

import torch
from torch import nn
from torch.nn import functional as F


class StockNetwork(nn.Module):
    """Anonymous grouped channels, daily context and a per-security sequence."""

    def __init__(self, groups, channels, context, sequence, embedding, hidden, head):
        super().__init__()
        self.groups = tuple(groups)
        self.encoders = nn.ModuleList(nn.Linear(g * channels, embedding) for g in groups)
        self.direct = nn.ModuleList(nn.Linear(embedding, 7) for _ in groups)
        self.context = nn.Linear(context, 7)
        self.daily = nn.Linear(sequence, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.project = nn.Linear((len(groups) + 1) * embedding + context + hidden, head)
        self.residual = nn.Linear(head, head)
        self.output = nn.Linear(head, 7)

    def forward(self, panel, context, sequence):
        # Each batch contains days, not independent securities.
        parts = panel.split(self.groups, dim=-2)
        reps = torch.stack([F.gelu(f(x.flatten(-2))) for f, x in zip(self.encoders, parts)], -2)
        local = torch.stack([f(x) for f, x in zip(self.direct, reps.unbind(-2))], -2).mean(-2)
        g = len(self.groups)
        cross = (reps.sum(-2).square() - reps.square().sum(-2)) / (g * (g - 1))
        history = F.gelu(self.daily(sequence)).flatten(0, 1).contiguous()
        _, h = self.gru(history)
        temporal = h[-1].reshape(*sequence.shape[:2], -1)
        joint = torch.cat([reps.flatten(-2), cross, context, temporal], -1)
        first = F.gelu(self.project(joint))
        return local + self.context(context) + self.output(first + F.gelu(self.residual(first)))


def daily_loss(value, mask):
    return ((value * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def stock_losses(z, y, valid, counts, *, bins, pairs, generator):
    """Targets already clipped and scaled. Return components before weighting."""
    if not 1 <= bins <= int(counts.min()) or pairs < 1 or int(counts.max()) > z.size(1):
        raise ValueError("Invalid group or pair counts")
    if not torch.isfinite(y).all():
        raise ValueError("Fill invalid targets before calling and pass their mask")
    slots = torch.arange(z.size(1), device=z.device)
    if (valid & (slots >= counts[:, None])).any():
        raise ValueError("Labels cannot be eligible in padding slots")
    amount = F.smooth_l1_loss(z[..., :4], y[..., :4], reduction="none").mean(-1)
    tails = F.binary_cross_entropy_with_logits(z[..., 4:6], y[..., 4:6], reduction="none").mean(-1)
    severity = F.smooth_l1_loss(F.softplus(z[..., 6]), y[..., 6], reduction="none")
    # Preordered slots. Sample both members within the same day and peer group.
    b = torch.arange(bins, device=z.device).repeat_interleave(pairs)[None]
    lo = (counts[:, None] * b + bins - 1) // bins
    hi = (counts[:, None] * (b + 1) + bins - 1) // bins

    def draw():
        return lo + (torch.rand(lo.shape, generator=generator, device=z.device) * (hi - lo)).long()

    i, j = draw(), draw()
    diff = y[..., 3].gather(1, i) - y[..., 3].gather(1, j)
    margin = z[..., 3].gather(1, i) - z[..., 3].gather(1, j)
    keep = valid.gather(1, i) & valid.gather(1, j) & diff.ne(0)
    return (daily_loss(amount, valid), daily_loss(tails, valid),
            daily_loss(severity, valid & (y[..., 6] > 0)),
            daily_loss(F.softplus(-diff.sign() * margin), keep))


def center(x, live):
    mask = live[:, None, :] if x.ndim == 3 else live
    n = mask.sum(-1, keepdim=True).clamp_min(1)
    z = (x - (x * mask).sum(-1, keepdim=True) / n) * mask
    # Demo stabilizer. Production bounds and exact normalization are omitted.
    return z / ((z * z).sum(-1, keepdim=True) / n + 1e-6).sqrt()


class Specialists(nn.Module):
    """A shared daily router. The prior, bounds and probability floor are omitted."""

    def __init__(self, experts, inputs, width, states, bottleneck):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(experts, inputs, width) / inputs**0.5)
        self.b1 = nn.Parameter(torch.zeros(experts, 1, width))
        self.w2 = nn.Parameter(torch.randn(experts, width, 1) / width**0.5)
        self.direct = nn.Parameter(torch.randn(experts, inputs, 1) / inputs**0.5)
        self.gate = nn.Sequential(nn.Linear(states, bottleneck), nn.Tanh(),
                                  nn.Linear(bottleneck, experts))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x, state, live):
        hidden = torch.tanh(x @ self.w1 + self.b1)
        scores = center((hidden @ self.w2 + x @ self.direct).squeeze(-1), live)
        shift = self.gate(state)
        route = shift.softmax(1)  # Demonstration only. No private routing rule.
        mix = (scores * route.unsqueeze(-1)).sum(1)
        return center(mix, live), scores, route, shift


def specialist_losses(output, eligible, target):
    """Unweighted diagnostics for the mixture and individual experts."""
    pred, heads, route, shift = output
    if not eligible.any(-1).all():
        raise ValueError("Empty supervised date")
    scores = torch.cat([pred.unsqueeze(1), heads], dim=1)
    valid = eligible[:, None, :]
    utility = target[:, None, :]
    covariance = (scores * utility * valid).sum(-1) / valid.sum(-1)
    prob = scores.masked_fill(~valid, -torch.inf).softmax(2)
    focus = (prob * utility).sum(-1)
    concentration = prob.square().sum(-1)
    balance = (route.mean(0) - 1 / route.size(1)).square().sum()
    return (-covariance.mean(), -focus.mean(), concentration.mean(),
            balance, shift.square().mean())


def smoke():
    """One synthetic CPU update per network, then perturb one unrelated date."""
    torch.manual_seed(314)
    torch.set_num_threads(1)
    d, s = 4, 9
    stock = StockNetwork((2, 2, 3), 3, 2, 6, 5, 4, 9)
    experts = Specialists(5, 3, 4, 6, 3)
    counts = torch.tensor([s, s - 1, s - 2, s])
    live = torch.arange(s) < counts[:, None]
    valid = live.clone()
    valid[0, 0] = False
    target = torch.randn(d, s, 7)
    target[..., 4:6] = (target[..., 4:6] > 0).float()
    target[..., 6] = target[..., 6].relu()
    stock_args = (torch.randn(d, s, 7, 3), torch.randn(d, s, 2), torch.randn(d, s, 5, 6))
    expert_args = (torch.randn(d, 5, s, 3), torch.randn(d, 6), live)
    z = stock(*stock_args)
    parts = stock_losses(z, target, valid, counts, bins=2, pairs=7,
                         generator=torch.Generator().manual_seed(123))
    result = experts(*expert_args)
    torch.testing.assert_close(result[2], torch.full_like(result[2], 1 / 5))
    specialist_parts = specialist_losses(result, valid, torch.randn(d, s))
    for model, losses in ((stock, parts), (experts, specialist_parts)):
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.zero_grad(set_to_none=True)
        sum(losses).backward()  # Toy equal weights only.
        nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
    with torch.inference_mode():
        for model, args in ((stock, stock_args), (experts, expert_args)):
            before = model(*args)
            args[0][-1].add_(100)
            after = model(*args)
            if isinstance(before, tuple):
                torch.testing.assert_close(before[2].sum(1), torch.ones(d))
                torch.testing.assert_close(before[0][~live], torch.zeros_like(before[0][~live]))
                before, after = before[0], after[0]
            torch.testing.assert_close(before[:-1], after[:-1])
    print("Synthetic CPU training and inference passed for both networks")


if __name__ == "__main__":
    smoke()
