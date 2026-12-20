"""Daily LambdaMART queries. No market data or model files are read."""

from math import isfinite
from random import Random


def queries(days, *, rng):
    """Each eligible item contains (anonymous vector, upper flag, lower flag).

    A missing item must be marked None by the caller using the complete label
    validity mask. The same permutation applies to both features and labels.
    """
    x, y, group = [], [], []
    width = None
    for day in days:
        valid = [row for row in day if row is not None]
        if not valid:
            raise ValueError("No eligible securities in ranking query")
        rng.shuffle(valid)
        group.append(len(valid))
        for vector, top, bottom in valid:
            if top not in (0, 1) or bottom not in (0, 1) or top + bottom > 1:
                raise ValueError("Ambiguous tail indicators")
            if width is None:
                width = len(vector)
            if not width or len(vector) != width or not all(map(isfinite, vector)):
                raise ValueError("Invalid feature row")
            x.append(list(vector))
            y.append(1 + top - bottom)
    if not group:
        raise ValueError("Missing queries")
    return x, y, group


def fit(days, *, rng, rounds, options):
    """Optional LightGBM path with caller-selected experimental settings."""
    import lightgbm as gb
    import numpy as np

    x, y, group = queries(days, rng=rng)
    data = gb.Dataset(np.asarray(x, dtype=np.float32), label=y, group=group)
    config = dict(options, objective="lambdarank", metric="ndcg", label_gain=[0, 1, 2])
    return gb.train(config, data, num_boost_round=rounds)


def smoke():
    import numpy as np

    # Toy values are independent of the private training run.
    days = [[([i, d], i == 4, i == 0) for i in range(5)] for d in range(9)]
    net = fit(days, rng=Random(314), rounds=3,
              options=dict(num_threads=1, min_data_in_leaf=2, verbosity=-1))
    probe = np.asarray([[0, 10], [4, 10]], dtype=np.float32)
    out = net.predict(probe, num_threads=1)
    if out.shape != (2,) or not np.isfinite(out).all() or out[0] >= out[1]:
        raise RuntimeError("Toy ranking did not recover the elementary ordering")
    print("Synthetic LambdaMART training and inference passed")


if __name__ == "__main__":
    # The smoke test is local and single-process. As in the training audit,
    # avoid importing distributed backends from unrelated environments.
    import sys
    sys.modules.setdefault("dask", None)
    smoke()
