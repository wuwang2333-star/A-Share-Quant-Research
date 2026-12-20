"""原样摘录。仅保留下列函数和类，原模块的其他逻辑未随附。"""

# scripts/temporal_audit12/timeline.py
def one(candidates):
    v, = list(candidates)
    return v


def timing_ok(signal, execution, cutoffs):
    if not cutoffs or any(not t for t in cutoffs):
        raise ValueError('Missing fit or calibration cutoff')
    return bool(signal < execution and max(cutoffs) < signal[:4]+'-01-01'
                and max(cutoffs) < execution[:4]+'-01-01')


# scripts/stage12/isolated12.py
class Restricted:
    """Expose one or two permitted rows, never the entire source array."""
    def __init__(self,**values):
        self.rows=values

    def __getitem__(self,key):
        if isinstance(key,tuple):
            row,ix=key
            return self.rows[str(row)][ix]
        return self.rows[str(key)]


def row(i,x):
    return Restricted(**{str(i):x})
