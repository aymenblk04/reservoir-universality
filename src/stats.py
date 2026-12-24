"""Student CI, bootstrap over draws, log-log slope before the floor, N*."""
import numpy as np
from scipy import stats as st

FLOOR_TOL = 0.1  # dex: the floor starts at the first N within 0.1 dex of the minimum


def t_ci(x, axis=0, level=0.95):
    x = np.asarray(x, float)
    R = x.shape[axis]
    m = x.mean(axis)
    h = st.t.ppf((1 + level) / 2, R - 1) * x.std(axis, ddof=1) / np.sqrt(R)
    return m, h


def fit_range(m, tol=FLOOR_TOL):
    """Index range [0, i1] of the decreasing part before the floor; whole curve if flat."""
    i1 = int(np.argmax(m <= np.nanmin(m) + tol))
    return (0, i1) if i1 >= 2 else (0, len(m) - 1)


def alpha_fit(Ns, m, tol=FLOOR_TOL):
    """log10 NMSE = a - alpha log10 N on the part before the floor. Returns (alpha, i0, i1)."""
    i0, i1 = fit_range(m, tol)
    slope = np.polyfit(np.log10(np.asarray(Ns[i0:i1 + 1], float)), m[i0:i1 + 1], 1)[0]
    return -float(slope), i0, i1


def nstar(Ns, m, thr, interp=False):
    """Smallest N with mean log10 NMSE <= log10 thr (inf if never). interp: log-linear crossing."""
    lt = np.log10(thr)
    hit = np.where(m <= lt)[0]
    if len(hit) == 0:
        return np.inf
    i = hit[0]
    if not interp or i == 0:
        return float(Ns[i])
    x0, x1 = np.log10(Ns[i - 1]), np.log10(Ns[i])
    return float(10 ** (x0 + (lt - m[i - 1]) / (m[i] - m[i - 1]) * (x1 - x0)))


def pct_ci(vals, level=0.95):
    v = np.sort(np.asarray(vals, float))  # inf allowed: no interpolation
    B = len(v)
    return v[int(np.floor((1 - level) / 2 * (B - 1)))], v[int(np.ceil((1 + level) / 2 * (B - 1)))]


def bootstrap(curves, stat, B=2000, seed=0):
    """curves (R, K) of log10 NMSE; resample the R draws; stat(mean curve) -> float."""
    rng = np.random.default_rng(seed)
    R = curves.shape[0]
    return np.array([stat(curves[rng.integers(0, R, R)].mean(0)) for _ in range(B)])


def log_curves(df, target, model, Ns, col="nmse_test"):
    """(R, len(Ns)) matrix of log10 NMSE_test (floored at 1e-16), rows = draws."""
    d = df[(df.target == target) & (df.model == model)]
    P = d.pivot(index="draw", columns="N", values=col).reindex(columns=Ns)
    return np.log10(np.clip(P.values, 1e-16, None))


def boot_ci(L, B=2000, seed=0, level=0.95):
    """L (R, K) log10 NMSE. Returns mean and bootstrap percentile CI (resampling the R draws), per column."""
    rng = np.random.default_rng(seed)
    R = L.shape[0]
    means = L[rng.integers(0, R, (B, R))].mean(1)
    a = (1 - level) / 2 * 100
    return L.mean(0), np.percentile(means, a, axis=0), np.percentile(means, 100 - a, axis=0)


def slope_all(Ns, m):
    """alpha over the whole N range (no floor selection): log10 y = a - alpha log10 N."""
    return -float(np.polyfit(np.log10(np.asarray(Ns, float)), m, 1)[0])
