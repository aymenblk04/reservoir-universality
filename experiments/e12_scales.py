"""E12: between a random draw and full training. The directions of all the random matrices and vectors are kept; only their
scales are chosen: sigma_max(A_0), sigma_max(A_1) with a sum of at most 0.95, and the norms of b_0, b_1, b_2 (sum fixed to 0.5).
The search minimises the VALIDATION error (Sobol points, then Nelder-Mead from the best one); the test series is used once,
for the default scales and for the chosen ones."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import qmc

from src.reservoirs import SAS
from src.runner import fit_reservoir, make_data, paths, seed_of

CAP, QNORM = 0.95, 0.5


def scales(v):
    """R^4 -> (s0, s1, |b_0|, |b_1|, |b_2|): total gain and share by a sigmoid, norms by a softmax."""
    v = np.clip(v, -12, 12)
    g, h = CAP / (1 + np.exp(-v[0])), 1 / (1 + np.exp(-v[1]))
    b = np.exp([0, v[2], v[3]])
    return np.array([g * (1 - h), g * h, *(QNORM * b / b.sum())])


def rescale(base, s):
    """Same directions as `base`, new scales s = (s0, s1, |b_0|, |b_1|, |b_2|)."""
    A = np.stack([a / np.linalg.norm(a, 2) * k for a, k in zip(base.A, s[:2])])
    B = np.stack([b / np.linalg.norm(b) * k for b, k in zip(base.B, s[2:])])
    r = SAS(A, B, base.fp, base.fq)
    r.check_hypotheses(CAP)
    return r


def _task(j, r, data, cfg):
    N, seed = cfg["e12_N"], seed_of(12, r, cfg["e12_N"])  # same matrices for all the targets
    base = SAS.random(N, np.random.default_rng(seed))
    data = dict(z=data["z"], Y=[y[:, [j]] for y in data["Y"]], names=[data["names"][j]])
    seen = []

    def val(v):
        s = scales(v)
        f = fit_reservoir(rescale(base, s), data, cfg["washout"])
        i = f["best"][0]
        seen.append((f["va"][i, 0], f["te"][i, 0], s))
        return np.log(f["va"][i, 0])

    f = fit_reservoir(base, data, cfg["washout"])
    i = f["best"][0]
    s_def = np.array([np.linalg.norm(a, 2) for a in base.A] + [np.linalg.norm(b) for b in base.B])
    pts = qmc.scale(qmc.Sobol(4, seed=seed).random(cfg["e12_sobol"]), [-1, -4, -4, -4], [6, 4, 4, 4])
    start = pts[int(np.argmin([val(v) for v in pts]))]
    minimize(val, start, method="Nelder-Mead", options=dict(maxfev=cfg["e12_nm"], initial_simplex=np.vstack([start, start + 0.7 * np.eye(4)])))
    va, te, s = min(seen, key=lambda t: t[0])
    rows = [("default", f["va"][i, 0], f["te"][i, 0], s_def)]
    rows.append(("scales", va, te, s) if va < rows[0][1] else ("scales", *rows[0][1:]))
    return [dict(experiment="E12", target=data["names"][0], model=m, N=N, T=cfg["T_train"], draw=r, seed=seed, nmse_val=a, nmse_test=b,
                 **dict(zip(("s0", "s1", "b0", "b1", "b2"), k.round(6)))) for m, a, b, k in rows]


def run(cfg):
    names = cfg["e12_targets"]
    datas = [make_data(12, r, names, cfg) for r in range(cfg["R"])]
    out = Parallel(n_jobs=cfg.get("n_jobs", -1))(delayed(_task)(j, r, datas[r], cfg) for r in range(cfg["R"]) for j in range(len(names)))
    df = pd.DataFrame([x for rows in out for x in rows]).sort_values(["target", "model", "draw"])
    df.to_csv(paths(cfg)["results"] / "e12_scales.csv", index=False)
    return df
