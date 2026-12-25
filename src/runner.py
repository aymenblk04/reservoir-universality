"""Data generation (with explicit seeds), reservoir factory, parallel sweep."""
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .reservoirs import SAS, LinearReservoir, LinearSqReservoir
from .targets import TargetDiverged, compute_targets
from .train import LAMBDAS, add_bias, ridge_path

ROOT = Path(__file__).resolve().parents[1]
COLS = ["experiment", "target", "model", "N", "n", "T", "draw", "seed", "lambda",
        "nmse_train", "nmse_test", "linf_test", "time_s", "cond"]
MAX_TRIES = 50
ARFIMA_PREFIX = 5000


def paths(cfg):
    sub = "" if cfg["name"] == "full" else cfg["name"]
    d = {k: ROOT / k / sub for k in ("results", "figures", "report")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    (d["figures"] / "print").mkdir(exist_ok=True)
    return d


def seed_of(*key):
    return int(np.random.SeedSequence([int(k) if isinstance(k, (int, np.integer)) else zlib.crc32(str(k).encode())
                                       for k in key]).generate_state(1)[0])


def make_data(exp_id, r, names, cfg, n=1, rej=None):
    """Three independent series (train, val, test) of length washout+T. Targets are computed on
    the full series (with a prefix for ARFIMA), then cut. A series on which a target diverges
    is rejected and redrawn with a new attempt index; rejections are counted, never hidden."""
    P = ARFIMA_PREFIX if any(s.startswith("ARFIMA") for s in names) else 0
    Ts = (cfg["T_train"], cfg["T_val"], cfg["T_test"])
    Z, Y = [], []
    for split, T in enumerate(Ts):
        L = cfg["washout"] + T
        for attempt in range(MAX_TRIES):
            rng = np.random.default_rng(seed_of(exp_id, 1000 + r, split, attempt))
            z = rng.uniform(-1, 1, (P + L, n) if n > 1 else P + L)
            try:
                y = compute_targets(z, names)
                break
            except TargetDiverged:
                if rej is not None:
                    rej.append(dict(experiment=exp_id, draw=r, split=split, attempt=attempt))
        else:
            raise RuntimeError("too many rejected series")
        Z.append(z[P:])
        Y.append(y[P:])
    return dict(z=Z, Y=Y, names=list(names), r=r)


def make_reservoir(model, N, rng, n=1, allow_expansive=False):
    if model == "lin":
        return LinearReservoir.random(N, rng)
    if model == "linsq":
        return LinearSqReservoir.random(N, rng)
    if model == "sas_multi":
        return SAS.random(N, rng, n=n)
    if model.startswith("sas_p"):  # sas_p4q5: deg p = 4, deg q = 5
        dp, dq = model.removeprefix("sas_p").split("q")
        return SAS.random(N, rng, dp=int(dp), dq=int(dq))
    naive = model.startswith("sas_naive_")
    d = int(model.removeprefix("sas_naive_d" if naive else "sas_d"))
    return SAS.random(N, rng, dp=d, dq=max(d, 2), allow_expansive=allow_expansive, naive=naive)


def fit_reservoir(res, data, wash):
    X = [add_bias(res.states(z)[wash:]) for z in data["z"]]
    Y = [y[wash:] for y in data["Y"]]
    return ridge_path(X[0], Y[0], X[1], Y[1], X[2], Y[2])


def rows_from_fit(fit, data, base, fixed_lambda_model=None):
    rows = []
    for j, name in enumerate(data["names"]):
        i = fit["best"][j]
        rows.append({**base, "target": name, "lambda": LAMBDAS[i], "nmse_train": fit["tr"][i, j],
                     "nmse_test": fit["te"][i, j], "linf_test": fit["linf"][i, j], "cond": fit["cond"][i]})
        if fixed_lambda_model:  # lambda = 1e-10 fixed (E5)
            rows.append({**base, "model": fixed_lambda_model, "target": name, "lambda": LAMBDAS[0],
                         "nmse_train": fit["tr"][0, j], "nmse_test": fit["te"][0, j], "linf_test": fit["linf"][0, j], "cond": fit["cond"][0]})
    return rows


def _task(exp, exp_id, model, N, r, data, cfg, n, fixed_lambda_model, time_map):
    seed = seed_of(exp_id, r, model, N, n)
    res = make_reservoir(model, N, np.random.default_rng(seed), n)
    fit = fit_reservoir(res, data, cfg["washout"])
    base = dict(experiment=exp, model=model, N=N, n=n, T=cfg["T_train"], draw=r, seed=seed,
                time_s=(time_map or {}).get((N, r), np.nan))
    return rows_from_fit(fit, data, base, fixed_lambda_model)


def run_sweep(exp, exp_id, names, models, Ns_by_model, cfg, n=1, fixed_lambda_model=None,
              time_map=None, out=None):
    """Ns_by_model: callable model -> list of N. Returns DataFrame (also written to `out`)."""
    rej = []
    datas = [make_data(exp_id, r, names, cfg, n, rej) for r in range(cfg["R"])]
    tasks = [(m, N, r) for m in models for N in Ns_by_model(m) for r in range(cfg["R"])]
    tasks.sort(key=lambda t: -t[1] * (3 if t[0] != "lin" else 1))
    out_rows = Parallel(n_jobs=cfg.get("n_jobs", -1))(
        delayed(_task)(exp, exp_id, m, N, r, datas[r], cfg, n, fixed_lambda_model, time_map) for m, N, r in tasks)
    df = pd.DataFrame([x for rows in out_rows for x in rows])[COLS + []]
    df["target"] = df["target"].astype(str)
    if out is not None:
        df.sort_values(["target", "model", "N", "draw"]).to_csv(out, index=False)
    return df, pd.DataFrame(rej, columns=["experiment", "draw", "split", "attempt"])
