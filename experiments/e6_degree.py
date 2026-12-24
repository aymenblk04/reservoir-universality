"""E6: degree of the structured SAS, (dp, dq) in {(1,2), (2,3), (4,5)}; test NMSE and NMSE conditional on |z_t| < 0.05."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.reservoirs import EPS, SAS, smax
from src.runner import make_data, paths, seed_of
from src.train import LAMBDAS, add_bias, ridge_path

TARGETS = ["SETAR_INPUT", "SETAR_STATE", "GARCH"]
COND_THR = 0.05
COLS6 = ["experiment", "target", "model", "dp", "dq", "k", "N", "T", "draw", "seed", "lambda", "nmse_train", "nmse_test",
         "nmse_cond", "n_cond", "cond"]


def draw_sas(N, dp, dq, rng):
    s = SAS.random(N, rng, dp=dp, dq=dq)
    assert sum(smax(a) for a in s.A) <= 0.95 + 1e-8, "sum sigma_max(A_k) > 0.95"
    assert s.Mq_bound() < 1 - EPS, "M_q >= 1 - eps"
    return s


def _task(dp, dq, N, r, data, cfg):
    seed = seed_of(6, r, f"p{dp}q{dq}", N)
    res = draw_sas(N, dp, dq, np.random.default_rng(seed))
    w = cfg["washout"]
    X = [add_bias(res.states(z)[w:]) for z in data["z"]]
    Y = [y[w:] for y in data["Y"]]
    mask = np.abs(data["z"][2][w:]) < COND_THR
    fit = ridge_path(X[0], Y[0], X[1], Y[1], X[2], Y[2], mask=mask)
    rows = []
    for j, name in enumerate(data["names"]):
        i = fit["best"][j]  # lambda chosen on validation only
        rows.append(dict(experiment="E6", target=name, model=f"sas_p{dp}q{dq}", dp=dp, dq=dq, k=max(dp, dq), N=N, T=cfg["T_train"],
                         draw=r, seed=seed, **{"lambda": LAMBDAS[i]}, nmse_train=fit["tr"][i, j], nmse_test=fit["te"][i, j],
                         nmse_cond=fit["cte"][i, j], n_cond=int(mask.sum()), cond=fit["cond"][i]))
    return rows


def run(cfg):
    d = paths(cfg)["results"]
    rej = []
    datas = [make_data(6, r, TARGETS, cfg, rej=rej) for r in range(cfg["R"])]
    tasks = [(dp, dq, N, r) for dp, dq in cfg["e6_deg"] for N in cfg["e6_N"] for r in range(cfg["R"])]
    tasks.sort(key=lambda t: -t[2] * (t[0] + 1))
    out = Parallel(n_jobs=cfg.get("n_jobs", -1))(delayed(_task)(dp, dq, N, r, datas[r], cfg) for dp, dq, N, r in tasks)
    df = pd.DataFrame([x for rows in out for x in rows])[COLS6]
    df.sort_values(["target", "model", "N", "draw"]).to_csv(d / "e6_degree.csv", index=False)
    pd.DataFrame(rej, columns=["experiment", "draw", "split", "attempt"]).to_csv(d / "rejections_e6.csv", index=False)
    return df
