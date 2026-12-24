"""E8: check on sin(3u_t): structured SAS of degree (dp, dq) = (4, 5), N in cfg['e6_N'], on the same series as E2
(data seed 2), to compare with the degree (1, 2) SAS already in e2_universality.csv."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.e2_universality import TARGETS as E2_TARGETS
from experiments.e6_degree import draw_sas
from src.runner import make_data, paths, seed_of
from src.train import LAMBDAS, add_bias, ridge_path

DP, DQ = 4, 5
COLS8 = ["experiment", "target", "model", "dp", "dq", "N", "T", "draw", "seed", "lambda", "nmse_train", "nmse_test", "cond"]


def _task(N, r, data, cfg):
    seed = seed_of(8, r, f"p{DP}q{DQ}", N)
    res = draw_sas(N, DP, DQ, np.random.default_rng(seed))
    w, j = cfg["washout"], E2_TARGETS.index("SIN")
    X = [add_bias(res.states(z)[w:]) for z in data["z"]]
    Y = [y[w:, j:j + 1] for y in data["Y"]]
    fit = ridge_path(X[0], Y[0], X[1], Y[1], X[2], Y[2])
    i = fit["best"][0]  # lambda chosen on validation only
    return dict(experiment="E8", target="SIN", model=f"sas_p{DP}q{DQ}", dp=DP, dq=DQ, N=N, T=cfg["T_train"], draw=r, seed=seed,
                **{"lambda": LAMBDAS[i]}, nmse_train=fit["tr"][i, 0], nmse_test=fit["te"][i, 0], cond=fit["cond"][i])


def run(cfg):
    datas = [make_data(2, r, E2_TARGETS, cfg) for r in range(cfg["R"])]
    tasks = sorted([(N, r) for N in cfg["e6_N"] for r in range(cfg["R"])], key=lambda t: -t[0])
    rows = Parallel(n_jobs=cfg.get("n_jobs", -1))(delayed(_task)(N, r, datas[r], cfg) for N, r in tasks)
    df = pd.DataFrame(rows)[COLS8].sort_values(["N", "draw"])
    df.to_csv(paths(cfg)["results"] / "e8_sin_degree.csv", index=False)
    return df
