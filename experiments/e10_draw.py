"""E10: effect of the random draw. The bound sigma_max(A_0) + sigma_max(A_1) = 0.95 is fixed; `share` = sigma_max(A_1) varies.
For a given draw and N, the same random matrices are used for every share: only their scales change."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.reservoirs import SAS
from src.runner import fit_reservoir, make_data, paths, rows_from_fit, seed_of

TARGETS = ["GARCH", "NARMA10", "SETAR_STATE", "SIN1", "SIN"]


def _task(N, r, data, cfg):
    seed, rows = seed_of(10, r, N), []
    for share in cfg["e10_share"]:
        fit = fit_reservoir(SAS.random(N, np.random.default_rng(seed), share=share), data, cfg["washout"])
        rows += rows_from_fit(fit, data, dict(experiment="E10", model="sas_d1", share=share, N=N, T=cfg["T_train"], draw=r, seed=seed))
    return rows


def run(cfg):
    datas = [make_data(10, r, TARGETS, cfg) for r in range(cfg["R"])]
    tasks = [(N, r) for N in sorted(cfg["e10_N"], reverse=True) for r in range(cfg["R"])]
    out = Parallel(n_jobs=cfg.get("n_jobs", -1))(delayed(_task)(N, r, datas[r], cfg) for N, r in tasks)
    df = pd.DataFrame([x for rows in out for x in rows]).sort_values(["target", "N", "share", "draw"])
    df.to_csv(paths(cfg)["results"] / "e10_draw.csv", index=False)
    return df
