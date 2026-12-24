"""E5: cost and stability of least squares (target sin(u_t), SIN1). Timing is done serially (no contention) on a Gaussian
design of the same shape (solve time does not depend on the values)."""
import time

import numpy as np
import pandas as pd

from src.runner import paths, run_sweep, seed_of

LAM = 1e-6


def timing(cfg):
    rows = []
    for N in cfg["e5_N"]:
        for r in range(cfg["e5_R"]):
            rng = np.random.default_rng(seed_of(5, r, N, "time"))
            X, y = rng.standard_normal((cfg["e5_T"], N + 1)), rng.standard_normal(cfg["e5_T"])
            t0 = time.perf_counter()
            G, b = X.T @ X, X.T @ y
            tg = time.perf_counter() - t0
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                np.linalg.solve(G + LAM * np.eye(N + 1), b)
                ts.append(time.perf_counter() - t0)
            rows.append(dict(experiment="E5", N=N, draw=r, T=cfg["e5_T"], time_gram_s=tg, time_solve_s=float(np.median(ts))))
    return pd.DataFrame(rows)


def run(cfg):
    d = paths(cfg)["results"]
    tm = timing(cfg)
    tm.to_csv(d / "e5_timing.csv", index=False)
    tmap = {(int(r.N), int(r.draw)): r.time_solve_s for r in tm.itertuples()}
    c5 = {**cfg, "T_train": cfg["e5_T"], "R": cfg["e5_R"]}
    df, _ = run_sweep("E5", 5, ["SIN1"], ["sas_d1"], lambda m: cfg["e5_N"], c5,
                      fixed_lambda_model="sas_d1_lam1e-10", time_map=tmap)
    df.sort_values(["model", "N", "draw"]).to_csv(d / "e5_least_squares.csv", index=False)
    return df
