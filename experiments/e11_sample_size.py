"""E11: estimation error. Error against the number T of training steps, for several N. For a given draw, the training
sets are the first T steps of one long series; the reservoir, the validation and the test series do not change."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.runner import make_data, make_reservoir, paths, rows_from_fit, seed_of
from src.train import add_bias, ridge_path

TARGETS = ["GARCH", "NARMA10", "SETAR_STATE", "SIN1"]


def _task(N, r, data, cfg):
    seed, w, rows = seed_of(11, r, "e11", N), cfg["washout"], []
    res = make_reservoir("sas_d1", N, np.random.default_rng(seed))
    X, Y = [add_bias(res.states(z)[w:]) for z in data["z"]], [y[w:] for y in data["Y"]]
    for T in cfg["e11_T"]:
        fit = ridge_path(X[0][:T], Y[0][:T], X[1], Y[1], X[2], Y[2])
        rows += rows_from_fit(fit, data, dict(experiment="E11", model="sas_d1", N=N, T=T, draw=r, seed=seed))
    return rows


def run(cfg):
    c = {**cfg, "T_train": max(cfg["e11_T"])}
    datas = [make_data(111, r, TARGETS, c) for r in range(cfg["R"])]
    tasks = [(N, r) for N in sorted(cfg["e11_N"], reverse=True) for r in range(cfg["R"])]
    out = Parallel(n_jobs=cfg.get("n_jobs", -1))(delayed(_task)(N, r, datas[r], cfg) for N, r in tasks)
    df = pd.DataFrame([x for rows in out for x in rows]).sort_values(["target", "N", "T", "draw"])
    df.to_csv(paths(cfg)["results"] / "e11_sample_size.csv", index=False)
    return df
