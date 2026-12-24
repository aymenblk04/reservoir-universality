"""E1: exact representations (Prop. 5.3, Remark 18)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import targets as T
from src.reservoirs import SAS, bilin_sas, garch_sas, prod_sas, product_sas
from src.runner import COLS, fit_reservoir, make_data, make_reservoir, paths, rows_from_fit, seed_of


def _prod_task(r, cfg):
    data = make_data(11, r, ["PROD"], cfg)
    rows = []
    for N in cfg["e1_lin_N"]:
        seed = seed_of(11, r, "lin", N)
        fit = fit_reservoir(make_reservoir("lin", N, np.random.default_rng(seed)), data, cfg["washout"])
        rows += rows_from_fit(fit, data, dict(experiment="E1", model="lin", N=N, n=1, T=cfg["T_train"], draw=r, seed=seed, time_s=np.nan))
    fit = fit_reservoir(prod_sas(), data, cfg["washout"])
    rows += rows_from_fit(fit, data, dict(experiment="E1", model="sas_exact", N=2, n=1, T=cfg["T_train"], draw=r, seed=0, time_s=np.nan))
    return rows


def _checks(r):
    rng = np.random.default_rng(seed_of(12, r))
    z = rng.uniform(-1, 1, 2000)
    s1, s2 = SAS.random(6, rng), SAS.random(5, rng, dp=2)
    w1, w2 = rng.normal(size=6), rng.normal(size=5)
    y = s1.states(z) @ w1 * (s2.states(z) @ w2)
    err_prod = np.max(np.abs(product_sas(s1, s2).states(z)[:, 11:] @ np.kron(w1, w2) - y))
    g, b = garch_sas(), bilin_sas()
    return [dict(item="product_SAS_6x5", draw=r, max_abs_error=err_prod),
            dict(item="GARCH_as_SAS", draw=r, max_abs_error=np.max(np.abs(g.states(z, g.x0)[:, 0] - T.garch(z)))),
            dict(item="BILIN_as_SAS", draw=r, max_abs_error=np.max(np.abs(b.states(z)[:, 0] - T.bilin(z))))]


def run(cfg):
    p = paths(cfg)["results"]
    rows = sum(Parallel(n_jobs=-1)(delayed(_prod_task)(r, cfg) for r in range(cfg["R"])), [])
    pd.DataFrame(rows)[COLS].to_csv(p / "e1_prod.csv", index=False)
    chk = pd.DataFrame([x for r in range(cfg["R"]) for x in _checks(r)])
    chk.to_csv(p / "e1_checks.csv", index=False)
    return chk
