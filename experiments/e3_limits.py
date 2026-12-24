"""E3: limits of the theorem (same protocol as E2, witnesses included)."""
from src.runner import paths, run_sweep

TARGETS = ["SETAR_INPUT", "SETAR_STATE", "ARFIMA_0.1", "ARFIMA_0.25", "ARFIMA_0.4", "AR1", "SIGN"]
MODELS = ["lin", "sas_d1"]


def run(cfg):
    d = paths(cfg)["results"]
    df, rej = run_sweep("E3", 3, TARGETS, MODELS, lambda m: cfg["Ns"], cfg, out=d / "e3_limits.csv")
    rej.to_csv(d / "rejections_e3.csv", index=False)
    return df
