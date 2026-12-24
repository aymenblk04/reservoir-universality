"""E7: linear reservoir fed with (z, z^2) on GARCH, against the SAS (1,2) and the classical linear reservoir (same data)."""
from src.runner import paths, run_sweep


def run(cfg):
    d = paths(cfg)["results"]
    df, rej = run_sweep("E7", 7, ["GARCH"], ["lin", "linsq", "sas_d1"], lambda m: cfg["Ns"], cfg, out=d / "e7_linsq.csv")
    rej.to_csv(d / "rejections_e7.csv", index=False)
    return df
