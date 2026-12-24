"""E2: universality when it works (Thm 19, Thm 34). Degree variants d in {1,2,3} of the random SAS."""
from src.runner import paths, run_sweep

TARGETS = ["SIN", "NARMA10", "GARCH", "BILIN", "SETAR_STATE", "AR1"]
MODELS = ["lin", "sas_d1", "sas_d2", "sas_d3", "sas_naive_d1"]  # naive = old Gaussian draw (control)


def run(cfg):
    d = paths(cfg)["results"]
    df, rej = run_sweep("E2", 2, TARGETS, MODELS, lambda m: cfg["Ns"], cfg, out=d / "e2_universality.csv")
    rej.to_csv(d / "rejections_e2.csv", index=False)
    return df
