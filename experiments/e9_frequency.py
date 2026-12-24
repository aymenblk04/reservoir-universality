"""E9: from which frequency omega does a random SAS stop learning sin(omega u_t)? SAS of degrees (1, 2) and (4, 5), linear reservoir."""
from src.runner import paths, run_sweep

MODELS = ["lin", "sas_d1", "sas_p4q5"]


def run(cfg):
    names = [f"SINW_{w:g}" for w in cfg["e9_omega"]]
    df, _ = run_sweep("E9", 9, names, MODELS, lambda m: cfg["e9_N"], cfg, out=paths(cfg)["results"] / "e9_frequency.csv")
    return df
