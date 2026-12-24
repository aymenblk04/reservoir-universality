"""E4: dimension n of the input (Remark 22). Multivariate SAS, N grid truncated for large n."""
import pandas as pd

from src.runner import paths, run_sweep


def run(cfg):
    d = paths(cfg)["results"]
    dfs = []
    for n in cfg["e4_n"]:
        Ns = [N for N in cfg["e4_N"] if n < 10 or N <= cfg["e4_Nmax_bign"]]
        df, _ = run_sweep("E4", 4, ["E4"], ["sas_multi"], lambda m: Ns, cfg, n=n)
        dfs.append(df)
        print(f"  E4 n={n} done", flush=True)
    df = pd.concat(dfs)
    df.sort_values(["n", "N", "draw"]).to_csv(d / "e4_input_dim.csv", index=False)
    return df
