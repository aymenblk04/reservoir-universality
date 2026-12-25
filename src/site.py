"""Data of the web page (docs/results.json), read from results/*.csv: `python -m src.site`."""
import json
from pathlib import Path

from .clear_figures import gm, read
from .config import FULL
from .extension import e9
from .theory import sin_bound_degree, sin_bound_linear

SIZE = [("garch", "e2_universality.csv", "GARCH"), ("narma10", "e2_universality.csv", "NARMA10"), ("state", "e3_limits.csv", "SETAR_STATE"),
        ("input", "e3_limits.csv", "SETAR_INPUT"), ("sine", "e2_universality.csv", "SIN")]


def curve(x, v):
    return [[float(a)] + [float(f"{b:.4g}") for b in p] for a, *p in zip(x, *v)]


def main(cfg=FULL):
    Ns, W, d = cfg["Ns"], cfg["e9_omega"], e9(cfg)
    d = d[d.N == cfg["e9_N"][-1]]
    grid = [0.5 + 0.05 * i for i in range(51)]
    out = dict(size={k: {m: curve(Ns, gm(cfg, read(cfg, f), "N", Ns, target=t, model=c)) for m, c in (("sas", "sas_d1"), ("linear", "lin"))} for k, f, t in SIZE},
               frequency={m: curve(W, gm(cfg, d, "omega", W, model=c)) for m, c in (("sas", "sas_d1"), ("linear", "lin"))},
               limit=dict(sas=[[round(w, 2), float(f"{sin_bound_degree(w, 2):.4g}")] for w in grid], linear=[[round(w, 2), float(f"{sin_bound_linear(w):.4g}")] for w in grid]))
    e12 = read(cfg, "e12_scales.csv")
    e12 = e12[e12.target.str.startswith("SINW")].assign(omega=lambda t: t.target.str[5:].astype(float))
    out["scales"] = {k: curve(W, gm(cfg, e12, "omega", W, model=m)) for k, m in (("random", "default"), ("tuned", "scales"))}
    (Path(__file__).resolve().parents[1] / "docs" / "results.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
