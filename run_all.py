"""Regenerates everything. `python run_all.py --quick` (R=3, small T) runs in ~2 min."""
import argparse
import time

from experiments import e0_esp, e1_exact, e2_universality, e3_limits, e4_input_dim, e5_least_squares, e6_degree, e7_linsq, e8_sin_degree, e9_frequency, e10_draw, e11_sample_size, e12_scales
from src import gallery, report
from src.config import FULL, QUICK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="comma list, e.g. e2,e3")
    ap.add_argument("--gallery", action="store_true", help="only redraw the colour figures and the animations")
    a = ap.parse_args()
    cfg = QUICK if a.quick else FULL
    if a.gallery:
        return gallery.make_all(cfg)
    exps = dict(e0=e0_esp, e1=e1_exact, e2=e2_universality, e3=e3_limits, e4=e4_input_dim, e5=e5_least_squares, e6=e6_degree, e7=e7_linsq, e8=e8_sin_degree,
                e9=e9_frequency, e10=e10_draw, e11=e11_sample_size, e12=e12_scales)
    for k, m in exps.items():
        if a.only and k not in a.only.split(","):
            continue
        t0 = time.time()
        m.run(cfg)
        print(f"{k} done in {time.time() - t0:.0f}s", flush=True)
    if not a.only:
        report.make_all(cfg)
        gallery.make_all(cfg)
        print("figures and tables done")


if __name__ == "__main__":
    main()
