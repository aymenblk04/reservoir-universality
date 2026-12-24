"""E0: ESP, contracting vs expanding (Prop. 4.1 and 5.2). Distance between two trajectories."""
import numpy as np
import pandas as pd

from src.reservoirs import SAS, haar_orthogonal
from src.runner import paths, seed_of

STEPS, N, R = 150, 50, 20


def run(cfg):
    rows, summ = [], []
    for r in range(R):
        seed = seed_of(0, r)
        rng = np.random.default_rng(seed)
        z = rng.uniform(-1, 1, STEPS)
        xa, xb = rng.normal(size=N), rng.normal(size=N)
        d0 = np.linalg.norm(xa - xb)
        for rho in (0.8, 1.05):  # linear reservoir A = rho * O
            O = haar_orthogonal(N, rng)
            c = rng.normal(size=N)
            xs, ys, d = xa, xb, []
            for t in range(STEPS):
                xs, ys = rho * O @ xs + c * z[t], rho * O @ ys + c * z[t]
                d.append(np.linalg.norm(xs - ys))
            rows += [dict(model=f"lin_rho{rho}", rho=rho, draw=r, seed=seed, t=t + 1, dist=v, dist0=d0) for t, v in enumerate(d)]
        for rho in (0.9, 1.1):
            s = SAS.random(N, rng, rho=rho, allow_expansive=rho >= 1, naive=True)  # naive Gaussian draw
            d = np.linalg.norm(s.states(z, xa) - s.states(z, xb), axis=1)
            sr = max(max(abs(np.linalg.eigvals(np.tensordot(s.fp(np.array([u]))[0], s.A, 1)))) for u in np.linspace(-1, 1, 41))
            summ.append(dict(experiment="E0", model=f"sas_rho{rho}", rho=rho, draw=r, sum_sigma_max=s.Mp_bound(),
                             max_spectral_radius_p=sr, log10_dist_slope_per_step=np.polyfit(np.arange(1, 16), np.log10(d[:15]), 1)[0],
                             final_dist=d[-1]))
            rows += [dict(model=f"sas_rho{rho}", rho=rho, draw=r, seed=seed, t=t + 1, dist=v, dist0=d0) for t, v in enumerate(d)]
    df = pd.DataFrame(rows)
    df.insert(0, "experiment", "E0")
    df.to_csv(paths(cfg)["results"] / "e0_esp.csv", index=False)
    pd.DataFrame(summ).to_csv(paths(cfg)["results"] / "e0_summary.csv", index=False)
    return df
