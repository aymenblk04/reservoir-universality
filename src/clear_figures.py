"""Self-contained colour figures (PNG) for the README and figures/README.md: the title gives the result, the subtitle
gives the setting, every curve is named. The figures of the report are in report.py. Numbers come from results/*.csv;
the prediction plots retrain the reservoirs on the series of the experiments (same seeds)."""
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from . import stats as S
from .runner import make_data, make_reservoir, paths, seed_of
from .theory import sin_bound_degree, sin_bound_linear
from .train import LAMBDAS, add_bias, ridge_path, ridge_solve

BG, EMBER, ICE, MINT = "#07080b", "#ff8a4c", "#74c0f5", "#7fe0b8"  # ember: random SAS, ice: linear reservoir, as on the web page
INK, MUTED, GRID, BAND = "#eceef2", "#a4abb8", "#1b1f26", "#12151b"
RAMP = ["#8a4a2c", "#d2703f", "#ffc9a8"]  # ordered values of N, small to large
E2_TARGETS = ["SIN", "NARMA10", "GARCH", "BILIN", "SETAR_STATE", "AR1"]  # order used to draw the series of E2
for f in ("Regular", "Bold"):  # Geist, the font of the web page, see fonts/LICENSE
    font_manager.fontManager.addfont(Path(__file__).parent / "fonts" / f"ReservoirSans-{f}.ttf")
STYLE = {"font.family": ["Reservoir Sans", "DejaVu Sans"], "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13, "axes.titleweight": "bold",
         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#59616f",
         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
         "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": BG, "axes.facecolor": BG}


def num(v, _=None):
    return f"{v:,.0f}" if v >= 1 else f"{v:g}"


def header(fig, title, sub, width=105, top=0.80):
    """Title and subtitle at a fixed distance from the top edge; the axes start below `top`."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.14 / h, title, fontsize=18, weight="bold", va="top")
    fig.text(0.012, 1 - 0.50 / h, "\n".join(textwrap.wrap(sub, width)), fontsize=12.5, color=MUTED, va="top", linespacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, top))


def curve(ax, x, y, lo, hi, color, label=None, hollow=False, ls="-"):
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=7, mfc=BG if hollow else color, mec=color, mew=1.8, label=label)


def error_axis(ax, lo=0.004, hi=2.4, words=True, bottom=False, left=False):
    """Log scale, shaded band where the target is learned, dashed line at 1. bottom / left: where to write 'learned'."""
    ax.set_yscale("log"); ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator([v for v in (0.001, 0.01, 0.05, 0.1, 1) if v >= lo])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(num))
    ax.axhspan(lo, 0.05, color=BAND, zorder=0, lw=0); ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    if words:
        ax.text(0.02 if left else 0.98, lo * 1.08 if bottom else 0.045, "learned: error below 0.05", transform=ax.get_yaxis_transform(),
                ha="left" if left else "right", va="bottom" if bottom else "top", fontsize=9.5, color="#a4abb8")
        ax.text(0.98, 1.25, "no better than a constant", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9.5, color=MUTED)


def log_x(ax, ticks, label):
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(num)); ax.set_xlabel(label)


def read(cfg, name):
    return pd.read_csv(paths(cfg)["results"] / name)


def gm(cfg, df, by, xs, **sel):
    """Geometric mean of the test NMSE over the draws and its 95% bootstrap interval, for each value of `by`."""
    for k, v in sel.items():
        df = df[df[k] == v]
    P = df.pivot(index="draw", columns=by, values="nmse_test").reindex(columns=xs)
    return tuple(10 ** v for v in S.boot_ci(np.log10(np.clip(P.values, 1e-16, None)), cfg["B"]))


def save(cfg, fig, name):
    d = paths(cfg)["figures"] / "explained"
    d.mkdir(exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=170); plt.close(fig)


# ------------------------------------------------------------------ predictions
def predict(res, data, j, wash):
    """Prediction on the test series of target j, ridge penalty chosen on the validation series. Returns y, yhat, NMSE."""
    X, Y = [add_bias(res.states(z)[wash:]) for z in data["z"]], [y[wash:, j:j + 1] for y in data["Y"]]
    f = ridge_path(X[0], Y[0], X[1], Y[1], X[2], Y[2])
    i = f["best"][0]
    return Y[2][:, 0], (X[2] @ ridge_solve(X[0], Y[0], LAMBDAS[i]))[:, 0], f["te"][i, 0]


def e2_prediction(cfg, target, model, N, data=None, r=0):
    data = data or make_data(2, r, E2_TARGETS, cfg)
    return predict(make_reservoir(model, N, np.random.default_rng(seed_of(2, r, model, N, 1))), data, E2_TARGETS.index(target), cfg["washout"])


# ------------------------------------------------------------------ figures
def fig_overview(cfg):
    N, e2, e3 = cfg["Ns"][-1], read(cfg, "e2_universality.csv"), read(cfg, "e3_limits.csv")
    rows = [(e2, "GARCH", "GARCH\n(volatility model)"), (e2, "NARMA10", "NARMA10\n(standard benchmark)"),
            (e2, "SETAR_STATE", "Threshold on the state\n(continuous)"), (e3, "SETAR_INPUT", "Threshold on the input\n(discontinuous)"),
            (e2, "SIN", "sin(3u)\n(fast oscillation)")]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for i, (df, t, _) in enumerate(rows):
        s, l = (gm(cfg, df, "N", [N], target=t, model=m)[0][0] for m in ("sas_d1", "lin"))
        ax.plot([s, l], [i, i], color="#3a404b", lw=2.5, zorder=1)
        ax.scatter(l, i, s=120, fc=BG, ec=ICE, lw=2.2, zorder=3, label="linear reservoir" if i == 0 else None)
        ax.scatter(s, i, s=60 if abs(np.log(s / l)) < 0.05 else 120, color=EMBER, zorder=4, label="random SAS" if i == 0 else None)
        ax.annotate(f"{s:.2g}" if s < 0.95 else "1.0", (s, i), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=10, bbox=dict(fc=BG, ec="none", pad=0.8) if s > 0.95 else None)
        if abs(np.log(s / l)) > 0.05:
            ax.annotate(f"{l:.2g}" if l < 0.95 else "1.0", (l, i), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=10, bbox=dict(fc=BG, ec="none", pad=0.8) if l > 0.95 else None)
    ax.set_xscale("log"); ax.set_xlim(0.005, 1.6); ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.axvspan(0.005, 0.05, color=BAND, zorder=0, lw=0); ax.axvline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.05, 0.1, 1])); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FuncFormatter(num))
    ax.set_yticks(range(len(rows)), [r[2] for r in rows]); ax.tick_params(axis="y", colors=INK, length=0); ax.grid(axis="y", visible=False)
    ax.set_xlabel("test error (0: perfect, 1: no better than a constant)")
    ax.text(0.0053, len(rows) - 0.56, "learned: error below 0.05", fontsize=9.5, color="#a4abb8", va="bottom")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.1, handletextpad=0.3)
    header(fig, "A random SAS learns three of the five targets, the linear reservoir none",
           f"Test error with N = {N} neurons, average over {cfg['R']} random reservoirs. Only the output layer is trained.")
    save(cfg, fig, "01_overview")


def fig_error_vs_N(cfg):
    e2, Ns = read(cfg, "e2_universality.csv"), cfg["Ns"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    for i, (ax, t, tt) in enumerate(zip(axs, ["GARCH", "NARMA10", "SIN"], ["GARCH: learned from N = 40", "NARMA10: learned from N = 320", "sin(3u): never learned"])):
        curve(ax, Ns, *gm(cfg, e2, "N", Ns, target=t, model="lin"), ICE, "linear reservoir", True)
        curve(ax, Ns, *gm(cfg, e2, "N", Ns, target=t, model="sas_d1"), EMBER, "random SAS")
        error_axis(ax, words=i == 0); log_x(ax, [5, 20, 80, 320], "number of neurons N"); ax.set_title(tt, fontsize=11.5)
    axs[0].set_ylabel("test error"); axs[0].legend(loc="lower left", bbox_to_anchor=(0, 0.06))
    axs[2].text(0.5, 0.60, "the two curves coincide", transform=axs[2].transAxes, ha="center", color=MUTED)
    header(fig, "More neurons help, but not on every target",
           f"Test error against the size of the reservoir. Points: average over {cfg['R']} random reservoirs; bands: 95% bootstrap intervals.", 130, 0.84)
    save(cfg, fig, "02_error_against_size")


def fig_predictions(cfg, n=90):
    N, data = cfg["Ns"][-1], make_data(2, 0, E2_TARGETS, cfg)
    fig, axs = plt.subplots(3, 1, figsize=(12, 8.6), sharex=True)
    for ax, t, tt in zip(axs, ["GARCH", "NARMA10", "SIN"], ["GARCH", "NARMA10", "sin(3u)"]):
        y, sas, es = e2_prediction(cfg, t, "sas_d1", N, data)
        _, lin, el = e2_prediction(cfg, t, "lin", N, data)
        ax.plot(y[:n], color="#59616f", lw=5, solid_capstyle="round", label="true value")
        ax.plot(lin[:n], color=ICE, lw=1.8, ls=(0, (4, 1.5)), label="linear reservoir"); ax.plot(sas[:n], color=EMBER, lw=1.8, label="random SAS")
        ax.set_title(f"{tt}     error: SAS {es:.2g}, linear {el:.2g}", fontsize=11.5); ax.set_ylabel("output"); ax.set_xlim(0, n - 1)
    axs[0].legend(loc="lower right", ncol=3, bbox_to_anchor=(1, 1.0), borderaxespad=0.1); axs[-1].set_xlabel("time step of the test series")
    header(fig, "What the predictions look like",
           f"First {n} steps of a test series never seen in training, one random reservoir with N = {N} neurons. The errors are computed on the whole test series.", 125, 0.90)
    save(cfg, fig, "03_predictions")


def fig_threshold(cfg):
    e3, Ns = read(cfg, "e3_limits.csv"), cfg["Ns"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 5), width_ratios=[1, 1, 1.35])
    v = np.linspace(-1, 1, 401)
    axs[0].plot(v, np.where(v > 0, 0.8, -0.5) * v, color=MINT, lw=2.5); axs[0].set_title("Threshold on the state: no jump", fontsize=11.5)
    axs[0].set_xlabel("previous output"); axs[0].set_ylabel("next output (input = 0)"); axs[0].set_ylim(-1, 1)
    neg, pos = v[v <= 0], v[v > 0]
    axs[1].plot(neg, -0.5 + neg, color=EMBER, lw=2.5); axs[1].plot(pos, 0.8 + pos, color=EMBER, lw=2.5)
    axs[1].plot(0, -0.5, "o", color=EMBER, ms=8); axs[1].plot(0, 0.8, "o", mfc=BG, mec=EMBER, mew=2, ms=8)
    axs[1].annotate("", (0, 0.7), (0, -0.4), arrowprops=dict(arrowstyle="<->", color=MUTED)); axs[1].text(0.06, 0.1, "jump of 1.3", color=MUTED)
    axs[1].set_title("Threshold on the input: a jump", fontsize=11.5); axs[1].set_xlabel("input"); axs[1].set_ylabel("next output (previous output = 1)")
    curve(axs[2], Ns, *gm(cfg, e3, "N", Ns, target="SETAR_INPUT", model="sas_d1"), EMBER, "threshold on the input")
    curve(axs[2], Ns, *gm(cfg, e3, "N", Ns, target="SETAR_STATE", model="sas_d1"), MINT, "threshold on the state", True)
    error_axis(axs[2], 0.012, bottom=True); log_x(axs[2], [5, 20, 80, 320], "number of neurons N"); axs[2].set_ylabel("test error of the random SAS")
    axs[2].legend(loc="lower left", bbox_to_anchor=(0, 0.07)); axs[2].set_title("Only the first one is learned", fontsize=11.5)
    header(fig, "A jump in the input breaks fading memory, and the error stays high",
           "Both models multiply the previous output by 0.8 or -0.5; only the variable compared with 0 changes. The jump rules out a uniform approximation. "
           "The remaining error also comes from the low degree and from the random draw (report, Appendix A.4).", 140, 0.80)
    save(cfg, fig, "04_threshold")


def fig_echo_state(cfg):
    e0 = read(cfg, "e0_esp.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, a, b, tt in [(axs[0], "lin_rho0.8", "lin_rho1.05", "Linear reservoir"), (axs[1], "sas_rho0.9", "sas_rho1.1", "Random SAS (Gaussian draw)")]:
        for mod, col, ls in [(b, ICE, "-"), (a, EMBER, "-")]:
            P = e0[(e0.model == mod) & (e0.t <= 100)].pivot(index="draw", columns="t", values="dist").clip(lower=1e-17)
            ax.fill_between(P.columns, P.quantile(0.025), P.quantile(0.975), color=col, alpha=0.18, lw=0)
            ax.plot(P.columns, P.median(), ls, color=col, lw=2.2, label=f"bound on the gain: {mod.split('rho')[1]}")
        ax.set_yscale("log"); ax.set_xlabel("time step"); ax.set_title(tt, fontsize=11.5); ax.legend(loc="upper right", bbox_to_anchor=(1, 0.8))
    axs[0].set_ylabel("distance between the two states")
    axs[1].text(40, 3e-15, "floating-point precision", color=MUTED, fontsize=9.5)
    header(fig, "The reservoir forgets its initial state",
           "Same input, two different initial states. A gain below 1 guarantees that the distance vanishes. Above 1 there is no guarantee: the linear reservoir "
           "diverges, but the random SAS still forgets. Lines: median over 20 draws; bands: 95% of the draws.", 130, 0.80)
    save(cfg, fig, "05_echo_state")


def fig_frequency(cfg):
    e9, W, N = read(cfg, "e9_frequency.csv"), cfg["e9_omega"], cfg["e9_N"][-1]
    names = {f"SINW_{w:g}": w for w in W}
    e9 = e9[e9.N == N].assign(omega=e9.target.map(names))
    g = np.linspace(W[0], W[-1], 120)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.2), sharey=True)
    for i, (ax, m, col, tt, b) in enumerate(zip(axs, ["lin", "sas_d1", "sas_p4q5"], [ICE, EMBER, MINT], ["Linear reservoir", "Random SAS, degrees (1, 2)", "Random SAS, degrees (4, 5)"],
                                                [sin_bound_linear, lambda w: sin_bound_degree(w, 2), lambda w: sin_bound_degree(w, 5)])):
        curve(ax, W, *gm(cfg, e9, "omega", W, model=m), col, "random reservoir", m == "lin")
        if b(W[-1]) > 0.0003:
            ax.plot(g, [max(b(w), 1e-9) for w in g], color=INK, lw=1.8, ls=(0, (5, 2)), label="best possible (theory)")
        else:
            ax.text(0.97, 0.13, "best possible (theory):\nbelow 0.0003 everywhere", transform=ax.transAxes, ha="right", fontsize=10)
        error_axis(ax, 0.0003, words=i == 0); ax.set_xlabel("frequency ω of the target sin(ω u)"); ax.set_title(tt, fontsize=11.5)
        ax.legend(loc="lower right", fontsize=10)
    axs[0].set_ylabel("test error")
    header(fig, "Fast oscillations: the random draw fails long before the theory does",
           f"Target sin(ω u), where u is an autoregression of the input, N = {N} neurons. Dashed: smallest error of any model of the same degree in each input, computed exactly. "
           "The gap between a curve and its dashed line is the price of the random draw (and of a finite N).", 140, 0.80)
    save(cfg, fig, "06_frequency")


NICE = {"GARCH": "GARCH", "NARMA10": "NARMA10", "SETAR_STATE": "Threshold on the state", "SIN1": "sin(u)", "SIN": "sin(3u)"}


def fig_draw(cfg):
    e10, sh = read(cfg, "e10_draw.csv"), cfg["e10_share"]
    fig, axs = plt.subplots(1, 5, figsize=(16, 5), sharey=True)
    for i, (ax, t) in enumerate(zip(axs, NICE)):
        for N, c in zip(cfg["e10_N"], (RAMP[0], RAMP[2])):
            curve(ax, sh, *gm(cfg, e10, "share", sh, target=t, N=N), c, f"N = {N}")
        error_axis(ax, 0.0008, words=i == 4); ax.axvline(0.15, color=MUTED, lw=1, ls=":"); ax.set_title(NICE[t], fontsize=11.5); ax.set_xticks([0, 0.3, 0.6, 0.9])
    axs[0].legend(loc="lower right"); axs[0].set_ylabel("test error"); axs[2].set_xlabel("size of the input-dependent matrix A₁  (A₀ has size 0.95 minus this value)")
    axs[0].annotate("value used\nin the report", (0.15, 0.0009), xytext=(6, 2), textcoords="offset points", fontsize=9.5, color=MUTED)
    header(fig, "No single split of the matrices suits every target, and none learns sin(3u)",
           "State equation x(t) = (A₀ + z(t) A₁) x(t-1) + q(z(t)). The total size of A₀ and A₁ is fixed at 0.95, only its split changes. "
           f"Average over {cfg['R']} draws, bands: 95% bootstrap intervals.", 160, 0.82)
    save(cfg, fig, "07_random_draw")


def fig_sample_size(cfg):
    e11, Ts = read(cfg, "e11_sample_size.csv"), cfg["e11_T"]
    names = [t for t in NICE if t != "SIN"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    for i, (ax, t) in enumerate(zip(axs, names)):
        for N, c in zip(cfg["e11_N"], RAMP):
            curve(ax, Ts, *gm(cfg, e11, "T", Ts, target=t, N=N), c, f"N = {N}")
        error_axis(ax, 0.004, words=i == 2, bottom=True); log_x(ax, [500, 2000, 5000, 20000], "training steps T"); ax.set_title(NICE[t], fontsize=11.5)
        ax.axvline(5000, color=MUTED, lw=1, ls=":")
    axs[0].legend(loc="upper right", bbox_to_anchor=(1, 0.82)); axs[0].set_ylabel("test error")
    axs[1].annotate("value used\nin the report", (5000, 0.0045), xytext=(-5, 2), textcoords="offset points", ha="right", fontsize=9.5, color=MUTED)
    header(fig, "Beyond 5,000 training steps, more data hardly helps: the reservoir is the limit", f"Test error against the number of training steps, for three sizes of random SAS. Average over {cfg['R']} draws, bands: 95% bootstrap intervals.", 150, 0.84)
    save(cfg, fig, "08_sample_size")


def fig_least_squares(cfg):
    e5, Ns, T = read(cfg, "e5_least_squares.csv"), cfg["e5_N"], cfg["e5_T"]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    curve(ax, Ns, *gm(cfg, e5, "N", Ns, model="sas_d1_lam1e-10"), ICE, "almost no penalty (λ = 1e-10)", True)
    curve(ax, Ns, *gm(cfg, e5, "N", Ns, model="sas_d1"), EMBER, "penalty chosen on the validation series")
    error_axis(ax, 0.02, left=True); log_x(ax, [10, 50, 200, 500, 1000, 2000], "number of neurons N"); ax.set_ylabel("test error")
    ax.axvline(T, color=MUTED, lw=1, ls=":"); ax.annotate(f"N = T = {T}", (T, 0.022), xytext=(-5, 0), textcoords="offset points", ha="right", fontsize=9.5, color=MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.76))
    header(fig, "Ridge regression removes overfitting when N is close to T",
           f"Target sin(u), {T} training steps. Without a penalty, the error rises again when there are as many neurons as training steps. Average over {cfg['e5_R']} draws.", 110, 0.82)
    save(cfg, fig, "09_least_squares")


def fig_dimension(cfg):
    e4, ns, N = read(cfg, "e4_input_dim.csv"), cfg["e4_n"], cfg["e4_Nref"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y, lo, hi = gm(cfg, e4[e4.N == N], "n", ns)
    curve(ax, range(len(ns)), y, lo, hi, EMBER); error_axis(ax, 0.03); ax.set_xticks(range(len(ns)), ns)
    for i, v in enumerate(y):
        ax.annotate(f"{v:.2f}", (i, v), xytext=(0, -20), textcoords="offset points", ha="center")
    ax.set_xlabel("number of inputs n"); ax.set_ylabel("test error of the random SAS")
    header(fig, "With more inputs, the same reservoir predicts less well",
           f"Reservoir of fixed size, N = {N} neurons. The target mixes the past of all the inputs. Average over {cfg['R']} draws, band: 95% bootstrap interval.", 110, 0.82)
    save(cfg, fig, "10_input_dimension")


def fig_scales(cfg):
    d = read(cfg, "e12_scales.csv")
    W = [w for w in cfg["e9_omega"] if f"SINW_{w:g}" in set(d.target)]
    s = d[d.target.str.startswith("SINW")].assign(omega=lambda t: t.target.str[5:].astype(float))
    x = np.linspace(min(W), max(W) + 1e-9, 120)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, gridspec_kw=dict(width_ratios=[2.2, 1]))
    for m, c, lab in (("default", MUTED, "random, default scales"), ("scales", EMBER, "random, five scales tuned")):
        curve(ax, W, *gm(cfg, s, "omega", W, model=m), c, lab, m == "default")
        e, lo, hi = np.array([[v[0] for v in gm(cfg, d, "N", [cfg["e12_N"]], target=t, model=m)] for t in ("GARCH", "NARMA10") if t in set(d.target)]).T
        k = np.arange(len(e)) + (0.12 if m == "scales" else -0.12)
        bx.errorbar(k, e, [e - lo, hi - e], fmt="o", ms=9, color=c, mfc=BG if m == "default" else c, mew=1.8, lw=2)
    ax.plot(x, [sin_bound_degree(w, 2) for w in x], color=INK, ls="--", lw=1.8, label="smallest possible error")
    error_axis(ax, 0.001, words=False); error_axis(bx, 0.001, bottom=True); ax.set_xlabel("frequency \u03c9 of the target sin(\u03c9u)"); ax.set_ylabel("test error"); ax.legend(loc="lower right", bbox_to_anchor=(1, 0.02))
    bx.set_xticks(range(len(e)), ["GARCH", "NARMA10"][:len(e)]); bx.set_xlim(-0.6, len(e) - 0.4); bx.grid(axis="x", visible=False); bx.tick_params(axis="x", colors=INK)
    header(fig, "Tuning five scales always helps, but does not reach the limit",
           f"The directions of the random matrices are kept, only their five sizes are chosen on a validation series. N = {cfg['e12_N']}, average over {cfg['R']} draws, bands: 95% bootstrap intervals.", 130, 0.84)
    save(cfg, fig, "11_five_scales")


FIGURES = (fig_overview, fig_error_vs_N, fig_predictions, fig_threshold, fig_echo_state, fig_frequency, fig_draw, fig_sample_size, fig_least_squares, fig_dimension, fig_scales)
