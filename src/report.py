"""Figures (PDF, uniform style from plotstyle), rates table (LaTeX + CSV). Every number comes from results/*.csv."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterSciNotation

from . import stats as S
from .plotstyle import BLACK, GREY, panel, plot_with_ci, point_with_ci, save, plt
from .runner import paths
from .targets import FMP


def _read(cfg, name):
    return pd.read_csv(paths(cfg)["results"] / name)


def cv(cfg, df, target, model, Ns, seed=0, col="nmse_test"):
    """Geometric-mean test NMSE over draws and its 95% bootstrap CI, on the natural scale."""
    m, lo, hi = S.boot_ci(S.log_curves(df, target, model, Ns, col), cfg["B"], seed)
    return 10 ** m, 10 ** lo, 10 ** hi


def logaxes(ax, xlabel="N", ylabel="test NMSE"):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.margins(y=0.15)
    ax.yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(0.5, 0.15)))  # tick labels on short ranges


def pair(ax, df, cfg, Ns, black, grey, dyb=0, dyg=0, margin=6, col="nmse_test"):
    """black / grey = (target, model, label)."""
    for (t, m, lab), colr, hol, dy in [(grey, GREY, True, dyg), (black, BLACK, False, dyb)]:
        plot_with_ci(ax, Ns, *cv(cfg, df, t, m, Ns, col=col), color=colr, hollow=hol, label=lab, dy=dy)
    logaxes(ax); ax.set_xlim(Ns[0], Ns[-1] * margin)


# ---------------------------------------------------------------- main figures
def fig1(cfg):
    """SAS against linear reservoir at N = 160 on GARCH, NARMA10, AR(1) (E2) and threshold on the input (E3)."""
    Nf = 160
    e2, e3 = _read(cfg, "e2_universality.csv"), _read(cfg, "e3_limits.csv")
    fig, ax = plt.subplots(figsize=(3.0, 1.9))
    cols = [(e2, "GARCH", "GARCH"), (e2, "NARMA10", "NARMA10"), (e2, "AR1", "AR(1)"), (e3, "SETAR_INPUT", "input threshold")]
    for i, (df, t, _) in enumerate(cols):
        for mod, off, grey in [("sas_d1", -0.13, False), ("lin", 0.13, True)]:
            y, lo, hi = (v[0] for v in cv(cfg, df, t, mod, [Nf]))
            point_with_ci(ax, i + off, y, lo, hi, GREY if grey else BLACK, grey)
    ax.set_yscale("log"); ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[2] for c in cols], rotation=30, ha="right", rotation_mode="anchor")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=c, mfc="white" if h else c, label=l)
                       for c, h, l in [(BLACK, False, "SAS"), (GREY, True, "linear")]],
              loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, handletextpad=0.2, borderaxespad=0)
    ax.set_xlim(-0.5, len(cols) - 0.5); ax.set_ylabel("test NMSE")
    save(fig, paths(cfg)["figures"] / "print" / "fig1_universality.pdf")


def fig2(cfg):
    """Row 1: L2 error (NMSE). Row 2: uniform error max|y - yhat| / std(y). Left: input threshold; right: ARFIMA."""
    e3, Ns = _read(cfg, "e3_limits.csv"), cfg["Ns"]
    fig, axs = plt.subplots(1, 2, figsize=(4.9, 1.9))
    pair(axs[0], e3, cfg, Ns, ("SETAR_INPUT", "sas_d1", "input"), ("SETAR_STATE", "sas_d1", "state"), 0, 0)
    pair(axs[1], e3, cfg, Ns, ("ARFIMA_0.4", "sas_d1", "ARFIMA"), ("AR1", "sas_d1", "AR(1)"), 0, 0)
    for ax, l in zip(axs, "ab"):
        panel(ax, l)
    save(fig, paths(cfg)["figures"] / "print" / "fig2_limits.pdf")


def e4_stats(cfg, thr=0.1):
    e4 = _read(cfg, "e4_input_dim.csv")
    out = []
    for n in sorted(e4.n.unique()):
        d = e4[e4.n == n]
        Ns = sorted(d.N.unique())
        L = np.log10(np.clip(d.pivot(index="draw", columns="N", values="nmse_test").values, 1e-16, None))
        f = lambda m: S.nstar(Ns, m, thr, interp=True)
        v = S.bootstrap(L, f, cfg["B"], seed=int(n))
        lo, hi = S.pct_ci(v)
        iref = Ns.index(cfg["e4_Nref"])
        m, mlo, mhi = S.boot_ci(L[:, [iref]], cfg["B"], int(n))
        out.append(dict(n=n, Nmax=max(Ns), nstar=f(L.mean(0)), lo=lo, hi=hi, censored_frac=float(np.mean(~np.isfinite(v))),
                        nmse_ref=10 ** m[0], nmse_ref_lo=10 ** mlo[0], nmse_ref_hi=10 ** mhi[0]))
    return pd.DataFrame(out)


def e5_stats(cfg):
    e5, tm = _read(cfg, "e5_least_squares.csv"), _read(cfg, "e5_timing.csv")
    g = tm.groupby("N").time_solve_s.median()
    big = g.index >= 100
    return e5, tm, float(np.polyfit(np.log10(g.index[big]), np.log10(g.values[big]), 1)[0])


def fig3(cfg):
    st = e4_stats(cfg)
    e5, tm, slope = e5_stats(cfg)
    T = cfg["e5_T"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(4.9, 1.9))
    plot_with_ci(a, st.n, st.nmse_ref, st.nmse_ref_lo, st.nmse_ref_hi)
    logaxes(a, "n", f"test NMSE at N = {cfg['e4_Nref']}")
    a.set_xticks(st.n); a.set_xticklabels(st.n.astype(int).astype(str)); a.minorticks_off()
    Ns = np.array(sorted(e5.N.unique()), float); hs = []
    for model, lab, col, hol in [("sas_d1_lam1e-10", r"$\lambda = 10^{-10}$", GREY, True), ("sas_d1", r"$\lambda$ optimised", BLACK, False)]:
        d = e5[e5.model == model]
        L = np.log10(np.clip(d.pivot(index="draw", columns="N", values="nmse_test").values, 1e-16, None))
        m, lo, hi = S.boot_ci(L, cfg["B"], 3)
        plot_with_ci(b, Ns / T, 10 ** m, 10 ** lo, 10 ** hi, color=col, hollow=hol)
        hs.append(Line2D([], [], color=col, marker="o", ms=4.5, mfc="white" if hol else col, label=lab))
    b.axvline(1, color=GREY, ls="--", lw=0.8)
    b.legend(handles=hs[::-1], loc="upper left", fontsize=8, handlelength=1.5, borderaxespad=0.1)
    logaxes(b, "N / T"); b.set_ylim(top=b.get_ylim()[1] * 3)
    rng = np.random.default_rng(0)
    pts = {}
    for N, g in tm.groupby("N").time_solve_s:
        v = g.values
        bm = np.median(v[rng.integers(0, len(v), (cfg["B"], len(v)))], axis=1)
        pts[N] = (np.median(v), *np.percentile(bm, [2.5, 97.5]))
    Nx = np.array(sorted(pts))
    y, lo, hi = (np.array([pts[N][i] for N in Nx]) for i in range(3))
    plot_with_ci(c, Nx, y, lo, hi)
    i0 = int(np.argmax(Nx >= 100))
    xr = np.array([Nx[i0], Nx[-1]], float)
    for k in (2, 3):
        c.plot(xr, y[i0] * (xr / xr[0]) ** k, "--", color=GREY, lw=0.8)
        c.annotate(f"$N^{k}$", (xr[-1], y[i0] * (xr[-1] / xr[0]) ** k), xytext=(4, 0), textcoords="offset points",
                   color=GREY, fontsize=8, va="center")
    logaxes(c, "N", "solve time (s)")
    c.set_xlim(right=Nx[-1] * 3)
    for ax, l in zip((a, b, c), "abc"):
        panel(ax, l)
    save(fig, paths(cfg)["figures"] / "print" / "fig3_dimension_and_cost.pdf")
    return st, slope


# ---------------------------------------------------------------- extras
def extras(cfg):
    ex = paths(cfg)["figures"] / "print"
    e0, e1, e2, e3 = (_read(cfg, f) for f in ("e0_esp.csv", "e1_prod.csv", "e2_universality.csv", "e3_limits.csv"))
    Ns = cfg["Ns"]
    # E0: distance between trajectories (median and 2.5-97.5% over draws), dashed reference rho^t
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    for ax, (m1, r1, m2, r2) in zip(axs, [("lin_rho0.8", 0.8, "lin_rho1.05", 1.05), ("sas_rho0.9", 0.9, "sas_rho1.1", 1.1)]):
        for mod, rho, col, hol in [(m2, r2, GREY, True), (m1, r1, BLACK, False)]:
            P = e0[e0.model == mod].pivot(index="draw", columns="t", values="dist")
            t = P.columns.values
            plot_with_ci(ax, t, P.median().values, P.quantile(0.025).values, P.quantile(0.975).values, col, hol,
                         label=f"rho = {rho}", markevery=25)
            ax.plot(t, P.iloc[:, 0].median() * rho ** t, "--", color="0.6", lw=0.7)
        ax.set_yscale("log"); ax.set_xlabel("t"); ax.set_ylabel("distance between trajectories"); ax.set_xlim(0, 200)
    for ax, l, tt in zip(axs, "ab", ["linear reservoir", "random SAS, naive draw"]):
        panel(ax, l, tt)
    save(fig, ex / "e0_esp.pdf")
    # E1: PROD
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for mod, col, hol, lab in [("lin", GREY, True, "linear"), ("sas_exact", BLACK, False, "SAS, N = 2")]:
        d = e1[e1.model == mod]
        L = np.log10(np.clip(d.pivot(index="draw", columns="N", values="nmse_test").values, 1e-16, None))
        m, lo, hi = S.boot_ci(L, cfg["B"], 1)
        plot_with_ci(ax, sorted(d.N.unique()), 10 ** m, 10 ** lo, 10 ** hi, col, hol, lab, ms=5)
    logaxes(ax)
    ax.set_xlim(1.5, 100 * 6)
    save(fig, ex / "e1_prod.pdf")
    # E2: all targets, SAS vs linear
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.2))
    for ax, t, l in zip(axs.ravel(), ["SIN", "NARMA10", "GARCH", "BILIN", "SETAR_STATE", "AR1"], "abcdef"):
        pair(ax, e2, cfg, Ns, (t, "sas_d1", "SAS"), (t, "lin", "linear"), 0, 0, margin=8)
        panel(ax, l, t)
    save(fig, ex / "e2_all_targets.pdf")
    # E2: control (naive Gaussian draw) and degree variants; reference = structured degree 1 (black)
    fig, axs = plt.subplots(3, 3, figsize=(6.9, 6.3))
    for row, t in zip(axs, ["GARCH", "NARMA10", "SIN"]):
        for ax, (m, lab) in zip(row, [("sas_naive_d1", "naive Gaussian"), ("sas_d2", "degree 2"), ("sas_d3", "degree 3")]):
            pair(ax, e2, cfg, Ns, (t, "sas_d1", "structured" if m == "sas_naive_d1" else "degree 1"), (t, m, lab), 9, -9, margin=25)
            if t == "SIN":
                ax.set_ylim(0.3, 3)
    for ax, l, t in zip(axs.ravel(), "abcdefghi", ["GARCH"] * 3 + ["NARMA10"] * 3 + ["SIN"] * 3):
        panel(ax, l, t)
    save(fig, ex / "e2_degree_and_control.pdf")
    # E3: other targets
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.4))
    for ax, t, l in zip(axs, ["SIGN", "ARFIMA_0.1", "ARFIMA_0.25"], "abc"):
        pair(ax, e3, cfg, Ns, (t, "sas_d1", "SAS"), (t, "lin", "linear"), 0, 0, margin=8)
        panel(ax, l, t)
    save(fig, ex / "e3_other_targets.pdf")
    # E4 N*(0.1) versus n, E5 train versus test
    st = e4_stats(cfg)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    a = axs[0]
    fin = st[np.isfinite(st.nstar)]
    plot_with_ci(a, fin.n, fin.nstar, fin.lo.replace(np.inf, np.nan), fin.hi.replace(np.inf, np.nan))
    cen = st[~np.isfinite(st.nstar)]
    a.plot(cen.n, cen.Nmax, "v", color=GREY, ms=5)
    if len(cen):
        a.annotate("N* > N_max", (cen.n.iloc[0], cen.Nmax.iloc[0]), xytext=(0, 8), textcoords="offset points", color=GREY, ha="center")
    logaxes(a, "n", "N*(0.1)")
    e5, _, _ = e5_stats(cfg)
    Nn = np.array(sorted(e5.N.unique()), float) / cfg["e5_T"]
    ax = axs[1]
    for col_name, col, hol, lab in [("nmse_train", GREY, True, "train"), ("nmse_test", BLACK, False, "test")]:
        L = np.log10(np.clip(e5[e5.model == "sas_d1"].pivot(index="draw", columns="N", values=col_name).values, 1e-16, None))
        m, lo, hi = S.boot_ci(L, cfg["B"], 4)
        plot_with_ci(ax, Nn, 10 ** m, 10 ** lo, 10 ** hi, col, hol, lab)
    logaxes(ax, "N / T", r"NMSE ($\lambda$ optimized)")
    ax.set_xlim(Nn[0], Nn[-1] * 3)
    for ax, l in zip(axs, "ab"):
        panel(ax, l)
    save(fig, ex / "e4_nstar_e5_train_test.pdf")


def rates(cfg):
    """alpha (+bootstrap CI, fit range), N*(0.05) (+CI), final NMSE, FMP status."""
    rows = []
    for fname, targets, models in [("e2_universality.csv", ["SIN", "NARMA10", "GARCH", "BILIN", "SETAR_STATE", "AR1"], ["sas_d1", "lin"]),
                                   ("e3_limits.csv", ["SETAR_INPUT", "ARFIMA_0.1", "ARFIMA_0.25", "ARFIMA_0.4", "SIGN"], ["sas_d1", "lin"])]:
        df, Ns = _read(cfg, fname), cfg["Ns"]
        if fname.startswith("e2"):
            for t in ["SIN", "GARCH"]:
                for mod in ["sas_d2", "sas_d3"]:
                    pass
        jobs = [(t, m) for t in targets for m in models] + (
            [(t, m) for t in ["SIN", "GARCH"] for m in ["sas_d2", "sas_d3"]] +
            [(t, "sas_naive_d1") for t in ["SIN", "NARMA10", "GARCH"]] if fname.startswith("e2") else [])
        for t, mod in jobs:
            L = S.log_curves(df, t, mod, Ns)
            m = L.mean(0)
            a, i0, i1 = S.alpha_fit(Ns, m)
            va = S.bootstrap(L, lambda x: S.alpha_fit(Ns, x)[0], cfg["B"], seed=1)
            vn = S.bootstrap(L, lambda x: S.nstar(Ns, x, 0.05), cfg["B"], seed=2)
            alo, ahi = S.pct_ci(va); nlo, nhi = S.pct_ci(vn)
            u = dict(ainf=np.nan, ainf_lo=np.nan, ainf_hi=np.nan, linf_first=np.nan, linf_final=np.nan, linf_lo=np.nan, linf_hi=np.nan)
            if "linf_test" in df and df[(df.target == t) & (df.model == mod)].linf_test.notna().all():
                U = S.log_curves(df, t, mod, Ns, "linf_test")
                vu = S.bootstrap(U, lambda x: S.slope_all(Ns, x), cfg["B"], seed=3)
                mu, lu, hu = S.boot_ci(U, cfg["B"], 5)
                u = dict(ainf=S.slope_all(Ns, U.mean(0)), ainf_lo=S.pct_ci(vu)[0], ainf_hi=S.pct_ci(vu)[1], linf_first=10 ** mu[0],
                         linf_final=10 ** mu[-1], linf_lo=10 ** lu[-1], linf_hi=10 ** hu[-1])
            rows.append(dict(**u, source=fname[:2], target=t, model=mod, alpha=a, alpha_lo=alo, alpha_hi=ahi, fit_Nmin=Ns[i0], fit_Nmax=Ns[i1],
                             nstar=S.nstar(Ns, m, 0.05), nstar_lo=nlo, nstar_hi=nhi, nmse_final_log10=m[-1], fmp=FMP[t]))
    r = pd.DataFrame(rows)
    r.to_csv(paths(cfg)["results"] / "rates.csv", index=False)
    return r


def _inf(x, nd=None):
    return r"$\infty$" if not np.isfinite(x) else (f"{x:g}" if nd is None else f"{x:.{nd}f}")


def table_tex(cfg, r):
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"target & model & FMP & $\alpha$ [95\% CI] & fit $N$ & $N^*(0.05)$ [95\% CI] & $\log_{10}$ NMSE \\", r"\midrule"]
    for x in r[~r.model.isin(["sas_d2", "sas_d3"])].itertuples():  # degree variants stay in rates.csv only
        name = x.target.replace("_", r"\_")
        mod = {"sas_d1": "SAS", "lin": "linear", "sas_d2": "SAS $d{=}2$", "sas_d3": "SAS $d{=}3$", "sas_naive_d1": "naive SAS"}[x.model]
        fmp = x.fmp.replace("no (J=5000: yes)", "no (trunc.)")
        lines.append(f"{name} & {mod} & {fmp} & {x.alpha:.2f} [{x.alpha_lo:.2f}, {x.alpha_hi:.2f}] & {x.fit_Nmin}--{x.fit_Nmax} & "
                     f"{_inf(x.nstar)} [{_inf(x.nstar_lo)}, {_inf(x.nstar_hi)}] & {x.nmse_final_log10:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (paths(cfg)["report"] / "table_rates.tex").write_text("\n".join(lines) + "\n")


def _key(*parts):
    """LaTeX macro names allow letters only: digits become letters, the rest is dropped."""
    return "".join(c if c.isalpha() else chr(ord("A") + int(c)) if c.isdigit() else "" for c in "".join(parts))


def macros(cfg, r, st, slope):
    """report/numbers.tex: every number quoted in sec_simulations.tex, read from the CSVs."""
    L = []
    def add(k, v):
        L.append(rf"\newcommand{{\{k}}}{{{v}}}")
    for x in r.itertuples():
        k = _key(x.target, x.model)
        add("al" + k, f"{x.alpha:.2f}"); add("alLo" + k, f"{x.alpha_lo:.2f}"); add("alHi" + k, f"{x.alpha_hi:.2f}")
        add("ns" + k, _inf(x.nstar)); add("nsLo" + k, _inf(x.nstar_lo)); add("nsHi" + k, _inf(x.nstar_hi))
        add("fin" + k, f"{x.nmse_final_log10:.2f}")
        if np.isfinite(x.ainf):
            add("ai" + k, f"{x.ainf:.2f}"); add("aiLo" + k, f"{x.ainf_lo:.2f}"); add("aiHi" + k, f"{x.ainf_hi:.2f}")
            add("lfFirst" + k, f"{x.linf_first:.2f}"); add("lf" + k, f"{x.linf_final:.2f}"); add("lfLo" + k, f"{x.linf_lo:.2f}"); add("lfHi" + k, f"{x.linf_hi:.2f}")
    for x in st.itertuples():
        k = _key(f"n{x.n}")
        add("nstarN" + k, _inf(x.nstar, 0)); add("nstarLoN" + k, _inf(x.lo, 0)); add("nstarHiN" + k, _inf(x.hi, 0)); add("nmseN" + k, f"{x.nmse_ref:.2f}")
    add("solveSlope", f"{slope:.2f}")
    p1 = _read(cfg, "e1_prod.csv")
    for m, g in p1.groupby("model"):
        add("prod" + _key(m), f"{g.nmse_test.mean():.3g}")
    ck = _read(cfg, "e1_checks.csv")
    add("exactErr", f"{ck.max_abs_error.max():.1e}")
    e5 = _read(cfg, "e5_least_squares.csv")
    for m, g in e5.groupby("model"):
        g = g.groupby("N").nmse_test.mean()
        add("ftMax" + _key(m), f"{g.max():.2f}"); add("ftMin" + _key(m), f"{g.min():.2f}"); add("ftAtMaxN" + _key(m), f"{g.iloc[-1]:.2f}")
    # extra checks quoted in the text
    from .reservoirs import EPS
    add("epsMargin", EPS)
    for e in ("e2", "e3"):
        rj = _read(cfg, f"rejections_{e}.csv"); add("nRej" + _key(e), len(rj))
    e0 = _read(cfg, "e0_summary.csv")
    for m, g in e0.groupby("model"):
        add("zeroSlope" + _key(m.replace(".", "p")), f"{g.log10_dist_slope_per_step.mean():.2f}")
        add("zeroFinal" + _key(m.replace(".", "p")), f"{g.final_dist.max():.0e}")
    for e, f in (("E2", "e2_universality.csv"), ("E3", "e3_limits.csv")):
        d = _read(cfg, f); d = d[d.model == "sas_d1"]
        add("gtOne" + _key(e), int((d.nmse_test > 1).sum())); add("allSas" + _key(e), len(d))
        add("gtOneMax" + _key(e), f"{d.nmse_test.max():.2f}")
    e3 = _read(cfg, "e3_limits.csv"); a = e3[(e3.target == "ARFIMA_0.4") & (e3.model == "sas_d1")]
    add("arfimaGtOne", int((a.nmse_test > 1).sum())); add("arfimaAll", len(a))
    d = _read(cfg, "e2_universality.csv"); d = d[(d.model == "sas_d1") & (d.target == "SIN")]
    add("sinMeanNmse", f"{d.nmse_test.mean():.3f}")
    d = _read(cfg, "e2_universality.csv"); d = d[(d.model == "sas_d1") & (d.target == "AR1")]
    add("arNmseMax", f"{d[d.N == d.N.max()].nmse_test.mean():.1e}")
    g = e5[e5.model == "sas_d1_lam1e-10"].groupby("N").nmse_test.mean(); add("ftArgminFixed", int(g.idxmin()))
    g = e5[e5.model == "sas_d1"].groupby("N").nmse_test.mean(); add("ftArgminOpt", int(g.idxmin()))
    add("condMax", f"{e5[e5.model == 'sas_d1_lam1e-10'].groupby('N').cond.mean().max():.0e}")
    for k, v in dict(R=cfg["R"], Ttrain=cfg["T_train"], Tval=cfg["T_val"], Ttest=cfg["T_test"], Bboot=cfg["B"], Rfive=cfg["e5_R"], Tfive=cfg["e5_T"]).items():
        add("cfg" + k, v)
    (paths(cfg)["report"] / "numbers.tex").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- E6 / E7
BOUND = {2: 0.160, 3: 0.097, 5: 0.069}  # lower bounds on the SETAR_INPUT NMSE, k = max(dp, dq) (report, Appendix B.4)


def tpt(df, col, **sel):
    """Student 95% CI on the mean of log10 over draws, returned on the natural scale: (geometric mean, lo, hi)."""
    d = df
    for k, v in sel.items():
        d = d[d[k] == v]
    L = np.log10(np.clip(d[col].values, 1e-16, None))
    m, h = S.t_ci(L)
    return 10 ** m, 10 ** (m - h), 10 ** (m + h)


def fig_degree(cfg):
    e6 = _read(cfg, "e6_degree.csv"); Nm = max(cfg["e6_N"]); ks = sorted(e6.k.unique())
    fig, ax = plt.subplots(figsize=(2.3, 1.9))
    for k in ks:
        y, lo, hi = tpt(e6, "nmse_test", target="SETAR_INPUT", N=Nm, k=k)
        point_with_ci(ax, k, y, lo, hi)
    ax.plot(ks, [BOUND[k] for k in ks], ":", color=GREY, lw=1.0, marker="_", ms=8, mew=1.2)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=BLACK, label=f"N = {Nm}"),
                       Line2D([], [], ls=":", color=GREY, label="bound")], loc="upper right", fontsize=8, handlelength=1.4,
              borderaxespad=0.1)
    ax.set_yscale("log"); ax.set_xticks(ks); ax.set_xlabel("k"); ax.set_ylabel("test NMSE")
    ax.set_xlim(1.5, 5.5); ax.margins(y=0.25); ax.set_ylim(top=ax.get_ylim()[1] * 1.8)
    save(fig, paths(cfg)["figures"] / "print" / "fig_degree.pdf")


def fig_cond(cfg):
    e6 = _read(cfg, "e6_degree.csv"); Ns = cfg["e6_N"]
    fig, ax = plt.subplots(figsize=(2.3, 1.9))
    hs = []
    for t, lab, col, hol in [("SETAR_STATE", "state", GREY, True), ("SETAR_INPUT", "input", BLACK, False)]:
        r = np.array([tpt(e6, "nmse_cond", target=t, N=N, k=2) for N in Ns]).T
        plot_with_ci(ax, Ns, *r, color=col, hollow=hol)
        hs.append(Line2D([], [], color=col, marker="o", ms=4.5, mfc="white" if hol else col, label=lab))
    ax.legend(handles=hs[::-1], loc="center right", fontsize=8, handlelength=1.5, borderaxespad=0.1)
    logaxes(ax, "N", "conditional NMSE"); ax.set_xticks(Ns); ax.set_xticklabels(map(str, Ns)); ax.minorticks_off()
    ax.set_xlim(Ns[0] * 0.8, Ns[-1] * 1.25)
    save(fig, paths(cfg)["figures"] / "print" / "fig_cond.pdf")


def macros_e67(cfg):
    """Appends the deg*, cond*, linsq* macros (numbers read from e6_degree.csv, e7_linsq.csv) to report/numbers.tex."""
    L = []
    add = lambda k, v: L.append(rf"\newcommand{{\{k}}}{{{v}}}")
    e6, Ns6 = _read(cfg, "e6_degree.csv"), cfg["e6_N"]; Nm = max(Ns6)
    tn = dict(SETAR_INPUT="Input", SETAR_STATE="State", GARCH="Garch")
    for k in sorted(e6.k.unique()):
        kk = _key(f"k{k}")
        for t, nm in tn.items():
            for col, pre in (("nmse_test", "deg"), ("nmse_cond", "condk")):
                y, lo, hi = tpt(e6, col, target=t, N=Nm, k=k)
                add(f"{pre}{nm}{kk}", f"{y:.3f}"); add(f"{pre}Lo{nm}{kk}", f"{lo:.3f}"); add(f"{pre}Hi{nm}{kk}", f"{hi:.3f}")
        d = e6[(e6.target == "SETAR_INPUT") & (e6.k == k)]
        means = d.groupby("N").nmse_test.apply(lambda v: 10 ** np.log10(v).mean())
        add(f"degBound{kk}", BOUND[k]); add(f"degMinMean{kk}", f"{means.min():.3f}")
        add(f"degMinDraw{kk}", f"{d.nmse_test.min():.3f}")
        add(f"degBelow{kk}", int((d.nmse_test < BOUND[k]).sum())); add(f"degAll{kk}", len(d))
        y, lo, hi = tpt(e6, "nmse_test", target="SETAR_INPUT", N=Nm, k=k)
        add(f"degRespected{kk}", "yes" if lo >= BOUND[k] else ("partly" if y >= BOUND[k] else "no"))
    add("degNmax", Nm); add("degNcond", int(e6.n_cond.mean()))
    for t, nm in (("SETAR_INPUT", "Input"), ("SETAR_STATE", "State")):  # conditional NMSE against N, degree (1,2)
        for N in Ns6:
            y, lo, hi = tpt(e6, "nmse_cond", target=t, N=N, k=2)
            add(f"cond{nm}{_key(f'N{N}')}", f"{y:.3f}"); add(f"condLo{nm}{_key(f'N{N}')}", f"{lo:.3f}"); add(f"condHi{nm}{_key(f'N{N}')}", f"{hi:.3f}")
        for k in sorted(e6.k.unique()):  # slope of log10 conditional NMSE on log10 N, bootstrap over draws
            d = e6[(e6.target == t) & (e6.k == k)]
            Lc = np.log10(np.clip(d.pivot(index="draw", columns="N", values="nmse_cond").values, 1e-16, None))
            v = S.bootstrap(Lc, lambda m: S.slope_all(Ns6, m), cfg["B"], seed=60 + k)
            lo, hi = S.pct_ci(v)
            add(f"condAlpha{nm}{_key(f'k{k}')}", f"{S.slope_all(Ns6, Lc.mean(0)):.2f}")
            add(f"condAlphaLo{nm}{_key(f'k{k}')}", f"{lo:.2f}"); add(f"condAlphaHi{nm}{_key(f'k{k}')}", f"{hi:.2f}")
    e7, Ns = _read(cfg, "e7_linsq.csv"), cfg["Ns"]
    for m, nm in (("linsq", "Linsq"), ("sas_d1", "Sas"), ("lin", "Lin")):
        Lc = S.log_curves(e7, "GARCH", m, Ns); mean = Lc.mean(0)
        a = S.alpha_fit(Ns, mean)[0]
        va = S.bootstrap(Lc, lambda x: S.alpha_fit(Ns, x)[0], cfg["B"], seed=71); vn = S.bootstrap(Lc, lambda x: S.nstar(Ns, x, 0.05), cfg["B"], seed=72)
        (alo, ahi), (nlo, nhi) = S.pct_ci(va), S.pct_ci(vn)
        y, lo, hi = tpt(e7[e7.target == "GARCH"], "nmse_test", model=m, N=Ns[-1])
        for k, v in dict(Alpha=f"{a:.2f}", AlphaLo=f"{alo:.2f}", AlphaHi=f"{ahi:.2f}", Ns=_inf(S.nstar(Ns, mean, 0.05)), NsLo=_inf(nlo), NsHi=_inf(nhi),
                         Nmse=f"{y:.3f}", NmseLo=f"{lo:.3f}", NmseHi=f"{hi:.3f}", Log=f"{mean[-1]:.2f}").items():
            add(f"linsq{k}{nm}", v)
    with open(paths(cfg)["report"] / "numbers.tex", "a") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- final report figures
def _curve_panel(ax, df, cfg, Ns, t, mod, color, hollow, label=None):
    y, lo, hi = cv(cfg, df, t, mod, Ns)
    plot_with_ci(ax, Ns, y, lo, hi, color=color, hollow=hollow, label=label)


def _thr_line(ax, text):
    ax.axhline(0.05, color=GREY, ls=(0, (1.5, 2.5)), lw=0.7, zorder=0)
    if text:
        ax.annotate("0.05", (1, 0.05), xycoords=ax.get_yaxis_transform(), xytext=(-2, 1.5), textcoords="offset points",
                    ha="right", va="bottom", color=GREY, fontsize=8)


def fig_regimes(cfg):
    """GARCH, NARMA10, sin(3u): SAS against linear reservoir, test NMSE against N, same vertical scale."""
    e2, Ns = _read(cfg, "e2_universality.csv"), cfg["Ns"]
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=True)
    for i, (ax, t, title) in enumerate(zip(axs, ["GARCH", "NARMA10", "SIN"], ["GARCH", "NARMA10", r"$\sin(3u_t)$"])):
        _curve_panel(ax, e2, cfg, Ns, t, "lin", GREY, True, "linear" if i == 0 else None)
        _curve_panel(ax, e2, cfg, Ns, t, "sas_d1", BLACK, False, "SAS" if i == 0 else None)
        logaxes(ax, "N", "test NMSE" if i == 0 else ""); ax.set_xlim(Ns[0], Ns[-1] * 8)
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        _thr_line(ax, i == 0)
        ax.set_title(title, fontsize=9, loc="left")
    save(fig, paths(cfg)["figures"] / "print" / "fig_regimes.pdf")


def fig_threshold(cfg):
    """SAS test NMSE against N, threshold on the input against threshold on the state (E3)."""
    e3, Ns = _read(cfg, "e3_limits.csv"), cfg["Ns"]
    fig, ax = plt.subplots(figsize=(2.4, 2.0))
    _curve_panel(ax, e3, cfg, Ns, "SETAR_STATE", "sas_d1", GREY, True, "state")
    _curve_panel(ax, e3, cfg, Ns, "SETAR_INPUT", "sas_d1", BLACK, False, "input")
    logaxes(ax); ax.set_xlim(Ns[0], Ns[-1] * 6)
    _thr_line(ax, True)
    save(fig, paths(cfg)["figures"] / "print" / "fig_threshold.pdf")


def macros_e8(cfg):
    """sinDeg* macros: test NMSE on sin(3u_t), SAS (4,5) from e8_sin_degree.csv against SAS (1,2) from e2_universality.csv."""
    e8, e2 = _read(cfg, "e8_sin_degree.csv"), _read(cfg, "e2_universality.csv")
    L = []
    for N in cfg["e6_N"]:
        for tag, d in (("PAQB", e2[(e2.target == "SIN") & (e2.model == "sas_d1")]), ("PDQE", e8)):
            y, lo, hi = tpt(d, "nmse_test", N=N)
            k = f"{tag}{_key(f'N{N}')}"
            for n, v in dict(Nmse=f"{y:.3f}", Lo=f"{lo:.3f}", Hi=f"{hi:.3f}", Min=f"{d[d.N == N].nmse_test.min():.3f}").items():
                L.append("\\newcommand{\\sinDeg" + n + k + "}{" + v + "}")
    f = paths(cfg)["report"] / "numbers.tex"
    old = [l for l in f.read_text().splitlines() if not l.startswith("\\newcommand{\\sinDeg")]
    f.write_text("\n".join(old + L) + "\n")


def make_all(cfg):
    fig1(cfg); fig2(cfg)
    st, slope = fig3(cfg)
    extras(cfg)
    r = rates(cfg)
    table_tex(cfg, r)
    macros(cfg, r, st, slope)
    fig_degree(cfg); fig_cond(cfg); macros_e67(cfg)
    fig_regimes(cfg); fig_threshold(cfg); macros_e8(cfg)
    st.to_csv(paths(cfg)["results"] / "e4_nstar.csv", index=False)
    pd.DataFrame([dict(solve_loglog_slope=slope)]).to_csv(paths(cfg)["results"] / "e5_slope.csv", index=False)
    return st, slope, r
