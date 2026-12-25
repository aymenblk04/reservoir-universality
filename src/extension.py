"""Figures (PDF), table and numbers of report/extension.tex (E9 to E11), read from results/*.csv.
Redraw with `python -m src.extension`."""
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .clear_figures import gm, read
from .plotstyle import plot_with_ci, plt, save
from .runner import paths
from .theory import sin_bound_linear, sin_bound_sas

EMBER, ICE, INK, MUTED, RAMP = "#d9541a", "#2b7fc0", "#191c22", "#59616f", ("#f0a27c", "", "#a83808")  # the colours of the web page, darker for paper
NAMES = {"GARCH": "GARCH", "NARMA10": "NARMA10", "SETAR_STATE": "state threshold", "SIN1": r"$\sin(u_t)$", "SIN": r"$\sin(3u_t)$"}


def fmt(v):
    """Two significant digits; upper bound for negligible values."""
    if v < 1e-3:
        return r"$<0.001$"
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


def _axes(ax, first, lo):
    ax.set_yscale("log"); ax.set_ylim(lo, 2)
    ax.yaxis.set_major_locator(FixedLocator([v for v in (1e-3, 1e-2, 1e-1, 1) if v >= lo])); ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(0.05, color=MUTED, ls=(0, (1.5, 2.5)), lw=0.7, zorder=0)
    if first:
        ax.set_ylabel("test NMSE")


def e9(cfg):
    d = read(cfg, "e9_frequency.csv")
    return d.assign(omega=d.target.str.removeprefix("SINW_").astype(float))


def fig_frequency(cfg):
    W, d = cfg["e9_omega"], e9(cfg)
    d, g = d[d.N == cfg["e9_N"][-1]], np.linspace(W[0], W[-1], 100)
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=True)
    for i, (ax, m, t, b) in enumerate(zip(axs, ["lin", "sas_d1", "sas_p4q5"], ["linear", "SAS, degrees (1, 2)", "SAS, degrees (4, 5)"],
                                          [sin_bound_linear, lambda w: sin_bound_sas(w, 1, 2), lambda w: sin_bound_sas(w, 4, 5)])):
        plot_with_ci(ax, W, *gm(cfg, d, "omega", W, model=m), color=ICE if m == "lin" else EMBER, hollow=m == "lin")
        ax.plot(g, [max(b(w), 1e-12) for w in g], "--", color=INK, lw=0.9)
        _axes(ax, i == 0, 5e-4); ax.set_xlabel(r"$\omega$"); ax.set_title(t, fontsize=9, loc="left"); ax.set_xticks([1, 2, 3])
    save(fig, paths(cfg)["report"] / "fig_ext_frequency.pdf")


def _panels(cfg, df, by, xs, names, Ns, xlabel, lo, name, log, size):
    fig, axs = plt.subplots(1, len(names), figsize=size, sharey=True)
    for i, (ax, t) in enumerate(zip(axs, names)):
        for N, c, h in zip(Ns, (RAMP[0], RAMP[2]), (True, False)):
            plot_with_ci(ax, xs, *gm(cfg, df, by, xs, target=t, N=N), color=c, hollow=h, ms=3.5)
        _axes(ax, i == 0, lo); ax.set_title(NAMES[t], fontsize=8, loc="left"); ax.set_xlabel(xlabel)
        if log:
            ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([1000, 10000])); ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        else:
            ax.set_xticks([0, 0.5, 0.95], ["0", "0.5", "0.95"])
    save(fig, paths(cfg)["report"] / f"{name}.pdf")


def fig_split(cfg):
    _panels(cfg, read(cfg, "e10_draw.csv"), "share", cfg["e10_share"], list(NAMES), cfg["e10_N"], "$s$", 4e-3, "fig_ext_split", False, (6.3, 1.9))


def fig_length(cfg):
    names = [n for n in NAMES if n != "SIN"]
    _panels(cfg, read(cfg, "e11_sample_size.csv"), "T", cfg["e11_T"], names, (cfg["e11_N"][0], cfg["e11_N"][-1]), "$T$", 4e-3, "fig_ext_length", True, (6.3, 1.9))


def table(cfg):
    W, d = cfg["e9_omega"], e9(cfg)
    d = d[d.N == cfg["e9_N"][-1]]
    y = {m: gm(cfg, d, "omega", W, model=m)[0] for m in ("lin", "sas_d1", "sas_p4q5")}
    L = [r"\begin{tabular}{ccccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Linear} & \multicolumn{2}{c}{SAS, degrees $(1,2)$} & \multicolumn{2}{c}{SAS, degrees $(4,5)$} \\",
         r"$\omega$ & observed & smallest & observed & smallest & observed & smallest \\", r"\midrule"]
    for i, w in enumerate(W):
        L.append(f"{w:g} & {fmt(y['lin'][i])} & {fmt(sin_bound_linear(w))} & {fmt(y['sas_d1'][i])} & {fmt(sin_bound_sas(w, 1, 2))} & "
                 f"{fmt(y['sas_p4q5'][i])} & {fmt(sin_bound_sas(w, 4, 5))} \\\\")
    (paths(cfg)["report"] / "extension_table.tex").write_text("\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def numbers(cfg):
    m = {}
    d, W = e9(cfg), cfg["e9_omega"]
    d = d[d.N == cfg["e9_N"][-1]]
    s, h = gm(cfg, d, "omega", W, model="sas_d1")[0], gm(cfg, d, "omega", W, model="sas_p4q5")[0]
    m.update(extHighThree=fmt(h[W.index(3)]), extHighBoundThree=fmt(sin_bound_sas(3, 4, 5)), extSasOne=fmt(s[W.index(1)]), extSasTwo=fmt(s[W.index(2)]), extSasThree=fmt(s[W.index(3)]), extHighTwo=fmt(h[W.index(2)]),
             extBoundOne=fmt(sin_bound_sas(1, 1, 2)), extBoundTwo=fmt(sin_bound_sas(2, 1, 2)), extBoundThree=fmt(sin_bound_sas(3, 1, 2)))
    d, S = read(cfg, "e10_draw.csv"), cfg["e10_share"]
    y = {t: gm(cfg, d, "share", S, target=t, N=cfg["e10_N"][-1])[0] for t in NAMES}
    for t, k in (("NARMA10", "Narma"), ("SIN1", "SinOne"), ("GARCH", "Garch"), ("SETAR_STATE", "State"), ("SIN", "SinThree")):
        i = int(np.argmin(y[t]))
        m.update({f"extBest{k}": f"{S[i]:g}", f"extMin{k}": fmt(y[t][i]), f"extZero{k}": fmt(y[t][0]), f"extLast{k}": fmt(y[t][-1]), f"extRep{k}": fmt(y[t][S.index(0.15)])})
    m["extLastSmallest"] = fmt(min(v[-1] for v in y.values()))
    d, T = read(cfg, "e11_sample_size.csv"), cfg["e11_T"]
    c = {(t, N): gm(cfg, d, "T", T, target=t, N=N)[0] for t in NAMES if t != "SIN" for N in cfg["e11_N"]}
    a, b, big = T.index(5000), T.index(20000), cfg["e11_N"][-1]
    m["extMaxGain"] = f"{100 * max(1 - v[b] / v[a] for v in c.values()):.0f}"
    m["extNarmaShort"], m["extNarmaRef"], m["extNarmaLong"] = (fmt(c['NARMA10', big][k]) for k in (0, a, b))
    m["extNarmaSmallShort"], m["extNarmaSmallRef"] = (fmt(c['NARMA10', cfg["e11_N"][0]][k]) for k in (0, a))
    (paths(cfg)["report"] / "extension_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    return m


def make_all(cfg):
    fig_frequency(cfg); fig_split(cfg); fig_length(cfg); table(cfg)
    return numbers(cfg)


if __name__ == "__main__":
    from .config import FULL
    print(make_all(FULL))
