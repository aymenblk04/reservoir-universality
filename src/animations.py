"""Animations (GIF) for the README and figures/README.md. One random reservoir each time, same seeds as the experiments."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.signal import lfilter

from matplotlib.colors import LinearSegmentedColormap

from .clear_figures import EMBER, E2_TARGETS, INK, MUTED, NICE, STYLE, error_axis, header, log_x
from .reservoirs import SAS
from .runner import make_data, make_reservoir, paths, seed_of
from .train import LAMBDAS, add_bias, ridge_path, ridge_solve

LIGHT = LinearSegmentedColormap.from_list("light", ["#07080b", "#3a2116", "#b55c30", "#ff8a4c", "#fff4ec"])  # light of a neuron, as on the web page


def fit_all(res, data, wash):
    """Test targets, test predictions and test NMSE for all the targets of `data` (penalty chosen on validation)."""
    X, Y = [add_bias(res.states(z)[wash:]) for z in data["z"]], [y[wash:] for y in data["Y"]]
    f = ridge_path(X[0], Y[0], X[1], Y[1], X[2], Y[2])
    P = np.column_stack([X[2] @ ridge_solve(X[0], Y[0][:, j], LAMBDAS[i]) for j, i in enumerate(f["best"])])
    return Y[2], P, f["te"][f["best"], np.arange(P.shape[1])]


def save(cfg, fig, update, frames, name, fps, hold=0):
    """The last frame is repeated `hold` times before the animation starts again."""
    d = paths(cfg)["figures"] / "animations"
    d.mkdir(exist_ok=True)
    seq = list(range(frames)) + [frames - 1] * hold
    FuncAnimation(fig, update, frames=seq, blit=False).save(d / f"{name}.gif", writer=PillowWriter(fps=fps), dpi=85)
    plt.close(fig)


def anim_reservoir(cfg, L=100, shown=24):
    """Input, states and output of a trained SAS on NARMA10, one time step per frame."""
    N, w, data = cfg["Ns"][-1], cfg["washout"], make_data(2, 0, E2_TARGETS, cfg)
    res = make_reservoir("sas_d1", N, np.random.default_rng(seed_of(2, 0, "sas_d1", N, 1)))
    Y, P, _ = fit_all(res, data, w)
    j = E2_TARGETS.index("NARMA10")
    z, y, p = data["z"][2][w:w + L], Y[:L, j], P[:L, j]
    X = res.states(data["z"][2])[w:w + L, :shown].T
    X = X / np.abs(X).max(1, keepdims=True)
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, height_ratios=[1, 1.7, 1.5])
    li, = axs[0].plot([], [], color=INK, lw=1.6, marker="o", ms=3); axs[0].set_ylim(-1.15, 1.15); axs[0].set_title("1. Input: a random number at each step", fontsize=11.5)
    M = np.full_like(X, np.nan)
    im = axs[1].imshow(M, aspect="auto", cmap=LIGHT, vmin=-1, vmax=1, extent=(-0.5, L - 0.5, shown, 0), interpolation="nearest")
    axs[1].grid(False); axs[1].set_yticks([]); axs[1].set_ylabel("neurons"); axs[1].set_title(f"2. State of the reservoir: {shown} of its {N} neurons (never trained)", fontsize=11.5)
    lt, = axs[2].plot([], [], color="#59616f", lw=5, label="true value"); lp, = axs[2].plot([], [], color=EMBER, lw=1.8, label="prediction")
    axs[2].set_ylim(min(y.min(), p.min()) - 0.03, max(y.max(), p.max()) + 0.03); axs[2].set_title("3. Output: a weighted sum of the neurons (the only trained part)", fontsize=11.5)
    axs[2].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, borderaxespad=0.1); axs[2].set_xlabel("time step"); axs[2].set_xlim(-0.5, L - 0.5)
    header(fig, "A reservoir computer at work", "Target: NARMA10, on a test series never seen in training. Dark to bright: low to high states, each neuron on its own scale.", 125, 0.88)

    def up(t):
        M[:, :] = np.nan; M[:, :t + 1] = X[:, :t + 1]; im.set_data(M)
        s = np.arange(t + 1)
        li.set_data(s, z[:t + 1]); lt.set_data(s, y[:t + 1]); lp.set_data(s, p[:t + 1])
    save(cfg, fig, up, L, "reservoir_at_work", 12, 24)


def anim_echo_state(cfg, L=60, K=10):
    """K trajectories of the same SAS, same input, different initial states: one neuron (left), spread of the states (right)."""
    rng = np.random.default_rng(seed_of(0, "animation"))
    s, z = SAS.random(50, rng), rng.uniform(-1, 1, L)
    x0 = rng.normal(size=(K, 50)) * 0.15
    T = np.stack([np.vstack([a, s.states(z, a)]) for a in x0])  # (K, L + 1, N)
    D = np.linalg.norm(T[:, None] - T[None], axis=-1).max((0, 1))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.4))
    m = np.abs(T[:, :, 0]).max() * 1.1
    a.set_xlim(0, L); a.set_ylim(-m, m); a.set_xlabel("time step"); a.set_ylabel("state of neuron 1"); a.set_title(f"{K} copies of the same reservoir", fontsize=11.5)
    tails = [a.plot([], [], color=c, lw=1.6)[0] for c in LIGHT(np.linspace(0.3, 1, K))]
    b.set_yscale("log"); b.set_xlim(0, L); b.set_ylim(D.min() / 3, D.max() * 5); b.set_xlabel("time step"); b.set_title("Largest distance between two copies", fontsize=11.5)
    b.plot(np.arange(L + 1), D[0] * 0.95 ** np.arange(L + 1), color=MUTED, lw=1.5, ls=(0, (4, 3)), label="guaranteed by the theory (0.95 per step)")
    ld, = b.plot([], [], color=EMBER, lw=2.4, label="observed"); b.legend(loc="lower left")
    header(fig, "Echo state property: the initial state is forgotten",
           "The copies receive the same input but start from different states. They end up on the same trajectory: the state depends on the input only.", 120, 0.83)

    def up(t):
        for l, x in zip(tails, T):
            l.set_data(np.arange(t + 1), x[:t + 1, 0])
        ld.set_data(np.arange(t + 1), D[:t + 1])
    save(cfg, fig, up, L + 1, "echo_state", 7, 14)


def anim_size(cfg, n=70):
    """Predictions of a SAS and its error as the number of neurons grows."""
    data, Ns, ts = make_data(2, 0, E2_TARGETS, cfg), cfg["Ns"], ["GARCH", "NARMA10", "SIN"]
    R = [fit_all(make_reservoir("sas_d1", N, np.random.default_rng(seed_of(2, 0, "sas_d1", N, 1))), data, cfg["washout"]) for N in Ns]
    fig, axs = plt.subplots(3, 2, figsize=(11.5, 8), width_ratios=[2.3, 1])
    lines = []
    for (a, b), t in zip(axs, ts):
        j = E2_TARGETS.index(t); y = R[0][0][:n, j]
        a.plot(y, color="#59616f", lw=5, label="true value"); lp, = a.plot([], [], color=EMBER, lw=2, label="random SAS"); a.set_xlim(0, n - 1)
        lo, hi = min(y.min(), *(r[1][:n, j].min() for r in R)), max(y.max(), *(r[1][:n, j].max() for r in R))
        a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)); a.set_title(NICE[t], fontsize=11.5)
        error_axis(b, 0.004, words=False); log_x(b, [5, 20, 80, 320], ""); b.set_xlim(4, 800); b.set_title("test error", fontsize=11.5)
        le, = b.plot([], [], color=EMBER, lw=2, marker="o", ms=6); lines.append((j, lp, le))
    axs[0, 1].text(4.4, 0.0045, "learned", fontsize=9.5, color="#a4abb8", va="bottom")
    axs[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, borderaxespad=0.1); axs[2, 0].set_xlabel("time step of the test series"); axs[2, 1].set_xlabel("number of neurons N")
    header(fig, "More neurons: two targets are learned, the third never is", "One random SAS of each size. Left: prediction on a test series. Right: error on the whole test series.", 120, 0.90)
    lab = fig.text(0.985, 1 - 0.14 / 8, "", fontsize=16, weight="bold", ha="right", va="top", color=EMBER)

    def up(k):
        for j, lp, le in lines:
            lp.set_data(np.arange(n), R[k][1][:n, j]); le.set_data(Ns[:k + 1], [r[2][j] for r in R[:k + 1]])
        lab.set_text(f"N = {Ns[k]}")
    save(cfg, fig, up, len(Ns), "more_neurons", 1, 2)


def anim_frequency(cfg, pts=700):
    """sin(omega u): predictions of one SAS against u, as omega grows."""
    W, N, w = np.arange(1, 13) / 4, cfg["Ns"][-1], cfg["washout"]
    data = make_data(9, 0, [f"SINW_{o:g}" for o in W], cfg)
    Y, P, E = fit_all(make_reservoir("sas_d1", N, np.random.default_rng(seed_of(9, 0, "sas_d1", N, 1))), data, w)
    u = lfilter([1.0], [1.0, -0.8], data["z"][2])[w:]
    g = np.linspace(u.min(), u.max(), 500)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.4), width_ratios=[1.6, 1])
    lt, = a.plot(g, g, color=INK, lw=2.2, label="target sin(ω u)"); sc = a.scatter(u[:pts], P[:pts, 0], s=9, color=EMBER, alpha=0.6, lw=0, label="prediction of the SAS")
    a.set_ylim(-1.7, 1.7); a.set_xlabel("u, an autoregression of the past inputs"); a.set_ylabel("output"); a.legend(loc="upper left", ncol=2)
    error_axis(b, min(0.0005, E.min() / 2), words=False); b.set_xlim(0, 3.15); b.set_xlabel("frequency ω"); b.set_title("test error", fontsize=11.5)
    le, = b.plot([], [], color=EMBER, lw=2, marker="o", ms=7); b.text(3.1, 0.045, "learned", ha="right", va="top", fontsize=9.5, color="#a4abb8")
    header(fig, "Why sin(3u) is not learned: the target oscillates too fast", f"One random SAS with N = {N} neurons, retrained for each frequency ω. The white curve is the target, each orange point is a prediction on the test series.", 125, 0.84)

    def up(k):
        lt.set_ydata(np.sin(W[k] * g)); sc.set_offsets(np.column_stack([u[:pts], P[:pts, k]])); le.set_data(W[:k + 1], E[:k + 1]); a.set_title(f"ω = {W[k]:.2f}", fontsize=13)
    save(cfg, fig, up, len(W), "frequency", 1.4, 3)


ANIMATIONS = (anim_reservoir, anim_echo_state, anim_size, anim_frequency)
