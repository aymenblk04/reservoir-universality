"""Uniform journal style: black = SAS (filled circle), grey = linear reservoir / witness (open circle).
No fills, no legend box: labels sit at the end of the curves. 95% bootstrap CI as thin dotted lines."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLACK, GREY = "black", "#555555"


def apply():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.3, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "pdf.fonttype": 42, "legend.frameon": False, "figure.dpi": 150,
    })


apply()


def _face(color, hollow):
    return "white" if hollow else color


def plot_with_ci(ax, x, y, lo, hi, color=BLACK, hollow=False, label=None, dx=5, dy=0, ha="left",
                 markevery=None, ms=4.5):
    """Solid line with markers, CI bounds as fine dotted lines of the same colour, label at the last point."""
    x = np.asarray(x, float)
    for b in (lo, hi):
        ax.plot(x, b, ":", color=color, lw=0.6)
    ax.plot(x, y, "-", color=color, lw=1.3, marker="o", ms=ms, mfc=_face(color, hollow), mec=color, mew=1.0,
            markevery=markevery)
    if label:
        ax.annotate(label, (x[-1], y[-1]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=color, annotation_clip=False)


def point_with_ci(ax, x, y, lo, hi, color=BLACK, hollow=False, label=None, dx=6, dy=0, ha="left"):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", color=color, mfc=_face(color, hollow), mec=color, mew=1.0,
                ms=5, capsize=2.5, elinewidth=0.9)
    if label:
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", color=color)


def panel(ax, letter, text=None):
    ax.set_title(f"({letter})" + (f" {text}" if text else ""), loc="left", fontsize=9)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
