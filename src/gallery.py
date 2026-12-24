"""All the colour figures and the animations, in parallel: `python run_all.py --gallery` (needs the CSV files of results/)."""
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from .animations import ANIMATIONS
from .clear_figures import FIGURES, STYLE


def _draw(f, cfg):
    with plt.rc_context(STYLE):
        f(cfg)


def make_all(cfg, only=""):
    Parallel(n_jobs=-1)(delayed(_draw)(f, cfg) for f in ANIMATIONS + FIGURES if only in f.__name__)
