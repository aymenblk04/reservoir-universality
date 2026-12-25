import numpy as np
import pytest

from experiments.e12_scales import CAP, QNORM, _task, rescale, scales
from src.config import QUICK
from src.reservoirs import SAS
from src.runner import make_data


def test_scales_respect_the_constraints():
    for v in np.random.default_rng(0).normal(0, 6, (200, 4)):
        s = scales(v)
        assert (s >= 0).all() and s[0] + s[1] <= CAP + 1e-12 and s[2:].sum() == pytest.approx(QNORM)


def test_rescale_keeps_the_directions():
    base = SAS.random(12, np.random.default_rng(1))
    s = scales(np.array([1.0, 0.5, -1.0, 2.0]))
    r = rescale(base, s)
    assert [np.linalg.norm(a, 2) for a in r.A] == pytest.approx(s[:2]) and np.linalg.norm(r.B, axis=1) == pytest.approx(s[2:])
    for a, b in list(zip(base.A, r.A)) + list(zip(base.B, r.B)):
        assert np.sum(a * b) == pytest.approx(np.linalg.norm(a) * np.linalg.norm(b))


def test_the_choice_uses_validation_only():
    cfg = dict(QUICK, e12_N=12, e12_sobol=4, e12_nm=6)
    data = make_data(12, 0, ["GARCH"], cfg)
    a = _task(0, 0, data, cfg)
    data["Y"][2] = np.random.default_rng(0).normal(size=data["Y"][2].shape)  # another test series: same choice
    b = _task(0, 0, data, cfg)
    assert [r["s0"] for r in a] == [r["s0"] for r in b] and a[1]["nmse_val"] == b[1]["nmse_val"] <= a[0]["nmse_val"]
