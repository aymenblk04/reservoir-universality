import numpy as np
import pandas as pd
import pytest

from src import targets as T
from src.reservoirs import SAS, smax
from src.runner import ROOT, make_reservoir
from src.theory import sin_bound_linear, sin_bound_sas, sin_variance


def test_sinw_matches_the_two_existing_sines():
    z = np.random.default_rng(0).uniform(-1, 1, 500)
    assert np.allclose(T.TARGETS["SINW_1"](z), T.sin1(z)) and np.allclose(T.TARGETS["SINW_3"](z), T.sin_t(z))


@pytest.mark.parametrize("omega", [0.5, 1.5, 3.0])
def test_sin_variance_and_linear_bound(omega):
    z = np.random.default_rng(1).uniform(-1, 1, 400_000)
    y = T.TARGETS[f"SINW_{omega:g}"](z)
    assert np.isclose(np.var(y), sin_variance(omega), rtol=0.02)
    X = np.column_stack([np.ones(len(z) - 40)] + [z[40 - j:len(z) - j] for j in range(40)])
    e = y[40:] - X @ np.linalg.lstsq(X, y[40:], rcond=None)[0]
    assert np.isclose(np.var(e) / np.var(y[40:]), sin_bound_linear(omega), atol=0.01)


@pytest.mark.parametrize("dp, dq", [(1, 2), (2, 2), (2, 3)])
def test_sas_bound_on_three_inputs(monkeypatch, dp, dq):
    # with three inputs only, compare with a least squares fit on all the monomials that a SAS of these degrees can produce
    import src.theory as th
    monkeypatch.setattr(th, "J", 3)
    g, w = np.polynomial.legendre.leggauss(16)
    Z = np.stack([v.ravel() for v in np.meshgrid(g, g, g, indexing="ij")], 1)
    W = np.sqrt(np.einsum("i,j,k->ijk", w, w, w).ravel() / 8)
    y = np.sin(2 * Z @ [1, 0.8, 0.64])
    X = []
    for J in range(3):  # p(z_0) ... p(z_{-J+1}) q(z_{-J})
        for k in np.ndindex(*[dp + 1] * J, dq + 1):
            X.append(np.prod(Z[:, :J + 1] ** np.array(k), axis=1))
    X = np.column_stack(X)
    e = W * y - (W[:, None] * X) @ np.linalg.lstsq(W[:, None] * X, W * y, rcond=None)[0]
    assert np.isclose((e @ e) / ((W * y) @ (W * y)), sin_bound_sas(2.0, dp, dq), atol=1e-10)


def test_bounds_are_ordered():
    for w in (0.5, 1, 2, 3):
        b = [sin_bound_linear(w)] + [sin_bound_sas(w, *d) for d in ((1, 1), (1, 2), (2, 2), (4, 5), (25, 25))]
        assert all(x >= y - 1e-12 for x, y in zip(b, b[1:])) and abs(b[-1]) < 1e-8


def test_no_reservoir_beats_the_bound():
    d = pd.read_csv(ROOT / "results" / "e12_scales.csv")
    for w in (1, 1.5, 2, 2.5, 3):
        assert d[d.target == f"SINW_{w:g}"].nmse_test.min() > 0.95 * sin_bound_sas(w, 1, 2)  # 5%: finite test series


def test_share_of_a1():
    a, b = (SAS.random(12, np.random.default_rng(3), **k) for k in ({}, {"share": 0.15}))
    assert np.array_equal(a.A, b.A) and np.array_equal(a.B, b.B)
    for s in (0.0, 0.5, 0.95):
        r = SAS.random(12, np.random.default_rng(3), share=s)
        assert np.isclose(smax(r.A[1]), s) and np.isclose(smax(r.A[0]), 0.95 - s)


def test_degree_model_name():
    r = make_reservoir("sas_p4q5", 6, np.random.default_rng(0))
    assert r.A.shape[0] == 5 and r.B.shape[0] == 6
