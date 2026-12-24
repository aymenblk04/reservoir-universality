import numpy as np
import pytest

from src import targets as T
from src.reservoirs import SAS, smax
from src.runner import make_reservoir
from src.theory import sin_bound_degree, sin_bound_linear, sin_variance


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


def test_degree_bound_on_two_inputs(monkeypatch):
    # with two inputs only, compare with a direct least squares fit on all monomials z0^a z1^b, a, b <= 2
    import src.theory as th
    monkeypatch.setattr(th, "J", 2)
    g, w = np.polynomial.legendre.leggauss(40)
    a, b = (v.ravel() for v in np.meshgrid(g, g))
    W = np.sqrt(np.outer(w, w).ravel() / 4)
    y = np.sin(3 * (a + 0.8 * b))
    X = np.column_stack([a ** i * b ** j for i in range(3) for j in range(3)])
    e = W * y - (W[:, None] * X) @ np.linalg.lstsq(W[:, None] * X, W * y, rcond=None)[0]
    assert np.isclose((e @ e) / ((W * y) @ (W * y)), sin_bound_degree(3.0, 2), atol=1e-10)


def test_bounds_are_ordered():
    for w in (0.5, 1, 2, 3):
        b = [sin_bound_linear(w)] + [sin_bound_degree(w, d) for d in (1, 2, 5, 25)]
        assert all(x >= y - 1e-12 for x, y in zip(b, b[1:])) and abs(b[-1]) < 1e-8


def test_share_of_a1():
    a, b = (SAS.random(12, np.random.default_rng(3), **k) for k in ({}, {"share": 0.15}))
    assert np.array_equal(a.A, b.A) and np.array_equal(a.B, b.B)
    for s in (0.0, 0.5, 0.95):
        r = SAS.random(12, np.random.default_rng(3), share=s)
        assert np.isclose(smax(r.A[1]), s) and np.isclose(smax(r.A[0]), 0.95 - s)


def test_degree_model_name():
    r = make_reservoir("sas_p4q5", 6, np.random.default_rng(0))
    assert r.A.shape[0] == 5 and r.B.shape[0] == 6
