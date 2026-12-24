import numpy as np

from experiments.e6_degree import draw_sas
from src.reservoirs import EPS, LinearSqReservoir, smax
from src.train import nmse, ridge_path


def test_conditional_nmse_matches_manual():
    r = np.random.default_rng(0)
    X, Xv, Xt = (r.normal(size=(300, 5)) for _ in range(3))
    w = r.normal(size=(5, 1))
    Y, Yv, Yt = (a @ w + 0.3 * r.normal(size=(300, 1)) for a in (X, Xv, Xt))
    mask = r.uniform(size=300) < 0.1
    f = ridge_path(X, Y, Xv, Yv, Xt, Yt, mask=mask)
    i = f["best"][0]
    W = np.linalg.solve(X.T @ X + 10.0 ** (-10 + i) * np.eye(5), X.T @ Y)
    assert np.isclose(f["cte"][i, 0], np.mean((Yt - Xt @ W)[mask] ** 2) / np.var(Yt), rtol=1e-6)
    assert np.isclose(f["te"][i, 0], nmse(Yt, Xt @ W)[0], rtol=1e-6)


def test_linsq_matches_recursion():
    rng = np.random.default_rng(1)
    res = LinearSqReservoir.random(7, rng)
    assert np.allclose(np.linalg.norm(res.C, axis=0), 0.5) and abs(smax(res.A) - 0.9) < 1e-9
    z = rng.uniform(-1, 1, 50)
    x, X = np.zeros(7), []
    for zt in z:
        x = res.A @ x + res.C @ np.array([zt, zt * zt])
        X.append(x)
    assert np.allclose(res.states(z), np.array(X), atol=1e-12)


def test_e6_draws_satisfy_hypotheses():
    for dp, dq in [(1, 2), (2, 3), (4, 5)]:
        s = draw_sas(12, dp, dq, np.random.default_rng(dp))
        assert s.A.shape[0] == dp + 1 and s.B.shape[0] == dq + 1
        assert sum(smax(a) for a in s.A) <= 0.95 + 1e-8 and s.Mq_bound() < 1 - EPS
        assert np.isclose(sum(smax(a) for a in s.A[1:]), 0.15)
