import numpy as np
from src import stats as S
from src.config import QUICK
from src.runner import make_data, seed_of
from src.train import nmse, ridge_path


def test_ridge_matches_lstsq_small_lambda():
    r = np.random.default_rng(0)
    X = r.normal(size=(400, 8))
    Y = X @ r.normal(size=(8, 2)) + 0.1 * r.normal(size=(400, 2))
    Xv, Xt = r.normal(size=(100, 8)), r.normal(size=(100, 8))
    Yv, Yt = Xv @ np.ones((8, 2)), Xt @ np.ones((8, 2))
    f = ridge_path(X, Y, Xv, Yv, Xt, Yt)
    W = np.linalg.lstsq(X, Y, rcond=None)[0]
    assert np.allclose(f["te"][0], nmse(Yt, Xt @ W), rtol=1e-6)
    assert np.allclose(f["tr"][0], nmse(Y, X @ W), rtol=1e-6)


def test_nmse_constant_predictor_is_one():
    y = np.random.default_rng(0).normal(size=(5000, 1)) * 3 + 2
    assert abs(nmse(y, np.full_like(y, y.mean()))[0] - 1) < 1e-12


def test_lambda_chosen_on_validation_only():
    r = np.random.default_rng(1)
    X, Xv, Xt = (r.normal(size=(60, 20)) for _ in range(3))
    w = r.normal(size=(20, 1))
    Y, Yv = X @ w + r.normal(size=(60, 1)), Xv @ w + r.normal(size=(60, 1))
    f1 = ridge_path(X, Y, Xv, Yv, Xt, Xt @ w)
    f2 = ridge_path(X, Y, Xv, Yv, Xt, r.normal(size=(60, 1)) * 100)  # corrupted test labels
    assert np.array_equal(f1["best"], f2["best"])


def test_splits_independent_and_deterministic():
    cfg = dict(QUICK)
    d1, d2 = make_data(1, 0, ["SIN"], cfg), make_data(1, 0, ["SIN"], cfg)
    assert all(np.array_equal(a, b) for a, b in zip(d1["z"], d2["z"]))
    assert not np.allclose(d1["z"][0][:300], d1["z"][1][:300])
    assert not np.allclose(d1["z"][1][:300], d1["z"][2][:300])
    assert len(d1["z"][0]) == 200 + cfg["T_train"] and len(d1["z"][2]) == 200 + cfg["T_test"]
    assert seed_of(1, 2, "lin", 5, 1) == seed_of(1, 2, "lin", 5, 1) != seed_of(1, 3, "lin", 5, 1)


def test_t_ci_coverage():
    r = np.random.default_rng(0)
    cover = 0
    for _ in range(400):
        m, h = S.t_ci(r.normal(5, 2, 20))
        cover += abs(m - 5) <= h
    assert 0.92 < cover / 400 < 0.98


def test_alpha_nstar_synthetic():
    Ns = np.array([5, 10, 20, 40, 80, 160, 320, 640])
    m = 1 - 0.8 * np.log10(Ns / 5)  # exact power law, alpha = 0.8
    a, i0, i1 = S.alpha_fit(Ns, m)
    assert abs(a - 0.8) < 1e-9 and (i0, i1) == (0, 7)
    a, i0, i1 = S.alpha_fit(Ns, np.maximum(m, -0.5))  # floor: fit stops at the floor
    assert abs(a - 0.8) < 1e-9 and i1 < 7
    assert S.nstar(Ns, m, 10 ** 0.5) == 40  # m <= 0.5 first holds at N=40 (crossing at N ~ 21)
    assert S.nstar(Ns, np.zeros(8), 0.05) == np.inf
    assert abs(S.nstar(Ns, m, 10 ** 0.5, interp=True) - 10 ** (np.log10(5) + 0.5 / 0.8)) < 1e-6


def test_bootstrap_ci_covers_alpha():
    Ns = np.array([5, 10, 20, 40, 80, 160])
    curves = 1 - 0.7 * np.log10(Ns / 5) + 0.05 * np.random.default_rng(0).normal(size=(20, 6))
    lo, hi = S.pct_ci(S.bootstrap(curves, lambda m: S.alpha_fit(Ns, m)[0], B=300))
    assert lo < 0.7 < hi
    assert S.pct_ci([1, 2, np.inf, np.inf])[1] == np.inf


def test_linf_constant_shift():
    import numpy as np
    from src.train import linf
    y = np.random.default_rng(0).standard_normal((500, 1))
    assert np.allclose(linf(y, y + 0.3), 0.3 / y.std())
