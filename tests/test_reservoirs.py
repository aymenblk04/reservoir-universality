import numpy as np
import pytest
from src import targets as T
from src.reservoirs import (EPS, SAS, HypothesisError, LinearReservoir, bilin_sas, garch_sas,
                            prod_sas, product_sas, smax)


def rng(s=0):
    return np.random.default_rng(s)


def test_esp_contraction():
    s = SAS.random(30, rng(1))
    z = rng(2).uniform(-1, 1, 60)
    xa, xb = rng(3).normal(size=30), rng(4).normal(size=30)
    d = np.linalg.norm(s.states(z, xa) - s.states(z, xb), axis=1)
    d0 = np.linalg.norm(xa - xb)
    Mp = s.Mp_bound()
    assert Mp < 1
    assert np.all(d <= Mp ** np.arange(1, 61) * d0 * (1 + 1e-9))


def test_hypothesis_violation_is_error():
    s = SAS.random(10, rng(0))
    with pytest.raises(HypothesisError):
        SAS(s.A * 3, s.B, s.fp, s.fq).check_hypotheses(0.95)
    with pytest.raises(HypothesisError):
        SAS(s.A, s.B * 5, s.fp, s.fq).check_hypotheses(0.95)
    with pytest.raises(HypothesisError):
        SAS.random(10, rng(0), rho=1.1, naive=True)
    SAS.random(10, rng(0), rho=1.1, naive=True, allow_expansive=True)  # E0 only


def test_random_draw_satisfies_lemma15():
    for n, d in [(1, 1), (1, 2), (1, 3), (4, 1)]:
        s = SAS.random(20, rng(n + d), n=n, dp=d, dq=max(d, 2))
        assert abs(sum(smax(a) for a in s.A) - 0.95) < 1e-9 and s.Mq_bound() < 0.96
        assert s.Mp_bound() <= 0.95 * (1 + 1e-8) < 1 - EPS + 1e-12
        s = SAS.random(20, rng(n + d), n=n, dp=d, dq=max(d, 2), naive=True)
        assert abs(sum(smax(a) for a in s.A) - 0.9) < 1e-9


def test_structured_sas():
    s = SAS.random(30, rng(0), dp=3, dq=3)
    assert np.allclose(s.A[0] @ s.A[0].T, 0.64 * np.eye(30))          # A_0 = 0.8 O
    assert np.max(np.abs(np.linalg.eigvals(s.A[0]))) == pytest.approx(0.8)
    assert [smax(a) for a in s.A[1:]] == pytest.approx([0.05] * 3)     # 0.15 shared
    L = LinearReservoir.random(30, rng(0))
    assert np.allclose(L.A @ L.A.T, 0.81 * np.eye(30))


def test_product_construction_prop53():
    for seed in range(3):
        s1, s2 = SAS.random(4, rng(seed)), SAS.random(3, rng(seed + 10), dp=2)
        z = rng(5).uniform(-1, 1, 200)
        w1, w2 = rng(6).normal(size=4), rng(7).normal(size=3)
        y1, y2 = s1.states(z) @ w1, s2.states(z) @ w2
        s3 = product_sas(s1, s2)
        assert s3.N == 4 + 3 + 12
        y3 = s3.states(z)[:, 7:] @ np.kron(w1, w2)
        assert np.max(np.abs(y3 - y1 * y2)) < 1e-10


def test_garch_bilin_are_exact_sas():
    z = rng(0).uniform(-1, 1, 500)
    g = garch_sas()
    assert np.max(np.abs(g.states(z, g.x0)[:, 0] - T.garch(z))) < 1e-10
    b = bilin_sas()
    assert np.max(np.abs(b.states(z)[:, 0] - T.bilin(z))) < 1e-10
    assert b.Mp_bound() == pytest.approx(0.8)
    assert g.Mp_bound() == pytest.approx(0.95)


def test_prod_sas_n2_exact():
    z = rng(0).uniform(-1, 1, 300)
    s = prod_sas()
    assert np.max(np.abs(s.states(z)[:, 1] / s.gain - T.prod(z))) < 1e-12
    assert s.Mp_bound() < 1


def test_linear_reservoir_is_linear():
    r = LinearReservoir.random(20, rng(0))
    z1, z2 = rng(1).uniform(-1, 1, 100), rng(2).uniform(-1, 1, 100)
    assert np.allclose(r.states(2 * z1 + 3 * z2), 2 * r.states(z1) + 3 * r.states(z2))


def test_linear_cannot_do_prod_but_sas_can():
    from src.runner import fit_reservoir
    z = [rng(s).uniform(-1, 1, 1200) for s in (1, 2, 3)]
    data = dict(z=z, Y=[T.prod(x)[:, None] for x in z], names=["PROD"])
    lin = fit_reservoir(LinearReservoir.random(50, rng(0)), data, 200)
    ex = fit_reservoir(prod_sas(), data, 200)
    assert lin["te"][lin["best"][0], 0] > 0.9
    assert ex["te"][ex["best"][0], 0] < 1e-12


def test_orthogonal_is_haar_not_always_eigenvalue_one():
    from src.reservoirs import haar_orthogonal
    for N in (5, 10, 20, 41):
        hits = sum(np.min(abs(np.linalg.eigvals(haar_orthogonal(N, rng(k))) - 1)) < 1e-8 for k in range(30))
        assert hits == 0  # the old QR had eigenvalue +1 always
    O = haar_orthogonal(30, rng(0))
    assert np.allclose(O @ O.T, np.eye(30))


def test_linear_reservoir_cannot_trivially_reproduce_ar1():
    from src.runner import fit_reservoir
    z = [rng(s).uniform(-1, 1, 3200) for s in (1, 2, 3)]
    data = dict(z=z, Y=[T.ar1(x)[:, None] for x in z], names=["AR1"])
    f = fit_reservoir(LinearReservoir.random(20, rng(0)), data, 200)
    assert f["te"][f["best"][0], 0] > 1e-6  # was ~1e-15 with the biased orthogonal
