import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.special import gamma
from src import targets as T


@pytest.mark.parametrize("name", [k for k in T.TARGETS if k != "E4"])
def test_causal(name):
    z = np.random.default_rng(0).uniform(-1, 1, 7000 if "ARFIMA" in name else 400)
    z2 = z.copy()
    z2[300:] = np.random.default_rng(1).uniform(-1, 1, len(z) - 300)
    a, b = T.TARGETS[name](z), T.TARGETS[name](z2)
    assert np.allclose(a[:300], b[:300])
    assert not np.allclose(a[300:], b[300:])


def test_e4_causal_and_n1():
    Z = np.random.default_rng(0).uniform(-1, 1, (300, 5))
    Z2 = Z.copy()
    Z2[200:] = 0.3
    assert np.allclose(T.e4_target(Z)[:200], T.e4_target(Z2)[:200])
    z = Z[:, :1]
    assert np.allclose(T.e4_target(z), np.sin(lfilter([1], [1, -.8], z[:, 0])))


def test_arfima_psi_matches_gamma():
    d = 0.25
    j = np.arange(0, 50)
    ref = gamma(j + d) / (gamma(j + 1) * gamma(d))
    assert np.allclose(T.arfima_psi(d, 49), ref)
    z = np.random.default_rng(0).uniform(-1, 1, 200)
    psi = T.arfima_psi(d)
    direct = np.array([np.dot(psi[:t + 1], z[t::-1]) for t in range(200)])
    assert np.allclose(T.arfima(z, d), direct)


def test_narma_stability_and_rejection_mechanism():
    with pytest.raises(T.TargetDiverged):
        T.narma10(np.full(500, 2.0))  # s = 0.75, outside [0, 0.5]: must diverge and be detected
    rej = 0
    for s in range(200):
        try:
            assert np.all(np.isfinite(T.narma10(np.random.default_rng(s).uniform(-1, 1, 9600))))
        except T.TargetDiverged:
            rej += 1
    print("NARMA10 rejections out of 200 series of length 9600:", rej)
    assert rej <= 10  # more than 5% would have to be reported as a problem


def test_other_targets_bounded():
    z = np.random.default_rng(0).uniform(-1, 1, 20000)
    for n in ["SIN", "GARCH", "BILIN", "AR1", "SETAR_STATE", "SETAR_INPUT"]:
        assert np.max(np.abs(T.TARGETS[n](z))) < 50, n


def test_setar_garch_formulas():
    z = np.array([0.5, -0.5, 0.2])
    y = T.setar_input(z)
    assert y[0] == 0.5 and y[1] == pytest.approx(-0.5 * 0.5 - 0.5) and y[2] == pytest.approx(0.8 * y[1] + 0.2)
    assert T.garch(z)[0] == pytest.approx(0.1 + (3 * 0.05 * 0.25 + 0.8) * (0.1 / 0.15))
