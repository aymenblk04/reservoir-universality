"""Causal targets: y[t] is a function of z[:t+1] only. Input z: (L,) (or (L,n) for E4)."""
import numpy as np
from scipy.signal import fftconvolve, lfilter

NARMA_BOUND = 10.0
J_ARFIMA = 5000


class TargetDiverged(Exception):
    pass


def prod(z):
    y = np.zeros_like(z)
    y[1:] = z[1:] * z[:-1]
    return y


def sin_t(z):
    return np.sin(3 * lfilter([1.0], [1.0, -0.8], z))  # sin(3 u_t), u_t = 0.8 u_{t-1} + z_t


def narma10(z):
    s = (z + 1) / 4
    L = len(z)
    y = np.zeros(L + 1)  # y[t] = y_t; target at t is y_{t+1}
    for t in range(L):
        s9 = s[t - 9] if t >= 9 else 0.0
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * y[max(0, t - 9):t + 1].sum() + 1.5 * s9 * s[t] + 0.1
        if not abs(y[t + 1]) < NARMA_BOUND:
            raise TargetDiverged("NARMA10")
    return y[1:]


def garch(z, omega=0.1, alpha=0.05, beta=0.8):
    y = np.empty(len(z))
    prev = omega / (1 - alpha - beta)  # sigma^2_0 = stationary mean
    for t, zt in enumerate(z):
        prev = omega + (3 * alpha * zt * zt + beta) * prev
        y[t] = prev
    return y


def bilin(z):
    y = np.empty(len(z))
    x = 0.0
    for t, zt in enumerate(z):
        x = 0.4 * x + 0.4 * x * zt + zt
        y[t] = x
    return y


def ar1(z):
    return lfilter([1.0], [1.0, -0.9], z)


def setar_state(z):
    y = np.empty(len(z))
    p = 0.0
    for t, zt in enumerate(z):
        p = (0.8 if p > 0 else -0.5) * p + zt
        y[t] = p
    return y


def setar_input(z):
    y = np.empty(len(z))
    p = 0.0
    for t, zt in enumerate(z):
        p = (0.8 if zt > 0 else -0.5) * p + zt
        y[t] = p
    return y


def sign_lag(z):
    y = np.zeros_like(z)
    y[1:] = np.sign(z[:-1])
    return y


def arfima_psi(d, J=J_ARFIMA):
    return np.concatenate([[1.0], np.cumprod((np.arange(1, J + 1) - 1 + d) / np.arange(1, J + 1))])


def arfima(z, d):
    return fftconvolve(z, arfima_psi(d))[:len(z)]


def e4_target(Z):
    Z = Z.reshape(len(Z), -1)
    n = Z.shape[1]
    u = lfilter([1.0], [1.0, -0.8], Z, axis=0)
    v = np.ones(n) / np.sqrt(n)
    y = np.sin(u @ v)
    if n > 1:
        y = y + 2 / (n * (n - 1)) * ((u.sum(1) ** 2 - (u ** 2).sum(1)) / 2)
    return y


def sin1(z):
    return np.sin(lfilter([1.0], [1.0, -0.8], z))  # sin(u_t): learnable target used by E5 only


TARGETS = {
    "SIN1": sin1,
    "PROD": prod, "SIN": sin_t, "NARMA10": narma10, "GARCH": garch, "BILIN": bilin,
    "AR1": ar1, "SETAR_STATE": setar_state, "SETAR_INPUT": setar_input, "SIGN": sign_lag,
    "ARFIMA_0.1": lambda z: arfima(z, 0.1), "ARFIMA_0.25": lambda z: arfima(z, 0.25),
    "ARFIMA_0.4": lambda z: arfima(z, 0.4), "E4": e4_target,
}
TARGETS.update({f"SINW_{w:g}": (lambda z, w=w: np.sin(w * lfilter([1.0], [1.0, -0.8], z))) for w in np.arange(1, 13) / 4})  # E9

# FMP status w.r.t. the theorem (for the table)
FMP = {"SIN1": "yes", "PROD": "yes", "SIN": "yes", "NARMA10": "yes", "GARCH": "yes", "BILIN": "yes", "AR1": "yes",
       "SETAR_STATE": "yes", "SETAR_INPUT": "no", "SIGN": "no", "ARFIMA_0.1": "no (J=5000: yes)",
       "ARFIMA_0.25": "no (J=5000: yes)", "ARFIMA_0.4": "no (J=5000: yes)", "E4": "yes"}


def compute_targets(z, names):
    Y = np.column_stack([TARGETS[n](z) for n in names])
    if not np.all(np.isfinite(Y)):
        raise TargetDiverged("non finite")
    return Y
