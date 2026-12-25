"""Smallest NMSE on sin(omega u_t), u_t = 0.8 u_{t-1} + z_t, z_t i.i.d. uniform on [-1, 1]: exact L2 projections.

y = Im F with F = prod_j f_j(z_{-j}), f_j(z) = exp(i omega 0.8^j z). The output of a SAS is a sum over J of terms
p(z_0) ... p(z_{-J+1}) q(z_{-J}): the oldest input has degree at most deg q, the more recent ones degree at most deg p
(report/extension.tex, Proposition C.1). In the Legendre basis, <f_j, P_k> = i^k j_k(omega 0.8^j), with j_k the spherical
Bessel functions."""
import numpy as np
from scipy.special import spherical_jn

AR, J = 0.8, 200


def _args(omega):
    return omega * AR ** np.arange(J)


def sin_variance(omega):
    return (1 - np.prod(np.sinc(2 * _args(omega) / np.pi))) / 2


def sin_bound_sas(omega, dp, dq):
    """Smallest NMSE of the SAS with deg p <= dp and deg q <= dq (dp <= dq), over all the sizes N and all the matrices."""
    assert dp <= dq
    x, k = _args(omega)[:, None], np.arange(dq + 1)
    e = (2 * k + 1) * spherical_jn(k, x) ** 2
    signed = e * (-1.0) ** k
    recent = [np.append(1, np.cumprod(m[:, :dp + 1].sum(1))[:-1]) for m in (e, signed)]  # inputs more recent than the oldest one
    older = np.append(np.cumprod(e[::-1, 0])[::-1][1:], 1)  # inputs absent from the product
    explained = (older * (recent[0] * e[:, 1:].sum(1) - recent[1] * signed[:, 1:].sum(1))).sum() / 2
    return 1 - explained / sin_variance(omega)


def sin_bound_linear(omega):
    """Lower bound on the NMSE of every linear functional of the past (plus a constant)."""
    x = _args(omega)
    j0, j1 = spherical_jn(0, x), spherical_jn(1, x)
    explained = sum(3 * (j1[i] * np.prod(np.delete(j0, i))) ** 2 for i in range(J))
    return 1 - explained / sin_variance(omega)
