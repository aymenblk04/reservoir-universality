"""Smallest NMSE on sin(omega u_t), u_t = 0.8 u_{t-1} + z_t, z_t i.i.d. uniform on [-1, 1]: exact L2 projections.

y = Im F with F = prod_j f_j(z_{-j}), f_j(z) = exp(i omega 0.8^j z). The output of a SAS has degree at most
d = max(deg p, deg q) in each input (Proposition B.2). The inputs are independent, so the projection of F on these
functions is the product of the projections of the f_j on the polynomials of degree at most d (same argument as in
Appendix B.4). In the Legendre basis, <f_j, P_k> = i^k j_k(omega 0.8^j), with j_k the spherical Bessel functions."""
import numpy as np
from scipy.special import spherical_jn

AR, J = 0.8, 200


def _args(omega):
    return omega * AR ** np.arange(J)


def sin_variance(omega):
    return (1 - np.prod(np.sinc(2 * _args(omega) / np.pi))) / 2


def sin_bound_degree(omega, d):
    """Lower bound on the NMSE of every function of degree at most d in each input."""
    x, k = _args(omega)[:, None], np.arange(d + 1)
    e = (2 * k + 1) * spherical_jn(k, x) ** 2
    explained = (np.prod(e.sum(1)) - np.prod((e * (-1.0) ** k).sum(1))) / 2
    return 1 - explained / sin_variance(omega)


def sin_bound_linear(omega):
    """Lower bound on the NMSE of every linear functional of the past (plus a constant)."""
    x = _args(omega)
    j0, j1 = spherical_jn(0, x), spherical_jn(1, x)
    explained = sum(3 * (j1[i] * np.prod(np.delete(j0, i))) ** 2 for i in range(J))
    return 1 - explained / sin_variance(omega)
