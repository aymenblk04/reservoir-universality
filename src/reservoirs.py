"""SAS (state-affine systems), linear reservoir, and exact constructions.

x_t = p(z_t) x_{t-1} + q(z_t),  p(z) = sum_k phi_p(z)_k A_k,  q(z) = sum_k phi_q(z)_k b_k.
"""
import numpy as np
from scipy.sparse.linalg import svds

EPS = 0.04  # margin: rho < 1 - EPS and M_q < 1 - EPS (structured SAS has rho = 0.95)


class HypothesisError(AssertionError):
    pass


def smax(M):
    return float(np.linalg.norm(M, 2))


def smax_check(M):
    # independent estimate (ARPACK) used for the assertions
    if min(M.shape) < 10 or not M.any():  # ARPACK fails on the zero matrix
        return smax(M)
    return float(svds(M, k=1, return_singular_vectors=False)[0])


def haar_orthogonal(N, rng):
    """Random orthogonal matrix, Haar on the component det = (-1)^N. Plain QR of a Gaussian always has
    eigenvalue +1, and Haar on O(N) has +1 half of the time; either way A = 0.9 O reproduces an AR(1)
    with coefficient 0.9 exactly. With det = (-1)^N, +1 is never forced (N even: det +1, no forced
    real eigenvalue; N odd: det -1 forces -1 only)."""
    Q, R = np.linalg.qr(rng.standard_normal((N, N)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) * (-1) ** N < 0:
        Q[:, 0] *= -1
    return Q


def poly_feats(z, d):
    return np.asarray(z)[:, None] ** np.arange(d + 1)


def multi_p_feats(Z):
    return np.hstack([np.ones((len(Z), 1)), Z])


def multi_q_feats(Z):
    iu = np.triu_indices(Z.shape[1])
    return np.hstack([np.ones((len(Z), 1)), Z, Z[:, iu[0]] * Z[:, iu[1]]])


def _run(Astack, Kp, Pf, Q, x0):
    N = Q.shape[1]
    X = np.empty(Q.shape)
    x = x0
    for t in range(len(Q)):
        x = Pf[t] @ (Astack @ x).reshape(Kp, N) + Q[t]
        X[t] = x
    return X


class SAS:
    def __init__(self, A, B, fp, fq):
        self.A, self.B, self.fp, self.fq = A, B, fp, fq
        self.Kp, self.N = A.shape[0], A.shape[1]
        self._Astack = np.ascontiguousarray(A.reshape(self.Kp * self.N, self.N))

    @classmethod
    def random(cls, N, rng, n=1, dp=1, dq=2, rho=0.9, qnorm=0.5, allow_expansive=False, naive=False, share=0.15):
        """Structured (default): A_0 = (0.95 - share) O (O orthogonal), A_i = G_i / sigma_max(G_i) * share/(Kp-1),
        so sum_k sigma_max(A_k) = 0.95. Default share: 0.15, so A_0 = 0.8 O. naive=True: Gaussian A_k rescaled so the sum is `rho`."""
        if n == 1:
            fp, fq = (lambda z: poly_feats(z, dp)), (lambda z: poly_feats(z, dq))
            Kp, Kq = dp + 1, dq + 1
        else:
            fp, fq = multi_p_feats, multi_q_feats
            Kp, Kq = n + 1, 1 + n + n * (n + 1) // 2
        if naive:
            A = rng.standard_normal((Kp, N, N))
            A *= rho / sum(smax(a) for a in A)
        else:
            rho = 0.95
            A = rng.standard_normal((Kp, N, N))
            A[0] = round(0.95 - share, 12) * haar_orthogonal(N, rng)
            for i in range(1, Kp):
                A[i] *= share / (Kp - 1) / smax(A[i])
        B = rng.standard_normal((Kq, N))
        B *= qnorm / np.linalg.norm(B, axis=1).sum()
        s = cls(A, B, fp, fq)
        s.check_hypotheses(rho, qnorm, allow_expansive)
        return s

    def Mp_bound(self):  # sum of sigma_max(A_k) >= M_p on [-1,1]^n
        return sum(smax_check(a) for a in self.A)

    def Mq_bound(self):
        return float(np.linalg.norm(self.B, axis=1).sum())

    def check_hypotheses(self, rho, qnorm=0.5, allow_expansive=False):
        mp, mq = self.Mp_bound(), self.Mq_bound()
        if mp > rho * (1 + 1e-8):
            raise HypothesisError(f"sum sigma_max(A_k)={mp} > rho={rho}")
        if not allow_expansive and not rho < 1 - EPS:
            raise HypothesisError(f"rho={rho} not < 1-eps")
        if mq >= 1 - EPS:
            raise HypothesisError(f"M_q bound {mq} >= 1-eps")

    def states(self, z, x0=None):
        z = np.asarray(z, float)
        x0 = np.zeros(self.N) if x0 is None else np.asarray(x0, float)
        return _run(self._Astack, self.Kp, self.fp(z), self.fq(z) @ self.B, x0)


class LinearReservoir:
    def __init__(self, A, c):
        self.A, self.c, self.N = A, c, len(c)

    @classmethod
    def random(cls, N, rng, rho=0.9, cnorm=0.5):
        A = rho * haar_orthogonal(N, rng)
        c = rng.standard_normal(N)
        c *= cnorm / np.linalg.norm(c)
        r = cls(A, c)
        if smax_check(A) > rho * (1 + 1e-8):
            raise HypothesisError("sigma_max(A) > rho")
        return r

    def states(self, z, x0=None):
        z = np.asarray(z, float)
        x0 = np.zeros(self.N) if x0 is None else np.asarray(x0, float)
        return _run(self.A, 1, np.ones((len(z), 1)), z[:, None] * self.c[None, :], x0)


class LinearSqReservoir:
    """Linear reservoir fed with (z, z^2): x_t = A x_{t-1} + C (z_t, z_t^2)^T, A = rho O, columns of C of norm cnorm."""
    def __init__(self, A, C):
        self.A, self.C, self.N = A, C, len(C)

    @classmethod
    def random(cls, N, rng, rho=0.9, cnorm=0.5):
        A = rho * haar_orthogonal(N, rng)
        C = rng.standard_normal((N, 2))
        C *= cnorm / np.linalg.norm(C, axis=0)
        if smax_check(A) > rho * (1 + 1e-8):
            raise HypothesisError("sigma_max(A) > rho")
        return cls(A, C)

    def states(self, z, x0=None):
        z = np.asarray(z, float)
        x0 = np.zeros(self.N) if x0 is None else np.asarray(x0, float)
        return _run(self.A, 1, np.ones((len(z), 1)), np.column_stack([z, z * z]) @ self.C.T, x0)


def garch_sas(omega=0.1, alpha=0.05, beta=0.8):
    """x_t = sigma^2_{t+1}; p(z) = beta + 3 alpha z^2, q = omega. x0 = stationary mean."""
    A = np.array([[[beta]], [[0.0]], [[3 * alpha]]])
    s = SAS(A, np.array([[omega]]), lambda z: poly_feats(z, 2), lambda z: poly_feats(z, 0))
    s.x0 = np.array([omega / (1 - alpha - beta)])
    return s


def bilin_sas():
    """x_t = 0.4 x_{t-1} + 0.4 z_t x_{t-1} + z_t."""
    A = np.array([[[0.4]], [[0.4]]])
    return SAS(A, np.array([[0.0], [1.0]]), lambda z: poly_feats(z, 1), lambda z: poly_feats(z, 1))


def prod_sas(rho=0.9, qs=0.5):
    """N=2 exact SAS for y_t = z_t z_{t-1}: x1_t = qs z_t, x2_t = rho z_t x1_{t-1} = rho qs y_t."""
    A = np.zeros((2, 2, 2))
    A[1, 1, 0] = rho
    B = np.zeros((2, 2))
    B[1, 0] = qs
    s = SAS(A, B, lambda z: poly_feats(z, 1), lambda z: poly_feats(z, 1))
    s.gain = rho * qs
    return s


def product_sas(s1, s2):
    """Prop. 5.3: SAS of dimension N1+N2+N1*N2 with state (x1, x2, x1 kron x2). Scalar input."""
    N1, N2 = s1.N, s2.N
    N = N1 + N2 + N1 * N2
    a1, a2, b1, b2 = s1.A, s2.A, s1.B, s2.B
    Kp = max(len(a1), len(a2), len(a1) + len(a2) - 1, len(a1) + len(b2) - 1, len(b1) + len(a2) - 1)
    Kq = max(len(b1), len(b2), len(b1) + len(b2) - 1)
    P, Q = np.zeros((Kp, N, N)), np.zeros((Kq, N))
    i1, i2, i3 = slice(0, N1), slice(N1, N1 + N2), slice(N1 + N2, N)
    for i, a in enumerate(a1):
        P[i][i1, i1] += a
    for j, a in enumerate(a2):
        P[j][i2, i2] += a
    for i, a in enumerate(a1):
        for j, a_ in enumerate(a2):
            P[i + j][i3, i3] += np.kron(a, a_)
        for j, b in enumerate(b2):
            P[i + j][i3, i1] += np.kron(np.eye(N1), b[:, None]) @ a
    for i, b in enumerate(b1):
        for j, a in enumerate(a2):
            P[i + j][i3, i2] += np.kron(b[:, None], np.eye(N2)) @ a
    for i, b in enumerate(b1):
        Q[i][i1] += b
    for j, b in enumerate(b2):
        Q[j][i2] += b
    for i, b in enumerate(b1):
        for j, b_ in enumerate(b2):
            Q[i + j][i3] += np.kron(b, b_)
    return SAS(P, Q, lambda z: poly_feats(z, Kp - 1), lambda z: poly_feats(z, Kq - 1))
