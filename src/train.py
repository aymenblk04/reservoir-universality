"""Washout, ridge with lambda chosen on validation, NMSE, conditioning."""
import numpy as np

LAMBDAS = 10.0 ** np.arange(-10, 1)
NMSE_FLOOR = 1e-16


def nmse(y, yhat):
    return np.mean((y - yhat) ** 2, axis=0) / np.var(y, axis=0)


def linf(y, yhat):
    """Uniform error on the series: max |y - yhat| / std(y)."""
    return np.max(np.abs(y - yhat), axis=0) / np.std(y, axis=0)


def add_bias(X):
    return np.hstack([X, np.ones((len(X), 1))])


def ridge_path(Xtr, Ytr, Xva, Yva, Xte, Yte, lambdas=LAMBDAS, mask=None):
    """One eigh of X'X gives all lambdas and all targets.
    Returns NMSE arrays (n_lambda, m) for train/val/test, best lambda index per target
    (argmin of VALIDATION nmse only) and kappa(X'X + lambda I) per lambda."""
    s, V = np.linalg.eigh(Xtr.T @ Xtr)
    s = np.clip(s, 0, None)
    b = V.T @ (Xtr.T @ Ytr)
    XV = [X @ V for X in (Xtr, Xva, Xte)]
    Ys = (Ytr, Yva, Yte)
    out = [np.empty((len(lambdas), Ytr.shape[1])) for _ in range(3)]
    uni = np.empty((len(lambdas), Ytr.shape[1]))
    cte = np.empty((len(lambdas), Ytr.shape[1]))  # test MSE on the `mask` instants / total test variance
    for i, lam in enumerate(lambdas):
        W = b / (s + lam)[:, None]
        for k in range(3):
            out[k][i] = nmse(Ys[k], XV[k] @ W)
        uni[i] = linf(Yte, XV[2] @ W)
        if mask is not None:
            cte[i] = np.mean(((Yte - XV[2] @ W)[mask]) ** 2, axis=0) / np.var(Yte, axis=0)
    cond = (s.max() + lambdas) / (s.min() + lambdas)
    return dict(tr=out[0], va=out[1], te=out[2], best=np.nanargmin(out[1], axis=0), cond=cond, linf=uni, cte=cte)


def ridge_solve(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
