"""Small, dependency-light estimators used in the analysis.

WLSFE: weighted least squares with explicit dummy fixed effects and
       cluster-robust (CR1) standard errors.
residualizer: the projection used for randomization inference.
"""
import numpy as np
import pandas as pd
from scipy import stats


def dummies(s, prefix, drop_first=True):
    """One-hot encode a Series (as float). If drop_first, the omitted
    (reference) level is the most common one, so the reference group is never
    empty or nearly empty in a subsample."""
    s = s.astype(str)
    d = pd.get_dummies(s, prefix=prefix, dtype=float)
    if drop_first:
        modal = s.value_counts().idxmax()
        d = d.drop(columns=f"{prefix}_{modal}")
    return d


class WLSFE:
    """y = D*b + Z*g + e, weights w, clusters c. D holds the coefficients of
    interest; Z holds fixed effects and controls (no constant needed if Z has
    a full set of group dummies)."""

    def __init__(self, y, D, Z, w, clusters):
        self.y = np.asarray(y, float)
        self.D = np.asarray(D, float).reshape(len(self.y), -1)
        self.Z = np.asarray(Z, float)
        self.w = np.asarray(w, float)
        self.cl = pd.factorize(np.asarray(clusters))[0]
        self.G = self.cl.max() + 1
        X = np.column_stack([self.D, self.Z])
        # drop exactly collinear columns of Z (keeps D intact)
        keep = self._independent_columns(X, self.D.shape[1])
        self.X = X[:, keep]
        self.k_d = self.D.shape[1]
        self._fit()

    @staticmethod
    def _independent_columns(X, k_d):
        nz = [j for j in range(X.shape[1]) if j < k_d or np.any(X[:, j] != 0)]
        if np.linalg.matrix_rank(X[:, nz]) == len(nz):
            return nz
        keep = list(range(k_d))
        for j in nz[k_d:]:
            cand = keep + [j]
            if np.linalg.matrix_rank(X[:, cand]) == len(cand):
                keep = cand
        return keep

    def _fit(self):
        sw = np.sqrt(self.w)
        Xw = self.X * sw[:, None]
        XtWX = Xw.T @ Xw
        self.B = np.linalg.pinv(XtWX)
        self.A = self.B @ (self.X * self.w[:, None]).T          # k x n
        self.beta_all = self.A @ self.y
        self.resid = self.y - self.X @ self.beta_all
        n, k = self.X.shape
        self.n, self.k = n, k
        self.c = self.G / (self.G - 1) * (n - 1) / (n - k)
        self.V = self._cluster_vcov(self.resid)
        self.beta = self.beta_all[:self.k_d]
        self.se = np.sqrt(np.diag(self.V)[:self.k_d])
        # weighted R-squared of the full model (fixed effects included)
        ybar = np.sum(self.w * self.y) / np.sum(self.w)
        self.r2 = 1 - np.sum(self.w * self.resid ** 2) / np.sum(self.w * (self.y - ybar) ** 2)

    def _cluster_vcov(self, e):
        # V = B (sum_g s_g s_g') B with s_g = X_g' W_g e_g
        S = np.zeros((self.G, self.X.shape[1]))
        np.add.at(S, self.cl, self.X * (self.w * e)[:, None])
        meat = S.T @ S
        return self.c * self.B @ meat @ self.B

    def pvalue(self, j=0):
        t = self.beta[j] / self.se[j]
        return 2 * stats.t.sf(abs(t), self.G - 1)

    def wald(self, idx):
        """Cluster-robust Wald test that coefficients idx (of D) are all zero.
        Returns F statistic and p-value with (q, G-1) degrees of freedom."""
        b = self.beta[idx]
        V = self.V[np.ix_(idx, idx)]
        q = len(idx)
        F = float(b @ np.linalg.solve(V, b)) / q
        return F, stats.f.sf(F, q, self.G - 1)


def residualizer(Z, w):
    """Return a function r(D) giving the WLS residual of D on Z."""
    Z = np.asarray(Z, float)
    sw = np.sqrt(w)
    Zw = Z * sw[:, None]
    P = np.linalg.pinv(Zw.T @ Zw) @ (Z * w[:, None]).T
    return lambda D: D - Z @ (P @ D)


def weighted_quantile(x, w, q=0.5):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w)
    return x[np.searchsorted(cw, q * cw[-1])]
