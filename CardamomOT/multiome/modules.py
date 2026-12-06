"""
Chromatin modules of the genes (multiome): a module is one accessibility switch of a gene (the regions of the model),
read through the fragments of its member peaks (a peak may be a member of modules of several genes). Member p of
module r at level l (0, 1 or a learned intermediate level of the module):

    y_p ~ Binomial(copies, l a_p q + (1 - l a_p) eps_p),

a_p the loading of the peak (its accessibility when the module is open; 1 for a module of one peak), eps_p its
background, q the capture of the cell. Readout of a module (representations: data and draws alike) = weighted mean
of the fragments of its members, weights omega_p proportional to logit p_p(1) - logit p_p(0) at the reference
capture (the sufficient statistic of a binary module), summing to 1 per module.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .atac import binom_logpmf

CHUNK = 4096  # cells per block of the member likelihoods
LOG_UNDERFLOW = -600.0  # below it, the closed / open likelihoods of a cell are rescaled together


def member_p(level, a, eps, q):
    """Fragment probability per copy l a q + (1 - l a) eps (broadcast)."""
    la = level * a
    return la * q + (1.0 - la) * eps


@dataclass
class Members:
    """Members of the modules: module region (P_m,) of each member, its loading a (P_m,) and background eps (P_m,),
    copies per peak, number of modules n_regions."""
    region: np.ndarray
    a: np.ndarray
    eps: np.ndarray
    copies: int
    n_regions: int

    def __post_init__(self):
        self.region = np.asarray(self.region, dtype=int)
        self.a = np.asarray(self.a, dtype=float)
        self.eps = np.asarray(self.eps, dtype=float)
        self.copies = int(self.copies)
        self.n_regions = int(self.n_regions)
        self._sum = sp.csr_matrix((np.ones(len(self.region)), (np.arange(len(self.region)), self.region)),
                                  shape=(len(self.region), self.n_regions))

    def cols(self, r):
        """Members of module r."""
        return np.flatnonzero(self.region == r)

    def loglik(self, Ym, q, levels):
        """Log-likelihoods (n, R, K) of the member fragments Ym (n, P_m) at the captures q (n,) for the levels (R, K)
        of the modules (NaN-padded: -inf)."""
        lv = np.asarray(levels, dtype=float)
        K = lv.shape[1]
        Ym, q = np.asarray(Ym, dtype=float), np.asarray(q, dtype=float)
        out = np.empty((len(Ym), self.n_regions, K))
        lm = np.nan_to_num(lv)[self.region]  # (P_m, K)
        for i in range(0, len(Ym), CHUNK):
            y, qq = Ym[i:i + CHUNK], q[i:i + CHUNK]
            for k in range(K):
                p = member_p(lm[None, :, k], self.a[None, :], self.eps[None, :], qq[:, None])
                out[i:i + CHUNK, :, k] = np.asarray(self._sum.T @ binom_logpmf(y, self.copies, p).T).T
        return np.where(np.isfinite(lv)[None], out, -np.inf)

    def likelihoods(self, Ym, q):
        """Likelihoods (L0, L1) (n, R) of the member fragments closed / open (rescaled together per cell and module
        where both underflow)."""
        ll = self.loglik(Ym, q, np.tile([0.0, 1.0], (self.n_regions, 1)))
        top = ll.max(axis=2, keepdims=True)
        ll = ll - np.where(top < LOG_UNDERFLOW, top, 0.0)
        return np.exp(ll[:, :, 0]), np.exp(ll[:, :, 1])

    def any_fragment(self, Ym):
        """(n, R) bool: a member of the module has a fragment."""
        return np.asarray((np.asarray(Ym) > 0).astype(float) @ self._sum.toarray()) > 0

    def weights(self, q_ref):
        """Readout weights omega (P_m,): logit p(1) - logit p(0) at the capture q_ref, normalised per module (uniform
        where all vanish)."""
        p0 = np.clip(self.eps, 1e-12, 1 - 1e-12)
        p1 = np.clip(member_p(1.0, self.a, self.eps, float(q_ref)), 1e-12, 1 - 1e-12)
        lam = np.maximum(np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)), 0.0)
        tot = np.bincount(self.region, weights=lam, minlength=self.n_regions)
        cnt = np.bincount(self.region, minlength=self.n_regions)
        return np.where(tot[self.region] > 0, lam / np.maximum(tot[self.region], 1e-300), 1.0 / cnt[self.region])

    def readout(self, Ym, omega):
        """Readout (n, R) of the member fragments Ym (n, P_m): sum of omega_p y_p over the members of each module."""
        W = sp.csr_matrix((np.asarray(omega, dtype=float), (np.arange(len(self.region)), self.region)),
                          shape=(len(self.region), self.n_regions))
        return np.asarray(sp.csr_matrix(np.asarray(Ym, dtype=float)) @ W.toarray())

    def draw(self, levels, q, u):
        """Member fragments (n, P_m) of the module levels (n, R), or (n, A, R) one per allele, at the captures q (n,),
        from the uniforms u (n, copies, P_m) (inverse CDF per copy; the copies split evenly between the alleles)."""
        lv = np.asarray(levels, dtype=float)
        lv = lv[:, None, :] if lv.ndim == 2 else lv
        n, A, _ = lv.shape
        if self.copies % A:
            raise ValueError(f"atac_copies ({self.copies}) must be a multiple of the alleles of the chromatin ({A})")
        lm = lv[:, :, self.region]  # (n, A, P_m)
        k = np.arange(self.copies)
        allele = np.minimum(k // max(self.copies // A, 1), A - 1)  # (C,)
        p = member_p(lm[:, allele, :], self.a[None, None, :], self.eps[None, None, :],
                     np.asarray(q, dtype=float)[:, None, None])  # (n, C, P_m)
        return (np.asarray(u)[:, :self.copies, :] < p).sum(axis=1).astype(np.int32)

    def subset(self, r):
        """(member columns, a, eps) of module r."""
        c = self.cols(r)
        return c, self.a[c], self.eps[c]


def members_of(cr):
    """Members of the regions cr (chromatin_regions / load_chromatin_regions: member_region, member_a, member_eps,
    copies)."""
    return Members(cr['member_region'], cr['member_a'], cr['member_eps'], int(cr['copies']), len(cr['levels']))
