"""
Joint mixture of the RNA counts and ATAC fragments of a gene (article/multiomics.tex, eq. 11). Latent state (u, c):
u the RNA state, c the levels of the chromatin modules of the gene (multiome.modules: a module is one switch read
through its member peaks), gate cbar(c) = g0 + (1 - g0) sum_r w_r c_r (w: link weights of the modules, summing to 1;
g0 = 0, or learned with estimate_gate_offset: closed chromatin transcribes at k_low). Stable states:
u in {0, 1}, or {0, mu, 1} with a central mode of sigma at a learned position mu (max_grid_levels >= 3, as the RNA grid),

    x ~ NB(k_low + (k_high - k_low) u cbar(c), rate) at the depth of the cell (depth_model),
    y_p ~ Binomial(copies, c_r a_p q + (1 - c_r a_p) eps_p)   (member p of module r, capture q given),

and transition states between adjacent stable RNA levels (levels regular on the logit scale, as the RNA grid): a
progressive, unstable change of u or of the chromatin, whose RNA does not follow the current gate (late mRNA after a
closing), their chromatin free. Prior per time factorised, pi_t(u) pi_t(c), c joint over the modules of the gene.
Module r has the levels 0, 1 and K_r - 2 intermediate levels learned (start np.linspace(0, 1, K_r)), chosen with the
transitions in the fit; member p a loading a_p (1 for a module of one peak) and a background eps_p with a weak Beta
prior (eps_count closed copies seen with a fraction eps_prior_p of fragments; it sets eps where the peak is never
closed). EM as fit_grid_mixture: weights MAP, M-step by L-BFGS on the distinct cells.

Two layers per gene (fit_gene_multiome): with at most max_regions_per_gene peaks, each peak first as a module of its
own (layer 1), then grouped into at most max_modules_per_gene modules by the within-time correlation of their levels
under the joint masses of layer 1; with more peaks, directly grouped by the within-time correlation of their open
states from the fragments alone (pairwise EM), the number of modules chosen by BIC.
"""
import itertools
import os
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit, logsumexp, psi

from ..inference.depth_model import burst_frequency
from ..inference.mixture import (MIDDLE_POS_BOUNDS, GRID_ALPHA, TRANSIT_EDGE, basis_counts, basis_weights,
                                 grid_weights_update, transit_basis, transit_groups, transit_levels)
from .atac import binom_logpmf, binom_dlogp
from .modules import member_p

EPS_MIN = 1e-6  # lower bound of the background eps of a peak
CHROM_ALPHA = GRID_ALPHA  # Dirichlet pseudo-count of each chromatin state in the weights per time
LEVEL_BOUNDS = MIDDLE_POS_BOUNDS  # intermediate accessibility levels, as the central modes
GATE_BOUNDS = (expit(0.5 - TRANSIT_EDGE), expit(TRANSIT_EDGE - 0.5))  # gates placing the transitions (logit scale)
LOADING_BOUNDS = (0.02, 0.999)  # loadings of the members of a module of several peaks
G0_BOUNDS, G0_START = (1e-3, 0.95), 0.2  # gate offset when learned (estimate_gate_offset)


class JointGrid:
    """
    Joint grid of one gene: n_grid = 2 or 3 modes of sigma (u = 0, 1, and a central mu with 3; 1: a single NB, which
    does not see the chromatin), the levels n_chrom of its modules (weights w, gate offset g0 fixed or learned with
    g0_free; members: the columns of the fragments of each module, default one column each; loadings learned for the
    modules of several columns, a_free; copies per column), and n_transit transition levels per interval between
    adjacent stable RNA levels: the stable classes of the RNA grid seen alone are the closed states (RNA k_low; u = 0
    only when g0 > 0) and each stable u > 0 times each class of open chromatin states (states with the same gate
    whatever the levels), sorted by position. States of u (L,): [u = 0, transition levels by interval, (u = mu,) u =
    1]; RNA of a stable state (u, c): k_low + dk u cbar(c); of a transition level: k_low + dk sigma, whatever c. theta:
    RNA (log k_low, log dk, log rate, logit mu with 3 modes; one mode: log k, log rate), then the logits of the
    intermediate levels of each module, the logit of g0 (g0_free), the logits of eps per column, whose prior is
    eps^a (1 - eps)^b, a = eps_count eps_prior, b = eps_count (1 - eps_prior) (mode eps_prior), then the logits of the
    loadings of the free columns.
    """

    def __init__(self, n_grid, n_chrom, w, n_transit=0, copies=2, bf=False, eps_prior=None, eps_count=0.0, g0=0.0,
                 members=None, a_free=None, g0_free=False):
        self.n_grid, self.n_chrom = min(int(n_grid), 3), [int(k) for k in n_chrom]
        self.R = len(self.n_chrom)
        self.members = [np.array([r]) for r in range(self.R)] if members is None else \
            [np.atleast_1d(np.asarray(m, dtype=int)) for m in members]
        self.P = int(sum(len(m) for m in self.members))
        self.a_free = [len(m) > 1 for m in self.members] if a_free is None else [bool(v) for v in a_free]
        self.g0_free = bool(g0_free)
        self.g0 = G0_START if self.g0_free else float(g0)
        self.w_unit = np.asarray(w, dtype=float) / np.sum(w)
        self.w = self.w_unit * (1.0 - self.g0)
        self.A, self.bf = np.broadcast_to(np.asarray(copies, dtype=int), (self.P,)).copy(), bool(bf)
        off = start = 2 if self.n_grid == 1 else (4 if self.n_grid == 3 else 3)
        self.mu = 3 if self.n_grid == 3 else None  # index of the logit of the central mode of sigma
        self.lv = []
        for k in self.n_chrom:
            self.lv.append(slice(off, off + k - 2))
            off += k - 2
        self.lv_all, self.n_lv = slice(start, off), off - start
        self.g0_idx = None
        if self.g0_free:
            self.g0_idx, off = off, off + 1
        self.shape = slice(3, off) if self.n_grid == 3 else slice(start, off)  # parameters moving the RNA positions
        self.n_shape = self.shape.stop - self.shape.start
        self.eps = slice(off, off + self.P)
        off += self.P
        cols_a = [c for r, m in enumerate(self.members) if self.a_free[r] for c in m]
        self.a_pos = np.full(self.P, -1, dtype=int)
        self.a_pos[np.asarray(cols_a, dtype=int)] = off + np.arange(len(cols_a))
        self.n_a = len(cols_a)
        self.a_sl = slice(off, off + self.n_a)
        self.size = off + self.n_a
        m = np.zeros(self.P) if eps_prior is None else np.broadcast_to(np.asarray(eps_prior, dtype=float), (self.P,))
        self.eps_a, self.eps_b = float(eps_count) * m, float(eps_count) * (1.0 - m)
        self.combos = np.array(list(itertools.product(*[range(k) for k in self.n_chrom])), dtype=int).reshape(-1, self.R)
        self.onehot_c = [np.eye(k)[self.combos[:, r]] for r, k in enumerate(self.n_chrom)]  # (M, K_r)
        # Classes of chromatin states with the same gate whatever the levels (e.g. modules of equal weights)
        rng = np.random.default_rng(0)
        g2 = [self.cbar([np.r_[0.0, np.sort(rng.uniform(0.1, 0.9, k - 2)), 1.0] for k in self.n_chrom]) for _ in range(2)]
        self.cls = np.unique(np.round(np.column_stack(g2), 12), axis=0, return_inverse=True)[1].reshape(-1)
        self.n_cls = int(self.cls.max()) + 1
        self.rep = np.array([np.flatnonzero(self.cls == k)[0] for k in range(self.n_cls)])
        # Class of the closed states (gate 0; None with an offset: their gate is g0)
        self.closed = None if self.g0 > 0 else int(self.cls[np.flatnonzero(~self.combos.any(axis=1))[0]])
        # Stable classes of the RNA grid seen alone: the closed states, and each stable u > 0 times each open class
        n_up = max(self.n_grid - 1, 0)
        self.n_v = 1 + (self.n_cls - (self.closed is not None)) * n_up if self.n_grid >= 2 else 1
        self.n_transit = int(n_transit or 0) if self.n_grid >= 2 else 0
        n_int = self.n_v - 1
        if self.n_grid == 1:
            self.groups = np.zeros(1, dtype=int)
        elif not self.n_transit:
            self.groups = np.arange(self.n_grid)
        else:
            self.groups = np.array([0] + [1 + i for i in range(n_int) for _ in range(self.n_transit)]
                                   + [n_int + 1 + a for a in range(n_up)])
        self.L = len(self.groups)
        self.transit = np.zeros(self.L, dtype=bool)
        if self.n_transit:
            self.transit[1:self.L - n_up] = True
        self.u_rows = np.arange(self.L - n_up, self.L)  # rows of the stable states u > 0 (mu, 1)

    def rna_params(self, th):
        """(k_low, k_high - k_low, rate); one mode: (0, k, rate)."""
        if self.n_grid == 1:
            return 0.0, float(np.exp(th[0])), float(np.exp(th[1]))
        return tuple(float(v) for v in np.exp(th[:3]))

    def region_levels(self, th):
        return [np.r_[0.0, expit(th[sl]), 1.0] for sl in self.lv]

    def gate_offset(self, th):
        """Gate offset g0 (learned with g0_free)."""
        return float(expit(th[self.g0_idx])) if self.g0_free else self.g0

    def loadings(self, th):
        """Loadings a (P,) of the columns (1 where fixed)."""
        a = np.ones(self.P)
        free = self.a_pos >= 0
        a[free] = expit(th[self.a_pos[free]])
        return a

    def cbar(self, lv, g0=None):
        """Gate (M,) of the chromatin states (g0: the learned offset with g0_free)."""
        if g0 is None or not self.g0_free:
            return self.g0 + sum(self.w[r] * lv[r][self.combos[:, r]] for r in range(self.R))
        return g0 + (1.0 - g0) * sum(self.w_unit[r] * lv[r][self.combos[:, r]] for r in range(self.R))

    def states(self, th):
        """
        RNA positions S (L, M) of the joint states (RNA k_low + dk S), their derivatives dS (L, M, n_shape) in the
        logits of mu, of the intermediate levels and of g0, the positions (L_v,) of the RNA grid seen alone (stable
        classes by increasing position, n_transit transitions between adjacent ones) and the index in it of each joint
        state (L, M).
        """
        M, P = len(self.combos), self.n_shape
        if self.n_grid == 1:
            return np.ones((1, M)), np.zeros((1, M, P)), np.ones(1), np.zeros((1, M), dtype=int)
        lv = self.region_levels(th)
        g0 = self.gate_offset(th)
        g = self.cbar(lv, g0)
        wr = self.w if not self.g0_free else self.w_unit * (1.0 - g0)
        dg = np.zeros((M, P))
        for r, sl in enumerate(self.lv):
            ell = lv[r][1:-1]
            for j in range(len(ell)):
                dg[:, sl.start - self.shape.start + j] = (wr[r] * ell[j] * (1 - ell[j])
                                                          * (self.combos[:, r] == j + 1))
        if self.g0_free:
            open_part = sum(self.w_unit[r] * lv[r][self.combos[:, r]] for r in range(self.R))
            dg[:, self.g0_idx - self.shape.start] = (1.0 - open_part) * g0 * (1.0 - g0)
        us, dus = [1.0], [np.zeros(P)]  # stable u > 0 and their derivatives
        if self.mu is not None:
            mu = float(expit(th[self.mu]))
            dmu = np.zeros(P)
            dmu[self.mu - self.shape.start] = mu * (1 - mu)
            us, dus = [mu, 1.0], [dmu, np.zeros(P)]
        # Stable classes: closed (position 0), then each u > 0 times each open class of chromatin states
        opn = [k for k in range(self.n_cls) if k != self.closed]
        cpos = np.array([0.0] + [u * g[self.rep[k]] for u in us for k in opn])
        cder = np.array([np.zeros(P)] + [u * dg[self.rep[k]] + du * g[self.rep[k]] for u, du in zip(us, dus)
                                         for k in opn]).reshape(len(cpos), P)
        order = np.argsort(cpos, kind='stable')  # closed class first
        rank = np.empty(len(cpos), dtype=int)
        rank[order] = np.arange(len(cpos))
        n, step = self.n_transit, self.n_transit + 1
        gm = cpos[order[1:-1]]
        inside = (gm > GATE_BOUNDS[0]) & (gm < GATE_BOUNDS[1])
        da = np.where(inside, 1.0 / (gm * (1 - gm)), 0.0)[:, None] * cder[order[1:-1]]  # logits of the central classes
        pos, der = transit_levels(len(cpos), n, logit(np.clip(gm, *GATE_BOUNDS)))
        pos[np.arange(len(cpos)) * step] = cpos[order]
        S, dS = np.zeros((self.L, M)), np.zeros((self.L, M, P))
        view = np.zeros((self.L, M), dtype=int)
        col = {k: i for i, k in enumerate(opn)}
        for a, (u, du, row) in enumerate(zip(us, dus, self.u_rows)):
            cid = np.array([0 if k == self.closed else 1 + a * len(opn) + col[k] for k in self.cls])
            S[row], dS[row], view[row] = u * g, u * dg + du[None, :] * g[:, None], rank[cid] * step
        if n:
            idx = np.array([i * step + 1 + j for i in range(len(cpos) - 1) for j in range(n)])
            tr = np.flatnonzero(self.transit)
            S[tr], dS[tr], view[tr] = pos[idx][:, None], (der[idx] @ da)[:, None, :], idx[:, None]
        return S, dS, pos, view

    def basis(self, th, span='adjacent'):
        """Basis (n_rows, L) of the weights of the states of u (transit_basis): u = 0, the transitions of each interval
        spread evenly between the gates of its classes (span 'extremes': one transition across the intermediate
        classes, weighted by the logit spacings), u = 1."""
        if not self.n_transit or span == 'adjacent':
            return transit_basis(self.groups, {})
        _, _, pos, _ = self.states(th)
        step = self.n_transit + 1
        borders = {i + 1: (pos[i * step], pos[(i + 1) * step]) for i in range(self.n_v - 1)}
        return transit_basis(self.groups, borders, span)

    def _rna(self, th, X, su, S):
        kl, dk, cc = self.rna_params(th)
        K = np.maximum(kl + dk * S, 1e-12)
        X3, s3 = X[:, None, None], su[:, None, None]
        r = K[None] * s3 if self.bf else np.broadcast_to(K[None], (len(X),) + K.shape)
        rate = cc if self.bf else cc / s3
        lp = gammaln(X3 + r) - gammaln(r) - gammaln(X3 + 1.0) + r * np.log(rate) - (X3 + r) * np.log1p(rate)
        return lp, r, rate, X3, s3

    def _atac(self, th, qu, Yu):
        """Per module: fragment probabilities per copy of its columns ([(U, K_r)] one per column) at each level and
        the log-likelihoods (U, K_r) of its fragments."""
        lv, eps, a = self.region_levels(th), expit(th[self.eps]), self.loadings(th)
        out = []
        for r, cols in enumerate(self.members):
            if len(cols) == 1 and not self.a_free[r]:  # one peak at a = 1
                c = int(cols[0])
                p = lv[r][None, :] * qu[:, None] + (1.0 - lv[r][None, :]) * eps[c]
                out.append(([p], binom_logpmf(Yu[:, c, None], self.A[c], p)))
                continue
            ps, ll = [], 0.0
            for c in cols:
                p = member_p(lv[r][None, :], a[c], eps[c], qu[:, None])
                ps.append(p)
                ll = ll + binom_logpmf(Yu[:, c, None], self.A[c], p)
            out.append((ps, ll))
        return out

    def log_prior(self, th):
        """Log prior of the eps."""
        e = expit(th[self.eps])
        return float(np.sum(self.eps_a * np.log(e) + self.eps_b * np.log1p(-e)))

    def log_lik(self, th, data):
        """Log-likelihoods (U, L, M) of the joint states for the cells data = (X, s, q, Y)."""
        X, su, qu, Yu = data
        ly = sum(lpy[:, self.combos[:, r]] for r, (_, lpy) in enumerate(self._atac(th, qu, Yu)))
        return self._rna(th, X, su, self.states(th)[0])[0] + ly[:, None, :]

    def neg_ll(self, th, Rn, data):
        """M-step objective -sum Rn log p - log prior (Rn: responsibilities x multiplicities, (U, L, M)) and its
        gradient."""
        X, su, qu, Yu = data
        kl, dk, cc = self.rna_params(th)
        S, dS = self.states(th)[:2]
        lv, eps, a = self.region_levels(th), expit(th[self.eps]), self.loadings(th)
        lp, r, rate, X3, s3 = self._rna(th, X, su, S)
        f = -np.sum(Rn * lp)
        GK = np.sum(Rn * (psi(X3 + r) - psi(r) + np.log(rate) - np.log1p(rate)) * (s3 if self.bf else 1.0), axis=0)
        g_rate = -np.sum(Rn * (r / rate - (X3 + r) / (1.0 + rate)) * (1.0 if self.bf else 1.0 / s3)) * cc
        grad = np.zeros(self.size)
        if self.n_grid == 1:
            grad[0], grad[1] = -np.sum(GK) * dk, g_rate
        else:
            grad[0] = -np.sum(GK) * kl
            grad[1] = -np.sum(GK * S) * dk
            grad[2] = g_rate
            grad[self.shape] -= dk * np.einsum('lm,lmp->p', GK, dS)  # mu, the levels and g0 move the RNA positions
        Rm = Rn.sum(axis=1)  # (U, M)
        for i, (ps, lpy) in enumerate(self._atac(th, qu, Yu)):
            Rr = Rm @ self.onehot_c[i]  # (U, K_i)
            f -= np.sum(Rr * lpy)
            ell = lv[i]
            free = self.a_free[i]
            for c, p in zip(self.members[i], ps):
                gp = Rr * binom_dlogp(Yu[:, c, None], self.A[c], p)
                if not free:  # one peak at a = 1
                    for j in range(len(ell) - 2):
                        grad[self.lv[i].start + j] -= np.sum(gp[:, j + 1] * (qu - eps[c])) * ell[j + 1] * (1 - ell[j + 1])
                    grad[self.eps.start + c] -= np.sum(gp * (1.0 - ell[None, :])) * eps[c] * (1 - eps[c])
                    continue
                for j in range(len(ell) - 2):
                    grad[self.lv[i].start + j] -= np.sum(gp[:, j + 1] * a[c] * (qu - eps[c])) * ell[j + 1] * (1 - ell[j + 1])
                grad[self.eps.start + c] -= np.sum(gp * (1.0 - a[c] * ell[None, :])) * eps[c] * (1 - eps[c])
                grad[self.a_pos[c]] -= np.sum(gp * ell[None, :] * (qu - eps[c])[:, None]) * a[c] * (1 - a[c])
        f -= self.log_prior(th)
        grad[self.eps] -= self.eps_a * (1.0 - eps) - self.eps_b * eps
        return f, grad


def _sort_levels(jg, th, Wc):
    """Intermediate levels of each region in increasing order, the weights (T, M) of the chromatin states permuted
    with them."""
    old = jg.combos.copy()
    for r, sl in enumerate(jg.lv):
        order = np.argsort(th[sl])
        if np.any(order != np.arange(len(order))):
            th[sl] = th[sl][order]
            old[:, r] = np.r_[0, order + 1, jg.n_chrom[r] - 1][old[:, r]]  # new level k <- old level
    if np.any(old != jg.combos):
        index = {tuple(cmb): m for m, cmb in enumerate(jg.combos)}
        Wc = Wc[:, [index[tuple(cmb)] for cmb in old]]
    return th, Wc


def fit_joint_grid(x, Y, q, w, vect_t, k_low, k_high, c, s=None, seuil=0.01, n_grid=2, n_chrom=None, n_transit=0,
                   chrom_mid=None, eps0=None, eps_max=0.1, eps_prior=None, eps_count=0.0, copies=2, mean_max=None,
                   c_max=None, n_em=300, tol=1e-8, transit_span='adjacent', mid=None, fix_mid=False, g0=0.0,
                   u_on=False, members=None, a0=None, g0_free=False):
    """
    Joint grid (JointGrid) of one gene: counts x (N,), fragments Y (N, P) of its peaks grouped into modules (members:
    the columns of each module, default one each; loadings learned from a0 (P,) for the modules of several columns;
    weights w of the modules, gate offset g0, or learned with g0_free; copies per column or one for all; u_on, two
    modes of sigma and g0 > 0: u = 1 in every cell, the RNA levels from the gate only: u = 0 and the transitions
    between it and the floor g0 of the gate excluded), capture q (N,),
    from the RNA start (k_low, k_high, c; one mode: k = k_high; three modes: central position mid, default 1/2, fixed
    with fix_mid) and the chromatin start (intermediate levels chrom_mid
    per module, default np.linspace; background eps0 per column, default the prior mean eps_prior or 1e-3; prior of weight
    eps_count, see JointGrid). As fit_grid_mixture: weights per time MAP (Dirichlet of the grid for u, CHROM_ALPHA for
    c; the mass of each transition spread evenly on its levels, per interval or across the intermediate classes by
    transit_span, see transit_basis), M-step by L-BFGS on the distinct
    (time, count, depth, capture, fragments), mean of the high mode at most mean_max, k_low floored. Returns a dict: levels (L_v,) and weights {t: (L_v,)}, posteriors post_view (N, L_v) of
    the RNA grid seen alone; rate c; mid (three modes, else None); post (N, L, M), weights_u {t: (L,)}, weights_c
    {t: (M,)} of the joint states;
    rna (L, M) RNA level of each joint state, transit (L,), view (L, M) its level in the RNA grid seen alone; chromatin
    levels, members, eps (P,), loadings a (P,), g0, combos (M, R), gate; loglik; None if it cannot be fitted.
    """
    x = np.asarray(x).astype(int)
    N = len(x)
    Y = np.minimum(np.asarray(Y).reshape(N, -1).astype(int), np.asarray(copies, dtype=int))
    q = np.asarray(q, dtype=float)
    n_mod = Y.shape[1] if members is None else len(members)
    n_chrom = [2] * n_mod if n_chrom is None else list(n_chrom)
    if N == 0 or (int(n_grid) >= 2 and not k_high > k_low):
        return None
    jg = JointGrid(n_grid, n_chrom, w, n_transit, copies, bf=s is not None and burst_frequency(),
                   eps_prior=eps_prior, eps_count=eps_count if eps_prior is not None else 0.0, g0=g0, members=members,
                   g0_free=g0_free)
    times, t_cell = np.unique(np.asarray(vect_t), return_inverse=True)
    t_cell = t_cell.reshape(-1)
    s_all = np.ones(N) if s is None else np.asarray(s, dtype=float)
    uk, mult = np.unique(np.column_stack([t_cell, x, np.round(s_all, 3), np.round(q, 3), Y]), axis=0,
                         return_counts=True)
    ti = uk[:, 0].astype(int)
    data = (uk[:, 1], uk[:, 2], uk[:, 3], uk[:, 4:].astype(int))

    c_hi = 1.0 / seuil if c_max is None else min(1.0 / seuil, c_max)
    cc0 = float(np.clip(c, seuil, c_hi))
    b_k, b_c, b_lv = (np.log(1e-8), np.log(1e5)), (np.log(seuil), np.log(c_hi)), tuple(logit(LEVEL_BOUNDS))
    if jg.n_grid == 1:
        th, bounds = [np.log(max(k_high, 1e-8)), np.log(cc0)], [b_k, b_c]
    else:
        th, bounds = [np.log(max(k_low, 1e-8)), np.log(max(k_high - k_low, 1e-8)), np.log(cc0)], [b_k, b_k, b_c]
        if jg.mu is not None:  # central mode of sigma
            m0 = float(logit(np.clip(0.5 if mid is None else mid, *MIDDLE_POS_BOUNDS)))
            th.append(m0)
            bounds.append((m0, m0) if fix_mid else tuple(logit(MIDDLE_POS_BOUNDS)))
    for r, k in enumerate(n_chrom):
        start = np.linspace(0, 1, k)[1:-1]
        if chrom_mid is not None and len(chrom_mid[r]) == k - 2:
            start = np.sort(np.asarray(chrom_mid[r], dtype=float))
        th += list(logit(np.clip(start, *LEVEL_BOUNDS)))
        bounds += [b_lv] * (k - 2)
    if jg.g0_free:
        th.append(float(logit(G0_START)))
        bounds.append(tuple(logit(G0_BOUNDS)))
    eps0 = (1e-3 if eps_prior is None else eps_prior) if eps0 is None else eps0
    th += list(logit(np.clip(np.broadcast_to(np.asarray(eps0, dtype=float), (jg.P,)), EPS_MIN, eps_max)))
    bounds += [(logit(EPS_MIN), logit(eps_max))] * jg.P
    if jg.n_a:
        a_start = np.ones(jg.P) if a0 is None else np.broadcast_to(np.asarray(a0, dtype=float), (jg.P,))
        th += list(logit(np.clip(a_start[jg.a_pos >= 0], *LOADING_BOUNDS)))
        bounds += [tuple(logit(LOADING_BOUNDS))] * jg.n_a
    th = np.array(th, dtype=float)

    # Constrained M-step: log(k_high / c) <= log_max, as fit_grid_mixture
    log_max = None if (mean_max is None or jg.n_grid == 1) else np.log(mean_max)
    mean_con = None if log_max is None else {
        'type': 'ineq', 'fun': lambda t: log_max + t[2] - np.logaddexp(t[0], t[1]),
        'jac': lambda t: np.r_[-np.exp(t[:2] - np.logaddexp(t[0], t[1])), 1.0, np.zeros(len(t) - 3)]}

    def on_bound(t):
        t = t.copy()
        high = np.exp(log_max + t[2])
        kl = min(np.exp(t[0]), high / 2)
        t[:2] = np.log([kl, high - kl])
        return t

    T, M = len(times), len(jg.combos)
    Tone = np.eye(T)[ti].T  # (T, U)
    u_on = bool(u_on) and jg.n_grid == 2 and jg.g0 > 0
    off = np.zeros(jg.L, bool)  # states of u excluded (u_on): u = 0 and the transitions of the first interval
    if u_on:
        off[0] = True
        off[jg.groups == 1] = jg.n_transit > 0

    def off_masses(W):  # masses (T, L) of u without the states excluded (u_on): no basin there
        if not off.any():
            return W
        W = np.where(off[None, :], 0.0, W)
        return W / np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
    span = transit_span if jg.n_transit and jg.n_v > 2 else 'adjacent'
    basis = jg.basis(th, span)
    n_ug = len(basis)
    Mu = np.full((T, n_ug), 1.0 / n_ug)  # masses of the modes and transitions of u per time
    Wu = off_masses(basis_weights(Mu, basis, jg.groups, span))
    Wc = np.full((T, M), 1.0 / M)
    prev = -np.inf
    for _ in range(n_em):
        lj = (jg.log_lik(th, data) + np.log(np.maximum(Wu[ti], 1e-300))[:, :, None]
              + np.log(np.maximum(Wc[ti], 1e-300))[:, None, :])
        lj[:, off, :] = -np.inf
        le = logsumexp(lj, axis=(1, 2), keepdims=True)
        Rn = np.exp(lj - le) * mult[:, None, None]
        ll = float(np.sum(le.ravel() * mult)) + jg.log_prior(th)
        Mu = grid_weights_update(basis_counts(Tone @ Rn.sum(axis=2), basis))
        Wu = off_masses(basis_weights(Mu, basis, jg.groups, span))
        Rc = Tone @ Rn.sum(axis=1) + CHROM_ALPHA
        Wc = Rc / Rc.sum(axis=1, keepdims=True)
        th0 = th
        th = minimize(jg.neg_ll, th0, args=(Rn, data), jac=True, method='L-BFGS-B', bounds=bounds).x
        if log_max is not None and np.logaddexp(th[0], th[1]) - th[2] > log_max:
            with warnings.catch_warnings():  # SLSQP clips its steps to the bounds, with a warning
                warnings.simplefilter('ignore', RuntimeWarning)
                th = on_bound(minimize(jg.neg_ll, th0, args=(Rn, data), jac=True, method='SLSQP', bounds=bounds,
                                       constraints=[mean_con]).x)
        th, Wc = _sort_levels(jg, th, Wc)
        if span == 'extremes' and jg.n_transit and jg.n_shape:  # the logit spacings move with mu and the levels
            basis = jg.basis(th, span)
            Wu = off_masses(basis_weights(Mu, basis, jg.groups, span))
        if jg.n_grid >= 2:  # floor of the low level, as fit_grid_mixture
            kl, dk, cc = np.exp(th[:3])
            floor = min(cc / 2, (kl + dk) / 100)
            if kl < floor:
                th[:3] = np.log([floor, max(kl + dk - floor, 1e-8), cc])
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    kl, dk, cc = jg.rna_params(th)
    if not (np.all(np.isfinite(th)) and dk > 0):
        return None
    lv, g0_hat = jg.region_levels(th), jg.gate_offset(th)
    S, _, pos, view = jg.states(th)
    lj = (jg.log_lik(th, (x.astype(float), s_all, q, Y)) + np.log(np.maximum(Wu[t_cell], 1e-300))[:, :, None]
          + np.log(np.maximum(Wc[t_cell], 1e-300))[:, None, :])
    lj[:, off, :] = -np.inf
    le = logsumexp(lj, axis=(1, 2), keepdims=True)
    post = np.exp(lj - le)
    to_view = np.eye(len(pos))[view.ravel()]  # (L M, L_v)
    return dict(levels=kl + dk * pos, c=cc, mid=None if jg.mu is None else float(expit(th[jg.mu])),
                post_view=post.reshape(N, -1) @ to_view,
                weights={t: np.outer(Wu[j], Wc[j]).ravel() @ to_view for j, t in enumerate(times)},
                post=post, weights_u={t: Wu[j] for j, t in enumerate(times)},
                weights_c={t: Wc[j] for j, t in enumerate(times)}, rna=kl + dk * S, transit=jg.transit.copy(),
                chrom_levels=lv, eps=expit(th[jg.eps]), combos=jg.combos, gate=jg.cbar(lv, g0_hat), n_grid=jg.n_grid,
                n_transit=jg.n_transit, n_groups_u=n_ug, n_chrom=list(jg.n_chrom), span=span, view=view,
                groups_u=jg.groups.copy(), loglik=float(le.sum()), u_on=u_on, members=[m.copy() for m in jg.members],
                a=jg.loadings(th), g0=g0_hat, g0_free=jg.g0_free, n_eps=jg.P, n_a=jg.n_a,
                w_gate=jg.w_unit * (1.0 - g0_hat))


def joint_criterion(fit, n_cells, criterion='bic', n_times=1, weights_per_time=False, free_mid=True,
                    u_per_time=False):
    """
    Criterion of a joint grid: BIC = -2 loglik + p log n, p = the RNA parameters (k_low, k_high, rate, and mu with
    three modes unless fixed; one mode: k, rate) + the masses of the stable states of u (none with u_on: u = 1 in every
    cell; per time with weights_per_time or u_per_time; the transitions cost nothing,
    as in mixture_criterion) + per module its intermediate levels, per peak its eps (and its loading in a module of
    several peaks), the gate offset when learned + the masses of the chromatin states (masses
    once, or per time with weights_per_time); 'icl': BIC + 2 entropy of the posteriors of the RNA grid seen alone
    (modes and transitions, span 'extremes': the transitions as one group), as mixture_criterion; 'loglik': -2 loglik.
    """
    if criterion == 'loglik':
        return -2.0 * fit['loglik']
    n_w = n_times if weights_per_time else 1
    n_wu = n_times if (weights_per_time or u_per_time) else 1
    p = (2 if fit['n_grid'] == 1 else 3 + int(fit['n_grid'] == 3 and free_mid)) + \
        (0 if fit.get('u_on') else (fit['n_grid'] - 1) * n_wu)
    p += sum(k - 2 for k in fit['n_chrom']) + fit.get('n_eps', len(fit['n_chrom'])) + fit.get('n_a', 0) + \
        int(fit.get('g0_free', False)) + (len(fit['combos']) - 1) * n_w
    bic = -2.0 * fit['loglik'] + p * np.log(n_cells)
    if criterion != 'icl':
        return bic
    L_v, n_tr = fit['post_view'].shape[1], int(fit['n_transit'] or 0)
    groups = transit_groups(L_v, n_tr)
    if fit['span'] == 'extremes' and n_tr and groups.max() > 2:
        groups = np.unique(np.where(groups % 2 == 1, 1, groups), return_inverse=True)[1].reshape(-1)
    grouped = fit['post_view'] @ np.eye(groups.max() + 1)[groups]
    return bic + 2.0 * float(-np.sum(grouped * np.log(np.maximum(grouped, 1e-300))))


def _time_weights(vect_t):
    """Times (T,) and their numbers of cells (T,)."""
    return np.unique(np.asarray(vect_t, dtype=float), return_counts=True)


def _correlation(E, V, C, n_t):
    """1 - within-time correlation (P, P) from the means E (T, P), variances V (T, P) and joint second moments C (T, P,
    P) of the levels per time, weights n_t sqrt(V_i V_j) (times where both vary); 1 off the diagonal without any."""
    cov = C - E[:, :, None] * E[:, None, :]
    sd = np.sqrt(np.maximum(V, 0.0))
    den = sd[:, :, None] * sd[:, None, :]
    ok = den > 1e-6
    wt = np.where(ok, n_t[:, None, None] * den, 0.0)
    rho = np.where(ok, cov / np.maximum(den, 1e-300), 0.0)
    tot = wt.sum(axis=0)
    out = 1.0 - np.where(tot > 0, (wt * rho).sum(axis=0) / np.maximum(tot, 1e-300), 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def joint_dissimilarity(fit, vect_t):
    """Dissimilarity (R, R) of the modules of a joint grid (layer 1: one peak each): 1 - within-time correlation of
    their levels under the masses of the chromatin states per time (weights_c), so that peaks switching in the same
    cells are close and peaks switching independently, at the same rate or not, are far."""
    times, n_t = _time_weights(vect_t)
    lv = np.stack([np.asarray(l, dtype=float)[fit['combos'][:, r]] for r, l in enumerate(fit['chrom_levels'])], axis=1)
    W = np.stack([np.asarray(fit['weights_c'][float(t)], dtype=float) for t in times])  # (T, M)
    E = W @ lv
    C = np.einsum('tm,mi,mj->tij', W, lv, lv)
    V = np.einsum('tii->ti', C) - E ** 2
    return _correlation(E, V, C, n_t.astype(float))


def atac_alone(Y, q, vect_t, copies=2, eps_prior=None, eps_count=0.0, eps_max=0.1, n_iter=50):
    """Each peak alone, from its fragments (open: capture q, closed: eps): background eps (P,) and open fraction per
    time (T, P) by EM (eps under its Beta prior), likelihoods closed / open L0, L1 (N, P) of the cells."""
    Y = np.asarray(Y, dtype=float)
    N, P = Y.shape
    t = np.asarray(vect_t, dtype=float)
    times, t_idx = np.unique(t, return_inverse=True)
    m = np.full(P, 1e-3) if eps_prior is None else np.broadcast_to(np.asarray(eps_prior, dtype=float), (P,))
    a_p, b_p = float(eps_count) * m, float(eps_count) * (1.0 - m)
    eps = np.clip(m, EPS_MIN, eps_max)
    pi = np.full((len(times), P), 0.5)
    L1 = np.exp(binom_logpmf(Y, copies, np.asarray(q, dtype=float)[:, None]))
    for _ in range(int(n_iter)):
        L0 = np.exp(binom_logpmf(Y, copies, np.broadcast_to(eps, Y.shape)))
        pc = pi[t_idx]
        r = pc * L1 / np.maximum(pc * L1 + (1 - pc) * L0, 1e-300)
        pi = np.clip(np.stack([r[t_idx == k].mean(axis=0) for k in range(len(times))]), 1e-4, 1 - 1e-4)
        cl = 1.0 - r
        eps = np.clip(((cl * Y).sum(axis=0) + a_p) / np.maximum((cl * copies).sum(axis=0) + a_p + b_p, 1e-12),
                      EPS_MIN, eps_max)
    L0 = np.exp(binom_logpmf(Y, copies, np.broadcast_to(eps, Y.shape)))
    return eps, pi, L0, L1


def pairwise_dissimilarity(L0, L1, pi, vect_t, n_iter=200, tol=1e-6, max_size=2e7, seed=0):
    """Dissimilarity (P, P) of the peaks from their fragments alone: per time, the four joint masses of the binary
    states of each pair by EM (likelihoods closed / open L0, L1 (N, P) fixed, start: independence at the open
    fractions pi (T, P)), their correlation (phi coefficient from the masses of the pair); 1 - mean over the times
    weighted by the cells and the spread sqrt(v_i v_j) of the pair (1 without any time where both vary); at most
    max_size cells x pairs per time (cells subsampled)."""
    t = np.asarray(vect_t, dtype=float)
    times, n_t = _time_weights(t)
    P = L0.shape[1]
    rng = np.random.default_rng(seed)
    num, tot = np.zeros((P, P)), np.zeros((P, P))
    for k, x in enumerate(times):
        idx = np.flatnonzero(t == x)
        n_max = max(int(max_size // max(P * P, 1)), 20)
        if len(idx) > n_max:
            idx = np.sort(rng.choice(idx, n_max, replace=False))
        l0, l1 = L0[idx], L1[idx]
        p = pi[k]
        m = [p[:, None] * p[None, :], p[:, None] * (1 - p[None, :]), (1 - p[:, None]) * p[None, :],
             (1 - p[:, None]) * (1 - p[None, :])]  # masses of (1, 1), (1, 0), (0, 1), (0, 0)
        lik = [l1[:, :, None] * l1[:, None, :], l1[:, :, None] * l0[:, None, :], l0[:, :, None] * l1[:, None, :],
               l0[:, :, None] * l0[:, None, :]]
        for _ in range(int(n_iter)):
            a = [mk[None] * lk for mk, lk in zip(m, lik)]
            z = np.maximum(sum(a), 1e-300)
            new = [(ak / z).mean(axis=0) for ak in a]
            done = max(float(np.max(np.abs(nk - mk))) for nk, mk in zip(new, m)) < tol
            m = new
            if done:
                break
        p_i, p_j = m[0] + m[1], m[0] + m[2]
        sd = np.sqrt(np.maximum(p_i * (1 - p_i), 0.0) * np.maximum(p_j * (1 - p_j), 0.0))
        ok = sd > 1e-3
        rho = np.where(ok, (m[0] - p_i * p_j) / np.maximum(sd, 1e-300), 0.0)
        num += np.where(ok, len(np.flatnonzero(t == x)) * sd * rho, 0.0)
        tot += np.where(ok, len(np.flatnonzero(t == x)) * sd, 0.0)
    out = 1.0 - np.where(tot > 0, num / np.maximum(tot, 1e-300), 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def module_partitions(D, max_modules, P=None):
    """Partitions of the P columns into M = 1..min(max_modules, P) modules {M: list of column arrays}, nested by
    average linkage on the dissimilarity D (P, P) (D None or max_modules 1: the single module of all the columns)."""
    P = D.shape[0] if P is None else int(P)
    if D is None or int(max_modules) <= 1:
        return {1: [np.arange(P)]}
    clusters = [[i] for i in range(P)]
    out = {}
    while True:
        if len(clusters) <= int(max_modules):
            out[len(clusters)] = [np.array(sorted(c), dtype=int) for c in clusters]
        if len(clusters) == 1:
            break
        best, pair = np.inf, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = float(np.mean(D[np.ix_(clusters[i], clusters[j])]))
                if d < best:
                    best, pair = d, (i, j)
        clusters[pair[0]] = clusters[pair[0]] + clusters.pop(pair[1])
    return out


def _loadings_start(open_frac, members):
    """Starting loadings (P,): open fraction of each column over that of the most open column of its module."""
    a = np.ones(len(open_frac))
    for m in members:
        if len(m) > 1:
            a[m] = np.clip(open_frac[m] / max(float(np.max(open_frac[m])), 1e-6), *LOADING_BOUNDS)
    return a


def fit_gene_multiome(x, Y, q, w, vect_t, s, starts_of, single_fit, seuil=0.01, c_max=None, min_components=1,
                      max_chrom=2, max_states=None, copies=2, eps_max=0.1, eps_prior=None, eps_count=0.0, n_transit=0,
                      mean_max=None, weights_per_time=False, max_grid=2, criterion='bic', mid=None, binary=None,
                      max_regions=3, max_modules=1, estimate_g0=False, shared_set=False):
    """
    Joint grid of one gene with peaks Y (N, P) (link weights w (P,); binary (P,) bool: peaks kept at two levels as
    modules of their own, shared by several genes; shared_set: the whole set of peaks is that of another gene, so that
    a single module of all of them stays binary), grouped into its chromatin modules in two layers:
    - P <= max_regions: layer 1, each peak a module of its own (the joint grid below), then the peaks grouped by
      joint_dissimilarity under its masses into M = 1..min(max_modules, P) modules (module_partitions; M = P: layer 1
      itself), each partition refitted (loadings from the open fractions of layer 1), the lowest BIC kept;
    - P > max_regions: directly the partitions of pairwise_dissimilarity of the peaks alone (atac_alone), M =
      1..max_modules, the lowest BIC kept;
    - estimate_g0: the gate offset learned (g0 free) against g0 = 0 by BIC, with u = 1 in every cell against u free
      when it is learned (u_on of fit_joint_grid: a gene always on, its lowest level the floor of the gate, not u = 0,
      so that a lagging mRNA is not read as an off gene).
    Each joint grid: one mode of sigma, two, or three with a central one (max_grid >= 3); one against two by BIC, then
    two against three by criterion (as the RNA grid); the other intermediate stable levels come from the chromatin. For
    each number of modes, the levels of each module (2..max_chrom, module by module by BIC, at most max_states
    chromatin states in all) are chosen with the transitions in the fit (n_transit levels per interval, free in the
    criterion), so that late mRNA is read as a transition, not as a chromatin level; with intermediate classes, one
    transition across them for the choice (span 'extremes', see TRANSIT_SPANS), freed per interval once the levels are
    chosen. starts_of(K): [(k_low, k_high, c, central positions)] of the grid of K modes (None without separated
    modes); mid: fixed central position (None: learned); single_fit(): fit (k, c) of one NB. Returns (levels (L_v,) of
    the RNA grid seen alone (stable levels k_low + dk cbar and transitions), rate, weights {t: (L_v,)}, posteriors
    (N, L_v), n_transit, chromatin dict: levels (per module), members (columns of each module), a and eps (P,), g0,
    w_gate (weights of the modules in the gate), combos, gate, weights_c, weights_u, n_chrom, rna (L, M), transit (L,),
    view (L, M), groups_u (L,) the mass groups of the states of u, mid the central mode of sigma (None without), post
    (N, L, M) float32 of the joint states).
    """
    n, T = len(x), len(np.unique(vect_t))
    Y = np.asarray(Y).reshape(n, -1)
    P = Y.shape[1]
    w = np.asarray(w, dtype=float)
    binary = np.zeros(P, bool) if binary is None else np.asarray(binary, dtype=bool)
    crit = lambda f, c='bic': joint_criterion(f, n, c, T, weights_per_time, free_mid=mid is None)

    def fit_modules(members, a0=None, eps0=None, g0_free=False):
        """Best joint grid of the gene with these modules (members: column arrays)."""
        R = len(members)
        wm = np.array([w[m].sum() for m in members])
        bin_m = [(len(m) == 1 and bool(binary[m[0]])) or (bool(shared_set) and len(m) == P) for m in members]
        kw = dict(s=s, seuil=seuil, c_max=c_max, copies=copies, eps_max=eps_max, eps_prior=eps_prior,
                  eps_count=eps_count, fix_mid=mid is not None, members=members, a0=a0, eps0=eps0, g0_free=g0_free)

        def best_start(K, n_chrom, sts, n_tr, span='extremes', u_on=False):
            best = None
            for st in sts:
                m0 = mid if mid is not None or K < 3 or len(st) < 4 else float(np.ravel(st[3])[0])
                k0 = max((st[0] - G0_START * st[1]) / (1.0 - G0_START), 1e-3 * st[1]) if u_on else st[0]  # floor
                f = fit_joint_grid(x, Y, q, wm, vect_t, k0, st[1], st[2], n_grid=K, n_chrom=n_chrom, n_transit=n_tr,
                                   mean_max=mean_max if K >= 2 else None, transit_span=span, mid=m0, u_on=u_on, **kw)
                if f is not None and (best is None or f['loglik'] > best['loglik']):
                    best = f
            return best

        def with_transits(K, n_chrom, sts, u_on=False):
            """Best grid at these levels, with the transitions (two RNA modes; without if they cannot be fitted)."""
            if K >= 2 and n_transit:
                f = best_start(K, n_chrom, sts, n_transit, u_on=u_on)
                if f is not None:
                    return f
            return best_start(K, n_chrom, sts, 0, u_on=u_on)

        def with_levels(K, sts, u_on=False):
            """Best grid over the numbers of levels of the modules, module by module by BIC."""
            best = with_transits(K, [2] * R, sts, u_on)
            if best is None:
                return None
            for r in range(R):
                if bin_m[r]:
                    continue
                for k in range(3, int(max_chrom) + 1):
                    n_chrom = list(best['n_chrom'])
                    n_chrom[r] = k
                    if max_states is not None and np.prod(n_chrom) > max_states:  # chromatin states capped
                        break
                    f = with_transits(K, n_chrom, sts, u_on)
                    if f is not None and crit(f) < crit(best):
                        best = f
            return best

        fits = {}
        if starts_of is not None:
            for K in range(2, min(int(max_grid), 3) + 1):
                f = with_levels(K, starts_of(K))
                if f is not None:
                    fits[K] = f
            if g0_free and 2 in fits:  # gate offset: u = 1 in every cell (levels from the gate only) against u free
                f = with_levels(2, starts_of(2), u_on=True)  # masses of u per time: what u = 1 everywhere saves
                crit_u = lambda f: joint_criterion(f, n, 'bic', T, weights_per_time, free_mid=mid is None,
                                                   u_per_time=True)
                if f is not None and crit_u(f) < crit_u(fits[2]):
                    fits[2] = f
        if min_components <= 1 or not fits:
            k1, c1 = single_fit()
            f = with_levels(1, [(k1, k1, c1)])
            if f is not None:
                fits[1] = f
        if not fits:
            raise RuntimeError("multiome: no joint grid could be fitted")
        several = [k for k in fits if k > 1]
        first = min(several) if several else None  # one mode against the first of more by BIC, then criterion
        if first is None or (1 in fits and crit(fits[1]) <= crit(fits[first])):
            best = fits[min(fits)]
        else:
            best = fits[min(several, key=lambda k: crit(fits[k], criterion))]
        if best['n_transit'] and best['span'] == 'extremes':  # levels chosen: transitions freed per interval
            lv = best['levels']
            free = fit_joint_grid(x, Y, q, wm, vect_t, lv[0], lv[-1], best['c'], n_grid=best['n_grid'],
                                  n_chrom=best['n_chrom'], n_transit=best['n_transit'],
                                  chrom_mid=[l[1:-1] for l in best['chrom_levels']], mean_max=mean_max,
                                  transit_span='adjacent', mid=best['mid'], u_on=best['u_on'],
                                  **dict(kw, eps0=best['eps'], a0=best['a']))
            if free is not None and free['loglik'] >= best['loglik']:
                best = free
        return best

    single = [np.array([p]) for p in range(P)]
    M_max = max(min(int(max_modules), P), 1)
    if P <= int(max_regions):  # layer 1: each peak a module of its own
        layer1 = fit_modules(single)
        cands = {P: layer1} if M_max >= P else {}
        if P > 1 and (M_max < P or M_max > 1):  # layer 2: peaks grouped by the joint masses of layer 1
            tt, n_t = _time_weights(vect_t)
            lv1 = [np.asarray(layer1['chrom_levels'][r], dtype=float)[layer1['combos'][:, r]] for r in range(P)]
            Wt = np.stack([np.asarray(layer1['weights_c'][float(t)], dtype=float) for t in tt])
            open_frac = (n_t[:, None] * (Wt @ np.stack(lv1, axis=1))).sum(axis=0) / n_t.sum()
            D = None if M_max <= 1 else joint_dissimilarity(layer1, vect_t)
            for k, m in sorted(module_partitions(D, M_max, P).items()):
                if k not in cands:
                    cands[k] = fit_modules(m, a0=_loadings_start(open_frac, m), eps0=layer1['eps'])
        best = min(cands.values(), key=crit)
    else:  # direct layer 2: peaks grouped from their fragments alone
        eps1, pi, L0, L1 = atac_alone(Y, q, vect_t, copies, eps_prior, eps_count, eps_max)
        _, n_t = _time_weights(vect_t)
        open_frac = (n_t[:, None] * pi).sum(axis=0) / n_t.sum()
        D = None if M_max <= 1 else pairwise_dissimilarity(L0, L1, pi, vect_t)
        cands = [fit_modules(m, a0=_loadings_start(open_frac, m), eps0=eps1)
                 for k, m in sorted(module_partitions(D, M_max, P).items())
                 if k == 1 or max_states is None or 2 ** k <= max_states]
        best = min(cands, key=crit)
    if estimate_g0:  # gate offset learned against g0 = 0
        f = fit_modules(best['members'], a0=best['a'], eps0=best['eps'], g0_free=True)
        if f is not None and crit(f) < crit(best):
            best = f
    chrom = {k: best[k] for k in ('eps', 'combos', 'gate', 'weights_c', 'weights_u', 'n_chrom', 'rna', 'transit',
                                  'view', 'groups_u', 'mid', 'members', 'a', 'g0', 'w_gate')}
    chrom.update(levels=best['chrom_levels'], post=best['post'].astype(np.float32))
    return best['levels'], best['c'], best['weights'], best['post_view'], best['n_transit'], chrom


def joint_state(chrom):
    """Joint states of one gene for the basins (from its chromatin dict): post (N, L, M), view (L, M), gate (M,),
    groups_u (L,), transit (L,), mid the central mode of sigma (None without), regions (R_g,) and combos (M, R_g) of
    the chromatin states, masses wu {t: (L,)} of u and wc
    {t: (M,)} of the chromatin states, rna (L, M) RNA levels of the joint states, basin_c (N,) chromatin state and
    basin_u (N,) state of u of the joint basins (None before them)."""
    return dict(post=chrom['post'], view=np.asarray(chrom['view'], dtype=int), mid=chrom.get('mid'),
                rna=np.asarray(chrom['rna'], dtype=float),
                regions=np.asarray(chrom['regions'], dtype=int), combos=np.asarray(chrom['combos'], dtype=int),
                gate=np.asarray(chrom['gate'], dtype=float), groups_u=np.asarray(chrom['groups_u'], dtype=int),
                transit=np.asarray(chrom['transit'], dtype=bool), wu=chrom['weights_u'], wc=chrom['weights_c'],
                basin_c=chrom.get('basin_c'), basin_u=chrom.get('basin_u'))


def _saved(z, key):
    """Array key of the npz z, with an explicit error when the file predates it."""
    if key not in z.files:
        raise ValueError(f"chromatin_mixture.npz has no {key}: rerun infer_mixture")
    return z[key]


def load_joint_states(out_dir, gene_names, n_stimuli):
    """Joint states {gene index: joint_state} of cardamomOT/chromatin_mixture.npz (gene_names: the genes of the data,
    after the n_stimuli stimuli); {} without the file."""
    path = os.path.join(out_dir, 'chromatin_mixture.npz')
    if not os.path.exists(path):
        return {}
    z = np.load(path, allow_pickle=False)
    times = z['times']
    index = {str(n): n_stimuli + i for i, n in enumerate(gene_names)}
    out = {}
    for name in z['genes']:
        name = str(name)
        if name not in index:
            raise ValueError(f"chromatin_mixture.npz: gene {name} not in the data: rerun infer_mixture")
        out[index[name]] = joint_state(dict(
            post=z[f'joint_{name}'], view=z[f'view_{name}'], gate=z[f'gate_{name}'], groups_u=z[f'groups_u_{name}'],
            transit=z[f'transit_{name}'], basin_c=z[f'basin_c_{name}'], regions=z[f'regions_{name}'],
            rna=z[f'rna_{name}'],
            basin_u=_saved(z, f'basin_u_{name}'),
            combos=z[f'combos_{name}'],
            mid=None if not np.isfinite(z[f'mid_{name}']) else float(z[f'mid_{name}']),
            weights_u={float(t): z[f'weights_u_{name}'][j] for j, t in enumerate(times)},
            weights_c={float(t): z[f'weights_c_{name}'][j] for j, t in enumerate(times)}))
    return out


LINK_KEYS = ('link_gene', 'link_region', 'link_w', 'offset_gene', 'offset')
MEMBER_KEYS = ('member_region', 'member_peak', 'member_a', 'member_eps')


def load_chromatin_regions(out_dir):
    """Modules of cardamomOT/chromatin_mixture.npz: modules (names), levels (R, K), open posteriors post_c (N, R, K),
    capture (N,), their members (member_region, member_peak: name of the peak, member_a: loading, member_eps:
    background) and the copies per peak, the links gene - module: link_gene (gene index after the stimuli),
    link_region, link_w (weight of the module in the gate of the gene; a module of several genes has one link per
    gene), offset_gene / offset the gate offsets of the genes, clock_rho / clock_kbar (R,) mRNA clock and speeds of
    the binary modules; None without the file."""
    path = os.path.join(out_dir, 'chromatin_mixture.npz')
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    out = {k: _saved(z, k) for k in ('modules', 'levels', 'post_c', 'capture', 'copies')}
    out['copies'] = int(out['copies'])
    for k in LINK_KEYS + MEMBER_KEYS + ('clock_rho', 'clock_kbar'):
        out[k] = _saved(z, k)
    out['member_peak'] = out['member_peak'].astype(str)
    return out


def with_fragments(cr, atac):
    """Regions cr with the member fragments Ym (N, P_m) of the cells of atac (AtacData: its peaks hold every member)."""
    col = {str(p): i for i, p in enumerate(atac.peaks)}
    missing = [p for p in np.asarray(cr['member_peak']).astype(str) if p not in col]
    if missing:
        raise ValueError(f"multiome: {len(missing)} peaks of the modules not in the ATAC data (e.g. {missing[0]}): "
                         "rerun infer_mixture")
    idx = np.array([col[str(p)] for p in cr['member_peak']], dtype=int)
    return dict(cr, Ym=np.asarray(atac.Y)[:, idx], copies=int(atac.copies))


def gate_matrix(cr, G_tot, n_stimuli):
    """(W (G_tot, R) weights of the modules in the gates of the genes, g0 (G_tot,) their gate offsets) of the modules
    cr (its links); rows of the stimuli and of the genes without module 0."""
    W, g0 = np.zeros((G_tot, len(cr['levels']))), np.zeros(G_tot)
    W[n_stimuli + np.asarray(cr['link_gene'], dtype=int), np.asarray(cr['link_region'], dtype=int)] = \
        np.asarray(cr['link_w'], dtype=float)
    g0[n_stimuli + np.asarray(cr['offset_gene'], dtype=int)] = np.asarray(cr['offset'], dtype=float)
    return W, g0


def region_genes(cr):
    """Genes (indices after the stimuli, sorted) of each module of cr (list of R arrays; a shared module: several)."""
    out = [set() for _ in range(len(cr['levels']))]
    for g, r in zip(np.asarray(cr['link_gene'], dtype=int), np.asarray(cr['link_region'], dtype=int)):
        out[r].add(int(g))
    return [np.array(sorted(o), dtype=int) for o in out]


def module_lik(Ym_r, q, a, eps, copies):
    """Log-likelihoods (N, 2) closed / open of the member fragments Ym_r (N, n_r) of one module (loadings a, eps
    (n_r,))."""
    y = np.asarray(Ym_r, dtype=float).reshape(len(q), -1)
    a, eps = np.asarray(a, dtype=float), np.asarray(eps, dtype=float)
    l0 = binom_logpmf(y, copies, np.broadcast_to(eps[None, :], y.shape)).sum(axis=1)
    l1 = binom_logpmf(y, copies, member_p(1.0, a[None, :], eps[None, :], np.asarray(q, dtype=float)[:, None])).sum(axis=1)
    return np.column_stack([l0, l1])


def shared_posterior(parts, Ym_r, q, copies):
    """Open posterior (N, 2) of a binary module shared by several genes, from the joint mixture of each gene parts =
    [(posterior (N, 2) of the module, prior (N, 2) of its time, loadings a, eps (n_r,) of the gene's fit)]: each gene's
    message is its posterior without the fragments and the prior, mu_g = p_g / (L_g pi_g); p proportional to pi L
    prod_g mu_g, pi the mean prior of the genes, L the member fragments Ym_r (N, n_r) at the mean loadings and eps
    (captures q, copies per peak); returns (posterior, a, eps)."""
    a = np.mean([np.asarray(p[2], dtype=float) for p in parts], axis=0)
    eps = np.mean([np.asarray(p[3], dtype=float) for p in parts], axis=0)
    lp = np.log(np.maximum(np.mean([pr for _, pr, _, _ in parts], axis=0), 1e-300)) + module_lik(Ym_r, q, a, eps, copies)
    for post, pr, a_g, e_g in parts:
        lp += np.log(np.maximum(post, 1e-300)) - module_lik(Ym_r, q, a_g, e_g, copies) - np.log(np.maximum(pr, 1e-300))
    P = np.exp(lp - lp.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True), a, eps


def collect_chromatin(chroms, atac, vect_t):
    """
    Chromatin outputs of the mixture from the per-gene results {g: chromatin dict, with peaks: the indices of its
    peaks in atac}: the modules of all genes (a module of several genes when they have the same peaks and are binary
    in each: its posteriors combined, shared_posterior; otherwise each gene its own module, a peak may be a member of
    several), regions of each gene dict set to its module indices; per module its levels (R, K) (NaN-padded) and the
    posteriors post_c (N, R, K); its members (member_region, member_peak: index in atac.peaks, member_a, member_eps);
    links gene - module with the weights of the gate, gate offsets; genes: the per-gene dicts.
    """
    N = atac.Y.shape[0]
    t = np.asarray(vect_t, dtype=float)
    mods, index = [], {}
    for g in sorted(chroms):
        ch = chroms[g]
        gp = np.asarray(ch['peaks'], dtype=int)
        regs = []
        for j, m in enumerate(ch['members']):
            key = tuple(sorted(int(gp[c]) for c in m))
            binary = len(ch['levels'][j]) == 2
            r = index.get(key) if binary else None
            if r is None:
                r = len(mods)
                mods.append(dict(key=key, of=[]))
                if binary:
                    index[key] = r
            mods[r]['of'].append((g, j))
            regs.append(r)
        ch['regions'] = np.array(regs, dtype=int)
    R = len(mods)
    K = max([len(l) for ch in chroms.values() for l in ch['levels']] + [2])
    levels, post_c = np.full((R, K), np.nan), np.zeros((N, R, K), dtype=np.float32)
    m_reg, m_peak, m_a, m_eps = [], [], [], []
    for r, md in enumerate(mods):
        peaks = list(md['key'])
        parts = []
        for g, j in md['of']:
            ch = chroms[g]
            gp = np.asarray(ch['peaks'], dtype=int)
            cols = np.asarray(ch['members'][j], dtype=int)
            order = [int(np.flatnonzero(gp[cols] == pk)[0]) for pk in peaks]  # columns in the order of the key
            cols = cols[order]
            Kr = len(ch['levels'][j])
            onehot = np.eye(Kr)[ch['combos'][:, j]]  # (M, K_r)
            post = ch['post'].sum(axis=1) @ onehot
            prior = np.stack([np.asarray(ch['weights_c'][float(x)], dtype=float) @ onehot for x in t])
            parts.append((post, prior, np.asarray(ch['a'], dtype=float)[cols], np.asarray(ch['eps'], dtype=float)[cols]))
            levels[r, :Kr] = ch['levels'][j]
            post_c[:, r, :Kr] = post
        a_r, eps_r = parts[0][2], parts[0][3]
        if len(parts) > 1:  # shared module (binary): one posterior from all its genes
            post2, a_r, eps_r = shared_posterior(parts, atac.Y[:, peaks], atac.q, int(atac.copies))
            post_c[:, r, :2] = post2
            levels[r, :] = np.nan
            levels[r, :2] = [0.0, 1.0]
        m_reg += [r] * len(peaks)
        m_peak += peaks
        m_a += list(a_r)
        m_eps += list(eps_r)
    links = [(g, int(r), float(ch['w_gate'][j])) for g, ch in sorted(chroms.items())
             for j, r in enumerate(ch['regions'])]
    return dict(levels=levels, post_c=post_c, genes=dict(chroms), shared=[r for r, md in enumerate(mods)
                                                                        if len(md['of']) > 1],
                member_region=np.array(m_reg, dtype=int), member_peak=np.array(m_peak, dtype=int),
                member_a=np.array(m_a, dtype=float), member_eps=np.array(m_eps, dtype=float), links=links,
                offsets={g: float(ch['g0']) for g, ch in chroms.items()})


def module_names(cm, gene_names, n_stimuli):
    """Names (R,) of the modules of the mixture cm: the genes of each module joined by '+', with ':k' (its slot in its
    first gene) when that gene has several modules."""
    if gene_names is None:
        return [f'module{r}' for r in range(len(cm['levels']))]
    genes, slot = {}, {}
    for g, r, _ in cm['links']:
        genes.setdefault(r, []).append(g)
    n_mod = {g: len(ch['regions']) for g, ch in cm['genes'].items()}
    for g, ch in cm['genes'].items():
        for j, r in enumerate(ch['regions']):
            slot.setdefault(int(r), (g, j))
    out, seen = [], set()
    for r in range(len(cm['levels'])):
        gs = sorted(set(genes.get(r, [])))
        name = '+'.join(str(gene_names[g - n_stimuli]) for g in gs)
        g1, j1 = slot.get(r, (None, 0))
        if g1 is not None and n_mod[g1] > 1:
            name += f':{j1 + 1}'
        while name in seen:
            name += "'"
        seen.add(name)
        out.append(name)
    return out


def chromatin_regions(model, gene_names=None):
    """Modules of the mixture of model (chrom_mixture, atac) as load_chromatin_regions: modules (names, module_names),
    levels (R, K), open posteriors post_c (N, R, K), capture (N,), the members (member_region, member_peak: names,
    member_a, member_eps) and the copies per peak, the links gene - module (link_gene, link_region, link_w) and the
    gate offsets (offset_gene, offset), clock_rho and clock_kbar (R,) the mRNA clock and its speeds (NaN before it)."""
    cm, atac, ns = model.chrom_mixture, model.atac, model.n_stimuli
    R = len(cm['levels'])
    lg = np.array([g - ns for g, _, _ in cm['links']], dtype=int)
    lr = np.array([r for _, r, _ in cm['links']], dtype=int)
    lw = np.array([w for _, _, w in cm['links']], dtype=float)
    og = np.array(sorted(cm['offsets']), dtype=int)
    return dict(modules=np.array(module_names(cm, gene_names, ns), dtype=str), levels=cm['levels'],
                post_c=cm['post_c'], capture=atac.q, copies=int(atac.copies),
                member_region=cm['member_region'], member_peak=np.array(atac.peaks, dtype=str)[cm['member_peak']],
                member_a=cm['member_a'], member_eps=cm['member_eps'],
                link_gene=lg, link_region=lr, link_w=lw, offset_gene=og - ns,
                offset=np.array([cm['offsets'][g] for g in og], dtype=float),
                clock_rho=np.asarray(cm.get('clock_rho', np.full(R, np.nan)), dtype=float),
                clock_kbar=np.asarray(cm.get('clock_kbar', np.full(R, np.nan)), dtype=float))


def save_chromatin_mixture(model, out_dir, gene_names, vect_t, verb=True):
    """
    cardamomOT/chromatin_mixture.npz: the modules (chromatin_regions: names, levels (R, K), post_c (N, R, K), members
    and copies, links gene - module and gate offsets, mRNA clock); capture (N,), times; per gene with modules (genes):
    joint_<gene> (N, L, M) posteriors of (u, chromatin state), combos_<gene> (M, R_g) levels of its modules in each
    state, regions_<gene> (R_g,) its modules, weights_c_<gene> (T, M) masses of the chromatin states per time,
    weights_u_<gene> (T, L) of the states of u, rna_<gene> (L, M) RNA level of each joint state, transit_<gene> (L,)
    its transition levels, view_<gene> (L, M) its level in the RNA grid seen alone, gate_<gene> (M,) the gates of the
    chromatin states, groups_u_<gene> (L,) the mass groups of the states of u, mid_<gene> the central mode of sigma
    (NaN without) and basin_c_<gene> (N,) the chromatin state of the joint basin of each cell.
    """
    cm, ns = model.chrom_mixture, model.n_stimuli
    times = np.sort(np.unique(np.asarray(vect_t, dtype=float)))
    out = dict(chromatin_regions(model, gene_names), times=times,
               genes=np.array([gene_names[g - ns] for g in cm['genes']], dtype=str))
    for g, ch in cm['genes'].items():
        name = gene_names[g - ns]
        out[f'joint_{name}'] = ch['post']
        out[f'combos_{name}'] = ch['combos']
        out[f'regions_{name}'] = np.asarray(ch['regions'], dtype=int)
        out[f'weights_c_{name}'] = np.stack([ch['weights_c'][t] for t in times])
        out[f'weights_u_{name}'] = np.stack([ch['weights_u'][t] for t in times])
        out[f'rna_{name}'], out[f'transit_{name}'], out[f'view_{name}'] = ch['rna'], ch['transit'], ch['view']
        out[f'gate_{name}'], out[f'groups_u_{name}'], out[f'basin_c_{name}'] = ch['gate'], ch['groups_u'], ch['basin_c']
        out[f'basin_u_{name}'] = ch['basin_u']
        out[f'mid_{name}'] = np.nan if ch.get('mid') is None else float(ch['mid'])
    path = os.path.join(out_dir, 'chromatin_mixture.npz')
    np.savez_compressed(path, **out)
    if verb:
        sizes = np.bincount(cm['member_region'], minlength=len(cm['levels']))
        print(f"[multiome] Chromatin mixture saved to {path}: {len(cm['levels'])} modules on {len(cm['genes'])} "
              f"genes, {len(cm['member_region'])} member peaks ({sizes.min() if len(sizes) else 0}-"
              f"{sizes.max() if len(sizes) else 0} per module), {len(cm['shared'])} shared by several genes")
    return path


def test_joint_posteriors(J, ll_mod, x, s, vect_t, rate, depth_model='mean', n_em=30):
    """
    Joint posteriors of held-out cells for one gene under the joint mixture of the training (infer_test): J its joint
    states (joint_state: RNA levels rna (L, M), combos, regions, masses wu / wc of the training times), ll_mod (n, R,
    K) the log-likelihoods of the member fragments of the cells at each level of every module (modules.Members.loglik),
    x (n,) counts at the depths s (n,) (None: 1), rate the NB rate of the gene. Masses pi_t(u) pi_t(c) of the held-out
    cells of each time by EM from those of the nearest training time, as the RNA mixture of the test cells. Returns
    (post (n, L, M), wu {t: (L,)}, wc {t: (M,)}).
    """
    x = np.asarray(x, dtype=float)
    s = np.ones(len(x)) if s is None else np.asarray(s, dtype=float)
    K = np.maximum(np.asarray(J['rna'], dtype=float), 1e-12)[None]  # (1, L, M)
    bf = burst_frequency(depth_model)
    r = K * s[:, None, None] if bf else np.broadcast_to(K, (len(x),) + K.shape[1:])
    lr = rate if bf else rate / s[:, None, None]
    X3 = x[:, None, None]
    ll = gammaln(X3 + r) - gammaln(r) - gammaln(X3 + 1.0) + r * np.log(lr) - (X3 + r) * np.log1p(lr)
    for j, reg in enumerate(np.asarray(J['regions'], dtype=int)):
        ll = ll + np.asarray(ll_mod)[:, reg, np.asarray(J['combos'])[:, j]][:, None, :]
    vect_t = np.asarray(vect_t, dtype=float)
    t_tr = np.array(sorted(J['wu']), dtype=float)
    post = np.zeros(ll.shape)
    wu, wc = {}, {}
    for t in np.unique(vect_t):
        m = vect_t == t
        t0 = float(t_tr[np.argmin(np.abs(t_tr - t))])
        a, b = np.asarray(J['wu'][t0], dtype=float), np.asarray(J['wc'][t0], dtype=float)
        for _ in range(int(n_em)):
            lp = ll[m] + np.log(np.maximum(a, 1e-300))[None, :, None] + np.log(np.maximum(b, 1e-300))[None, None, :]
            P = np.exp(lp - logsumexp(lp, axis=(1, 2), keepdims=True))
            a, b = P.sum(axis=2).mean(axis=0), P.sum(axis=1).mean(axis=0)
        post[m], wu[float(t)], wc[float(t)] = P, a, b
    return post, wu, wc


def combine_shared(joint, post_c, Ym, q, mem, vect_t):
    """Posteriors post_c (n, R, K) with each binary module of several genes of joint {g: joint_state} (post, combos,
    regions, masses wc per time) replaced by the combination of their posteriors (shared_posterior; members mem
    (modules.Members), member fragments Ym (n, P_m), captures q); returns (post_c, shared modules)."""
    t = np.asarray(vect_t, dtype=float)
    of = {}
    for g, J in joint.items():
        for j, r in enumerate(np.asarray(J['regions'], dtype=int)):
            of.setdefault(int(r), []).append((g, j))
    shared = sorted(r for r, gl in of.items() if len(gl) > 1)
    out = np.array(post_c, dtype=np.float32, copy=True)
    for r in shared:
        cols, a, eps = mem.subset(r)
        parts = []
        for g, j in of[r]:
            J = joint[g]
            onehot = np.eye(2)[np.asarray(J['combos'], dtype=int)[:, j]]
            parts.append((np.asarray(J['post'], dtype=float).sum(axis=1) @ onehot,
                          np.stack([np.asarray(J['wc'][float(x)], dtype=float) @ onehot for x in t]), a, eps))
        out[:, r, :2] = shared_posterior(parts, np.asarray(Ym)[:, cols], q, mem.copies)[0]
    return out, shared


def region_posteriors(joint, n_cells, levels):
    """Posteriors (n, R, K) of the levels of every region from the joint posteriors of the genes {g: joint_state}
    (post (n, L, M), combos, regions), as collect_chromatin; levels (R, K) NaN-padded."""
    R, K = np.shape(levels)
    out = np.zeros((n_cells, R, K), dtype=np.float32)
    for J in joint.values():
        Pm = np.asarray(J['post'], dtype=float).sum(axis=1)
        combos = np.asarray(J['combos'], dtype=int)
        for j, reg in enumerate(np.asarray(J['regions'], dtype=int)):
            Kr = int(np.sum(np.isfinite(levels[reg])))
            out[:, reg, :Kr] = Pm @ np.eye(Kr)[combos[:, j]]
    return out
