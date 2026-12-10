"""
Chromatin network and speeds along the trajectories (article/multiomics.tex, eq. chromfit). For each binary region r,
the regulatory input sigma(b_r + sum_j theta_rj P_j) of the mirror rates and the speed kbar_r are fitted by maximising
the likelihood of the fragments of the target cells of the trajectory intervals, the open probability of the source
cell (its posterior, teacher forcing) being propagated along the protein path of the interval:
p(t_{j+1}) = p(t_j) exp(-kbar dt) + sum_q w_q(kbar) sigma(Z(P(s_q))) (nodes s_q regular, hat functions). Penalty: L1 on
theta at the QUT level of the null model (theta = 0), whose support is ordered by |theta| and cut by EBIC (refits
without L1, with the ridge); log-normal prior N(mu0, tau0^2) on log kbar, kbar >= kbar_min (lower bound from the mean accessibility per
time). As the GRN: first fit (QUT + ridge), then refinement (until min_n_loops) or EBIC path (after), the path ordered
by |theta| of the first fit; the anchor of the scale of the refits is the self-regulation (protein of the gene of the
region, with chrom_self_regulation) held at its first-fit value when the first fit keeps it, else the basal held at
its first-fit value (the path then starting from no regulator at all). With the self-regulation and a free speed, the
speed is that of the fit without the self-regulation, held in the fit with it.
"""
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit

from .atac import binom_logpmf
from .modules import member_p, LOG_UNDERFLOW
from ..inference.sigma import chrom_features

BRIDGE_INTERVALS = 4  # regular sub-intervals of each trajectory interval (nodes s_q = t_j + q dt / Q)
SPEED_TAU0 = np.log(10.0)  # width of the log-normal prior of the speeds: one decade at one standard deviation
QUT_DRAWS = 100  # null draws of the target fragments for the QUT level of the L1 penalty
KMIN_QUANTILE, KMIN_BOOT = 0.1, 100  # conservative lower bound: quantile over bootstraps of the cells of each time
KMIN_RANGE = (0.05, 0.95)  # mean accessibilities used by the bound (posteriors saturate near 0 and 1 with few copies)
THETA_MAX = 50.0
FLAT_BASAL = 10.0  # basal of a region without variability: +/- this value, the sign of its dominant level
PRIOR_W0 = 10.0  # weight of the speed prior of the refits after the loop (variance tau0^2 / W0)
STATIONARY_DT = 1e9  # length of the rows of the stationary start: open probability sigma(Z) whatever the speed


def stationary_open(s, k, tilt):
    """Open probability (n,) of a population at rest under the input s (n,) and the speed k when its open cells grow at
    tilt (n,) more than its closed ones: root in [0, 1] of k (s - p) + tilt p (1 - p) = 0 (s at tilt 0), and its
    derivatives in s and k."""
    s, t = np.asarray(s, dtype=float), np.asarray(tilt, dtype=float)
    disc = np.sqrt((k - t) ** 2 + 4.0 * t * k * s)
    p = np.where(k >= t, 2.0 * k * s / np.maximum((k - t) + disc, 1e-300),
                 ((t - k) + disc) / (2.0 * np.where(t > 0, t, 1.0)))  # the form without cancellation
    p = np.clip(p, 0.0, 1.0)
    den = np.maximum(k - t * (1.0 - 2.0 * p), 1e-300)
    return p, k / den, (s - p) / den


def stationary_start(nodes, dt, src, tgt, w, first):
    """Intervals (nodes, dt, src, tgt, w) plus one row per interval leaving a cell of first (N,) bool (cells at the
    first time of their sample): that cell read at the stationary law of its region under its own proteins (constant
    protein path, infinite length: open probability sigma(Z(P))), with the weight of the interval."""
    rows = np.flatnonzero(np.asarray(first, dtype=bool)[src])
    if not rows.size:
        return nodes, dt, src, tgt, w
    st = np.repeat(nodes[rows, :1], nodes.shape[1], axis=1)
    return (np.concatenate([nodes, st]), np.concatenate([np.asarray(dt, float), np.full(rows.size, STATIONARY_DT)]),
            np.concatenate([src, src[rows]]), np.concatenate([tgt, src[rows]]),
            np.concatenate([np.asarray(w, float), np.asarray(w, float)[rows]]))


def hat_weights(k, dt, Q):
    """Weights (n, Q + 1) of the nodes s_q = t + q dt / Q (n intervals of lengths dt) of the kernel k exp(-k (t + dt -
    s)) integrated against their hat functions: A = sum_q w_q sigma(s_q) for sigma linear between nodes; they sum to
    1 - exp(-k dt)."""
    a = k * np.asarray(dt, dtype=float) / Q
    small = a < 1e-8
    a_ = np.where(small, 1.0, a)
    # Side of a node towards the end of the interval times exp(-a), (1 - e^-a - a e^-a) / a (no overflow for large a)
    later = np.where(small, a / 2, (-np.expm1(-a_) - a_ * np.exp(-a_)) / a_)
    earlier = np.where(small, a / 2, (a_ - 1.0 + np.exp(-a_)) / a_)  # side towards its start
    q = np.arange(Q + 1)
    decay = np.exp(-(Q - q)[None, :] * a[:, None])  # exp(-k (t_end - s_q))
    decay_l = np.exp(-np.maximum(Q - q - 1, 0)[None, :] * a[:, None])  # exp(-k (t_end - s_q) + a)
    w = decay_l * later[:, None] + decay * earlier[:, None]
    w[:, 0] = decay_l[:, 0] * later
    w[:, -1] = earlier
    return w


def speed_prior_centre(times):
    """mu0 = -1/2 log((t_T - t_1) min dt): log of the geometric middle of the speeds that the sampling resolves."""
    t = np.sort(np.unique(np.asarray(times, dtype=float)))
    return -0.5 * np.log((t[-1] - t[0]) * np.min(np.diff(t)))


def speed_lower_bound(p_open, vect_t, rng, quantile=KMIN_QUANTILE, n_boot=KMIN_BOOT, rates=None):
    """Lower bound of the speed of a region from its mean accessibility per time: max_j max(log((1 - p_j) / (1 -
    p_j+1)), log(p_j / p_j+1)) / dt_j over the intervals whose two means of the open probabilities p_open of the cells
    lie in KMIN_RANGE, lower quantile over bootstraps of the cells of each time. rates (r_src, r_tgt) (N,): net
    proliferation rates of the cells over the interval that starts at their time and at their own time (None: no
    selective growth or death); the means are then those of the population at the middle of each interval, as the
    marginals of the transport (sources weighted by exp(r_src dt / 2), targets by exp(-r_tgt dt / 2)), so that the
    growth of the open or closed cells is not read as switching."""
    vect_t = np.asarray(vect_t, dtype=float)
    times = np.sort(np.unique(vect_t))
    if len(times) < 2:
        return 0.0
    dt = np.diff(times)
    idx = [np.flatnonzero(vect_t == t) for t in times]

    def mean(d, r, h):
        if r is None:
            return float(p_open[d].mean())
        e = r[d] * h
        return float(np.average(p_open[d], weights=np.exp(e - e.max())))

    r_src, r_tgt = (None, None) if rates is None else (np.asarray(rates[0], float), np.asarray(rates[1], float))
    out = np.empty(n_boot)
    for b in range(n_boot):
        draws = [rng.choice(i, len(i)) for i in idx]
        src = np.array([mean(d, r_src, dt[j] / 2) for j, d in enumerate(draws[:-1])])
        tgt = np.array([mean(d, r_tgt, -dt[j] / 2) for j, d in enumerate(draws[1:])])
        inside = (src > KMIN_RANGE[0]) & (src < KMIN_RANGE[1]) & (tgt > KMIN_RANGE[0]) & (tgt < KMIN_RANGE[1])
        ps, pt = np.clip(src, *KMIN_RANGE), np.clip(tgt, *KMIN_RANGE)
        r = np.maximum(np.log((1 - ps) / (1 - pt)), np.log(ps / pt)) / dt
        r = np.where(inside, r, 0.0)
        out[b] = max(float(r.max()), 0.0)
    return float(np.quantile(out, quantile))


def _open_posterior(l0, l1, n_iter=200, tol=1e-8):
    """EM of the open fraction pi of one region in a group of cells from the likelihoods closed / open l0, l1 (n,) of
    their fragments: (open posteriors (n,), pi)."""
    pi = 0.5
    for _ in range(n_iter):
        pr = pi * l1 / np.maximum(pi * l1 + (1 - pi) * l0, 1e-300)
        pi_new = float(pr.mean())
        if abs(pi_new - pi) < tol:
            break
        pi = pi_new
    return pr, pi


def _rate_contrast(pr, rates):
    """Mean net proliferation rate of the open cells of a group minus that of its closed ones, from their open
    posteriors pr (n,) on the fragments alone (the rates independent of the fragments given the state: E[rate | pr] is
    linear in pr, of this slope); 0 when pr does not vary."""
    v = float(np.var(pr))
    return float(np.mean((pr - pr.mean()) * (rates - rates.mean())) / v) if v > 1e-12 else 0.0


def growth_contrast(L0, L1, rates, groups, min_cells=5):
    """Difference (N, R) of net proliferation rate rates (N,) between the open and closed cells of each region in the
    group (groups (N,)) of each cell, from the fragments alone (likelihoods closed / open L0, L1 (N, R)); 0 in the
    groups of fewer than min_cells cells."""
    L0, L1 = np.asarray(L0, dtype=float), np.asarray(L1, dtype=float)
    rates, groups = np.asarray(rates, dtype=float), np.asarray(groups)
    out = np.zeros(L0.shape)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        if len(i) < min_cells:
            continue
        for r in range(L0.shape[1]):
            out[i, r] = _rate_contrast(_open_posterior(L0[i, r], L1[i, r])[0], rates[i])
    return out


def mrna_clock_rho(L0, L1, x, top, bottom, vect_t, w=None, gene=None, varying=None, gate_span=None, rates=None):
    """mRNA clock of the regions, independent of the trajectories and of d0 (the mRNA, of lifetime 1 / d0, records
    the past of the gate): per time, the open fraction of each region is fitted by EM on the fragments alone
    (likelihoods closed / open L0, L1 (N, R) of the fragments of each cell, never its RNA: the RNA is the regressed
    variable); per time and gene, the counts x (N, R) of the gene (column of each region) regressed jointly on the
    open posteriors p of its varying regions whose open fraction lies in KMIN_RANGE (gate = g0 + sum_r w_r c_r: partial
    slope of r = its own contrast open - closed); slope of r = mean over the times (weights: the information of its
    regressor, the residual variances alike over the times); rho = slope / (w_r span / gate_span), span the mean counts
    of the cells in the top basin top (N, R) bool minus those of the bottom basin bottom, gate_span (R,) the gate
    between these basins (default 1) (telegraph gate at equilibrium: contrast = rho K / d0, rho = d0 / (d0 + kbar)).
    w (R,) weights of the regions in the gate of their gene (default 1), gene (R,) their gene (default: each region
    alone), varying (R,) bool the regions with a variable binary accessibility (default all). rates (N,): net
    proliferation rates of the cells at their time (None: no selective growth or death). In a growing population, the
    lineage of a sampled cell leaves its state at k_close + lambda - R_1 (open) and k_open + lambda - R_0 (closed),
    lambda the mean net rate: the clock reads kbar + (2 pi - 1)(R_1 - R_0), pi the open fraction, R_1 - R_0 the
    difference of net rate between open and closed cells (_rate_contrast); this shift (R,) is averaged over the times
    with the weights of the slopes. Returns rho (R,), NaN where undefined (not varying, no informative time, no span),
    and the shift (R,) (0 without rates); the speeds follow with d0 (clock_speeds)."""
    vect_t = np.asarray(vect_t, dtype=float)
    L0, L1 = np.asarray(L0, dtype=float), np.asarray(L1, dtype=float)
    N, R = L0.shape
    rates = None if rates is None else np.asarray(rates, dtype=float)
    shift_num = np.zeros(R)
    w = np.ones(R) if w is None else np.asarray(w, dtype=float)
    gene = np.arange(R) if gene is None else np.asarray(gene)
    varying = np.ones(R, bool) if varying is None else np.asarray(varying, bool)
    gate_span = np.ones(R) if gate_span is None else np.asarray(gate_span, dtype=float)
    span = np.array([float(np.mean(x[top[:, r], r]) - np.mean(x[bottom[:, r], r])) if top[:, r].any() and
                     bottom[:, r].any() else 0.0 for r in range(R)])
    num, den = np.zeros(R), np.zeros(R)
    for t in np.unique(vect_t):
        i = vect_t == t
        if i.sum() < 5:
            continue
        p, inform, bias = np.zeros((i.sum(), R)), np.zeros(R, bool), np.zeros(R)
        for r in np.flatnonzero(varying & (span > 0)):
            pr, pi = _open_posterior(L0[i, r], L1[i, r])  # EM of the open fraction of the time
            p[:, r], inform[r] = pr, KMIN_RANGE[0] < pi < KMIN_RANGE[1]
            if rates is not None:
                bias[r] = (2.0 * pi - 1.0) * _rate_contrast(pr, rates[i])
        for g in np.unique(gene[inform]):
            regs = np.flatnonzero(inform & (gene == g))
            X = np.column_stack([np.ones(i.sum()), p[:, regs]])
            beta = np.linalg.lstsq(X, x[i, regs[0]], rcond=None)[0]
            c = np.diag(np.linalg.pinv(X.T @ X))[1:]
            ok = c > 1e-12
            num[regs[ok]] += beta[1:][ok] / c[ok]
            den[regs[ok]] += 1.0 / c[ok]
            shift_num[regs[ok]] += bias[regs[ok]] / c[ok]
    rho, shift = np.full(R, np.nan), np.zeros(R)
    ok = (den > 0) & varying & (span > 0) & (w > 0) & (gate_span > 0)
    rho[ok] = num[ok] / den[ok] / (w[ok] * span[ok] / gate_span[ok])
    shift[den > 0] = shift_num[den > 0] / den[den > 0]
    return rho, shift


def clock_speeds(rho, d0, rho_range=(0.01, 0.99), shift=None):
    """Speeds (R,) of the mRNA clock rho (R,) (mrna_clock_rho): kbar = d0 (1 / rho - 1) (stationary telegraph gate:
    rho = d0 / (d0 + kbar)), rho clipped to rho_range, d0 (R,) of the genes of the regions, minus the growth shift
    (R,) of mrna_clock_rho (None: 0), floored at the slowest speed the clock reads (rho = rho_range[1]); NaN where rho
    is."""
    rho, d0 = np.asarray(rho, dtype=float), np.asarray(d0, dtype=float)
    k = d0 * (1.0 / np.clip(rho, *rho_range) - 1.0)
    if shift is None:
        return k
    return np.maximum(k - np.asarray(shift, dtype=float), d0 * (1.0 / rho_range[1] - 1.0))


def readout_likelihoods(post_open, groups):
    """Likelihoods (N, R) closed / open of the data of each cell on its regions read by the joint mixture (fragments
    and mRNA of the gated genes): L1 = post / pi, L0 = (1 - post) / (1 - pi), post_open (N, R) the open posterior and
    pi the mean posterior of its group groups (N,) (sample, time; the prior of the mixture at its EM fixed point), i.e.
    p(data | c) / p(data); and pi (N, R)."""
    pc = np.clip(np.asarray(post_open, dtype=float), 1e-6, 1 - 1e-6)
    pi = np.empty_like(pc)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        m = groups == g
        pi[m] = np.clip(pc[m].mean(axis=0), 1e-4, 1 - 1e-4)
    return (1 - pc) / (1 - pi), pc / pi, pi


class JointReadoutSampler:
    """Null draws of the readout of one binary region under the joint mixture of its gene: given the drawn level c of
    the region, the chromatin state m of the gene from its prior at the time of the cell restricted to that level, the
    state l of u from its prior (transition levels included), the RNA x ~ NB(K[l, m], rate) at the reference depth,
    the fragments of the member peaks of every module of the gene ~ Binomial(copies, l a q + (1 - l a) eps); then the
    open posterior of the region under the mixture and the readout L1 = post / pi, L0 = (1 - post) / (1 - pi) as for
    the real cells. Wu (N, L), Wc (N, M): priors of u and of the chromatin states at the time of each real cell; K (L,
    M): RNA levels of the joint states, rate: NB rate of the gene; levels: levels of the modules of the gene (list of
    (K_r,)), parts: per module (a (n_r,) or None for one peak at a = 1, eps (n_r,) or a scalar), combos (M, R_g), j:
    the region among those of the gene, q (N,) capture, copies per peak, pi (N,) mean posterior of the region at the
    time of each cell."""

    def __init__(self, Wu, Wc, K, rate, levels, parts, combos, j, q, copies, pi):
        self.Wu, self.Wc = np.asarray(Wu, float), np.asarray(Wc, float)
        self.K, self.rate = np.maximum(np.asarray(K, float), 1e-12), float(rate)
        self.lv = [np.asarray(l, float) for l in levels]
        self.parts, self.combos, self.j = list(parts), np.asarray(combos, int), int(j)
        self.q, self.pi = np.asarray(q, float), np.asarray(pi, float)
        self.A = int(copies)
        self.top = len(self.lv[self.j]) - 1
        self.open_m = self.combos[:, self.j] == self.top  # chromatin states with the region open

    def __call__(self, c, rng, cells):
        """(L0, L1) (M, n) of data drawn for the target cells cells (n,) at the drawn levels c (M, n) bool."""
        M_d, n = c.shape
        Wu, Wc, q = self.Wu[cells], self.Wc[cells], self.q[cells]
        L, Mg = self.K.shape
        u = rng.random((M_d, n))
        l = np.minimum((np.cumsum(Wu, axis=1)[None] < u[..., None]).sum(-1), L - 1)
        wc = np.where(c[..., None], Wc[None] * self.open_m, Wc[None] * ~self.open_m)
        wc = wc / np.maximum(wc.sum(-1, keepdims=True), 1e-300)
        m = np.minimum((np.cumsum(wc, axis=-1) < rng.random((M_d, n))[..., None]).sum(-1), Mg - 1)
        x = rng.poisson(rng.gamma(self.K[l, m], 1.0 / self.rate))
        ll = (gammaln(x[..., None, None] + self.K) - gammaln(self.K) - gammaln(x[..., None, None] + 1.0)
              + self.K * np.log(self.rate) - (x[..., None, None] + self.K) * np.log1p(self.rate))  # (M, n, L, Mg)
        for r, lv in enumerate(self.lv):
            a, eps = self.parts[r]
            if a is None:  # one peak at a = 1
                pr = lv[self.combos[:, r]][None, None, :] * q[None, :, None] + \
                    (1.0 - lv[self.combos[:, r]][None, None, :]) * float(eps)  # (1, n, Mg)
                y = rng.binomial(self.A, np.take_along_axis(np.broadcast_to(pr, (M_d, n, Mg)), m[..., None], -1)[..., 0])
                ll = ll + binom_logpmf(y[..., None], self.A, pr)[:, :, None, :]
                continue
            a, eps = np.asarray(a, float), np.asarray(eps, float)
            pr = member_p(lv[self.combos[:, r]][None, None, :, None], a, eps, q[None, :, None, None])  # (1, n, Mg, n_r)
            pd = np.take_along_axis(np.broadcast_to(pr, (M_d, n, Mg, len(a))), m[..., None, None], 2)[:, :, 0, :]
            y = rng.binomial(self.A, pd)  # (M, n, n_r)
            ll = ll + binom_logpmf(y[:, :, None, :], self.A, pr).sum(-1)[:, :, None, :]
        ll = ll + np.log(np.maximum(Wu, 1e-300))[None, :, :, None] + np.log(np.maximum(Wc, 1e-300))[None, :, None, :]
        ll = ll - ll.max(axis=(-2, -1), keepdims=True)
        P = np.exp(ll)
        post = np.clip(P[..., self.open_m].sum(axis=(-2, -1)) / P.sum(axis=(-2, -1)), 1e-6, 1 - 1e-6)
        pi = self.pi[cells][None]
        return (1 - post) / (1 - pi), post / pi


class RegionData:
    """Trajectory intervals of one region: proteins at the nodes (n, Q + 1, G), lengths dt (n,), open probability of
    the source p_src (n,), likelihoods of the target data closed / open L0, L1 (n,), weights w (n,), one basal,
    and for the null draws the capture q (n,) of the targets, the background eps and the copies per peak (fragments
    y (n,) of one peak at a = 1, or y (n, n_r) of the member peaks of a module, their loadings a (n_r,) and eps
    (n_r,), modules.member_p). readout (L0, L1 (N,)
    of the cells, sampler, tgt (n,)): target likelihoods read by the joint mixture (readout_likelihoods) in place of the
    fragments alone, and their null draws (JointReadoutSampler). tilt (n,): growth tilt of the rows of the stationary
    start (dt >= STATIONARY_DT; stationary_open), None or 0: sigma(Z). Parameters x = (basals (S,), theta+ (G,), theta-
    (G,), log k)."""

    def __init__(self, nodes, dt, p_src, y, q, eps, copies, w, ridge=None, readout=None, a=None, tilt=None):
        self.nodes, self.dt, self.p_src, self.w = nodes, np.asarray(dt, float), np.asarray(p_src, float), w
        tilt = None if tilt is None else np.asarray(tilt, dtype=float)
        self.tilted = None if tilt is None else np.flatnonzero((tilt != 0) & (self.dt >= STATIONARY_DT))
        if self.tilted is not None and not self.tilted.size:
            self.tilted = None
        self.tilt = None if self.tilted is None else tilt[self.tilted]
        self.ridge = np.zeros(nodes.shape[2]) if ridge is None else np.asarray(ridge, float)  # 0.5 sum c theta^2
        self.q, self.A = np.asarray(q, float), int(copies)
        self.a = None if a is None else np.asarray(a, float)
        self.eps = float(eps) if self.a is None else np.asarray(eps, float)
        self.readout = None
        if readout is None:
            self.L0, self.L1 = self.likelihoods(np.asarray(y))
        else:
            self._set_readout(*readout)
        self.Q = nodes.shape[1] - 1
        self.G = nodes.shape[2]
        self.groups, self.S = np.zeros(len(self.dt), dtype=int), 1  # one basal

    def _set_readout(self, L0, L1, sampler, tgt):
        """Target likelihoods of the joint mixture and the sampler of their null draws (None: drawn on the fragments)."""
        tgt = np.asarray(tgt, dtype=int)
        self.L0, self.L1 = np.asarray(L0, float)[tgt], np.asarray(L1, float)[tgt]
        self.readout = None if sampler is None else (sampler, tgt)

    def unpack(self, x):
        """(basals (S,), theta (G,), log k) of x."""
        S, G = self.S, self.G
        return x[:S], x[S:S + G] - x[S + G:S + 2 * G], x[-1]

    def pack(self, b, th, kappa):
        """x of (basals (S,) or scalar, theta (G,), log k)."""
        return np.concatenate([np.broadcast_to(np.asarray(b, dtype=float), (self.S,)), np.maximum(th, 0.0),
                               np.maximum(-th, 0.0), [kappa]])

    def _p_open(self):
        """Fragment probability per copy of the open members (n, n_r)."""
        return member_p(1.0, self.a[None, :], self.eps[None, :], self.q[:, None])

    def likelihoods(self, y):
        """Likelihoods (..., n) of the fragments y closed and open (members: (..., n, n_r), rescaled together where
        both underflow)."""
        if self.a is None:
            return (np.exp(binom_logpmf(y, self.A, np.full(self.q.shape, self.eps))),
                    np.exp(binom_logpmf(y, self.A, self.q)))
        y = np.asarray(y, dtype=float)
        l0 = binom_logpmf(y, self.A, np.broadcast_to(self.eps, y.shape)).sum(-1)
        l1 = binom_logpmf(y, self.A, np.broadcast_to(self._p_open(), y.shape)).sum(-1)
        sh = np.where(np.maximum(l0, l1) < LOG_UNDERFLOW, np.maximum(l0, l1), 0.0)
        return np.exp(l0 - sh), np.exp(l1 - sh)

    def forward(self, b, th, k):
        """Input sigma at the nodes (n, Q + 1), weights W (n, Q + 1), decay D (n,) and open probability p (n,) of the
        targets, basals b (S,)."""
        s = expit(np.asarray(b, dtype=float)[self.groups][:, None] + self.nodes @ th)
        W = hat_weights(k, self.dt, self.Q)
        D = np.exp(-k * self.dt)
        p = np.clip(self.p_src * D + (W * s).sum(axis=1), 1e-9, 1 - 1e-9)
        if self.tilted is not None:  # stationary start with a growth tilt: dp / ds on the first node (constant path)
            pt, dps, _ = stationary_open(s[self.tilted, 0], k, self.tilt)
            p[self.tilted] = np.clip(pt, 1e-9, 1 - 1e-9)
            W = W.copy()
            W[self.tilted] = 0.0
            W[self.tilted, 0] = dps
        return s, W, D, p

    def objective(self, x, lam, mu, tau, use_ridge=False):
        """-loglik + sum lam |theta| (lam scalar or (G,)) + (log k - mu)^2 / (2 tau^2) (+ the ridge 0.5 sum c theta^2
        with use_ridge) and its gradient."""
        S, G = self.S, self.G
        lam = np.broadcast_to(np.asarray(lam, dtype=float), (G,))
        b, th, kappa = self.unpack(x)
        k = np.exp(kappa)
        s, W, D, p = self.forward(b, th, k)
        lik = (1 - p) * self.L0 + p * self.L1
        g_p = self.w * (self.L1 - self.L0) / np.maximum(lik, 1e-300)
        ds = W * s * (1 - s)
        gb = np.bincount(self.groups, weights=g_p * ds.sum(axis=1), minlength=S)
        gth = np.einsum('n,nq,nqg->g', g_p, ds, self.nodes)
        h = 1e-6 * k
        dW = (hat_weights(k + h, self.dt, self.Q) - hat_weights(k - h, self.dt, self.Q)) / (2 * h)
        gk = float(np.sum(g_p * (-self.dt * D * self.p_src + (dW * s).sum(axis=1)))) * k
        if self.tilted is not None:  # the tilted stationary rows depend on k (dW = 0 and D = 0 there)
            gk += float(np.sum(g_p[self.tilted] * stationary_open(s[self.tilted, 0], k, self.tilt)[2])) * k
        f = -float(np.sum(self.w * np.log(np.maximum(lik, 1e-300)))) \
            + float(np.sum(lam * (x[S:S + G] + x[S + G:S + 2 * G]))) + (kappa - mu) ** 2 / (2 * tau ** 2)
        grad = np.concatenate([-gb, -gth + lam, gth + lam, [-gk + (kappa - mu) / tau ** 2]])
        if use_ridge:
            f += 0.5 * float(np.sum(self.ridge * th ** 2))
            grad[S:S + G] += self.ridge * th
            grad[S + G:S + 2 * G] -= self.ridge * th
        return f, grad

    def null_scores(self, b, th, k, rng, M=QUT_DRAWS):
        """Scores (M, G) of theta at (b, th, k) under target data drawn from this model: fragments, or with the
        readout the data of the joint mixture (RNA and fragments) at the drawn levels."""
        s, W, D, p = self.forward(b, th, k)
        c = rng.random((M, len(p))) < p
        if self.readout is None and self.a is None:
            L0, L1 = self.likelihoods(rng.binomial(self.A, np.where(c, self.q, self.eps)))
        elif self.readout is None:
            L0, L1 = self.likelihoods(rng.binomial(self.A, np.where(c[..., None], self._p_open()[None], self.eps)))
        else:
            sampler, tgt = self.readout
            L0, L1 = sampler(c, rng, tgt)
        g_p = self.w * (L1 - L0) / np.maximum((1 - p) * L0 + p * L1, 1e-300)
        Xs = np.einsum('nq,nqg->ng', W * s * (1 - s), self.nodes)
        return g_p @ Xs


def _fit(d, lam, mu, tau, kmin, kmax, x0, support, ridge=False, cap=None, fixed=None, basal=None, sign=None):
    """L-BFGS-B of RegionData.objective, theta restricted to support (G,) bool; cap (G,): signed bound of each theta
    (same sign, |theta| <= |cap|); fixed {j: value}: thetas held (self-regulation); basal: the basals held at it;
    sign (G,): signs imposed (signed priors, 0: free)."""
    pos, neg = [], []
    for j in range(d.G):
        if fixed and j in fixed:
            v = float(fixed[j])
            pos.append((max(v, 0.0), max(v, 0.0)))
            neg.append((max(-v, 0.0), max(-v, 0.0)))
        elif not support[j]:
            pos.append((0.0, 0.0))
            neg.append((0.0, 0.0))
        elif cap is None:
            pos.append((0.0, THETA_MAX))
            neg.append((0.0, THETA_MAX))
        else:
            pos.append((0.0, max(float(cap[j]), 0.0)))
            neg.append((0.0, max(-float(cap[j]), 0.0)))
        if sign is not None and sign[j] != 0 and (not fixed or j not in fixed):  # signed prior
            if sign[j] > 0:
                neg[-1] = (0.0, 0.0)
            else:
                pos[-1] = (0.0, 0.0)
    b_bounds = [(-30.0, 30.0)] * d.S if basal is None else [(float(basal), float(basal))] * d.S
    bounds = b_bounds + pos + neg + [(np.log(kmin), np.log(kmax))]
    x0 = np.clip(x0, [lo for lo, _ in bounds], [hi for _, hi in bounds])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        res = minimize(d.objective, x0, args=(lam, mu, tau, ridge), jac=True, method='L-BFGS-B', bounds=bounds)
    return res.x, float(res.fun)


def _loglik(d, x):
    """Weighted log-likelihood of the target fragments at x."""
    b, th, kappa = d.unpack(x)
    s, W, D, p = d.forward(b, th, np.exp(kappa))
    return float(np.sum(d.w * np.log(np.maximum((1 - p) * d.L0 + p * d.L1, 1e-300))))


def _debias_region(d, b, th, kappa, edges, free_basal, free_speed, mu, tau, delta=1e-3, n_iter=3, joint=True):
    """Factors c_e (G,) of the bounds of the refits of a region (the GRN _debias_factors): n_iter Newton steps on its
    -loglik plus the ridge of the region, as the refits (no L1; the speed prior kept) in the corrections c_e (theta_e = c_e th_e) of edges from c = 1,
    joint (default) over the edges, the free basals (anchor = a regulator) and the speed (Hessian damped where nearly
    collinear), else each edge alone with them profiled out when the basals are free; the anchor and the other thetas
    held; 1 elsewhere."""
    from ..inference.network import _newton_factors
    S, G = d.S, d.G
    edges = np.asarray(edges, dtype=int)
    c = np.ones(G)
    if not len(edges):
        return c
    k = len(edges)
    nb = S if free_basal else 0
    z0 = np.r_[np.ones(k), np.broadcast_to(np.asarray(b, dtype=float), (S,))[:nb], [kappa] if free_speed else []]
    b_all = np.broadcast_to(np.asarray(b, dtype=float), (S,)).copy()

    def grad(z):
        ce = np.ones(G)
        ce[edges] = z[:k]
        bb = b_all.copy()
        bb[:nb] = z[k:k + nb]
        kap = z[k + nb] if free_speed else kappa
        gx = d.objective(d.pack(bb, ce * th, kap), 0.0, mu, tau, True)[1]
        return np.r_[th[edges] * gx[S + edges], gx[:nb], [gx[-1]] if free_speed else []]
    g0 = grad(z0)
    H = np.zeros((len(z0), len(z0)))
    for a in range(len(z0)):
        zp, zm = z0.copy(), z0.copy()
        zp[a] += delta
        zm[a] -= delta
        H[:, a] = (grad(zp) - grad(zm)) / (2 * delta)
    c[edges] = _newton_factors(grad, z0, g0, 0.5 * (H + H.T), k, per_edge=free_basal and not joint,
                               n_iter=max(1, int(n_iter)))
    return c


def fit_region(d, mu, tau, kmin, kmax, qut_level, rng, own=None, ebic_gamma=0.5, n_cells=None, k_fixed=None,
               prune=False, relaxed=False, max_bound=10.0, refine_max_bound=3.0, tie=0.8, min_intensity=1e-2,
               self_reg=True, p_target=None, debias=False,
               debias_steps=3, debias_joint=True, ordered=False, prior=None, max_regulators=None):
    """
    Fit of one region, as the GRN (inference_network_multi), the anchor of the scale of the refits held at its
    first-fit value: the self-regulation own when self_reg and present in the first fit, else the basal:
    - null model of the QUT not saturated: theta = 0, the basal held at logit(p_target), the mean accessibility of the
      targets (default that of the sources), only the speed fitted, so that its scores do not vanish (a basal at its
      bound, the region always closing or opening, would explain the course of the mean accessibility with a
      saturated input);
    - first fit with one basal, an L1 at the QUT level of the scores of this null model and the ridge of the
      RegionData (own: columns of the genes of the region, their self-regulations, left out with self_reg False), started
      from this null model and from the free null model (basal fitted too), the lower penalised objective kept;
    - then, the anchor held: prune False (until min_n_loops),
      refinement theta_e = c_e theta_tmp_e on the support of the first fit, adaptive lasso at its own QUT (null model
      as above with the anchor; c_e in [0, max_bound]) or relaxed without L1 but with the ridge (c_e in [0,
      refine_max_bound]); prune True, EBIC path: the candidates in the order of their |theta| in the first fit, in
      tie groups (_bic_groups); from the first group to all of them (and no candidate at all when the anchor is the
      basal: the null model, basal and speed only), refits without L1 but with the ridge, c_e in [0,
      refine_max_bound] (the pruning removes negligible edges, it does not transfer their effects), the anchor held,
      -2 loglik + k log n + 2 gamma log C(K, k) (K candidates, the anchor out of them, n = n_cells); ordered: bound
      factors of the path non-increasing along its order (_ordered_bounds: the ratios of the largest values allowed
      never above those of the first fit).
    debias: every bound above times c_e per edge (_debias_region: debias_steps Newton steps on the -loglik plus the
    ridge, from the first fit, jointly over the edges with the basal (free when the anchor is the self-regulation) and
    the speed (debias_joint; else each edge alone with them profiled out)).
    prior (G,): weights of ref_network_chrom (after prior_network_pen, as the GRN): L1 of each edge times 1 / |w| (QUT
    on max |score| |w|), |w| = 0 out of the candidates, |w| > 1 a signed prior (sign imposed, never removed by the EBIC
    path). max_regulators (None: none): hard cap of the regulators of the region, as the GRN (cap_regulators): the
    candidates in the order of the first fit, in tie groups within the cap (the first always kept), the anchor and the
    signed priors out of the count; the refinement on them only, the EBIC path stopped there (K: every candidate).
    Edges below min_intensity are absent; k_fixed: speed kept at this value. Returns (b, theta (G,), kbar, lam,
    loglik, penalised objectives (2,) of the first fit from the null model not saturated and from the free one).
    """
    from scipy.special import gammaln
    from ..inference.network import _bic_groups, _cap_groups, _ordered_bounds
    G = d.G
    kmin = max(kmin, np.exp(mu - 6 * tau), 1e-6)
    if k_fixed is not None:
        kmin = kmax = float(k_fixed)
    k0 = float(np.clip(np.exp(mu), kmin, kmax))
    p_bar = np.average(d.p_src, weights=d.w) if p_target is None else p_target
    b_bar = float(logit(np.clip(p_bar, 1e-3, 1 - 1e-3)))
    none = np.zeros(G, bool)
    d1 = d
    allowed = np.ones(G, bool)
    w_p = np.ones(G) if prior is None else np.minimum(np.abs(np.asarray(prior, dtype=float)), 1.0)
    sgn = None if prior is None else np.where(np.abs(prior) > 1.0, np.sign(prior), 0.0)
    allowed &= w_p > 0
    own = None if own is None else np.atleast_1d(np.asarray(own, dtype=int))  # genes of the region (several: shared)
    if own is not None and not self_reg:
        allowed[own] = False
    # Null models: basal at the mean accessibility (QUT, first start) and free (second start)
    x_bar, _ = _fit(d1, 0.0, mu, tau, kmin, kmax, d1.pack(b_bar, np.zeros(G), np.log(k0)), none, basal=b_bar)
    x_free, _ = _fit(d1, 0.0, mu, tau, kmin, kmax, x_bar, none)
    b_n, _, kap_n = d1.unpack(x_bar)
    scores = d1.null_scores(b_n, np.zeros(G), np.exp(kap_n), rng)[:, allowed] * w_p[allowed]
    lam = float(np.quantile(np.max(np.abs(scores), axis=1), qut_level))
    lam_w = np.where(allowed, lam / np.maximum(w_p, 1e-12), 0.0)  # L1 of each edge / its prior weight
    # First fit from both, the lower penalised objective kept
    fits = [_fit(d1, lam_w, mu, tau, kmin, kmax, x0, allowed, ridge=True, sign=sgn) for x0 in (x_bar, x_free)]
    objs = np.array([f for _, f in fits])
    x_tmp = fits[int(np.argmin(objs))][0]
    b_tmp, th_tmp, kap_tmp = d1.unpack(x_tmp)
    b_tmp = float(b_tmp[0])
    th_tmp = np.where(np.abs(th_tmp) < min_intensity, 0.0, th_tmp)
    # Anchor of the scale of the refits: the self-regulation when present, else the basal
    h = next((int(o) for o in own if th_tmp[int(o)] != 0), None) if self_reg and own is not None else None
    b_hold = b_tmp if h is None else None
    signed = [] if sgn is None else [j for j in range(G) if j != h and sgn[j] != 0 and th_tmp[j] != 0.0]
    cand = [j for j in range(G) if j != h and th_tmp[j] != 0.0 and j not in signed]  # signed priors: always kept
    # Order of the first fit, tie groups within the hard cap of the regulators (as the GRN)
    order = sorted(cand, key=lambda j: -abs(th_tmp[j]))
    groups = _cap_groups(_bic_groups(order, np.abs(th_tmp), tie), max_regulators)
    K = len(cand)  # candidates of the first fit (EBIC)
    if not prune:  # refinement on the capped candidates only (their order kept)
        kept = {j for grp in groups for j in grp}
        cand = [j for j in cand if j in kept]
        th_tmp = np.where(np.isin(np.arange(G), cand + signed + ([] if h is None else [h])), th_tmp, 0.0)
    sup = np.isin(np.arange(G), cand + signed)
    # Per-edge factors of the bounds (debias): shrinkage left by the L1 of the first fit
    free_k = kmax > kmin
    th_a = th_tmp.copy()
    deb = _debias_region(d1, b_tmp, th_a, kap_tmp, cand, h is not None, free_k, mu, tau,
                         n_iter=debias_steps, joint=debias_joint) if debias else np.ones(G)
    fixed = {} if h is None else {h: th_a[h]}
    x1 = d1.pack(b_tmp, th_a, kap_tmp)
    if not prune:
        if relaxed:
            x, _ = _fit(d1, 0.0, mu, tau, kmin, kmax, x1, sup, ridge=True, cap=refine_max_bound * deb * th_tmp,
                        fixed=fixed, basal=b_hold)
        else:  # adaptive lasso: L1 on c_e = theta_e / theta_tmp_e at the QUT of the garrote (candidates at 0)
            x_n, _ = _fit(d1, 0.0, mu, tau, kmin, kmax, d1.pack(b_bar, th_a * ~sup, kap_tmp), none, fixed=fixed,
                          basal=b_bar)
            b_n, th_n, kap_n = d1.unpack(x_n)
            sc = d1.null_scores(b_n, th_n, np.exp(kap_n), rng) * th_tmp[None, :]
            lam_g = float(np.quantile(np.max(np.maximum(sc[:, sup], 0.0), axis=1), qut_level)) if sup.any() else 0.0
            lam_c = np.where(sup, lam_g / np.maximum(np.abs(th_tmp) * w_p, 1e-12), 0.0)
            x, _ = _fit(d1, lam_c, mu, tau, kmin, kmax, x1, sup, ridge=True, cap=max_bound * deb * th_tmp, fixed=fixed,
                        basal=b_hold)
    else:
        b_path = refine_max_bound * np.broadcast_to(deb, (G,)).astype(float)
        if ordered and groups:  # bound factors non-increasing along the order (ratios of the first fit kept)
            b_path = _ordered_bounds(groups, b_path)
        n = float(np.sum(d.w) if n_cells is None else n_cells)
        x, best_c, start = None, np.inf, x1
        sig = np.isin(np.arange(G), signed)
        if not groups or h is None:  # no candidate (the basal as anchor: the null model, a point of the path)
            x, _ = _fit(d1, 0.0, mu, tau, kmin, kmax, x1, sig, ridge=True, cap=b_path * th_tmp, fixed=fixed,
                        basal=b_hold)
            best_c = -2 * _loglik(d1, x)
        for kg in range(1, len(groups) + 1):  # EBIC path, the anchor held
            kept = [j for grp in groups[:kg] for j in grp] + signed
            x_k, _ = _fit(d1, 0.0, mu, tau, kmin, kmax, start, np.isin(np.arange(G), kept), ridge=True,
                          cap=b_path * th_tmp, fixed=fixed, basal=b_hold)
            start, k = x_k, len(kept) - len(signed)
            crit = -2 * _loglik(d1, x_k) + k * np.log(n) + 2 * ebic_gamma * (gammaln(K + 1) - gammaln(k + 1)
                                                                             - gammaln(K - k + 1))
            if crit < best_c:
                x, best_c = x_k, crit
        if x is None:  # no point with a finite criterion: the first fit
            x = x1
    b1, th, kap = d1.unpack(x)
    th = np.where(np.abs(th) < min_intensity, 0.0, th)
    return float(b1[0]), th, float(np.exp(kap)), lam, _loglik(d1, x), objs


def _region_data(nodes_r, dt, p_src, Ym, q, mem, r, tgt, w, ridge=None, readout=None, tilt=None):
    """RegionData of module r (Members mem, member fragments Ym (N, P_m) of the cells, captures q (N,)) on the
    target cells tgt (n,): one peak at a = 1 read as a single region, several through their loadings; tilt (n,) of
    the stationary rows (RegionData)."""
    cols, a, eps = mem.subset(r)
    if len(cols) == 1 and a[0] == 1.0:
        return RegionData(nodes_r, dt, p_src, np.asarray(Ym)[tgt, cols[0]], q[tgt], eps[0], mem.copies, w, ridge,
                          readout=readout, tilt=tilt)
    return RegionData(nodes_r, dt, p_src, np.asarray(Ym)[tgt][:, cols], q[tgt], eps, mem.copies, w, ridge,
                      readout=readout, a=a, tilt=tilt)


def _row_tilt(tilt, src, r, dt):
    """Growth tilt (n,) of the rows of region r: that of the source cell (tilt (N, R)) on the rows of the stationary
    start, 0 elsewhere; None without tilt."""
    if tilt is None:
        return None
    return np.where(np.asarray(dt, dtype=float) >= STATIONARY_DT, np.asarray(tilt, dtype=float)[src, r], 0.0)


def _region_readout(readout, post_open, r, tgt):
    """readout argument of RegionData for region r (None without readout)."""
    if readout is None:
        return None
    L0, L1, samplers = readout
    return L0[:, r], L1[:, r], samplers[r], tgt


def fit_chromatin_network(nodes, dt, src, tgt, w, post_open, Ym, q, mem, vect_t, regions, own=None,
                          qut_level=0.5, ebic_gamma=0.5, seed=0, verb=True, prior_weight=1.0, kbar_fixed=None,
                          network_ridge=20.0, prune=False, relaxed=False, max_bound=10.0, refine_max_bound=3.0,
                          tie=0.8, min_intensity=1e-2, self_reg=True,
                          debias=False, debias_steps=3, debias_joint=True,
                          ordered=False, spec_c=None, no_regulators=None, mu_r=None, readout=None, prior=None,
                          max_regulators=None, rates=None, tilt=None):
    """
    Chromatin network of the binary regions regions (indices) from the trajectory intervals or pairs of the plans:
    proteins at the nodes nodes (n, Q + 1, G_tot) (source state, bridge, end state), lengths dt (n,), real source and
    target cells src, tgt (n,), weights w (n,), open posteriors post_open (N, R) of the cells, member fragments Ym
    (N, P_m) of the modules mem (modules.Members), capture q (N,), times vect_t (N,) of the cells, own (R,) the columns of the genes of
    each region (their self-regulations, left out with self_reg False; with self_reg and a free speed, the speed is that of the
    fit without the self-regulation, then held in the fit with it: the protein of the gene, a lagged copy of the
    accessibility, would otherwise trade its memory for a fast speed); debias: bounds x c_e (debias_steps Newton steps, joint over the edges with debias_joint); ordered: bound
    factors of the EBIC path non-increasing along its order; spec_c: families of the opening function of the regions (sigma.chrom_spec, None:
    logistic of a linear input), the inputs of the regulators of each region transformed by its phi (returned in spec_c)
    (fit_region); no_regulators (R,) bool: regions without variability, not fitted: no regulators, basal +/- FLAT_BASAL
    (sign of their dominant level), speed the mean of the fitted regions (prior centre without any); mu_r (R,): log of
    the centre of the speed prior of each region (NaN: the default centre, speed_prior_centre); prior_weight w multiplies the prior
    of log kbar (variance tau0^2 / w); kbar_fixed (R,): speeds kept (loop, between their updates); network_ridge: ridge of the effects in the first fit (Gaussian
    prior sd_j theta_j ~ N(0, s^2), s = 2 logit(1 - 1 / network_ridge), as the GRN); prune,
    relaxed, max_bound, refine_max_bound, tie, ebic_gamma, min_intensity, max_regulators: refinement or EBIC path of
    fit_region (n = the
    real target cells); readout (L0, L1 (N, R), samplers (R,)): target likelihoods of the joint mixture
    (readout_likelihoods) in place of the fragments alone, with the samplers of their null draws (JointReadoutSampler);
    prior (G, R): weights of ref_network_chrom after prior_network_pen (fit_region), None: none; rates (r_src, r_tgt)
    (N,): net proliferation rates of the cells (speed_lower_bound), None: none; tilt (N, R): growth tilt of the
    stationary start of each cell and region (stationary_open), None: none. Returns a dict: basal_c (R,), inter_c
    (G_tot, R), kbar, kbar_min, lam, loglik (R,), fitted (R,) bool (NaN / False elsewhere).
    """
    R, G = mem.n_regions, nodes.shape[2]
    rng = np.random.default_rng(seed)
    mu, tau = speed_prior_centre(vect_t), SPEED_TAU0 / np.sqrt(max(float(prior_weight), 1e-12))
    kmax = 10.0 / max(float(np.min(dt)), 1e-9) * 10.0  # far beyond the resolution of the sampling
    out = dict(basal_c=np.full(R, np.nan), inter_c=np.zeros((G, R)), kbar=np.full(R, np.nan),
               kbar_min=np.full(R, np.nan), lam=np.full(R, np.nan), loglik=np.full(R, np.nan),
               fitted=np.zeros(R, bool), first_fit=np.full((R, 2), np.nan), mu=mu, flat=np.zeros(R, bool),
               tau=SPEED_TAU0, spec_c=spec_c)
    e_r = 1.0 / max(float(network_ridge), 2.0 + 1e-12)
    vect_t = np.asarray(vect_t, dtype=float)
    flat = np.zeros(R, bool) if no_regulators is None else np.asarray(no_regulators, dtype=bool)
    regions = [r for r in regions if not flat[r]] + [r for r in regions if flat[r]]  # flat regions last (mean speed)
    for r in regions:
        if flat[r]:
            fit_r = [j for j in regions if not flat[j]]
            if kbar_fixed is not None and np.isfinite(kbar_fixed[r]):  # speeds fixed: kept, as for the other regions
                k = float(kbar_fixed[r])
            else:
                k = float(np.mean(out['kbar'][fit_r])) if fit_r else float(np.exp(mu))
            b = FLAT_BASAL if np.mean(post_open[:, r]) >= 0.5 else -FLAT_BASAL
            out['basal_c'][r], out['kbar'][r], out['kbar_min'][r], out['fitted'][r] = b, k, k, True
            out['flat'][r] = True
            if verb:
                print(f"[chromatin] region {r}: no variability, no regulators, basal {b:.0f}, kbar {k:.3g} (mean)")
            continue
        kmin = speed_lower_bound(post_open[:, r], vect_t, rng, rates=rates)
        nodes_r = chrom_features(nodes, r, spec_c)  # inputs of the regulators of the region (its family)
        ridge = (nodes_r.reshape(-1, G).std(axis=0) / (2.0 * np.log((1.0 - e_r) / e_r))) ** 2
        d = _region_data(nodes_r, dt, post_open[src, r], Ym, q, mem, r, tgt, w, ridge,
                         readout=_region_readout(readout, post_open, r, tgt), tilt=_row_tilt(tilt, src, r, dt))
        own_r = None if own is None else np.atleast_1d(np.asarray(own[r], dtype=int))
        k_r = None if kbar_fixed is None else kbar_fixed[r]
        args = (d, mu if mu_r is None or not np.isfinite(mu_r[r]) else float(mu_r[r]), tau, kmin, kmax, qut_level, rng,
                own_r, ebic_gamma)
        kw = dict(n_cells=len(np.unique(tgt)), prune=prune, relaxed=relaxed, max_bound=max_bound,
                  refine_max_bound=refine_max_bound, tie=tie, min_intensity=min_intensity,
                  p_target=float(np.average(post_open[tgt, r], weights=w)), debias=debias, debias_steps=debias_steps,
                  debias_joint=debias_joint, ordered=ordered, prior=None if prior is None else prior[:, r],
                  max_regulators=max_regulators)
        if self_reg and own_r is not None and k_r is None:
            # Free speed with the self-regulation: that of the fit without it (memory before feedback), then held
            k_r = fit_region(*args, k_fixed=None, self_reg=False, **kw)[2]
        b, th, k, lam, ll, objs = fit_region(*args, k_fixed=k_r, self_reg=self_reg, **kw)
        out['first_fit'][r] = objs
        out['basal_c'][r], out['inter_c'][:, r], out['kbar'][r] = b, th, k
        out['kbar_min'][r], out['lam'][r], out['loglik'][r], out['fitted'][r] = kmin, lam, ll, True
        if verb:
            top = np.argsort(-np.abs(th))[:3]
            print(f"[chromatin] region {r}: kbar {k:.3g} (lower bound {kmin:.3g}, prior centre "
                  f"{np.exp(mu):.3g}), basal {b:.2f}, regulators "
                  + ', '.join(f'{j}: {th[j]:.2f}' for j in top if abs(th[j]) > 0)
                  + f"; first fit objective from the mean-accessibility null {objs[0]:.2f}, from the free null "
                    f"{objs[1]:.2f}")
    return out


def refit_chromatin_network(net, nodes, dt, src, tgt, w, post_open, Ym, q, mem, network_ridge=20.0,
                            refine_max_bound=3.0, prior_weight=PRIOR_W0, verb=True, readout=None, fix_speed=False,
                            own=None, tilt=None):
    """Chromatin network net refitted on the intervals (nodes, dt, src, tgt, w, as fit_chromatin_network), as the final
    refit of the GRN: on its support only (signs kept, |theta| <= refine_max_bound |theta of net|), no L1 nor pruning,
    the ridge of network_ridge, the anchor held: the self-regulation (own (R,), columns of the genes of each region) when
    in the support, with the speed of net, else the basal when the region has regulators (free otherwise), the speed
    under a log-normal prior centred on that of net (variance tau0^2 / prior_weight). Regions without variability
    (net['flat']) and regions not fitted are kept; readout, tilt as fit_chromatin_network; fix_speed: the speeds of
    net kept. Returns a copy of net."""
    out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in net.items()}
    G = nodes.shape[2]
    e_r = 1.0 / max(float(network_ridge), 2.0 + 1e-12)
    kmax = 10.0 / max(float(np.min(dt)), 1e-9) * 10.0
    tau = SPEED_TAU0 / np.sqrt(max(float(prior_weight), 1e-12))
    flat = np.asarray(net.get('flat', np.zeros(len(net['kbar']), bool)), dtype=bool)
    spec_c = net.get('spec_c')
    for r in np.flatnonzero(np.asarray(net['fitted'], dtype=bool) & ~flat):
        th0, b0, k0 = np.asarray(net['inter_c'][:, r], dtype=float), float(net['basal_c'][r]), float(net['kbar'][r])
        h = None if own is None else next((int(o) for o in np.atleast_1d(own[r]) if th0[int(o)] != 0), None)
        hold_k = fix_speed or h is not None  # its speed held with it (memory and feedback not separable)
        kmin = k0 if hold_k else min(float(np.nan_to_num(net['kbar_min'][r], nan=k0)), k0)
        kmax_r = k0 if hold_k else kmax
        nodes_r = chrom_features(nodes, r, spec_c)
        ridge = (nodes_r.reshape(-1, G).std(axis=0) / (2.0 * np.log((1.0 - e_r) / e_r))) ** 2
        d = _region_data(nodes_r, dt, post_open[src, r], Ym, q, mem, r, tgt, w, ridge,
                         readout=_region_readout(readout, post_open, r, tgt), tilt=_row_tilt(tilt, src, r, dt))
        sup = th0 != 0
        x, _ = _fit(d, 0.0, np.log(k0), tau, kmin, kmax_r, d.pack(b0, th0, np.log(k0)), sup, ridge=True,
                    cap=refine_max_bound * th0, fixed=None if h is None else {h: th0[h]},
                    basal=b0 if sup.any() and h is None else None)
        b, th, kap = d.unpack(x)
        out['basal_c'][r], out['inter_c'][:, r], out['kbar'][r] = float(b[0]), th, float(np.exp(kap))
        out['loglik'][r] = _loglik(d, x)
        if verb:
            print(f"[chromatin] refit of region {r}: kbar {k0:.3g} -> {np.exp(kap):.3g}, basal {float(b[0]):.2f}, "
                  "regulators " + ', '.join(f'{j}: {th0[j]:.2f} -> {th[j]:.2f}' for j in np.flatnonzero(sup)))
    return out


def initial_chromatin(post_open, vect_t, regions, G, seed=0, spec_c=None, kbar0=None, rates=None):
    """Chromatin network before any fit (dict as fit_chromatin_network, with initial = True): theta = 0, basal from the
    mean accessibility, kbar = max(kbar0 (R,), kbar_min) (kbar0 NaN or None: exp(mu0); rates of speed_lower_bound) for
    the regions regions (indices), so that the chromatin term of the transport only favours the persistence of the
    accessibility."""
    R = post_open.shape[1]
    rng = np.random.default_rng(seed)
    mu = speed_prior_centre(vect_t)
    out = dict(basal_c=np.full(R, np.nan), inter_c=np.zeros((G, R)), kbar=np.full(R, np.nan),
               kbar_min=np.full(R, np.nan), lam=np.full(R, np.nan), loglik=np.full(R, np.nan),
               fitted=np.zeros(R, bool), mu=mu, tau=SPEED_TAU0, initial=True, spec_c=spec_c)
    for r in regions:
        kmin = speed_lower_bound(post_open[:, r], vect_t, rng, rates=rates)
        out['basal_c'][r] = logit(np.clip(np.mean(post_open[:, r]), 1e-3, 1 - 1e-3))
        k0 = np.exp(mu) if kbar0 is None or not np.isfinite(kbar0[r]) else float(kbar0[r])
        out['kbar'][r], out['kbar_min'][r], out['fitted'][r] = max(k0, kmin), kmin, True
    return out


def open_after(net, nodes, dt, p_src):
    """Open probability (n, R) at the end of the intervals (proteins at the regular nodes nodes (n, Q + 1, G), lengths
    dt (n,)) from the open probabilities p_src (n, R) at their start, under the chromatin network net (NaN for the
    regions not fitted)."""
    n, R = len(dt), len(net['kbar'])
    out = np.full((n, R), np.nan)
    for r in np.flatnonzero(net['fitted']):
        Z = net['basal_c'][r] + chrom_features(nodes, r, net.get('spec_c')) @ net['inter_c'][:, r]  # (n, Q + 1)
        W = hat_weights(net['kbar'][r], dt, nodes.shape[1] - 1)
        out[:, r] = np.clip(p_src[:, r] * np.exp(-net['kbar'][r] * dt) + (W * expit(Z)).sum(axis=1), 0, 1)
    return out


def chromatin_nll(net, nodes, dt, src, tgt, w, post_open, Ym, q, mem, per_region=False, readout=None):
    """Chromatin term of the transport cost on pairs: mean over the pairs (weights w (n,)) of -log p(fragments of the
    target | source, two-node bridge of the chromatin network net) in excess of its floor -log max(L0, L1) (the best
    prediction of the fragments: no noise of the fragments left), summed over its fitted regions; nodes (n, 2,
    G_tot), lengths dt (n,), real source and target cells src, tgt (n,), open posteriors post_open (N, R), member
    fragments Ym (N, P_m) of the modules mem, capture q (N,); per_region: the term of each region (R,) (NaN if not fitted);
    readout as fit_chromatin_network (the data of the targets read by the joint mixture)."""
    w = np.asarray(w, dtype=float)
    per = np.full(len(net['kbar']), np.nan)
    for r in np.flatnonzero(net['fitted']):
        d = _region_data(chrom_features(nodes, r, net.get('spec_c')), dt, post_open[src, r], Ym, q, mem, r, tgt, w,
                         readout=_region_readout(readout, post_open, r, tgt))
        floor = float(np.sum(w * np.log(np.maximum(np.maximum(d.L0, d.L1), 1e-300))))
        per[r] = floor - _loglik(d, d.pack(net['basal_c'][r], net['inter_c'][:, r], np.log(net['kbar'][r])))
    per = per / max(float(np.sum(w)), 1e-300)
    return per if per_region else float(np.nansum(per))


def bridge_terms(net, dt):
    """Weights of the two-node chromatin bridge of the transport over an interval of length dt (source and end
    proteins, input linear between them): decay D (R,), weights w0 (source) and w1 (end) (R,); 0 for the regions not
    fitted."""
    R = len(net['kbar'])
    D, w0, w1 = np.zeros(R), np.zeros(R), np.zeros(R)
    for r in np.flatnonzero(net['fitted']):
        W = hat_weights(net['kbar'][r], np.array([dt]), 1)[0]
        D[r], w0[r], w1[r] = np.exp(-net['kbar'][r] * dt), W[0], W[1]
    return D, w0, w1
