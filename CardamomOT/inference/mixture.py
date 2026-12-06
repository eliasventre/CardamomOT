"""
mixture.py
-----------
NB mixture of each gene (infer_mixture, NetworkModel.core_binarization).

* Initialisation: one NB per group of cells (times or cell types) with a common rate (group_init), giving the starts of
  each number of modes (initial_modes), and the maximum likelihood of one NB (single_mode).
* Continuous model of the counts: NB of the burst frequency k_low + (k_high - k_low) sigma on the levels of a grid
  (modes and transitions) with weights per time (fit_grid_mixture), and its selection criteria (mixture_criterion).
"""

import warnings
from typing import Any

import numpy as np
from scipy.special import expit, gammaln, logit, logsumexp, psi, zeta
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from CardamomOT.logging import get_logger
from .sampling import stratified_choice
from .depth_model import burst_frequency, set_depth_model

# module-level logger
logger = get_logger(__name__)

EPS = 1e-16

# ---------------------------
# Initialisation: NB per group of cells
# ---------------------------

def estim_gamma_poisson(x, mod=0, a_init=0, b_init=0):
    """Estimate parameters a and b of the Gamma-Poisson(a,b) distribution."""
    m = np.mean(x)
    v = np.var(x)
    if m == 0: return 0, 1
    if v == 0: return m, 1
    r = v - m
    if r > 0: 
        a = (m**2) / r
        b = a / m
    else:
        if a_init and b_init:
            if a_init/b_init < v:
                a = ((a_init/b_init)**2) / (v - a_init/b_init)
                b = a / m
            else:
                a: int = a_init
                b: int = b_init
        else:
            a = (m**2) / v
            b = a / m
    if mod == -1 and a_init:
        if a_init/b_init < a/b:
            a, b = a_init, b_init
    elif mod == 1 and a_init:
        if a_init/b_init > a/b:
            a, b = a_init, b_init
    return a, b


def _rate_mean_mle(A, x, s, b, n_steps=3):
    """Rate b of the counts x ~ NB(A_i, b / s_i) (depth_model 'mean') given the shape A_i of each cell: Newton steps on
    log b from b for sum_i A_i / b - (A_i + x_i) / (b + s_i) = 0 (the moment b = sum A s / sum x is the exact maximum
    of the likelihood only without depth factors and with 'burst_frequency'); the moment if not concave there."""
    A, x, s = (np.asarray(v, dtype=float) for v in (A, x, s))
    moment = float(np.sum(A * s) / max(np.sum(x), EPS))
    if not (np.isfinite(moment) and moment > 0):  # degenerate shapes (all 0): no likelihood to refine
        return moment
    b = float(b) if np.isfinite(b) and b > 0 else moment
    for _ in range(n_steps):
        g = np.sum(A / b - (A + x) / (b + s))
        h = np.sum((A + x) / (b + s) ** 2 - A / b ** 2)
        if not (np.isfinite(g) and np.isfinite(h)) or h >= 0:
            return moment
        step = float(np.clip(-g / (h * b), -1.0, 1.0))
        b *= np.exp(step)
        if abs(step) < 1e-10:
            break
    return float(b)


def infer_kinetics_temporal(x, times, a_init=np.ones(100), b_init=1, max_iter=100, seuil=0.001, tol=1e-6, verb=False,
                            s=None, c_max=None) -> tuple[Any, Any]:
    """
    Original version used for initialization with discrete timepoints.
    s: per-cell depth factors (counts NB(a s_i, b) with depth_model 'burst_frequency', NB(a, b / s_i) with 'mean');
    None = 1.
    c_max: cap of the rate b (None: 1 / seuil). Poisson-like counts have their likelihood increasing towards b -> infinity
    (a / b fixed): b is then fixed at c_max and the a fitted at that rate.
    """
    t = np.sort(list(set(times)))
    m: int = t.size
    n = np.zeros(m)
    a = np.zeros(m)
    b = np.zeros(m)
    
    # Distinct counts and their multiplicities per group: sums over cells become sums over values
    vals, mult = [], []
    for i in range(m):
        cells = (times == t[i])
        n[i] = np.sum(cells)
        a[i], b[i] = estim_gamma_poisson(x[cells] if s is None else x[cells] / s[cells], mod=(i==m)-(i==0),
                                         a_init=a_init[i], b_init=b_init)
        v, w = np.unique(x[cells], return_counts=True)
        vals.append(v); mult.append(w)
    b = np.mean(b)
    # Groups as rows of a padded (m, n_values) table; zero multiplicity on the padding
    V = np.zeros((m, max(len(v) for v in vals)))
    Wm = np.zeros_like(V)
    for i in range(m):
        V[i, :len(vals[i])], Wm[i, :len(vals[i])] = vals[i], mult[i]
    
    # Moment equation for b on the raw counts: Σ_i (a_g(i) / b) s_i = Σ_i x_i, i.e. b = Σ_g a_g S_g / Σ x
    # with S_g the sum of the depth factors of group g (S_g = n_g without depth factors): the counts
    # expected at the cells' depths keep the observed total; exact maximum of likelihood without depth factors and
    # with burst_frequency, refined by _rate_mean_mle with the depth model 'mean'
    sx: float = max(np.sum(x), EPS)
    gidx = np.searchsorted(t, times) if s is not None else None
    w_b = n if s is None else np.bincount(gidx, weights=s, minlength=m)
    bf = s is not None and burst_frequency()

    k, c = 0, 0
    b_fixed = False
    while (k == 0) or (k < max_iter and c > tol):
        # Newton step on every a_i > 0 at once (trigamma = zeta(2, .)):
        # gradient Σ_i [ψ(x_i+a) + log(b/s_i) - log(1+b/s_i) - ψ(a)]
        pos = a > 0
        if not pos.any():  # no burst in any group (gene ~ unexpressed): nothing to fit, b as after an update
            b = np.sum(w_b * a) / sx
            break
        a_s = np.where(pos, a, 1.0)
        if bf:
            # Shape a s_i per cell: gradient Σ_i s_i [ψ(x_i + a s_i) - ψ(a s_i) + log(b / (1 + b))]
            r = a_s[gidx] * s
            d = (np.bincount(gidx, weights=s * (psi(x + r) - psi(r)), minlength=m)
                 + w_b * (np.log(b) - np.log(1 + b)))
            h = np.bincount(gidx, weights=s ** 2 * (zeta(2, x + r) - zeta(2, r)), minlength=m)
        else:
            z = a_s[:, None] + V
            p0 = np.sum(Wm * psi(z), axis=1)
            p1 = np.sum(Wm * zeta(2, z), axis=1)
            if s is None:
                lb = n * (np.log(b) - np.log(1 + b))
            else:  # Σ_i log(b / (b + s_i)) per group
                lb = np.bincount(gidx, weights=np.log(b) - np.log(b + s), minlength=m)
            d = p0 + lb - n * psi(a_s)
            h = p1 - n * zeta(2, a_s)
        ok = pos & (h != 0)
        da = np.where(ok, -d / np.where(ok, h, 1.0), 0.0)
        
        a += np.maximum(da, -a)
        if not b_fixed:
            # Rate: moment (exact without depth or with burst_frequency), else its maximum of likelihood (depth 'mean')
            b = np.sum(w_b * a) / sx if (s is None or bf) else _rate_mean_mle(a[gidx], x, s, b)
            if c_max is not None and b > c_max:  # Poisson-like drift: rate fixed at its cap, a fitted at that rate
                a *= c_max / b
                b, b_fixed = c_max, True
        c = np.max(np.abs(da))
        k += 1
        if (k > 100) and (b > 1/seuil or b < seuil): break
    
    if (k == max_iter) or (c > tol):
        if verb:
            logger.warning("Bad convergence (b = %s), progress %.3f, delta %.3e", b, k/max_iter, c)
        if b > 1/seuil: a, b = a/(b*seuil), 1/seuil
    
    if np.sum(a < 0) > 0 and verb:
        logger.warning("a < 0 detected during kinetics inference")
    if b <= 0 and verb:
        logger.warning("b <= 0 detected during kinetics inference")
    if np.all(a == 0) and verb:
        logger.warning("All a coefficients are zero")
    
    b_old = b
    b = np.clip(b, seuil, 1/seuil if c_max is None else min(1/seuil, c_max))
    a *= b/(b_old + EPS)
    # Keep a > 0 even when all a[i] == 0 (nbinom.logpmf is NaN for a zero rate).
    floor = b/2 if np.max(a) <= 0 else np.minimum(b/2, np.max(a)/100)
    a = np.maximum(a, floor)

    return a, b


def nb_separation(kmin, kmax, c):
    """Separation of two NB modes of shapes kmin, kmax sharing the rate c (mean k / c, variance
    k (1 + c) / c^2): gap between the means over their pooled standard deviation."""
    return (kmax - kmin) * np.sqrt(2 / max((kmin + kmax) * (c + 1), EPS))


# Groups smaller than this are left out of the initialization (their extreme modes may be chance)
MIN_GROUP_CELLS, MIN_GROUP_FRAC = 50, 0.05
# Position of the central mode between the extreme modes (at its bounds, it is nearly merged with an extreme)
MIDDLE_POS_BOUNDS = (0.05, 0.95)


def large_groups(groups):
    """Cells of the groups holding at least MIN_GROUP_CELLS cells and MIN_GROUP_FRAC of the cells."""
    labels, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    ok = counts >= max(MIN_GROUP_CELLS, MIN_GROUP_FRAC * len(groups))
    return ok[inv]


def group_init(x, groups_list, seuil=0.001, s=None, c_max=None):
    """
    Initialization of the mixture from labelled groups of cells (times, cell types): for each
    labelling, one NB shape per group with a common rate (infer_kinetics_temporal, rate at most c_max), small groups
    left out (large_groups); the labelling whose extreme modes are the most separated
    (nb_separation) is kept.
    Returns (kmin, kmax, c, separation, index of the labelling kept, modes of its groups).
    """
    best = None
    for i, groups in enumerate(groups_list):
        if groups is None:
            continue
        keep = large_groups(groups)
        if len(np.unique(groups[keep])) <= 1:
            continue
        a, b = infer_kinetics_temporal(x[keep], groups[keep], seuil=seuil, max_iter=1e5,
                                       s=None if s is None else s[keep], c_max=c_max)
        cand = (np.min(a), np.max(a), b, nb_separation(np.min(a), np.max(a), b), i, a)
        if best is None or cand[3] > best[3]:
            best = cand
    return best


def high_mode_bound(x, vect_t, pct):
    """Upper bound of the mean of the high mode, x the counts at the reference depth: the value above which lie the pct %
    highest cells, at the time where it is the highest (large_groups; the same value on the non-zero cells if it is 0).
    A high mode above it would hold less than about pct % of the cells at every time: the tail of the distribution."""
    t = np.asarray(vect_t)
    keep = large_groups(t)
    bound = max(np.percentile(x[t == u], 100 - pct) for u in np.unique(t[keep] if keep.any() else t))
    return float(bound if bound > 0 else np.percentile(x[x > 0], 100 - pct))


def intermediate_position(modes, kmin, kmax):
    """Start of the central mode, position in (0, 1) between the extreme modes: the mode of a group the closest to their
    middle, 1/2 if none lies within MIDDLE_POS_BOUNDS."""
    u = (np.asarray(modes, dtype=float) - kmin) / max(kmax - kmin, EPS)
    u = u[(u >= MIDDLE_POS_BOUNDS[0]) & (u <= MIDDLE_POS_BOUNDS[1])]
    return float(u[np.argmin(np.abs(u - 0.5))]) if len(u) else 0.5


def initialisation_cells(vect_t, n_cells=None, strata=None):
    """Cells of the initialisation: at most n_cells per time (None: all), cell-type proportional within each time
    (strata)."""
    vect_t = np.asarray(vect_t)
    if n_cells is None:
        return np.arange(len(vect_t))
    idx = [np.flatnonzero(vect_t == t) for t in np.unique(vect_t)]
    return np.concatenate([stratified_choice(i, n_cells, None if strata is None else np.asarray(strata)[i])
                           for i in idx])


def initial_modes(x, vect_t, n_modes, vect_celltypes=None, seuil=0.01, s=None, c_max=None):
    """
    Starts {K: (ks (K,), c)} of the mixture of one gene for each number of modes K in n_modes. Extreme modes of the
    labelling (times or cell types) whose extreme modes are the most separated (group_init: one NB per group, common
    rate c at most c_max), else of all the times; central modes evenly spaced, for three modes the mode of a group the
    closest to their middle (intermediate_position); modes whose means do not differ by one count are moved apart to
    quantiles of the counts. s: depth factors (parameters at the reference depth).
    """
    x = np.asarray(x)
    xr = x if s is None else x / s
    init = group_init(x, [vect_t, vect_celltypes], seuil, s, c_max=c_max)
    if init is None:
        a, c = infer_kinetics_temporal(x, vect_t, seuil=seuil, max_iter=1e5, s=s, c_max=c_max)
        kmin, kmax, groups = np.min(a), np.max(a), None
    else:
        kmin, kmax, c, _, _, groups = init
    starts = {}
    for K in n_modes:
        ks = np.linspace(kmin, kmax, K)
        if K == 3 and groups is not None:
            ks[1] = kmin + (kmax - kmin) * intermediate_position(groups, kmin, kmax)
        m, M, n = np.min(ks), np.max(ks), 1 / 2
        while len(np.unique((ks / c).astype(int))) < K and n > 1 / x.size:
            ks = np.linspace(min(m, np.quantile(seuil + xr * c, n)), max(M, np.quantile(seuil + xr * c, 1 - n)), K)
            n /= 2
        starts[K] = (np.maximum(ks, seuil * c).astype(float), float(c))  # a zero shape gives a NaN log-pmf
    return starts


def single_mode(x, seuil=0.01, s=None, c_max=None):
    """Maximum likelihood (k, c) of one NB for all the cells, c in [seuil, min(1 / seuil, c_max)] (depth factors s): L-BFGS
    on (log k, log c) over the distinct (count, depth) pairs, from the moments and from the Newton of
    infer_kinetics_temporal (alone, the Newton can stop far from the maximum, or collapse to c = seuil)."""
    x = np.asarray(x).astype(float)
    sd = np.ones(len(x)) if s is None else np.asarray(s, dtype=float)
    uk, mult = np.unique(np.stack([x, sd], axis=1), axis=0, return_counts=True)
    X, su = uk[:, 0], uk[:, 1]
    lgx, bf = gammaln(X + 1), s is not None and burst_frequency()
    c_hi = 1.0 / seuil if c_max is None else min(1.0 / seuil, c_max)
    bounds = [(np.log(1e-8), np.log(1e5)), (np.log(seuil), np.log(c_hi))]

    def neg_ll(th):
        k, c = np.exp(th)
        r, rate = (k * su, c) if bf else (k, c / su)  # NB(k s_i, c) or NB(k, c / s_i)
        lp = gammaln(X + r) - gammaln(r) - lgx + r * np.log(rate) - (X + r) * np.log1p(rate)
        dk = (psi(X + r) - psi(r) + np.log(rate) - np.log1p(rate)) * (su if bf else 1.0)
        dc = (r / rate - (X + r) / (1 + rate)) * (1.0 if bf else 1.0 / su)
        return -np.sum(mult * lp), -np.array([np.sum(mult * dk) * k, np.sum(mult * dc) * c])

    a0, b0 = estim_gamma_poisson(x if s is None else x / sd)
    a1, b1 = infer_kinetics_temporal(x, np.zeros(len(x)), a_init=np.array([a0]), b_init=b0, seuil=seuil, max_iter=1e5,
                                     s=s, c_max=c_max)
    fits = [minimize(neg_ll, np.clip(np.log([max(k0, 1e-8), max(c0, 1e-8)]), *np.array(bounds).T), jac=True,
                     method='L-BFGS-B', bounds=bounds) for k0, c0 in ((a0, b0), (a1[0], b1))]
    k, c = np.exp(min(fits, key=lambda f: f.fun).x)
    return float(k), float(c)


def nb_logpmf_vectorized(x, ks, c, s=None):
    """
    Vectorized log-PMF of a Negative Binomial.

    Model: X_i | z=k ∼ NB(ks_k, c); depth factors s: NB(ks_k s_i, c) (depth_model 'burst_frequency') or
    NB(ks_k, c / s_i) ('mean').

    Parameters
    ----------
    x  : (N,)   observations (integer counts)
    ks : (K,)   shape parameters
    c  : float  dispersion parameter for the gene (shared across components)

    Returns
    -------
    logpmf : (N, K)
    """
    x  = np.asarray(x).reshape(-1)
    ks = np.clip(np.asarray(ks).reshape(-1), 1e-8, 1e5)
    c  = float(np.clip(c, 1e-8, 1e5))

    X  = x[:, None]                         # (N, 1)
    K  = ks[None, :]                        # (1, K)

    ln_c: np.ndarray[Any, np.dtype[Any]]   = np.log(c + EPS)               # scalar
    ln_1pc: np.ndarray[Any, np.dtype[Any]] = np.log(1.0 + c + EPS)         # scalar
    if s is not None and burst_frequency():  # NB(k s_i, c): shape k s_i per cell
        K = K * np.asarray(s, dtype=float).reshape(-1, 1)
    elif s is not None:  # NB(k, c / s_i): rate c / s_i per cell
        s = np.asarray(s, dtype=float).reshape(-1, 1)
        ln_c, ln_1pc = np.log(c / s + EPS), np.log(1.0 + c / s + EPS)

    return (gammaln(X + K) - gammaln(K) - gammaln(X + 1.0)
            + K * ln_c - (X + K) * ln_1pc)


def predict_resp(x, ks, c, pi=None, s=None) -> tuple[Any, Any]:
    """Posteriors (N, K) of the NB modes ks (rate c, depth factors s) under the masses pi (None: uniform), and the log
    joint (N, K)."""
    n_components: int = len(ks)
    if pi is not None and np.size(pi) != n_components:
        # A size mismatch would silently broadcast resp to the wrong width.
        logger.warning("predict_resp: pi has %d entries but ks has %d components; falling back to a uniform pi",
                       np.size(pi), n_components)
        pi = None
    pi = np.ones(n_components) / n_components if pi is None else pi / (pi.sum() + EPS)
    log_joint = nb_logpmf_vectorized(x, ks, c, s) + np.log(pi + EPS)[None, :]
    resp = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    resp = np.clip(resp, EPS, 1.0)
    resp /= resp.sum(axis=1, keepdims=True)
    return resp, log_joint


# Continuous model of the counts (max_grid_levels): sigma on the levels of [0, 1], two extremes and possibly a central
# mode, NB(k_low + (k_high - k_low) sigma_l, c), weights per time with a Dirichlet prior GRID_ALPHA on every mode and
# transition + GRID_ALPHA_EXT on the two extremes (anchors k_low and k_high on occupied levels: without it, the extremes
# drift outwards with little mass); rate c at most c_max (dispersion_max of the model)
GRID_ALPHA, GRID_ALPHA_EXT = 0.01, 1.0


def grid_weights_update(counts, alpha=GRID_ALPHA, alpha_ext=GRID_ALPHA_EXT):
    """MAP weights of the levels from their expected counts (..., L) under the Dirichlet prior of the grid."""
    prior = np.full(counts.shape[-1], alpha)
    prior[[0, -1]] += alpha_ext
    w = counts + prior
    return w / w.sum(axis=-1, keepdims=True)


# Transitions between adjacent modes (mixture_transit_nodes): levels regular on the logit scale of sigma, along which a
# switching cell moves (the input of sigma), the extreme modes taken at logit -/+ TRANSIT_EDGE (sigma 0.018 / 0.982)
TRANSIT_EDGE = 4.0


def transit_levels(n_modes, n, mid_logit=()):
    """Positions (L,) of the levels of n_modes modes (0, the central modes expit(mid_logit) (n_modes - 2,) in
    increasing order, 1) and of n transition levels in each interval between adjacent modes, and their derivatives
    (L, n_modes - 2) in mid_logit."""
    f = np.arange(1, int(n) + 1) / (int(n) + 1)
    J = max(int(n_modes) - 2, 0)
    a = np.r_[-TRANSIT_EDGE, np.ravel(mid_logit)[:J], TRANSIT_EDGE]  # logits of the modes (extremes at -/+ edge)
    pos, der = [0.0], [np.zeros(J)]
    for i in range(J + 1):  # interval between the modes i and i + 1
        u = expit(a[i] + (a[i + 1] - a[i]) * f)
        du = np.zeros((len(f), J))
        if i >= 1:
            du[:, i - 1] = u * (1 - u) * (1 - f)
        if i < J:
            du[:, i] = u * (1 - u) * f
        pos += list(u)
        der += list(du)
        if i < J:
            m = expit(a[i + 1])
            pos.append(m)
            der.append(np.eye(J)[i] * m * (1 - m))
    pos.append(1.0)
    der.append(np.zeros(J))
    return np.array(pos), np.array(der).reshape(len(pos), J)


def central_starts(mid, n_modes):
    """Positions (n_modes - 2,) of the central modes in MIDDLE_POS_BOUNDS, increasing: mid (sorted) if it holds one per
    central mode, else evenly spaced between the extremes."""
    J = max(int(n_modes) - 2, 0)
    m = np.sort(np.atleast_1d(np.asarray(mid, dtype=float)))
    if len(m) != J:
        m = np.arange(1, J + 1) / (J + 1)
    return np.clip(m, *MIDDLE_POS_BOUNDS)


def transit_groups(n_levels, n):
    """Group (n_levels,) of each level of a mixture with n transition levels per interval: 2 i for the mode i, 2 i + 1
    for the transition between the modes i and i + 1 (n = 0: one group per level, the modes 0, 1, ...)."""
    n = int(n or 0)
    if not n:
        return np.arange(n_levels)
    if (n_levels + n) % (n + 1):
        raise ValueError(f"{n_levels} levels do not fit modes with {n} transition levels per interval")
    n_modes = (n_levels + n) // (n + 1)
    return np.concatenate([[0]] + [np.r_[np.full(n, 2 * i + 1), 2 * i + 2] for i in range(n_modes - 1)]).astype(int)


def transit_weights(masses, groups):
    """Weights (..., L) of the levels from the masses (..., n_groups) of the modes and transitions, each transition
    spread evenly on its levels."""
    return np.asarray(masses, dtype=float)[..., groups] / np.bincount(groups)[groups]


# Masses of the transitions with central modes: 'adjacent' = one per interval; 'extremes' = one transition from the
# lowest to the highest mode across the central ones (uniform on the logit scale over the whole range), so that a
# central mode is only an accumulation on top of that continuum (choice of the number of modes)
TRANSIT_SPANS = ('adjacent', 'extremes')


def _interval_logit(border):
    """Length on the logit scale of the interval between two modes (sigma_low, sigma_up), extremes at -/+ TRANSIT_EDGE."""
    a, b = logit(np.clip(np.asarray(border, dtype=float), expit(-TRANSIT_EDGE), expit(TRANSIT_EDGE)))
    return b - a


def transit_basis(groups, borders, span='adjacent'):
    """
    Basis (n_rows, L) of the weights of the levels in groups (L,): one row per mode, one row per transition (groups in
    borders {group: (sigma_low, sigma_up)}, the modes it joins) spread evenly on its levels (uniform on the logit scale
    of sigma), rows in the order of the groups (first and last: the extreme modes). span 'extremes' with several
    transitions: their levels share the row of one transition (at the place of the first), weighted by the logit
    spacing of the levels of each interval. Weights of the levels = masses of the rows @ basis.
    """
    if span not in TRANSIT_SPANS:
        raise ValueError(f"transition span {span!r} not in {TRANSIT_SPANS}")
    groups = np.asarray(groups)
    merged = span == 'extremes' and len(borders) > 1
    rows = []
    for gid in range(int(groups.max()) + 1):
        if merged and gid in borders:
            if gid != min(borders):
                continue
            members = sorted(borders)
            idx = np.concatenate([np.flatnonzero(groups == k) for k in members])
            sh = np.concatenate([np.full(np.sum(groups == k), _interval_logit(borders[k]) / (np.sum(groups == k) + 1))
                                 for k in members])
        else:
            idx = np.flatnonzero(groups == gid)
            sh = np.ones(len(idx))
        r = np.zeros(len(groups))
        r[idx] = sh / sh.sum()
        rows.append(r)
    return np.array(rows)


def grid_basis(pos, n_transit, span='adjacent'):
    """transit_basis of a grid of modes at positions pos (L,) with n_transit levels per interval (transit_groups), and
    its groups."""
    groups = transit_groups(len(pos), n_transit)
    borders = {}
    if n_transit:
        for gid in range(1, int(groups.max()), 2):
            idx = np.flatnonzero(groups == gid)
            borders[gid] = (pos[idx[0] - 1], pos[idx[-1] + 1])
    return transit_basis(groups, borders, span), groups


def basis_weights(masses, basis, groups, span='adjacent'):
    """Weights (..., L) of the levels from the masses (..., n_rows) of the rows of the basis (transit_weights on
    adjacent intervals)."""
    if span == 'adjacent':
        return transit_weights(masses, groups)
    return np.asarray(masses, dtype=float) @ basis


def basis_counts(counts, basis):
    """Expected counts (..., n_rows) of the rows of the basis from the counts (..., L) of the levels."""
    return counts @ (basis > 0).T.astype(float)


def grid_weights_fixed(x, vect_t, levels, c, s=None, n_em=500, tol=1e-7, transit=0):
    """Posteriors (N, L) and MAP weights per time {t: (L,)} of cells under fixed levels (continuous model), with transit
    transition levels per interval of the training (only the masses of the modes and transitions re-estimated)."""
    lp = nb_logpmf_vectorized(x, levels, c, s)
    resp, W = np.zeros_like(lp), {}
    lv = np.asarray(levels, dtype=float)
    pos = (lv - lv[0]) / (lv[-1] - lv[0]) if len(lv) > 1 and lv[-1] > lv[0] else np.zeros(len(lv))
    basis, groups = grid_basis(pos, int(transit or 0))
    for t in np.unique(vect_t):
        rows = np.asarray(vect_t) == t
        L = np.exp(lp[rows] - lp[rows].max(axis=1, keepdims=True))
        m = np.full(len(basis), 1.0 / len(basis))
        w = basis_weights(m, basis, groups)
        for _ in range(n_em):
            post = L * w
            post /= post.sum(axis=1, keepdims=True)
            m = grid_weights_update(basis_counts(post.sum(axis=0), basis))
            w_new = basis_weights(m, basis, groups)
            done = np.max(np.abs(w_new - w)) < tol
            w = w_new
            if done:
                break
        post = L * w
        resp[rows] = post / post.sum(axis=1, keepdims=True)
        W[t] = w
    return resp, W


def mixture_criterion(x, vect_t, levels, c, weights, s=None, criterion='icl', weights_per_time=False, transit=0,
                      free_mid=True, span='adjacent'):
    """
    Selection criterion of a NB mixture of burst frequencies levels (K,), rate c, weights per time {t: (K,)} (or
    common), with transit transition levels per interval between adjacent modes (transit_groups): BIC = -2 loglik +
    p log n, p = min(M, 2) + 1 + (M - 1) + M - 2, M modes (k_low, k_high, c; the masses of the modes, counted once since
    the weights of the times are pulled together by their Dirichlet prior, or once per time with weights_per_time; the
    positions of the M - 2 central modes, unless fixed: free_mid = False); the transitions cost nothing (always there,
    nearly empty for a gene that does not switch: they must not penalise its modes); ICL (Biernacki, Celeux and
    Govaert 2000) = BIC + 2 entropy of the posteriors of the modes and transitions (span 'extremes': the transitions as
    one group, see TRANSIT_SPANS), which penalises overlapping levels, so that a gene that
    switches keeps two modes and levels are added only when the counts separate them; 'loglik': -2 loglik alone.
    Returns (criterion, posteriors).
    """
    x = np.asarray(x).astype(int)
    vt = np.asarray(vect_t)
    K = len(levels)
    of = (lambda t: weights[t]) if isinstance(weights, dict) else (lambda t: weights)  # per time, or common
    W = np.stack([np.pad(np.asarray(of(t), dtype=float), (0, max(0, K - len(of(t)))))[:K] for t in vt])
    lj = nb_logpmf_vectorized(x, levels, c, s) + np.log(np.maximum(W, 1e-300))
    le = logsumexp(lj, axis=1, keepdims=True)
    post = np.exp(lj - le)
    n_w = len(np.unique(vt)) if weights_per_time else 1
    groups = transit_groups(K, transit)
    M = (K + int(transit or 0)) // (int(transit or 0) + 1)
    if span == 'extremes' and transit and M > 2:  # one transition group across the central modes
        groups = np.where(groups % 2 == 1, 1, groups)
        groups = np.unique(groups, return_inverse=True)[1].reshape(-1)
    grouped = post @ np.eye(groups.max() + 1)[groups]
    ent = -np.sum(grouped * np.log(np.maximum(grouped, 1e-300)))
    p = min(M, 2) + 1 + max(M - 2, 0) * int(free_mid) + (M - 1) * n_w
    bic = float(-2 * np.sum(le) + p * np.log(len(x)))
    if criterion == 'loglik':
        return float(-2 * np.sum(le)), post
    return (bic + 2 * ent if criterion == 'icl' else bic), post


def fit_grid_mixture(x, vect_t, k_low, k_high, c, s=None, seuil=0.01, n_grid=2, n_em=300, tol=1e-8,
                     depth_model=None, c_max=None, n_transit=0, mid=0.5, mean_max=None, free_mid=True,
                     span='adjacent', accel=True):
    """
    Continuous model of the counts of one gene, from the modes of a start (k_low, k_high, c, positions mid of the central
    modes): x ~ NB(k_low + (k_high - k_low) sigma_l, c) at the depth s of the cell (depth_model), with weights per time
    (grid_weights_update), by EM on the weights and on (k_low, k_high, c) (M-step by L-BFGS on their logarithms, k_low
    floored at min(c / 2, k_high / 100) as in the initialization), on the distinct (time, count, depth) triples (M-step
    from sums per distinct count when the shapes are shared by the cells: no depth factor or depth_model 'mean'). n_grid = 2: the
    extreme modes, sigma in {0, 1}. n_grid >= 3: n_grid - 2 central modes (stable intermediate states) at increasing
    positions sigma_m learned in the M-step (start mid, central_starts, within MIDDLE_POS_BOUNDS; free_mid = False:
    fixed at mid). n_transit > 0: the transitions between adjacent modes,
    n_transit levels in each interval (transit_levels, moving with the sigma_m), the mass of each transition per time spread
    evenly on its levels (uniform on the logit scale, transit_basis), with central modes one mass per interval or one
    across them (span, TRANSIT_SPANS). mean_max: upper bound of the mean k_high / c of the high mode at the
    reference depth (high_mode_bound), None: no bound. Returns (levels, c, weights {t: (L,)}, posteriors (N, L),
    n_transit), or None for a constant gene. depth_model: set in the process that runs the fit (parallel workers),
    None: current setting. c_max: cap of the rate c (dispersion_max), None: 1 / seuil. The EM (at most n_em steps) stops
    when its objective (log-likelihood + log prior of the masses) moves by less than tol (relative); accel: EM
    accelerated by SQUAREM (same fixed points), else plain EM.
    """
    if depth_model is not None:
        set_depth_model(depth_model)
    x = np.asarray(x).astype(int)
    if x.size == 0 or x.min() == x.max() or not k_high > k_low:
        return None
    n_transit = int(n_transit or 0)
    J = max(int(n_grid) - 2, 0)
    free_mid = J > 0 and free_mid
    span = span if J > 0 and n_transit else 'adjacent'
    mid = central_starts(mid, n_grid)
    sig_of = lambda th: transit_levels(n_grid, n_transit, th[3:] if free_mid else logit(mid))
    n_lev = len(sig_of(np.r_[0.0, 0.0, 0.0, logit(mid)])[0])
    groups = transit_groups(n_lev, n_transit)
    times, t_cell = np.unique(np.asarray(vect_t), return_inverse=True)
    sd = np.ones(len(x)) if s is None else np.round(np.asarray(s, dtype=float), 3)
    uk, mult = np.unique(np.stack([t_cell, x.astype(float), sd], axis=1), axis=0, return_counts=True)
    ti, X, su = uk[:, 0].astype(int), uk[:, 1][:, None], uk[:, 2][:, None]
    bf = s is not None and burst_frequency()
    lgx = gammaln(X + 1)  # constant term of the log-pmf
    # Shapes shared by the cells (no depth factor, or depth_model 'mean'): the gamma and digamma terms only depend on the
    # count and the level, computed once per distinct count
    vals, xi = np.unique(X[:, 0], return_inverse=True)
    vals, xi = vals[:, None], xi.reshape(-1)

    def terms(th, grad=False):
        kl, dk, cc = np.exp(th[:3])
        sg, dsg = sig_of(th)
        K = (kl + dk * sg)[None, :]
        if bf:  # shapes k s_i per cell
            r = np.maximum(K * su, 1e-12)
            lp = gammaln(X + r) - gammaln(r) - lgx + r * np.log(cc) - (X + r) * np.log1p(cc)
            dpsi = psi(X + r) - psi(r) if grad else None
            return lp, dpsi, r, cc, kl, dk, cc, sg, dsg
        r, rate = np.maximum(K, 1e-12), cc / su
        lp = (gammaln(vals + r) - gammaln(r))[xi] - lgx + r * np.log(rate) - (X + r) * np.log1p(rate)
        dpsi = (psi(vals + r) - psi(r))[xi] if grad else None
        return lp, dpsi, r, rate, kl, dk, cc, sg, dsg

    def neg_ll(th, R):
        lp, dpsi, r, rate, kl, dk, cc, sg, dsg = terms(th, grad=True)
        dK = -R * (dpsi + np.log(rate) - np.log1p(rate)) * (su if bf else 1.0)
        drate = -R * (r / rate - (X + r) / (1 + rate)) * (1.0 if bf else 1.0 / su)
        grad = [np.sum(dK) * kl, np.sum(dK * sg) * dk, np.sum(drate) * cc]
        if free_mid:  # logits of the positions of the central modes (the transition levels move with them)
            grad = np.r_[grad, np.sum(dK, axis=0) @ dsg * dk]
        return -np.sum(R * lp), np.array(grad)

    if not bf:  # rows summed per distinct count (shapes shared by the cells)
        Xf, sf = X[:, 0], su[:, 0]
        to_vals = csr_matrix((np.ones(len(xi)), (xi, np.arange(len(xi)))), shape=(len(vals), len(xi)))

    def m_step_objective(R):
        """neg_ll at fixed posteriors R. Shapes shared by the cells: from sufficient statistics (posteriors per distinct
        count and level, R.T @ terms of the rate per row), without any (rows x levels) special function."""
        if bf:
            return lambda th: neg_ll(th, R)
        RV, Rrow = to_vals @ R, R.sum(axis=1)
        RX, cst = Rrow * Xf, float(Rrow @ lgx[:, 0])

        def f(th):
            kl, dk, cc = np.exp(th[:3])
            sg, dsg = sig_of(th)
            r, rate = np.maximum(kl + dk * sg, 1e-12), cc / sf
            l1r = np.log1p(rate)
            Rg = R.T @ (np.log(rate) - l1r)
            val = np.sum(RV * (gammaln(vals + r) - gammaln(r))) - cst + r @ Rg - RX @ l1r
            dK = -(np.sum(RV * (psi(vals + r) - psi(r)), axis=0) + Rg)  # per level
            drate = -(r @ (R.T @ (1.0 / (rate * (1.0 + rate) * sf))) - np.sum(RX / ((1.0 + rate) * sf)))
            grad = [np.sum(dK) * kl, dK @ sg * dk, drate * cc]
            if free_mid:
                grad = np.r_[grad, dK @ dsg * dk]
            return -val, np.array(grad)
        return f

    c_hi = 1.0 / seuil if c_max is None else min(1.0 / seuil, c_max)
    th = np.log([max(k_low, 1e-8), max(k_high - k_low, 1e-8), np.clip(c, seuil, c_hi)])
    bounds = [(np.log(1e-8), np.log(1e5))] * 2 + [(np.log(seuil), np.log(c_hi))]
    if free_mid:
        th = np.r_[th, logit(mid)]
        bounds += [tuple(logit(MIDDLE_POS_BOUNDS))] * J
    log_max = None if mean_max is None else np.log(mean_max)

    def on_bound(t):
        # k_high / c brought back to its bound, the low level below it
        t = t.copy()
        high = np.exp(log_max + t[2])
        kl = min(np.exp(t[0]), high / 2)
        t[:2] = np.log([kl, high - kl])
        return t
    # Constrained M-step: log(k_high / c) <= log_max (the likelihood is that of an EM whatever the bound)
    mean_con = None if log_max is None else {
        'type': 'ineq', 'fun': lambda t: log_max + t[2] - np.logaddexp(t[0], t[1]),
        'jac': lambda t: np.r_[-np.exp(t[:2] - np.logaddexp(t[0], t[1])), 1.0, np.zeros(len(t) - 3)]}
    basis0 = grid_basis(sig_of(th)[0], n_transit, span)[0]
    moving = free_mid and span == 'extremes' and n_transit  # the logit spacings move with the central modes
    basis_of = (lambda t: grid_basis(sig_of(t)[0], n_transit, span)[0]) if moving else (lambda t: basis0)
    prior = np.full(len(basis0), GRID_ALPHA)  # Dirichlet prior of the masses (grid_weights_update)
    prior[[0, -1]] += GRID_ALPHA_EXT
    lo, hi = np.array(bounds).T

    def e_step(t, Mw):
        """Posteriors (rows x levels, x multiplicities), basis, objective of the EM (log-likelihood + log prior of the
        masses) and log-likelihood at (t, Mw)."""
        b = basis_of(t)
        lj = terms(t)[0] + np.log(np.maximum(basis_weights(Mw, b, groups, span)[ti], 1e-300))
        le = logsumexp(lj, axis=1, keepdims=True)
        ll = float(np.sum(le[:, 0] * mult))
        return np.exp(lj - le) * mult[:, None], b, ll + float(np.sum(prior * np.log(np.maximum(Mw, 1e-300)))), ll

    def project(t):
        """Central modes in increasing order; floor of the low level, as in the initialization: k_low >= min(c / 2,
        k_high / 100), k_high kept."""
        if free_mid:
            t[3:] = np.sort(t[3:])
        kl, dk, cc = np.exp(t[:3])
        floor = min(cc / 2, (kl + dk) / 100)
        if kl < floor:
            t[:3] = np.log([floor, max(kl + dk - floor, 1e-8), cc])
        return t

    # Floor of the low level as constraints of the M-step (linear in the logarithms): k_low >= k_high / 100, i.e.
    # dk <= 99 k_low, or k_low >= c / 2, the one giving the floor at the free solution (projected after a free M-step,
    # the floor makes the EM decrease and converge below the constrained maximum)
    unit = lambda i, j: (lambda t: np.r_[np.eye(3)[i] - np.eye(3)[j], np.zeros(len(t) - 3)])
    floor_high = {'type': 'ineq', 'fun': lambda t: np.log(99) + t[0] - t[1], 'jac': unit(0, 1)}
    floor_c = {'type': 'ineq', 'fun': lambda t: np.log(2) + t[0] - t[2], 'jac': unit(0, 2)}

    def m_step(t, E):
        """Masses (MAP) and parameters (L-BFGS; SLSQP with the bound of the high mode and the floor of the low level if
        the free solution breaks them) from the posteriors of the E-step E."""
        R, b = E[0], E[1]
        Mw = grid_weights_update(basis_counts(np.stack([R[ti == j].sum(axis=0) for j in range(len(times))]), b))
        obj = m_step_objective(R)
        t1 = minimize(obj, t, jac=True, method='L-BFGS-B', bounds=bounds).x
        cons = []
        if log_max is not None and np.logaddexp(t1[0], t1[1]) - t1[2] > log_max:
            cons.append(mean_con)
        kl, dk, cc = np.exp(t1[:3])
        if kl < min(cc / 2, (kl + dk) / 100) * (1 - 1e-9):
            cons.append(floor_high if (kl + dk) / 100 <= cc / 2 else floor_c)
        if cons:
            with warnings.catch_warnings():  # SLSQP clips its steps to the bounds, with a warning
                warnings.simplefilter('ignore', RuntimeWarning)
                t1 = minimize(obj, t, jac=True, method='SLSQP', bounds=bounds, constraints=cons).x
            if mean_con in cons:
                t1 = on_bound(t1)
        return project(t1), Mw

    th, Mw = th, np.full((len(times), len(basis0)), 1.0 / len(basis0))  # masses of the modes and transitions per time
    E = e_step(th, Mw)
    n_m = 0  # EM steps (M-steps), at most n_em
    if not accel:  # plain EM, until the objective moves by less than tol (relative)
        while n_m < n_em:
            th, Mw = m_step(th, E)
            n_m += 1
            E, Q0 = e_step(th, Mw), E[2]
            if abs(E[2] - Q0) < tol * abs(Q0):
                break
    else:
        # SQUAREM (Varadhan and Roland 2008, SqS3): two EM steps, extrapolation of length alpha along them (alpha = 1:
        # the second EM step), then one EM step; kept only if the objective does not decrease (else the second EM step,
        # and a shorter maximal length), so that the fixed points are those of the EM. Parameters (th, log masses).
        flat = lambda t, M: np.r_[t, np.log(np.maximum(M, 1e-300)).ravel()]
        step_max = 1.0
        while n_m < n_em:
            Q0 = E[2]
            th1, M1 = m_step(th, E)
            E1 = e_step(th1, M1)
            th2, M2 = m_step(th1, E1)
            n_m += 2
            f0, f1, f2 = flat(th, Mw), flat(th1, M1), flat(th2, M2)
            r, v = f1 - f0, f2 - 2 * f1 + f0
            alpha = float(np.clip(np.linalg.norm(r) / max(np.linalg.norm(v), 1e-300), 1.0, step_max))
            new = None
            if alpha > 1.01:
                fe = f0 + 2 * alpha * r + alpha ** 2 * v
                te = fe[:len(th)].copy()
                if log_max is not None and np.logaddexp(te[0], te[1]) - te[2] > log_max:
                    te = on_bound(te)
                te = project(np.clip(te, lo, hi))
                le = fe[len(th):].reshape(Mw.shape)
                Me = np.exp(le - le.max(axis=1, keepdims=True))
                Ee = e_step(te, Me / Me.sum(axis=1, keepdims=True))
                if np.isfinite(Ee[2]) and Ee[2] >= Q0:  # stabilized by one EM step
                    thn, Mn = m_step(te, Ee)
                    n_m += 1
                    En = e_step(thn, Mn)
                    if np.isfinite(En[2]) and En[2] >= Q0:
                        new = (thn, Mn, En)
                if new is None and alpha >= step_max:
                    step_max = max(1.0, step_max / 4)
                alpha = alpha if new is not None else 1.0
            if new is None:
                new = (th2, M2, e_step(th2, M2))
            if alpha >= step_max:
                step_max *= 4
            th, Mw, E = new
            if abs(E[2] - Q0) < tol * abs(Q0):
                break
    W = basis_weights(Mw, basis_of(th), groups, span)
    kl, dk, cc = np.exp(th[:3])
    if not (np.all(np.isfinite([kl, dk, cc])) and dk > 0):
        return None
    levels = kl + dk * sig_of(th)[0]
    weights = {t: W[j] for j, t in enumerate(times)}
    lj = nb_logpmf_vectorized(x, levels, cc, s) + np.stack([np.log(weights[t]) for t in np.asarray(vect_t)])
    resp = np.exp(lj - logsumexp(lj, axis=1, keepdims=True))
    return levels, float(cc), weights, resp, n_transit
