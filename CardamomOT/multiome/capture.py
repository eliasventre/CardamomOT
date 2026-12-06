"""
Capture q_n of the ATAC data of each cell (estimate_atac_capture.py): probability that a fragment of an open copy of a
region is sequenced, read on reference peaks open in every cell.

The fragments of a region open on its copies follow Binomial(copies, q_n) (background negligible), so the capture is
identifiable only on peaks of known accessibility: c = 1 by convention means "as open as the reference peaks".
Reference peaks: the most detected of the peaks whose openness y / (copies q) is homogeneous across the groups (sample,
time, cell type) (Pearson dispersion of the group sums under the binomial), as open as the most open of them, chosen
in turn with q.
Estimator: q_n = sum_ref y_nr / (copies |ref|), shrunk (beta-binomial empirical Bayes) toward the saturation curve
1 - exp(-kappa_s f_n) of the fragments f_n of the cell (relative to the median of its sample, kappa_s per sample).
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar

MIN_PEAKS_CAPTURE = 500         # peaks needed to estimate the capture (whole peak set, not the model regions)
FRAGMENTS_KEY = 'atac_fragments'  # obs: total unique fragments of each cell (e.g. cellranger-arc), else counts in peaks
Q_CLIP = (1e-4, 1.0 - 1e-4)
NU_MAX = 1e6


def capped(X, copies):
    """Fragment counts (CSR float) capped at copies (a copy gives at most one fragment)."""
    X = sp.csr_matrix(X, dtype=float, copy=True)
    np.minimum(X.data, float(copies), out=X.data)
    X.eliminate_zeros()
    return X


def group_indicator(groups):
    """(labels, sparse indicator (n_groups, N))."""
    labels, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    G = sp.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(labels), len(inv)))
    return labels, G


def dispersion(S, Q1, Q2):
    """
    Openness o (R,) and Pearson dispersion D (R,) of the group sums S (n_groups, R) of the fragments, given the sums
    Q1 = sum copies q and Q2 = sum copies q^2 of each group: expected o Q1, binomial variance o Q1 - o^2 Q2;
    D ~ 1 for a peak equally open in every group.
    """
    o = S.sum(axis=0) / max(Q1.sum(), 1e-12)
    E = o[None, :] * Q1[:, None]
    V = np.maximum(E - o[None, :] ** 2 * Q2[:, None], 1e-12)
    D = ((S - E) ** 2 / V).sum(axis=0) / max(len(Q1) - 1, 1)
    return o, D


def reference_peaks(X, groups, n_ref, copies, n_iter=3, n_cand=3, min_cells=20, min_open=0.5, min_ref=50):
    """
    Reference peaks (indices into the columns of X, capped counts of the cells with a group; groups None or '' =
    no group): among the n_cand x n_ref most detected peaks, those homogeneous across the groups of at least min_cells
    cells (dispersion below its chi-square 0.999 quantile, scaled by the median dispersion of the n_ref most
    homogeneous: excess noise of q), the n_ref most detected of them, without those less open than min_open x the
    90th percentile of their openness (peaks partially open everywhere); q re-read on them n_iter times. Returns
    (indices, dispersion of the candidates, candidate indices, groups used).
    """
    from scipy.stats import chi2
    R = X.shape[1]
    det = np.asarray(X.mean(axis=0)).ravel()
    cand = np.argsort(-det, kind='stable')[:min(R, int(n_cand * n_ref))]
    n_ref = min(int(n_ref), len(cand))
    Xc = X[:, cand]
    q = np.asarray(Xc.sum(axis=1)).ravel() / (copies * len(cand))
    grp = np.asarray(groups if groups is not None else np.full(X.shape[0], ''), dtype=object).astype(str)
    labels, G = group_indicator(grp)
    size = np.asarray(G.sum(axis=1)).ravel()
    big = (size >= min_cells) & (labels != '')
    G, n_g = G[big], int(big.sum())
    S = np.asarray((G @ Xc).todense()) if n_g >= 2 else None
    D = np.full(len(cand), np.nan)
    for _ in range(int(n_iter)):
        homog = np.arange(len(cand))  # positions in cand, most detected first
        if S is not None:  # contrast between groups
            _, D = dispersion(S, copies * (G @ q), copies * (G @ q ** 2))
            scale = max(1.0, float(np.median(np.sort(D)[:n_ref])))
            homog = np.flatnonzero(D <= scale * chi2.ppf(0.999, n_g - 1) / (n_g - 1))
            if len(homog) < min(min_ref, n_ref):
                homog = np.sort(np.argsort(D, kind='stable')[:min(min_ref, n_ref)])
        sel = homog[:n_ref]
        o = det[cand[sel]] / max(copies * float(q.mean()), 1e-12)  # openness y / (copies q)
        sel = sel[o >= min_open * np.quantile(o, 0.9)]
        q = np.asarray(Xc[:, sel].sum(axis=1)).ravel() / (copies * len(sel))
    return cand[np.sort(sel)], D, cand, labels[big]


def fit_saturation(Y, m, f):
    """kappa of the saturation curve mu = 1 - exp(-kappa f) maximising the binomial likelihood of the reference
    fragments Y (N,) out of m copies, f the fragments of the cells relative to their median."""
    def nll(lk):
        mu = np.clip(1.0 - np.exp(-np.exp(lk) * f), *Q_CLIP)
        return -float(np.sum(Y * np.log(mu) + (m - Y) * np.log1p(-mu)))
    q0 = float(np.clip(Y.sum() / (m * len(Y)), *Q_CLIP))
    lk0 = np.log(-np.log1p(-q0))
    return float(np.exp(minimize_scalar(nll, bounds=(lk0 - 5, lk0 + 5), method='bounded').x))


def shrink(Y, m, mu):
    """Posterior mean of q under the beta prior of mean mu (N,) and concentration nu (moments of the beta-binomial
    excess variance of Y around m mu): (Y + nu mu) / (m + nu). Returns (q, nu)."""
    ratio = float(np.mean((Y - m * mu) ** 2 / np.maximum(m * mu * (1.0 - mu), 1e-12)))
    rho = (ratio - 1.0) / max(m - 1.0, 1.0)
    nu = NU_MAX if rho <= 1.0 / (NU_MAX + 1.0) else 1.0 / rho - 1.0
    return np.clip((Y + nu * mu) / (m + nu), *Q_CLIP), float(nu)


def estimate_capture(X, groups, samples, fragments=None, n_ref=1000, copies=2, n_iter=3):
    """
    Capture of each cell of the ATAC counts X (cells x every peak): reference peaks chosen on the cells with a group
    (reference_peaks), raw estimate on them, shrinkage toward the saturation curve of the fragments of each sample.
    fragments: total fragments of each cell (FRAGMENTS_KEY), else the counts in peaks. Returns dict(q, q_raw, ref,
    dispersion (candidates), candidates, kappa {sample: kappa}, nu, groups).
    """
    Xc = capped(X, copies)
    grp = np.asarray(groups, dtype=object).astype(str) if groups is not None else np.full(Xc.shape[0], '')
    has = grp != ''
    has = has if has.any() else np.ones(len(grp), bool)  # no group: every cell, the most detected peaks
    ref_sel, D, cand, labels = reference_peaks(Xc[has], grp[has], n_ref, copies, n_iter=n_iter)
    m = float(copies * len(ref_sel))
    Y = np.asarray(Xc[:, ref_sel].sum(axis=1)).ravel()
    q_raw = np.clip(Y / m, *Q_CLIP)
    f = (np.asarray(fragments, dtype=float) if fragments is not None
         else np.asarray(sp.csr_matrix(X, dtype=float).sum(axis=1)).ravel())
    smp = np.asarray(samples, dtype=object).astype(str) if samples is not None else np.full(len(Y), '0')
    mu, kappa = np.zeros(len(Y)), {}
    for s in np.unique(smp):
        k = smp == s
        fr = f[k] / max(float(np.median(f[k])), 1e-12)
        kappa[str(s)] = fit_saturation(Y[k], m, fr)
        mu[k] = np.clip(1.0 - np.exp(-kappa[str(s)] * fr), *Q_CLIP)
    q, nu = shrink(Y, m, mu)
    return dict(q=q, q_raw=q_raw, mu=mu, ref=ref_sel, dispersion=D, candidates=cand, kappa=kappa, nu=nu,
                groups=labels, fragments=f)
