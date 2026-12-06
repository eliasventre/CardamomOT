"""
ATAC data of the multiome mixture (article/multiomics.tex): fragments of the regions linked to the genes, capture of
each cell, and the likelihood of the fragments of a region at an accessibility level.

Data/atac.h5ad: X = fragment counts (cells x every peak; one count per fragment overlapping the peak, checked by
check_fragment_counts), var = peaks, obs['atac_capture'] = capture q_n of each cell (estimate_atac_capture),
uns['peak_gene_links'] = table (peak, gene, score, method) when given there (else from the workbook, multiome.links).
Its cells are matched to the RNA cells by obs_names. split_h5mu writes Data/data.h5ad and Data/atac.h5ad from a .h5mu
file (mod 'rna' and 'atac').
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammaln

ATAC_FILE = 'atac.h5ad'
CAPTURE_KEY = 'atac_capture'
EPS_PRIOR_KEY = 'atac_eps_prior'  # var: prior mean of the background eps of each region (optional)
LINKS_KEY = 'peak_gene_links'


def binom_logpmf(y, A, p):
    """log Binomial(y; A, p), broadcast, p kept within (1e-12, 1 - 1e-12)."""
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return gammaln(A + 1.0) - gammaln(y + 1.0) - gammaln(A - y + 1.0) + y * np.log(p) + (A - y) * np.log1p(-p)


def binom_dlogp(y, A, p):
    """Derivative of binom_logpmf in p."""
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return y / p - (A - y) / (1.0 - p)


MODULE_SEP = ';'  # peaks of a module joined (tables of the selection)
DYNAMIC_LEVEL = 0.999  # quantile of the chi-square of the dispersion above which a peak is dynamic
COUNTS_KEY = 'atac_counts'  # uns: unit of the counts after check_fragment_counts ('fragments', 'halved', 'binary')
# Share of even values among the non-zero counts above which they are counts of fragment ends: with one count per
# fragment of each of two copies, the share of 2 is q / (2 - q), below 1/2 for any capture q < 2/3
ENDS_EVEN_SHARE = 0.5


def fragment_counts_kind(X):
    """
    Unit of the ATAC counts X (cells x peaks) from its non-zero values: 'fragments' (one count per fragment overlapping
    the peak, the expected input), 'doubled' (every count even: two ends per fragment, e.g. Tn5 insertions of fragments
    inside the peaks; halved exactly), 'ends' (most counts even: counts of fragment ends, a fragment inside a peak
    counted twice, one crossing its border once; cannot be halved), 'binary' (0 / 1 only), 'not_counts' (negative or
    non-integer values: normalised data). Returns (kind, share of even values among the non-zero ones).
    """
    v = np.asarray(X.data if sp.issparse(X) else X, dtype=float).ravel()
    v = v[v != 0]
    if not v.size:
        return 'fragments', 0.0
    if np.any(v < 0) or np.any(v != np.rint(v)):
        return 'not_counts', float('nan')
    even = float(np.mean(v % 2 == 0))
    if even == 1.0:
        return 'doubled', even
    if even > ENDS_EVEN_SHARE:
        return 'ends', even
    return ('binary' if v.max() <= 1 else 'fragments'), even


def check_fragment_counts(X, tag='[multiome]'):
    """
    The ATAC counts X (cells x peaks) as fragment counts (fragment_counts_kind): halved when every count is even
    (fragment ends), with a message; ValueError for counts of fragment ends that cannot be halved exactly and for
    non-count values; a warning for binary counts. Returns (X, kind): kind 'fragments', 'halved' or 'binary'.
    """
    kind, even = fragment_counts_kind(X)
    if kind == 'not_counts':
        raise ValueError("the ATAC data must be raw fragment counts per cell and peak (non-negative integers), not "
                         "normalised values")
    if kind == 'ends':
        raise ValueError(f"the ATAC counts look like counts of fragment ends (Tn5 insertions, 'cut sites'): {even:.0%} "
                         f"of the non-zero counts are even (below {ENDS_EVEN_SHARE:.0%} with one count per fragment), "
                         f"so that a fragment inside a peak is counted twice and one crossing its border once. Recount "
                         f"the fragments of each cell per peak from the fragment file (one count per fragment "
                         f"overlapping the peak)")
    if kind == 'doubled':
        print(f"{tag} Warning: every non-zero ATAC count is even: counts of fragment ends (two per fragment); halved to "
              f"fragment counts")
        X = X.copy()
        if sp.issparse(X):
            X.data = (np.rint(np.asarray(X.data, dtype=float)) // 2).astype(X.data.dtype)
            X.eliminate_zeros()
        else:
            X = (np.rint(np.asarray(X, dtype=float)) // 2).astype(np.asarray(X).dtype)
        return X, 'halved'
    if kind == 'binary':
        print(f"{tag} Warning: the ATAC counts are 0 / 1: the two fragments of an open peak (one per copy) are never "
              f"seen; give the raw fragment counts if possible (otherwise set atac_copies = 1)")
    return X, kind


def capped_dense(X, cols, copies):
    """Fragments (N, len(cols)) int of the columns cols of the counts X (cells x peaks), each capped at copies."""
    X = sp.csc_matrix(X)[:, list(cols)]
    return np.minimum(np.rint(np.asarray(X.todense())).astype(int), int(copies))


@dataclass
class AtacData:
    """ATAC data on the RNA cells: fragments Y (N, P) of the peaks selected for the genes (each at most copies),
    capture q (N,), names of the peaks (P,), per gene column g of the model (stimuli first) its peaks {g: (peak
    indices, link weights w normalised over them)}, copies per peak, the prior mean of the background eps of each
    peak (P,). The joint mixture groups the peaks of each gene into its chromatin modules (multiome.mixture)."""
    Y: np.ndarray
    q: np.ndarray
    peaks: list
    regions: dict
    copies: int = 2
    eps_prior: np.ndarray = None

    def gene(self, g):
        """(fragments (N, P_g), link weights (P_g,), peak indices) of gene column g."""
        idx, w = self.regions[g]
        return self.Y[:, idx], w, idx

    def genes_of_peaks(self):
        """Number of genes (P,) linked to each peak."""
        n = np.zeros(len(self.peaks), dtype=int)
        for idx, _ in self.regions.values():
            n[np.asarray(idx, dtype=int)] += 1
        return n


def _links_table(uns):
    """Peak-gene links (peak, gene, w) of an uns, w = 1 if absent."""
    if LINKS_KEY not in uns:
        raise KeyError(f"multiome: no peak-gene link (uns['{LINKS_KEY}'] of {ATAC_FILE}, workbook sheet "
                       f"peak_gene_links or link_files): no gene has chromatin; give them or set multiome = False")
    links = uns[LINKS_KEY]
    links = links.copy() if isinstance(links, pd.DataFrame) else pd.DataFrame(dict(links))
    if 'w' not in links:
        links['w'] = links['score'] if 'score' in links else 1.0
    return links.assign(peak=links['peak'].astype(str), gene=links['gene'].astype(str), w=links['w'].astype(float))


def load_atac(project, rna, n_stimuli=1, copies=2, eps_prior=0.01, verb=True):
    """
    AtacData of Data/atac.h5ad on the cells and genes of the RNA data rna (AnnData) (atac_data, groups sample | time |
    cell type of its obs), the capture obs['atac_capture'] of the ATAC data, else of the RNA data.
    """
    import anndata as ad
    path = os.path.join(project, 'Data', ATAC_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"multiome: {path} not found (fragments, peak_gene_links, atac_capture)")
    atac = ad.read_h5ad(path)
    missing = rna.obs_names.difference(atac.obs_names)
    if len(missing):
        raise ValueError(f"multiome: {len(missing)} RNA cells without ATAC data in {path} (e.g. {missing[0]})")
    kind, even = fragment_counts_kind(atac.X)
    if kind in ('doubled', 'ends', 'not_counts'):
        raise ValueError(f"multiome: the counts of {path} are not fragment counts ({kind}, {even:.0%} of even non-zero "
                         f"counts): run estimate_atac_capture, which checks them (and halves counts of fragment ends "
                         f"that are all even)")
    atac = atac[rna.obs_names].copy()
    # Peaks of the genes selected by select_regions (multiome.regions), else the region-gene links of every source
    # (uns, workbook, link_files; multiome.links), the weight w the score brought to the scale of its method
    from .links import collect_links, link_weights
    from .regions import selected_links, cell_groups
    sel = selected_links(project)
    if sel is not None:
        atac.uns[LINKS_KEY] = sel
    else:
        pg = collect_links(project, peaks=list(atac.var_names), verb=verb)['peak_gene_links']
        if len(pg):
            atac.uns[LINKS_KEY] = link_weights(pg)
        else:
            atac.uns.pop(LINKS_KEY, None)  # no link from any source: error in atac_data
    obs = atac.obs if CAPTURE_KEY in atac.obs else rna.obs
    if CAPTURE_KEY not in obs:
        raise KeyError(f"multiome: obs['{CAPTURE_KEY}'] (capture of each cell, in (0, 1)) missing")
    return atac_data(atac, list(rna.var_names), n_stimuli, copies, eps_prior, q=obs[CAPTURE_KEY].to_numpy(float),
                     groups=cell_groups(rna.obs)[0], verb=verb)


def atac_data(atac, gene_names, n_stimuli=1, copies=2, eps_prior=0.01, q=None, groups=None, min_cells=20, verb=True):
    """
    AtacData of the ATAC data atac (AnnData, its rows the cells of the RNA data) for the genes gene_names (columns of the
    RNA data after the n_stimuli stimuli): the peaks linked to them (uns['peak_gene_links'], w > 0) selected by
    select_genes (links['selected'] of the selection, multiome.regions), else the dynamic ones (links['dynamic'] when
    given, else Pearson dispersion across the groups (N,) of at least min_cells cells above its DYNAMIC_LEVEL quantile;
    all without groups); constant peaks are left out (no gate offset: a closed gene transcribes at k_low). Capture q
    (N,) (None: obs['atac_capture']), prior mean of eps var['atac_eps_prior'] where given (e.g. from the fragments
    outside peaks), else eps_prior; per gene, w normalised over its peaks. A peak linked to several genes is one column
    shared by them.
    """
    from scipy.stats import chi2
    from .capture import capped, group_indicator, dispersion
    if q is None:
        if CAPTURE_KEY not in atac.obs:
            raise KeyError(f"multiome: obs['{CAPTURE_KEY}'] (capture of each cell, in (0, 1)) missing")
        q = atac.obs[CAPTURE_KEY].to_numpy(float)
    q = np.asarray(q, dtype=float)
    if not np.all((q > 0) & (q < 1)):
        raise ValueError(f"multiome: obs['{CAPTURE_KEY}'] must lie in (0, 1)")
    gene_names = [str(g) for g in gene_names]
    links = _links_table(atac.uns)
    links['gene'] = links['gene'].str.upper().map({g.upper(): g for g in gene_names})  # names compared in upper case
    links = links[links['gene'].notna() & links['peak'].isin(atac.var_names) & (links['w'] > 0)].reset_index(drop=True)
    links = links.drop_duplicates(['gene', 'peak']).reset_index(drop=True)
    n_links, n_linked = len(links), links['gene'].nunique()
    if 'selected' in links:
        keep = links['selected'].astype(bool).to_numpy()
    elif 'dynamic' in links:
        keep = links['dynamic'].astype(bool).to_numpy()
    elif groups is not None and n_links:
        cand = list(dict.fromkeys(links['peak']))
        Xc = capped(atac[:, cand].X, copies)
        _, Gm = group_indicator(groups)
        Gm = Gm[np.asarray(Gm.sum(axis=1)).ravel() >= min_cells]
        if Gm.shape[0] >= 2:
            S = np.asarray((Gm @ Xc).todense())
            _, D = dispersion(S, copies * (Gm @ q), copies * (Gm @ q ** 2))
            dyn = dict(zip(cand, D > chi2.ppf(DYNAMIC_LEVEL, Gm.shape[0] - 1) / (Gm.shape[0] - 1)))
            keep = links['peak'].map(dyn).to_numpy(dtype=bool)
        else:
            keep = np.ones(n_links, bool)
    else:
        keep = np.ones(n_links, bool)
    links = links[keep].reset_index(drop=True)
    peaks = list(dict.fromkeys(links['peak']))
    col = {p: i for i, p in enumerate(peaks)}
    Y = capped_dense(atac[:, peaks].X, range(len(peaks)), copies) if peaks else np.zeros((len(q), 0), dtype=int)
    prior = np.full(len(peaks), float(eps_prior))
    if EPS_PRIOR_KEY in atac.var and peaks:
        given = atac.var.loc[peaks, EPS_PRIOR_KEY].to_numpy(float)
        prior = np.where(np.isfinite(given), given, prior)
    regions = {}
    for gi, gene in enumerate(gene_names):
        rows = links[links['gene'] == gene]
        if not len(rows):
            continue
        w = rows['w'].to_numpy(float)
        regions[n_stimuli + gi] = (np.array([col[p] for p in rows['peak']], dtype=int), w / w.sum())
    out = AtacData(Y, q, peaks, regions, int(copies), prior)
    if verb:
        n_sh = int(np.sum(out.genes_of_peaks() > 1))
        sizes = [len(v[0]) for v in regions.values()]
        print(f"[multiome] {n_links} peaks linked to {n_linked} of {len(gene_names)} "
              f"genes, {len(links)} selected" + (" by select_regions" if 'selected' in _links_table(atac.uns) else '')
              + f": {len(peaks)} peaks on {len(regions)} genes ({n_sh} shared by several genes), peaks per gene "
              f"{min(sizes, default=0)}-{max(sizes, default=0)}, cells with a fragment per peak "
              f"{np.round(np.median((Y > 0).mean(axis=0)), 2) if peaks else 0} (median)")
    return out


def attach_atac(model, rna, project, verb=True):
    """model.atac from Data/atac.h5ad on the cells and genes of rna (a single sample for now)."""
    if 'dataset_id' in rna.obs and rna.obs['dataset_id'].nunique() > 1:
        raise NotImplementedError("multiome: the joint mixture handles a single sample for now")
    model.atac = load_atac(project, rna, model.n_stimuli, copies=model.atac_copies, eps_prior=model.atac_eps_prior,
                           verb=verb)
    return model.atac


def read_h5mu(path, verb=True):
    """(rna, atac) AnnData of a .h5mu file: mod 'rna' with the global obs columns, mod 'atac' with the obs columns
    atac_* and the link tables of its uns (peak_gene_links, tf_peak_links, tf_gene_links, multiome.links) when given.
    Without peak_gene_links, an error message and the ATAC data without them (they can come from the workbook)."""
    import mudata as md
    mdata = md.read_h5mu(path)
    rna, atac = mdata.mod['rna'].copy(), mdata.mod['atac'].copy()
    for col in [c for c in mdata.obs.columns if ':' not in c]:
        target = atac if col.startswith('atac_') else rna
        target.obs[col] = mdata.obs.loc[target.obs_names, col].values
    for key in (LINKS_KEY, 'tf_peak_links', 'tf_gene_links'):  # link tables (multiome.links)
        t = mdata.uns.get(key, atac.uns.get(key))
        if t is not None:
            atac.uns[key] = t if isinstance(t, pd.DataFrame) else pd.DataFrame(dict(t))
    if LINKS_KEY not in atac.uns and verb:
        print(f"[multiome] Error: no uns['{LINKS_KEY}'] in {path}: the ATAC data are written without peak-gene links; "
              f"give them in the workbook (sheet {LINKS_KEY} or link_files), else no gene has chromatin")
    return rna, atac


def split_h5mu(path, data_dir, verb=True):
    """Data/data.h5ad and Data/atac.h5ad (read_h5mu) from a .h5mu file, the ATAC counts checked as fragment counts
    (check_fragment_counts: halved when they are all doubled, ValueError when they are counts of fragment ends)."""
    rna, atac = read_h5mu(path, verb=verb)
    atac.X, atac.uns[COUNTS_KEY] = check_fragment_counts(atac.X)
    os.makedirs(data_dir, exist_ok=True)
    rna.write_h5ad(os.path.join(data_dir, 'data.h5ad'))
    atac.write_h5ad(os.path.join(data_dir, ATAC_FILE))
    if verb:
        print(f"[multiome] {path} -> {data_dir}/data.h5ad {rna.shape}, {ATAC_FILE} {atac.shape}")
    return rna, atac
