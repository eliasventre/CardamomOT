"""
Peaks of the model of each gene selected by select_genes (select_regions.py, multiome), read as such by the joint
mixture (atac_data): among the peaks linked to the gene (peak_gene_links of multiome.links), those whose accessibility
varies across the groups of cells sample | time | cell type (Pearson dispersion of their openness y / (copies q) under
the binomial, multiome.capture.dispersion, above its chi-square quantile `level`) are selected; the constant ones are
left out (a gene with closed chromatin transcribes at k_low: no gate offset from them). The weight w of a peak in the
gate is its link score brought to the scale of its method (multiome.links.link_weights). The mixture groups the
selected peaks of each gene into its chromatin modules (multiome.mixture, max_modules_per_gene). Every candidate peak
is written to cardamomOT/region_selection.csv with its scores and whether it is selected.
(gene_chromatin and chromatin_parameter_count, for a selection of the genes by their chromatin, are not called by the
pipeline: select_genes selects on the RNA only.)
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2

from .capture import capped, group_indicator, dispersion

SELECTION_FILE = 'region_selection.csv'


def region_scores(X, q, groups, copies=2, min_cells=20):
    """Openness (R,), dispersion across the groups of at least min_cells cells (R,), coverage (R,) of the regions of the
    fragments X (cells x regions) at the captures q (N,), the number of groups used and the group sums of the fragments
    (n_groups, R) (None with fewer than two groups)."""
    Xc = capped(X, copies)
    labels, G = group_indicator(groups)
    big = np.asarray(G.sum(axis=1)).ravel() >= min_cells
    G = G[big]
    cov = np.asarray((Xc > 0).mean(axis=0)).ravel()
    if G.shape[0] < 2:
        o = np.asarray(Xc.sum(axis=0)).ravel() / max(copies * float(np.sum(q)), 1e-12)
        return o, np.full(Xc.shape[1], np.nan), cov, int(G.shape[0]), None
    S = np.asarray((G @ Xc).todense())
    o, D = dispersion(S, copies * (G @ q), copies * (G @ q ** 2))
    return o, D, cov, int(G.shape[0]), S


def select_regions(X, peaks, q, groups, genes, links, copies=2, level=0.999, min_cells=20):
    """
    Peaks of the model of the genes genes among their peak_gene_links (X: fragments of the cells of the selection on
    the peaks peaks, q their captures, groups their labels sample | time | cell type; rule of the module docstring).
    Returns the table of the candidate peaks (gene, peak, w = link weight (link_weights: score over the largest of its
    method, largest over the methods; links of weight <= 0 left out), coverage, openness, dispersion, dynamic,
    n_binders = genes of the model binding it, rank: dynamic first, then the binders, the dispersion and w; selected =
    dynamic).
    """
    from .links import link_weights
    cols = ['gene', 'peak', 'w', 'coverage', 'openness', 'dispersion', 'dynamic', 'n_binders', 'rank', 'selected']
    up = {str(g).upper(): str(g) for g in genes}
    pg = link_weights(links['peak_gene_links'])  # scaled on every link of each method, then the genes of the model
    pg = pg[pg['gene'].isin(set(up)) & (pg['w'] > 0)]
    if not len(pg):
        return pd.DataFrame(columns=cols)
    col = {p: i for i, p in enumerate(peaks)}
    cand = sorted(dict.fromkeys(pg['peak']), key=col.get)
    o, D, cov, n_g, S = region_scores(sp.csr_matrix(X)[:, [col[p] for p in cand]], np.asarray(q, dtype=float),
                                      groups, copies, min_cells)
    thr = chi2.ppf(level, n_g - 1) / (n_g - 1) if n_g >= 2 else np.nan
    sc = pd.DataFrame({'peak': cand, 'coverage': cov, 'openness': o, 'dispersion': D,
                       'dynamic': (D > thr) if n_g >= 2 else np.ones(len(cand), bool)})
    tp = links['tf_peak_links']
    nb = tp[tp['tf'].isin(set(up))].groupby('peak')['tf'].nunique()
    out = pg.merge(sc, on='peak')
    out['n_binders'] = out['peak'].map(nb).fillna(0).astype(int)
    out = out.sort_values(['gene', 'dynamic', 'n_binders', 'dispersion', 'w'], ascending=[True, False, False, False,
                                                                                         False], kind='mergesort')
    out['rank'] = out.groupby('gene').cumcount()
    out = out.reset_index(drop=True)
    out['selected'] = out['dynamic'].astype(bool)
    out['gene'] = out['gene'].map(up)
    return out[cols]


def selected_peaks(tab):
    """Selected peaks of a table of select_regions (region_selection.csv), in order (none without the table)."""
    if tab is None or not len(tab) or 'selected' not in tab:
        return []
    return list(dict.fromkeys(tab.loc[tab['selected'].astype(bool), 'peak'].astype(str)))


def cell_groups(obs):
    """Groups (N,) sample | time | cell type of the cells of obs (DataFrame; depth_groups) and the cell-type key used
    (None without)."""
    import anndata as ad
    from ..config import resolve_cell_type_obs
    from ..inference.depth import depth_groups
    times = obs['time'].to_numpy(dtype=float) if 'time' in obs else np.zeros(len(obs))
    samples = obs['dataset_id'].astype(str).to_numpy(dtype=object) if 'dataset_id' in obs else None
    ct_key = resolve_cell_type_obs(ad.AnnData(obs=obs), 'selection')
    cts = None if ct_key is None else obs[ct_key].astype(str).to_numpy(dtype=object)
    return depth_groups(times, samples, cts), ct_key


def gene_chromatin(project, genes, obs, model, links, level=0.999, verb=True):
    """
    Chromatin dynamics of the genes (names as in the data) on the cells obs (index: cell names; time, dataset_id, cell
    types) of Data/atac.h5ad: their regions of peak_gene_links scored across the groups sample | time | cell type
    (region_scores), dynamic when the dispersion exceeds its chi-square quantile level. Returns (Series over the genes
    with a dynamic region: max over them of dispersion / quantile x percentile rank of the link score within its method,
    so that weak links rank last: the dynamics of a region cannot tell a primed gene from a wrong link; table of the
    peaks: gene, peak, w (link score), coverage, openness, dispersion, ratio, dynamic, link_rank), (None, None)
    without links or groups.
    """
    import anndata as ad
    from .atac import CAPTURE_KEY
    up = {str(g).upper(): str(g) for g in genes}
    pg = links['peak_gene_links'].copy()
    pg['link_rank'] = pg.groupby(pg['method'].fillna('unknown').astype(str))['score'].rank(pct=True, method='max')
    pg['w'] = pg['score'].astype(float)
    pg = pg[pg['gene'].isin(set(up))]
    if not len(pg):
        return None, None
    atac = ad.read_h5ad(os.path.join(project, 'Data', 'atac.h5ad'), backed='r')
    names = [n for n in obs.index.astype(str) if n in set(atac.obs_names)]
    peaks = list(dict.fromkeys(pg['peak']))
    A = atac[names, peaks].to_memory()
    if CAPTURE_KEY not in A.obs:
        raise KeyError(f"multiome: obs['{CAPTURE_KEY}'] missing in Data/atac.h5ad (run estimate_atac_capture)")
    groups, ct_key = cell_groups(obs.loc[names])
    o, D, cov, n_g, S = region_scores(A.X, A.obs[CAPTURE_KEY].to_numpy(float), groups, int(model.atac_copies))
    if n_g < 2:
        if verb:
            print("[regions] Fewer than two groups of cells: no chromatin dynamics for the selection")
        return None, None
    thr = chi2.ppf(level, n_g - 1) / (n_g - 1)
    reg = pd.DataFrame({'peak': peaks, 'coverage': cov, 'openness': o, 'dispersion': D, 'ratio': D / thr,
                        'dynamic': D > thr})
    tab = pg.groupby(['peak', 'gene'], as_index=False)[['link_rank', 'w']].max().merge(reg, on='peak')
    tab['gene'] = tab['gene'].map(up)
    dyn = tab[tab['dynamic']]
    score = (dyn['ratio'] * dyn['link_rank']).groupby(dyn['gene']).max().sort_values(ascending=False)
    if verb:
        print(f"[regions] Chromatin of the selection universe: {len(peaks)} linked regions of {tab['gene'].nunique()} "
              f"genes, {int(reg['dynamic'].sum())} dynamic across {n_g} groups (sample, time"
              f"{', ' + ct_key if ct_key else ''}); {len(score)} genes with a dynamic region")
    return score, tab


def chromatin_parameter_count(regions, links, lit=None, depth=3, n_stimuli=1, max_modules=1):
    """Callable (selected genes) -> free parameters of their chromatin network at most (upper bound of the modules
    the mixture may form): per gene with dynamic peaks (regions table of gene_chromatin), min(max_modules, its number
    of dynamic peaks) modules, each with the regulators allowed on any of its peaks among the selection
    (multiome.links.chrom_prior, weight > 0) and the stimuli."""
    from .links import chrom_prior
    per_gene = {str(g): list(t['peak']) for g, t in regions[regions['dynamic']].groupby('gene')}

    def count(sel):
        tot, cols = 0, []
        for g in sel:
            pk = per_gene.get(str(g), [])
            if pk:
                cols.append((min(int(max_modules), len(pk)), pk))
        if not cols:
            return 0
        peaks = list(dict.fromkeys(p for _, pk in cols for p in pk))
        col = {p: j for j, p in enumerate(peaks)}
        A = np.abs(chrom_prior(list(sel), peaks, links, lit, depth).to_numpy()) > 0
        for m, pk in cols:
            tot += m * (int(A[:, [col[p] for p in pk]].any(axis=1).sum()) + n_stimuli)
        return int(tot)
    return count


def write_region_selection(project, genes, obs, model, links, verb=True):
    """Peaks of the model of the genes on the cells obs (index: cell names; time, dataset_id, cell types) of
    Data/atac.h5ad (select_regions), written to cardamomOT/region_selection.csv; None (and an earlier file removed)
    without links."""
    import anndata as ad
    from .atac import CAPTURE_KEY
    path = os.path.join(project, 'cardamomOT', SELECTION_FILE)
    if not len(links['peak_gene_links']):
        if os.path.exists(path):
            os.remove(path)
        return None
    atac = ad.read_h5ad(os.path.join(project, 'Data', 'atac.h5ad'), backed='r')
    names = [n for n in obs.index.astype(str) if n in set(atac.obs_names)]
    pg = links['peak_gene_links']
    linked = set(pg.loc[pg['gene'].isin({str(g).upper() for g in genes}), 'peak'])  # peaks of the genes of the model
    peaks = [p for p in atac.var_names if p in linked]
    A = atac[names, peaks].to_memory()
    if CAPTURE_KEY not in A.obs:
        raise KeyError(f"multiome: obs['{CAPTURE_KEY}'] missing in Data/atac.h5ad (run estimate_atac_capture)")
    groups, ct_key = cell_groups(obs.loc[names])
    tab = select_regions(A.X, peaks, A.obs[CAPTURE_KEY].to_numpy(float), groups, genes, links,
                         copies=int(model.atac_copies))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tab.to_csv(path, index=False)
    if verb:
        sel = tab[tab['selected'].astype(bool)]
        per = sel.groupby('gene').size()
        print(f"[regions] {len(tab)} peaks linked to {tab['gene'].nunique()} genes of the model: {len(sel)} dynamic "
              f"across the groups (sample, time{', ' + ct_key if ct_key else ''}) selected on {len(per)} genes "
              f"({per.min() if len(per) else 0}-{per.max() if len(per) else 0} per gene, {sel['peak'].nunique()} "
              f"distinct peaks), the constant ones left out; saved {path}")
    return tab


def selected_links(project):
    """Links (peak, gene, w, dynamic, n_binders, selected) of write_region_selection
    (cardamomOT/region_selection.csv), read by atac_data; None without it."""
    path = os.path.join(project, 'cardamomOT', SELECTION_FILE)
    if not os.path.exists(path):
        return None
    tab = pd.read_csv(path)
    cols = [c for c in ('peak', 'gene', 'w', 'dynamic', 'n_binders', 'selected') if c in tab]
    return tab[cols].reset_index(drop=True)
