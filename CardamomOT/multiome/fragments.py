"""
Fragments of the chromatin modules in the check steps (multiome): drawn from the levels of the modules of each stage
and written as ATAC AnnData next to the RNA ones (adata_atac_<stage>_<tag>.h5ad: cells x modules of the model).

Observation model of the joint mixture (multiome.modules): member peak p of module r, y_p ~ Binomial(copies,
l_r a_p q + (1 - l_r a_p) eps_p), the copies split evenly between the alleles when the chromatin carries one level per
allele (diploid simulations). Data and draws are both read per module and per gene as the readout of the module, the
weighted mean of the fragments of its members (weights omega_p of modules.Members.weights at the reference capture),
so that the observed fragments and those of the model are compared after the same selection and grouping.
Capture factor of a cell = q / q_ref, q_ref the reference capture (uns['atac_capture']['reference'] of Data/atac.h5ad,
else the median of obs['atac_capture'] over its cells), as the depth factor of the RNA (median 1).
capture_depth_for_representation: True = model draws at q_ref (factor 1), data divided by their factor in the
representations; False = model draws at the q of the cell they mimic, data raw. obs['capture_factor'] of each file is
the factor of its draws (that of the cells for the data); the inference always uses the q of each cell.
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit

from .atac import ATAC_FILE, CAPTURE_KEY, capped_dense

FACTOR_KEY = 'capture_factor'
# Uniform streams of the fragments (common random numbers: a perturbation keeps the draws of the regions it misses)
STREAM_SIM, STREAM_BETA, STREAM_THETA, STREAM_THETA_C, STREAM_MIXTURE, STREAM_TEST = 30, 31, 32, 33, 34, 35


def region_levels(joint_states, levels, n_regions, real):
    """Accessibility level (n, R) of each region for the real cells real (n,): chromatin state of the joint basin of
    the first gene of the region, its level in levels (R, K) when finite, else state / (number of states - 1); NaN
    for the rows without real cell (-1) and the regions of no gene."""
    real = np.asarray(real, dtype=int)
    out = np.full((len(real), n_regions), np.nan)
    lv = None if levels is None else np.asarray(levels, dtype=float)
    ok = np.flatnonzero(real >= 0)
    done = set()
    for J in joint_states.values():
        combos = np.asarray(J['combos'], dtype=int)
        st = combos[np.asarray(J['basin_c'], dtype=int)[real[ok]]]
        for k, r in enumerate(np.asarray(J['regions'], dtype=int)):
            if r in done:
                continue
            done.add(r)
            K = combos[:, k].max() + 1
            val = lv[r, st[:, k]] if lv is not None and np.all(np.isfinite(lv[r, :K])) \
                else st[:, k] / max(K - 1, 1)
            out[ok, r] = val
    return out


def fill_levels(levels, times):
    """Levels (n, R) with the NaN rows (states without real cell) replaced by the mean level of the region at their
    time (over all the rows if none at that time)."""
    out = np.array(levels, dtype=float)
    times = np.asarray(times, dtype=float)

    def mean(x):
        ok = np.isfinite(x)
        return np.where(ok.any(axis=0), np.where(ok, x, 0.0).sum(axis=0) / np.maximum(ok.sum(axis=0), 1), np.nan)

    glob = np.nan_to_num(mean(out))
    for t in np.unique(times):
        rows = times == t
        m = mean(out[rows])
        m = np.where(np.isfinite(m), m, glob)
        out[rows] = np.where(np.isfinite(out[rows]), out[rows], m[None, :])
    return out


class Fragments:
    """
    Chromatin modules of the model (cardamomOT/chromatin_mixture.npz: names, genes, member peaks with their loadings
    and backgrounds, gate weights and offsets) with the fragments of their member peaks and the captures in
    Data/atac.h5ad, the readout weights omega of the members at the reference capture, and the capture rule of the
    draws (capture_depth_for_representation rep).
    """

    def __init__(self, p, gene_names, rep=True, copies=2):
        from .mixture import load_chromatin_regions, gate_matrix, region_genes
        from .modules import members_of
        import anndata as ad
        reg = load_chromatin_regions(os.path.join(p, 'cardamomOT'))
        if reg is None:
            raise FileNotFoundError("cardamomOT/chromatin_mixture.npz missing: run infer_mixture with multiome")
        self.modules = [str(x) for x in reg['modules']]
        self.mem = members_of(reg)
        self.member_peak = [str(x) for x in reg['member_peak']]
        self.W, self.g0 = gate_matrix(reg, len(gene_names), 0)  # (genes, R) weights of the modules, gate offsets
        self.levels = reg['levels']
        self.genes = ['+'.join(str(gene_names[g]) for g in gs) for gs in region_genes(reg)]  # genes of each module
        self.genes_with_regions = np.flatnonzero(self.W.sum(axis=1) > 0)  # gene indices after the stimuli
        self.copies_peak, self.rep = int(reg['copies']), bool(rep)
        atac = ad.read_h5ad(os.path.join(p, 'Data', ATAC_FILE), backed='r')
        peaks = list(dict.fromkeys(self.member_peak))
        missing = [x for x in peaks if x not in atac.var_names]
        if missing:
            raise ValueError(f"multiome: {len(missing)} peaks of the model missing from Data/{ATAC_FILE} "
                             f"(e.g. {missing[0]}): rerun infer_mixture")
        self.atac = atac[:, peaks].to_memory()
        atac.file.close()
        col = {x: i for i, x in enumerate(peaks)}
        self._cols = np.array([col[x] for x in self.member_peak], dtype=int)
        self.q_ref = self._reference_capture()
        self.omega = self.mem.weights(self.q_ref)

    @property
    def n_regions(self):
        return len(self.modules)

    @property
    def n_members(self):
        return len(self.member_peak)

    def _reference_capture(self):
        uns = self.atac.uns.get(CAPTURE_KEY, {})
        if isinstance(uns, dict) and 'reference' in uns:
            return float(uns['reference'])
        if CAPTURE_KEY not in self.atac.obs:
            raise KeyError(f"multiome: obs['{CAPTURE_KEY}'] missing in Data/{ATAC_FILE}")
        return float(np.median(self.atac.obs[CAPTURE_KEY].to_numpy(float)))

    def cells(self, obs_names, rna_obs=None):
        """Member fragments (n, P_m) (each peak at most copies) and captures (n,) of the cells obs_names (capture of
        the RNA obs rna_obs if Data/atac.h5ad has none)."""
        names = pd.Index([str(x) for x in obs_names])
        missing = names.difference(self.atac.obs_names)
        if len(missing):
            raise ValueError(f"multiome: {len(missing)} cells without ATAC data in Data/{ATAC_FILE} (e.g. {missing[0]})")
        A = self.atac[names]
        Ym = capped_dense(A.X, self._cols, self.copies_peak).astype(np.int32)
        if CAPTURE_KEY in A.obs:
            q = A.obs[CAPTURE_KEY]
        elif rna_obs is not None and CAPTURE_KEY in rna_obs:
            q = rna_obs.loc[names, CAPTURE_KEY]
        else:
            raise KeyError(f"multiome: obs['{CAPTURE_KEY}'] missing")
        return Ym, np.asarray(q, dtype=float)

    def readout(self, Ym):
        """Readout (n, R) of the member fragments Ym (n, P_m): weighted mean of the fragments of each module."""
        return self.mem.readout(Ym, self.omega)

    def capture(self, q_mimic):
        """(captures of the draws (n,), capture factors stored (n,)) for cells mimicking captures q_mimic (n,)."""
        q_mimic = np.asarray(q_mimic, dtype=float)
        if self.rep:
            return np.full(len(q_mimic), self.q_ref), np.ones(len(q_mimic))
        return q_mimic, q_mimic / self.q_ref

    def draw(self, levels, q_mimic, seed, *keys):
        """(member fragments (n, P_m), capture factors (n,)) of the module levels (n, R) or (n, A, R), uniforms of
        the stream keys."""
        from ..inference.seeding import common_uniforms
        q, f = self.capture(q_mimic)
        u = common_uniforms(seed, (len(q), self.copies_peak, self.n_members), *keys)
        return self.mem.draw(levels, q, u), f

    def gates(self, levels, n_genes):
        """Gate (n, n_genes) of each gene, g0 + sum of w_r c_r over its modules (1 for the genes without module), from
        the levels (n, R) or (n, A, R) (mean of the alleles)."""
        lv = np.asarray(levels, dtype=float)
        lv = lv.mean(axis=1) if lv.ndim == 3 else lv
        out = np.ones((len(lv), n_genes))
        for g in self.genes_with_regions:
            out[:, g] = self.g0[g] + lv @ self.W[g]
        return out

    def adata(self, Ym, obs, factor):
        """ATAC AnnData of a stage: readouts of the member fragments Ym (n, P_m) on the modules (var: gene, number of
        peaks), obs (DataFrame or dict of columns) with obs['capture_factor'] = factor; uns: copies and reference
        capture."""
        import anndata as ad
        obs = pd.DataFrame(obs).reset_index(drop=True)
        obs.index = obs.index.astype(str)
        obs[FACTOR_KEY] = np.asarray(factor, dtype=float)
        n_p = np.bincount(self.mem.region, minlength=self.n_regions)
        var = pd.DataFrame({'gene': self.genes, 'n_peaks': n_p}, index=pd.Index(self.modules, name='module'))
        A = ad.AnnData(X=sp.csr_matrix(self.readout(Ym).astype(np.float32)), obs=obs, var=var)
        A.uns['atac_copies'] = self.copies_peak
        A.uns['capture_reference'] = self.q_ref
        return A


def network_open(cdir, prot, simul=False):
    """Stationary open probability (n, R) of the regions under the chromatin network (chromatin_network.npz, or with
    simul that of the refinement) at the protein states prot (n, G_tot): sigma_c(Z_c(P)); NaN for the regions not
    fitted. None without the file."""
    from ..inference.sigma import chrom_features
    path = os.path.join(cdir, 'chromatin_network_simul.npz' if simul else 'chromatin_network.npz')
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        net = {k: z[k] for k in z.files}
    spec_c = net.get('spec_c')
    spec_c = None if spec_c is None or spec_c.ndim < 2 else spec_c
    fitted = np.asarray(net['fitted'], dtype=bool)
    P = np.asarray(prot, dtype=float)
    out = np.full((len(P), len(fitted)), np.nan)
    for r in np.flatnonzero(fitted):
        out[:, r] = expit(net['basal_c'][r] + chrom_features(P, r, spec_c) @ net['inter_c'][:, r])
    return out


def gated_kon(kon, gates, genes, a, sample_idx=None):
    """kon (n, G_tot) with the genes genes (indices after the stimuli) gated as the burst frequency of the model,
    k_low + gate (kon - k_low), k_low the lowest normalised mode of the mixture a ((M + 1, G_tot) or per sample
    (S, M + 1, G_tot)); gates (n, G) of the genes."""
    a = np.asarray(a, dtype=float)
    ns = kon.shape[1] - gates.shape[1]
    cols = ns + np.asarray(genes, dtype=int)
    if a.ndim == 2:
        kl = (a[0] / np.maximum(a[:-1].max(axis=0), 1e-12))[None]
    else:
        idx = np.zeros(len(kon), dtype=int) if sample_idx is None else np.minimum(np.asarray(sample_idx, int), len(a) - 1)
        kl = a[idx, 0] / np.maximum(a[idx, :-1].max(axis=1), 1e-12)
    out = np.array(kon, dtype=float)
    out[:, cols] = kl[:, cols] + gates[:, cols - ns] * (out[:, cols] - kl[:, cols])
    return out


def fragment_posteriors(ll_mod, levels, post_ref, times_ref, times):
    """Posteriors (n, R, K) of the levels of each module of cells seen only through their member fragments, ll_mod (n,
    R, K) their log-likelihoods at each level (modules.Members.loglik): prior = mean posterior post_ref (N_ref, R, K)
    of the reference cells (times times_ref) at the nearest time; levels (R, K) NaN-padded (probability 0)."""
    lv = np.asarray(levels, dtype=float)
    times_ref, times = np.asarray(times_ref, dtype=float), np.asarray(times, dtype=float)
    tu = np.unique(times_ref)
    prior = np.stack([np.asarray(post_ref, dtype=float)[times_ref == t].mean(axis=0) for t in tu])  # (T, R, K)
    pr = prior[np.abs(times[:, None] - tu[None, :]).argmin(axis=1)]
    ll = np.asarray(ll_mod, dtype=float) + np.log(np.maximum(pr, 1e-300))
    ll = np.where(np.isfinite(lv)[None], ll, -np.inf)
    P = np.exp(ll - ll.max(axis=2, keepdims=True))
    return P / P.sum(axis=2, keepdims=True)


def run_fragments(p, gene_names, model):
    """Fragments of a multiome run (chromatin_mixture.npz present), None otherwise; capture rule and copies of model."""
    if not os.path.exists(os.path.join(p, 'cardamomOT', 'chromatin_mixture.npz')):
        return None
    return Fragments(p, gene_names, rep=model.capture_depth_for_representation, copies=model.atac_copies)


def state_capture(q_cells, real_idx, q_ref):
    """Capture (n,) of each trajectory state: that of the real cell behind it (real_idx), q_ref without one."""
    real_idx = np.asarray(real_idx, dtype=int)
    ok = (real_idx >= 0) & (real_idx < len(q_cells))
    return np.where(ok, np.asarray(q_cells, dtype=float)[np.where(ok, real_idx, 0)], q_ref)


def states_levels(levels_cells, real_idx, times):
    """Levels (n, R) of the trajectory states: those of the real cell behind each (levels_cells (N_cells, R)), the
    mean of their time for the states without one (fill_levels)."""
    real_idx = np.asarray(real_idx, dtype=int)
    out = np.full((len(real_idx), levels_cells.shape[1]), np.nan)
    ok = (real_idx >= 0) & (real_idx < len(levels_cells))
    out[ok] = levels_cells[real_idx[ok]]
    return fill_levels(out, times)


def simulation_levels(cdir, n_regions, label=''):
    """Accessibility per allele (n, A, R) of a simulation (data_chrom_simul[_label].npy); None without it or when its
    regions are not those of the model (chromatin_simul.npz with other regions)."""
    path = os.path.join(cdir, f"data_chrom_simul{'_' + label if label else ''}.npy")
    if not os.path.exists(path):
        return None
    lv = np.load(path)
    if lv.shape[-1] != n_regions:
        print(f"[multiome] Warning: {os.path.basename(path)} has {lv.shape[-1]} regions, the model {n_regions}: "
              "no simulated fragments")
        return None
    return lv


def simulation_atac(fr, levels, q_states, times_states, times_sim, obs, seed, key=STREAM_SIM):
    """ATAC AnnData of a simulation: each simulated cell at the capture of the state it starts from (as the depth,
    depth.simulation_depth), fragments of its levels (n, A, R) from the stream key (the same for the WT and the
    perturbations: common random numbers)."""
    from ..inference.depth import simulation_depth
    q_sim = simulation_depth(q_states, np.arange(len(q_states)), times_states, times_sim)
    Y, f = fr.draw(levels, q_sim, seed, key)
    return fr.adata(Y, obs, f)
