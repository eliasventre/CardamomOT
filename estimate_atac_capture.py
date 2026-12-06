"""
estimate_atac_capture.py
------------------------
Multiome step after estimate_cell_depth: capture q_n of the ATAC data of each cell, the probability that a fragment of
an open copy of a region is sequenced, read by the joint mixture (obs['atac_capture'] of Data/atac.h5ad).

The counts are first checked (CardamomOT/multiome/atac.py, check_fragment_counts): the model reads one count per
fragment overlapping the peak; counts of fragment ends (Tn5 insertions, 'cut sites') count a fragment inside a peak
twice. Counts that are all even are halved (Data/atac.h5ad rewritten); counts of which most are even, or that are not
integers, stop the step with an error (recount the fragments per peak from the fragment file).

The capture is confounded with the share of open regions of a cell; it is identifiable on reference peaks open in
every cell (c = 1 then means "as open as the reference peaks"), whose fragments follow Binomial(atac_copies, q_n).
Reference peaks (CardamomOT/multiome/capture.py), on the whole peak set of Data/atac.h5ad (at least
MIN_PEAKS_CAPTURE peaks; the model regions alone cannot carry it): among the 3 x atac_capture_reference_peaks most
detected, the atac_capture_reference_peaks whose openness is the most homogeneous across the groups (sample, time,
cell type of Data/data.h5ad), chosen in turn with q. Estimate q_n = sum_ref y / (copies |ref|), shrunk (beta-binomial
empirical Bayes) toward the saturation curve 1 - exp(-kappa_s f_n) of the fragments f_n of the cell
(obs['atac_fragments'] if given, else its counts in peaks; relative to the median of its sample).
The check steps and the report use the relative factor q_n / median(q) (capture_depth_for_representation).
With compute_atac_capture = False, or too few peaks, an existing obs['atac_capture'] is only read (never removed).

Usage:
    python estimate_atac_capture.py -i <project_path>
(multiome, compute_atac_capture, atac_capture_reference_peaks, atac_copies: model_parameters sheet)

Outputs:
    - Data/atac.h5ad: obs['atac_capture'] (shrunk), obs['atac_capture_raw'] (reference peaks only),
      var['capture_reference'], uns['atac_capture'] (reference = median capture, kappa per sample, nu, n_reference)
    - cardamomOT/capture_diagnostic.csv: capture per group (cells, median fragments, q quantiles)
    - cardamomOT/capture_diagnostic.json: global indicators (reference peaks, dispersion, saturation, correlations)
"""
import sys; sys.path += ['../']
import os
import json
import numpy as np
import pandas as pd
import anndata as ad

from CardamomOT import NetworkModel, harmonize_obs, resolve_cell_type_obs
from CardamomOT.inference.depth import depth_groups, growth_association
from CardamomOT.multiome.atac import ATAC_FILE, CAPTURE_KEY, COUNTS_KEY, check_fragment_counts
from CardamomOT.multiome.capture import MIN_PEAKS_CAPTURE, FRAGMENTS_KEY, estimate_capture
from CardamomOT.run_options import parse_step_options, configure

TAG = "[estimate_atac_capture]"


def summary(q, label):
    q05, q50, q95 = np.percentile(q, [5, 50, 95])
    print(f"{TAG} {label}: median {q50:.3f}, q05-q95 {q05:.3f}-{q95:.3f} (x{q95 / max(q05, 1e-12):.2f})")


def diagnostics(q, groups, f, rna_obs, cells):
    """Per-group table and correlations of the capture with the RNA depth factor and the birth rate."""
    rows = []
    for g in np.unique(groups):
        m = groups == g
        rows.append(dict(group=g, n_cells=int(m.sum()), median_fragments=float(np.median(f[m])),
                         q_median=float(np.median(q[m])), q_q05=float(np.quantile(q[m], .05)),
                         q_q95=float(np.quantile(q[m], .95))))
    out = {}
    obs = rna_obs.reindex(cells)
    if 'depth_factor' in obs:
        s = obs['depth_factor'].to_numpy(dtype=float)
        ok = np.isfinite(s) & (s > 0)
        if ok.sum() > 2:
            out['corr_log_depth_factor'] = float(np.corrcoef(np.log(q[ok]), np.log(s[ok]))[0, 1])
    if 'proliferation_birth_rate' in obs:
        b = obs['proliferation_birth_rate'].to_numpy(dtype=float)
        res = growth_association(q, b, groups)
        if res is not None:
            out['birth_association'] = res
    return pd.DataFrame(rows), out


def main(argv):
    opts = parse_step_options(argv, 'estimate_atac_capture', __doc__)
    p = opts.p
    model = configure(NetworkModel(1), opts)
    if not model.multiome:
        print(f"{TAG} multiome = False: nothing to do")
        return
    atac_path = os.path.join(p, 'Data', ATAC_FILE)
    if not os.path.exists(atac_path):
        print(f"{TAG} Error: {atac_path} not found (fragments of every peak, peak_gene_links)")
        sys.exit(1)
    out_dir = os.path.join(p, 'cardamomOT')
    os.makedirs(out_dir, exist_ok=True)
    atac = ad.read_h5ad(atac_path)
    # Unit of the counts: one count per fragment overlapping the peak; counts of fragment ends that are all even are
    # halved (and saved), the others stop the run
    try:
        atac.X, kind = check_fragment_counts(atac.X, TAG)
    except ValueError as e:
        print(f"{TAG} Error: {atac_path}: {e}")
        sys.exit(1)
    if kind == 'halved':
        atac.uns[COUNTS_KEY] = kind
        atac.write_h5ad(atac_path)
        print(f"{TAG} Saved {atac_path} with the halved counts (uns['{COUNTS_KEY}'] = '{kind}')")
    copies = int(model.atac_copies)
    given = CAPTURE_KEY in atac.obs
    if not model.compute_atac_capture or atac.n_vars < MIN_PEAKS_CAPTURE:
        why = ("compute_atac_capture = False" if not model.compute_atac_capture
               else f"{atac.n_vars} peaks in {ATAC_FILE} (< {MIN_PEAKS_CAPTURE}: the whole peak set is needed)")
        if given:
            summary(atac.obs[CAPTURE_KEY].to_numpy(float), f"{why}: existing obs['{CAPTURE_KEY}'] kept")
        else:
            print(f"{TAG} Error: {why} and no obs['{CAPTURE_KEY}'] in {atac_path}: the joint mixture needs the capture "
                  f"of each cell")
            sys.exit(1)
        return

    # Groups (sample, time, cell type) of the RNA cells; ATAC cells without RNA: capture only, no group
    rna = ad.read_h5ad(os.path.join(p, 'Data', 'data.h5ad'), backed='r')
    meta = ad.AnnData(obs=rna.obs.copy())
    harmonize_obs(meta)
    obs = meta.obs
    missing = obs.index.difference(atac.obs_names)
    if len(missing):
        print(f"{TAG} Error: {len(missing)} cells of Data/data.h5ad without ATAC data (e.g. {missing[0]})")
        sys.exit(1)
    o = obs.reindex(atac.obs_names)
    has = atac.obs_names.isin(obs.index)
    times = o['time'].to_numpy(dtype=float) if 'time' in o else np.zeros(atac.n_obs)
    samples = (o['dataset_id'].astype(str).to_numpy(dtype=object) if 'dataset_id' in o
               else np.full(atac.n_obs, '0', dtype=object))
    ct_key = resolve_cell_type_obs(meta, 'selection')
    cts = o[ct_key].astype(str).to_numpy(dtype=object) if ct_key else None
    groups = np.full(atac.n_obs, '', dtype=object)
    groups[has] = depth_groups(times[has], samples[has], None if cts is None else cts[has])
    if 'dataset_id' in atac.obs:  # samples of the cells without RNA
        samples[~has] = atac.obs['dataset_id'].astype(str).to_numpy(dtype=object)[~has]
    frag = atac.obs[FRAGMENTS_KEY].to_numpy(dtype=float) if FRAGMENTS_KEY in atac.obs else None
    n_ref = int(model.atac_capture_reference_peaks)
    print(f"{TAG} Capture of {atac.n_obs} cells on {atac.n_vars} peaks: {n_ref} reference peaks among the "
          f"{min(3 * n_ref, atac.n_vars)} most detected, homogeneous across {len(np.unique(groups[has]))} groups "
          f"(sample, time{', ' + ct_key if ct_key else ''}); fragments of the saturation curve: "
          + (f"obs['{FRAGMENTS_KEY}']" if frag is not None else "counts in peaks"))
    res = estimate_capture(atac.X, groups, samples, fragments=frag, n_ref=n_ref, copies=copies)
    q = res['q']
    D = res['dispersion']
    ref_mask = np.zeros(atac.n_vars, bool)
    ref_mask[res['ref']] = True
    in_ref = np.isin(res['candidates'], res['ref'])
    if given:
        prev = atac.obs[CAPTURE_KEY].to_numpy(float)
        print(f"{TAG} Previous obs['{CAPTURE_KEY}'] replaced (correlation with the estimate "
              f"{np.corrcoef(prev, q)[0, 1]:.3f}, median ratio {np.median(q / prev):.3f})")
    summary(res['q_raw'], f"raw capture on the {len(res['ref'])} reference peaks")
    summary(q, f"capture shrunk toward the saturation curve (nu = {res['nu']:.0f} pseudo-copies)")
    for s_, k in res['kappa'].items():
        print(f"{TAG} Sample {s_}: saturation 1 - exp(-kappa f / median f), kappa = {k:.3f} (capture of the median "
              f"cell {1 - np.exp(-k):.3f})")
    if np.isfinite(D).any():
        print(f"{TAG} Dispersion of the openness across groups (1 = binomial): reference peaks median "
              f"{np.median(D[in_ref]):.2f}, other candidates {np.median(D[~in_ref]) if (~in_ref).any() else np.nan:.2f}")
    else:
        print(f"{TAG} Warning: fewer than 2 groups of >= 20 cells: reference = the most detected peaks (no homogeneity "
              f"check)")
    per_group, extra = diagnostics(q[has], groups[has], res['fragments'][has], obs, atac.obs_names[has])
    if 'corr_log_depth_factor' in extra:
        print(f"{TAG} Correlation of log capture with log depth_factor (RNA): {extra['corr_log_depth_factor']:.2f}")
    if 'birth_association' in extra:
        b = extra['birth_association']
        print(f"{TAG} log capture vs birth rate within groups: beta = {b['beta_raw']:.1f} +/- {b['se']:.1f} h "
              f"(cells in S/G2M hold more copies)")
    glob = dict(estimated=True, n_cells=int(atac.n_obs), n_peaks=int(atac.n_vars), n_reference=int(len(res['ref'])),
                copies=copies, nu=res['nu'], kappa=res['kappa'], reference=float(np.median(q)),
                dispersion_reference=float(np.median(D[in_ref])) if np.isfinite(D).any() else None,
                dispersion_candidates=float(np.median(D[~in_ref])) if np.isfinite(D).any() and (~in_ref).any() else None,
                fragments=FRAGMENTS_KEY if frag is not None else 'counts in peaks', **extra)
    per_group.to_csv(os.path.join(out_dir, 'capture_diagnostic.csv'), index=False)
    json.dump(glob, open(os.path.join(out_dir, 'capture_diagnostic.json'), 'w'), indent=1)
    atac.obs[CAPTURE_KEY] = q
    atac.obs[CAPTURE_KEY + '_raw'] = res['q_raw']
    atac.var['capture_reference'] = ref_mask
    atac.uns['atac_capture'] = dict(written_by='estimate_atac_capture', reference=float(np.median(q)),
                                    n_reference=int(len(res['ref'])), nu=float(res['nu']),
                                    kappa=pd.Series(res['kappa'], dtype=float).to_dict())
    atac.write_h5ad(atac_path)
    print(f"{TAG} Saved {atac_path} (obs['{CAPTURE_KEY}'], var['capture_reference'], uns['atac_capture'])")


if __name__ == "__main__":
    main(sys.argv[1:])
