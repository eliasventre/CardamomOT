"""
infer_network_structure.py
---------------------------
Gene regulatory network structure inference pipeline.

Estimates the regulatory interactions between genes by solving an optimal
transport problem that matches the temporal dynamics of the inferred
mixture model to observed transcriptomic data.

Usage:
    python infer_network_structure.py -i <project_path> [--stimulus <float>] [--prior <float>]
                                      [--force-basins <float>] [--temporal-basins <0|1>]

Required input files:
    - Data/data_<split>.h5ad: count matrix with degradation rates
    - cardamom/modes.npy, basins.npy, mixture_parameters.npy, mixture_transit_nodes.npy: from infer_mixture.py
    - cardamomOT/ref_network_chrom.csv (multiome, select_genes): prior of the chromatin network (regulators x regions,
      as ref_network; prior_network_pen for the edges absent from it)
    - cardamom/chromatin_mixture.npz (multiome): joint states (u, c) of the genes with regions and their basins, and
      Data/atac.h5ad (fragments of the regions, for the chromatin network along the trajectories)
    - Data/data_prot.h5ad (optional): proteins of the cells (same cell and gene names, any unit per gene): the network is
      then fitted by an EM on the real cells, without trajectories (fit_observed_proteins); scale of each gene saved in
      cardamomOT/protein_scale.npy

Output files:
    - cardamom/inter.npy: gene interaction matrix (G×G)
    - cardamom/importance.npy: signed importance of each regulation (share of the deviance of its target explained by
      its regulators, split in proportion to |theta|), as inter
    - cardamomOT/edge_identifiability.npz: local identifiability of the regulations (Fisher information of the network fit,
      basals profiled out): z / se (C, G, G) [condition, regulator, target], corr (C, G, G, G) correlations of the
      estimates of each target (near -1: substitutes), lam_min (C, G) and flat (C, G, G) flattest combination per target
    - cardamom/basal.npy: basal expression parameters per sample (n_samples×G)
    - cardamom/alpha.npy: cellular scaling factors
    - cardamomOT/alpha_chrom.npy (multiome): switch fractions of the regions along the trajectories (T - 1, N, R)
    - cardamomOT/chrom_context.npz (multiome): ratio of the scales of the chromatin and network terms of the transport
      per interval (sample, index of t_from, index of t_to) at the last iteration (infer_test)
    - cardamomOT/chrom_levels_final.npy (multiome): accessibility level of each region in the final joint basin of
      each cell (N_cells, R), for the fragments of the check steps
    - cardamomOT/couplings.npz: final soft couplings of the trajectories between consecutive observed times
    - cardamomOT/transition_rates_corrected.json: samples with a transition constraint: prescribed transitions, those
      consistent with the final plans, model and realised splits of the types per interval
      (sparse: src / tgt = rows of data_<split>.h5ad, w = mass, sample, t_from, t_to; CardamomOT.tools.velocity)
"""
import sys; sys.path += ['../']
import numpy as np
from CardamomOT.inference.integration import load_dispersions
from CardamomOT import NetworkModel as NetworkModel_beta, find_data_file
from CardamomOT.inputs import input_dir
from CardamomOT import check_stationary, STATIONARY_EXIT_CODE, STATIONARY_MESSAGE
from CardamomOT import read_stimulus_targets, stimulus_target_mask
from CardamomOT.run_options import parse_step_options, settings, configure
from CardamomOT.config import inference_schedule
import anndata as ad
import pandas as pd
import os
import pickle

def load_observed_proteins(path, adata, ns):
    """(N_cells, ns + G) proteins of the cells of adata (stimuli columns zero), matched by cell and gene names, in the
    units of the file (rescaled by fit_observed_proteins)."""
    prot = ad.read_h5ad(path)
    missing_c = adata.obs_names.difference(prot.obs_names)
    missing_g = adata.var_names.difference(prot.var_names)
    if len(missing_c) or len(missing_g):
        raise ValueError(f"{path}: {len(missing_c)} cells and {len(missing_g)} genes of the data are missing "
                         f"(e.g. {list(missing_c[:3]) + list(missing_g[:3])})")
    X = prot[adata.obs_names, adata.var_names].X
    X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X, dtype=float)
    return np.hstack([np.zeros((adata.n_obs, ns)), X])


def main(argv):
    """
    Infer the gene regulatory network structure from temporal scRNA-seq data.

    Args:
        argv: Command-line arguments (-i <project> and the options of run_options.STEP_OPTIONS).
    """
    opts = parse_step_options(argv, 'infer_network_structure', __doc__)
    p = opts.p
    split = settings(opts).split

    data_path = os.path.join(p, 'Data', 'data_{}.h5ad'.format(split))
    if os.path.exists(data_path):
        adata = ad.read_h5ad(data_path)
        print(f"[infer_network_structure] Loaded data from {data_path}")
    else:
        error_msg = (
            f"Error: Data file not found at {data_path}.\n"
            f"Ensure you have created a 'data_{split}.h5ad' file in the Data/ directory."
        )
        print(error_msg)
        raise FileNotFoundError(error_msg)

    # ─── CHECK TEMPORAL INFORMATION ──────────────────────────────────────
    # Stationary data are handled by CardamomOT-stat (in prep.)
    if check_stationary(adata):
        print(f"[infer_network_structure] {STATIONARY_MESSAGE}")
        sys.exit(STATIONARY_EXIT_CODE)

    print(f"[infer_network_structure] Starting network inference ({adata.shape[1]} genes)...")

    # ─── LOAD STIMULUS SCHEDULE (optional) ──────────────────────────────
    # Rows on the timepoints of the data, by their time when the workbook gives it
    sched_path = os.path.join(input_dir(p), 'stimulus_schedule_inference.txt')
    stim_sched = inference_schedule(input_dir(p), adata.obs['time'].values)
    if stim_sched is not None:
        print(f"[infer_network_structure] Loaded stimulus schedule from {sched_path}")

    # ─── DETECT n_stimuli FROM SCHEDULE ─────────────────────────────────
    _stim_arr = np.asarray(stim_sched) if stim_sched is not None else None
    n_stimuli = int(_stim_arr.shape[1]) if (_stim_arr is not None and _stim_arr.ndim == 2) else 1
    print(f"[infer_network_structure] n_stimuli detected: {n_stimuli}")

    # ─── LOAD MIXTURE PARAMETERS ────────────────────────────────────────
    try:
        model = NetworkModel_beta(adata.shape[1], n_stimuli=n_stimuli)
        configure(model, opts)  # workbook, then the command-line options
        print(f"[infer_network_structure] stimulus={model.stimulus}, prior_network_pen={model.prior_network_pen}, "
              f"force_basins={model.force_basins}, temporal_basins={model.temporal_basins}")
        model.modes = np.load(os.path.join(p, 'cardamomOT', 'modes.npy'))
        with open(os.path.join(p, 'cardamomOT', 'pi_init.pkl'), "rb") as f:
            model.pi_init = pickle.load(f)
        model.basins = np.load(os.path.join(p, 'cardamomOT', 'basins.npy'))
        model.proba_init = np.load(os.path.join(p, 'cardamomOT', 'proba_init.npy'))
        model.a = np.load(os.path.join(p, 'cardamomOT', 'mixture_parameters.npy'))
        model.c_levels = load_dispersions(os.path.join(p, 'cardamomOT'))  # rates per level (dispersion per mode), if any
        model.transit_nodes = np.load(os.path.join(p, 'cardamomOT', 'mixture_transit_nodes.npy'))
        # Multiome: joint states (u, c) of the genes with regions, gates of the cells
        from CardamomOT.multiome import attach_atac, load_chromatin_regions, load_joint_states
        model.set_joint_states(load_joint_states(os.path.join(p, 'cardamomOT'), list(adata.var_names), model.n_stimuli),
                               adata.n_obs, adata.shape[1] + model.n_stimuli)
        if model.joint_states:  # regions and fragments of the chromatin network fit
            regions = load_chromatin_regions(os.path.join(p, 'cardamomOT'))
            atac = attach_atac(model, adata, p, verb=False)
            from CardamomOT.multiome.mixture import with_fragments
            model.chrom_regions = with_fragments(regions, atac)
            # Prior of the chromatin network (select_genes, multiome.links): regulators x peaks, per module the
            # strongest prior of its member peaks
            chrom_ref = os.path.join(p, 'cardamomOT', 'ref_network_chrom.csv')
            if os.path.exists(chrom_ref):
                df = pd.read_csv(chrom_ref, index_col=0)
                df.index = df.index.astype(str).str.upper()
                rows = ['__stimulus__'] * model.n_stimuli + [g.upper() for g in adata.var_names]
                df = df.reindex(index=rows)
                cols = {}
                m_reg, m_peak = np.asarray(regions['member_region'], dtype=int), np.asarray(regions['member_peak'])
                for r, name in enumerate(str(x) for x in regions['modules']):
                    sub = df.reindex(columns=list(m_peak[m_reg == r])).to_numpy(dtype=float)
                    k = np.nan_to_num(np.abs(sub), nan=-1.0).argmax(axis=1)
                    cols[name] = sub[np.arange(len(sub)), k]
                df = pd.DataFrame(cols, index=rows).fillna(1.0)
                model.ref_network_chrom = df.to_numpy()
                v = model.ref_network_chrom[model.n_stimuli:]
                print(f"[infer_network_structure] Prior of the chromatin network (ref_network_chrom.csv): "
                      f"{np.mean(np.abs(v) >= 1) * 100:.0f}% of the regulator-region pairs allowed at full weight, "
                      f"{int(np.sum(np.abs(v) > 1))} signed, the others at prior_network_pen = {model.prior_network_pen}")

        print(f"[infer_network_structure] Loaded mixture parameters ({model.a.shape[-2] - 1} modes max)")
    except FileNotFoundError as e:
        error_msg = (
            f"Error: Required mixture parameter files not found. "
            f"Run infer_mixture.py first. {e}"
        )
        print(error_msg)
        raise SystemExit(error_msg)

    G_tot = adata.shape[1] + model.n_stimuli
    ns = model.n_stimuli
    model.ref_network = np.ones((G_tot, G_tot))
    # Possible targets of the stimuli (STIMk of the row all of perturbation_inference), applied in fit_network
    model.stimulus_targets = stimulus_target_mask(read_stimulus_targets(input_dir(p)),
                                                  list(adata.var_names), ns)
    stim_labels = ['Stimulus'] if ns == 1 else [f'Stimulus_{i}' for i in range(ns)]
    genes_list = stim_labels + [g.upper() for g in adata.var_names]
    genes_only = [g.upper() for g in adata.var_names]   # no stimulus prefix
    ref_path = os.path.join(p, 'cardamomOT', 'ref_network.csv')
    if os.path.exists(ref_path):
        ref_df = pd.read_csv(ref_path, index_col=0)
        ref_df.columns = ref_df.columns.astype(str)
        ref_df.index = ref_df.index.astype(str)
        # CSV contains only genes (no stimulus rows/cols)
        common_genes = [g for g in genes_only if g in ref_df.index]
        if common_genes:
            sub_df = ref_df.loc[common_genes, [c for c in common_genes if c in ref_df.columns]]
            print(f"[infer_network_structure] shape of ref_network gene block = {sub_df.shape}")
            ref_mat = sub_df.to_numpy()  # signed: |v| > 1 forces the edge sign
            row_idxs = [ns + genes_only.index(g) for g in sub_df.index]
            col_idxs = [ns + genes_only.index(g) for g in sub_df.columns]
            for ii, ri in enumerate(row_idxs):
                model.ref_network[ri, col_idxs] = ref_mat[ii, :]
            # stimulus rows/cols are left at 1.0 and will be overridden by model.stimulus
            # inside fit_network (self.ref_network[:ns, :] = self.stimulus)

    # ─── LOAD USER-PROVIDED reference_network.csv FROM Data/ ─────────────
    # Users can place Data/reference_network.csv to override or supplement the
    # structural prior without running build_reference_network.py.
    data_ref_path = os.path.join(p, 'Data', 'reference_network.csv')
    if os.path.exists(data_ref_path):
        _ref_df = pd.read_csv(data_ref_path, index_col=0)
        _ref_df.columns = _ref_df.columns.astype(str).str.upper()
        _ref_df.index = _ref_df.index.astype(str).str.upper()
        _common_ref = [g for g in genes_only if g in _ref_df.index]
        if _common_ref:
            _sub = _ref_df.loc[_common_ref, [c for c in _common_ref if c in _ref_df.columns]]
            _ref_mat = _sub.to_numpy()  # signed: |v| > 1 forces the edge sign
            _row_idxs = [ns + genes_only.index(g) for g in _sub.index]
            _col_idxs = [ns + genes_only.index(g) for g in _sub.columns]
            for _ii, _ri in enumerate(_row_idxs):
                model.ref_network[_ri, _col_idxs] = _ref_mat[_ii, :]
            print(f"[infer_network_structure] Loaded structural prior from {data_ref_path} "
                  f"({len(_common_ref)}/{len(genes_only)} genes matched).")
        else:
            # No gene names recognised — validate size then assume positional order
            _n_genes = len(genes_only)
            _r, _c = _ref_df.shape
            if (_r, _c) != (_n_genes, _n_genes) and (_r, _c) != (G_tot, G_tot):
                print(
                    f"[infer_network_structure] ERROR: Data/reference_network.csv has no "
                    f"recognisable gene names and its shape {(_r, _c)} is inconsistent with "
                    f"{_n_genes} genes (expected {_n_genes}×{_n_genes} or {G_tot}×{G_tot} "
                    f"including stimulus). Add gene names as row/column headers or provide a "
                    f"matrix of the correct size."
                )
                raise SystemExit(1)
            import warnings as _warnings
            _warnings.warn(
                f"Data/reference_network.csv has no gene names — assuming positional order "
                f"matches adata.var_names.",
                UserWarning, stacklevel=2
            )
            _vals = _ref_df.to_numpy().astype(float)
            if _vals.shape[0] == G_tot:
                # Full matrix including stimulus provided
                _block = _vals
            else:
                # Gene-only matrix: embed into gene block
                _block = np.zeros((G_tot, G_tot))
                _block[ns:ns + _n_genes, ns:ns + _n_genes] = _vals
            model.ref_network[:, :] = _block

    # Infer network
    model.d = np.ones((2, G_tot))
    model.d[1, model.n_stimuli:], model.d[0, model.n_stimuli:] = adata.var['d1'].values, adata.var['d0'].values
    if model.mrna_dilution and not model.protein_dilution:
        print("[infer_network_structure] Warning: mrna_dilution needs protein_dilution (same birth rates): ignored")
    if model.mrna_dilution_on():
        # mRNA turnover of the literature minus the growth of its source cell lines: pure decay, the dilution of
        # each cell being added at its birth rate (floored at min_ratio x d1 at the start of fit_network)
        dr = adata.uns.get('degradation_rates')
        if dr is not None and 'mrna_growth_rate' not in dr:
            raise SystemExit("[infer_network_structure] mrna_dilution: growth rate of the source cell lines of d0 "
                             "missing (uns['degradation_rates']['mrna_growth_rate']): rerun get_degradation_rates")
        mu = 0.0 if dr is None else dr['mrna_growth_rate']  # no uns: rates of the user, pure decay
        d0_lit = model.d[0, ns:].copy()
        model.d[0, ns:] = np.maximum(d0_lit - float(mu), 0.0)
        print(f"[infer_network_structure] mrna_dilution: d0 minus the growth of the source cell lines "
              f"({float(mu):.4f} h^-1): median half-life {np.log(2) / np.median(d0_lit):.2f} -> "
              f"{np.log(2) / max(np.median(model.d[0, ns:]), 1e-12):.2f} h, "
              f"{int(np.sum(model.d[0, ns:] <= 0))} gene(s) at 0")

    # ─── LOAD OPTIONAL INIT / REF ARRAYS ────────────────────────────────
    def _load_gene_vec(fname):
        """Load a (G_tot,) or per-sample (n_samples, G_tot) basal vector from npy or csv (one column per sample)."""
        npy = os.path.join(p, 'Data', fname + '.npy')
        csv = os.path.join(p, 'Data', fname + '.csv')
        if os.path.exists(npy):
            arr = np.load(npy)
            print(f"[infer_network_structure] Loaded {fname} from {npy} shape={arr.shape}")
            return arr
        if os.path.exists(csv):
            df = pd.read_csv(csv, index_col=0)
            df.index = df.index.astype(str).str.upper()
            common = [g for g in df.index if g in genes_list]
            arr = np.zeros((G_tot, df.shape[1]))
            for row_g in common:
                arr[genes_list.index(row_g), :] = df.loc[row_g].values
            arr = arr[:, 0] if arr.shape[1] == 1 else arr.T
            print(f"[infer_network_structure] Loaded {fname} from {csv} shape={arr.shape}")
            return arr
        return None

    def _load_gene_mat(fname):
        """Load a (G_tot, G_tot) (or per-sample (n_samples, G_tot, G_tot)) inter matrix from npy or csv.

        If the CSV index contains gene names (case-insensitive), values are remapped to adata
        gene order. Otherwise the file is treated as positional: a warning is emitted and the
        pipeline stops with an error if the matrix dimensions are inconsistent with the data.
        """
        import warnings as _warnings

        npy = os.path.join(p, 'Data', fname + '.npy')
        csv = os.path.join(p, 'Data', fname + '.csv')
        if os.path.exists(npy):
            arr = np.load(npy)
            print(f"[infer_network_structure] Loaded {fname} from {npy} shape={arr.shape}")
            return arr
        if os.path.exists(csv):
            df = pd.read_csv(csv, index_col=0)
            # Normalise to uppercase so lowercase gene names in the CSV still match.
            # Convert to str first in case the index/columns are numeric (float).
            df.columns = df.columns.astype(str).str.upper()
            df.index = df.index.astype(str).str.upper()
            common = [g for g in df.index if g in genes_list]
            if common:
                # Gene-named path: reorder to match adata gene order
                arr = np.zeros((G_tot, G_tot))
                for row_g in common:
                    for col_g in [c for c in df.columns if c in genes_list]:
                        arr[genes_list.index(row_g), genes_list.index(col_g)] = df.loc[row_g, col_g]
                print(f"[infer_network_structure] Loaded {fname} from {csv} (gene-named) shape={arr.shape}")
                return arr

            # ── Positional fallback: no gene names recognised ────────────────
            def _is_float(s):
                try:
                    float(str(s).strip())
                    return True
                except ValueError:
                    return False
            raw = pd.read_csv(csv, header=None, dtype=str)
            data = raw.values
            r0 = [str(v).strip() for v in data[0]]
            # Detect header row (first cell empty OR first row non-numeric)
            has_header = (not r0[0]) or not all(_is_float(v) for v in r0 if v)
            sr = 1 if has_header else 0
            # Detect index column (empty corner cell OR first col non-numeric)
            if has_header and not r0[0]:
                has_idx = True
            else:
                c0 = [str(v).strip() for v in data[sr:, 0]]
                has_idx = not all(_is_float(v) for v in c0 if v)
            sc = 1 if has_idx else 0
            vals = data[sr:, sc:].astype(float)

            # ── Size validation ──────────────────────────────────────────────
            n_genes = G_tot - ns   # expected number of gene rows/cols (no stimulus)
            if vals.shape[0] == G_tot and vals.shape[1] == G_tot:
                # Full matrix (genes + stimulus) provided positionally
                _is_full = True
            elif vals.shape[0] == n_genes and vals.shape[1] == n_genes:
                # Gene-only matrix
                _is_full = False
            else:
                print(
                    f"[infer_network_structure] ERROR: Data/{fname}.csv has no recognisable "
                    f"gene names and its shape {vals.shape} is inconsistent with {n_genes} genes "
                    f"(expected {n_genes}×{n_genes} without stimulus or {G_tot}×{G_tot} with "
                    f"stimulus). Add gene names as row/column headers or provide a matrix of the "
                    f"correct size."
                )
                raise SystemExit(1)

            _warnings.warn(
                f"Data/{fname}.csv has no gene names — assuming positional order matches "
                f"adata.var_names.",
                UserWarning, stacklevel=2
            )
            print(
                f"[infer_network_structure] WARNING: Data/{fname}.csv has no gene names — "
                f"assuming gene order matches adata.var_names."
            )

            arr = np.zeros((G_tot, G_tot))
            if _is_full:
                arr[:, :] = vals[:G_tot, :G_tot]
            else:
                # Gene-only: place at gene rows/cols (offset by ns stimulus indices)
                arr[ns:ns + n_genes, ns:ns + n_genes] = vals[:n_genes, :n_genes]
            print(f"[infer_network_structure] Loaded {fname} from {csv} (positional, assumed adata gene order) shape={arr.shape}")
            return arr
        return None

    basal_init = _load_gene_vec('basal_init')
    inter_init = _load_gene_mat('inter_init')
    basal_ref  = _load_gene_vec('basal_ref') 
    inter_ref  = _load_gene_mat('inter_ref')

    # ─── PER-SAMPLE KOV PRIOR (overrides basal_ref if present) ──────────
    # perturbation_inference sheet : TSV with columns  sample_id | KO | OV
    # sample_id values must match adata.obs['dataset_id'].
    # KO genes get basal_ref = -100 (forced OFF), OV genes get +100 (forced ON).
    # Also saves basal_ref_mask.npy: bool (n_samples, G_tot) for downstream
    # simulate_network_KOV clean-basal computation.
    kov_path = os.path.join(input_dir(p), 'KO_OV_inference.txt')
    if os.path.exists(kov_path):
        try:
            df_kov = pd.read_csv(kov_path, sep='\t', dtype=str).fillna('')
            df_kov.columns = [c.strip().upper() for c in df_kov.columns]

            if 'DATASET_ID' in df_kov.columns:
                df_kov = df_kov.rename(columns={'DATASET_ID': 'SAMPLE_ID'})
            if 'SAMPLE_ID' not in df_kov.columns:
                raise ValueError("KO_OV_inference.txt must have a 'sample_id' column")

            unique_samples = (np.sort(adata.obs['dataset_id'].unique())
                              if 'dataset_id' in adata.obs else np.array(['0']))
            n_samp = len(unique_samples)
            sample_to_idx = {str(s): i for i, s in enumerate(unique_samples)}
            basal_ref_kov = np.zeros((n_samp, G_tot))
            basal_ref_mask = np.zeros((n_samp, G_tot), dtype=bool)

            def _parse_genes(cell):
                if not cell or cell in ('0', 'nan', 'NAN'):
                    return []
                return [g.strip().upper() for g in cell.split(',') if g.strip()]

            for _, row in df_kov.iterrows():
                sid = str(row.get('SAMPLE_ID', '')).strip()
                if sid not in sample_to_idx:
                    print(f"[infer_network_structure] Warning: sample_id '{sid}' not in dataset_id — skipped")
                    continue
                s_idx = sample_to_idx[sid]
                for gene in _parse_genes(row.get('KO', '')):
                    if gene in genes_only:
                        gi = ns + genes_only.index(gene)
                        basal_ref_kov[s_idx, gi] = -100.0
                        basal_ref_mask[s_idx, gi] = True
                for gene in _parse_genes(row.get('OV', '')):
                    if gene in genes_only:
                        gi = ns + genes_only.index(gene)
                        basal_ref_kov[s_idx, gi] = 100.0
                        basal_ref_mask[s_idx, gi] = True

            np.save(os.path.join(p, 'cardamomOT', 'basal_ref_mask'), basal_ref_mask)
            basal_ref = basal_ref_kov   # (n_samples, G_tot)
            print(f"[infer_network_structure] Loaded per-sample KOV prior from {kov_path} "
                  f"({n_samp} samples, mask nnz={basal_ref_mask.sum()})")
        except Exception as e:
            print(f"[infer_network_structure] Warning: could not load KO_OV_inference.txt: {e}")

    # ─── LOAD TRANSITION RATES (optional) ───────────────────────────────────
    from CardamomOT.inputs import load_transition_rates, load_transition_effects
    transition_rates = load_transition_rates(p)  # {'default': matrix or None, dataset_id: matrix}, or None
    transition_effects = load_transition_effects(p)   # TRANSk of perturbation_inference
    if transition_rates is not None:
        _m = transition_rates
        print(f"[infer_network_structure] Loaded transition rates: " + (f"shape={_m.shape}" if hasattr(_m, 'shape') else
              "default " + ('yes' if _m.get('default') is not None else 'no') + ", own matrix for " +
              (', '.join(k for k in _m if k != 'default') or 'no sample')))

    # ─── OBSERVED PROTEINS (optional) ───────────────────────────────────────
    # Data/data_prot.h5ad: observed proteins of the cells (EM without trajectories)
    prot_path = os.path.join(p, 'Data', 'data_prot.h5ad')
    if os.path.exists(prot_path):
        model.observed_prot = load_observed_proteins(prot_path, adata, ns)
        print(f"[infer_network_structure] Observed proteins loaded from {prot_path}")

    model.fit_network(adata, verb=1, stimulus_schedule=stim_sched,
                      basal_init=basal_init, inter_init=inter_init,
                      basal_ref=basal_ref, inter_ref=inter_ref,
                      transition_rates=transition_rates, transition_effects=transition_effects)

    # Save inferred network structure parameters
    cardamom_dir = os.path.join(p, 'cardamomOT')
    if inter_ref is not None:
        np.save(os.path.join(cardamom_dir, 'inter_ref'), inter_ref)
    if basal_ref is not None:
        np.save(os.path.join(cardamom_dir, 'basal_ref'), basal_ref)
    np.save(os.path.join(cardamom_dir, 'basal'), model.basal)
    np.save(os.path.join(cardamom_dir, 'inter'), model.inter)
    np.save(os.path.join(cardamom_dir, 'inter_t'), model.inter_t)
    np.save(os.path.join(cardamom_dir, 'basal_tmp'), model.basal_tmp)
    np.save(os.path.join(cardamom_dir, 'inter_tmp'), model.inter_tmp)
    # Signed importance of each regulation (comparable between targets): network shown in the reports
    if model.importance is not None:
        np.save(os.path.join(cardamom_dir, 'importance'), model.importance)
    # Local identifiability of the regulations (Fisher information of the network fit): uncertain regulators
    ident_path = os.path.join(cardamom_dir, 'edge_identifiability.npz')
    if model.edge_identifiability is not None:
        np.savez(ident_path, **model.edge_identifiability)
    elif os.path.exists(ident_path):
        os.remove(ident_path)
    # EBIC selection of the regulators (last pruning pass): one row per target, condition fitted apart and sub-sample
    bic_path = os.path.join(cardamom_dir, 'network_bic_selection.csv')
    bic_tab = getattr(model, 'network_bic_table', None)
    if bic_tab:
        pd.DataFrame([{'target': genes_list[r['target']], 'condition': r['condition'], 'fit': r.get('fit', 0),
                       'n_candidates': r['n_candidates'], 'k': r['k'],
                       'kept': ';'.join(genes_list[j] for j in r['kept']),
                       'anchor': 'basal' if r.get('anchor') is None else genes_list[r['anchor']],
                       'deviance_scale': r.get('scale', np.nan),
                       'debias': ';'.join(f'{genes_list[j]}:{c:.3g}' for j, c in zip(*r['debias']))
                       if 'debias' in r else '',
                       'path_k': ';'.join(str(k) for k, _, _ in r['scores']),
                       'path_deviance': ';'.join(f'{d:.4g}' for _, d, _ in r['scores']),
                       'path_criterion': ';'.join(f'{e:.4g}' for _, _, e in r['scores'])} for r in bic_tab]
                     ).to_csv(bic_path, index=False)
    elif os.path.exists(bic_path):
        os.remove(bic_path)
    # Families of the GRN sigma (model_learning_grn), used by every later step; removed otherwise (logistic)
    from CardamomOT.inference.sigma import save_sigma_spec_grn
    save_sigma_spec_grn(cardamom_dir, model._spec_grn())
    hist = getattr(model, 'model_learning_history', None) if model.model_learning_grn else None
    sel_path = os.path.join(cardamom_dir, 'sigma_selection.npz')
    if hist:  # held-out cross-entropy (selections, families, genes) and family of each gene at each selection
        from CardamomOT.inference.sigma import family_name
        cands = model._model_learning_candidates()
        np.savez(sel_path, n_iter=np.array([h['n_iter'] for h in hist]), scores=np.stack([h['scores'] for h in hist]),
                 family=np.stack([h['family'] for h in hist]),
                 candidates=np.array([family_name(fam) for fam in cands]),
                 window=np.array([h['window'] for h in hist]))  # 0: window of the base form, 1: form window
    elif os.path.exists(sel_path):
        os.remove(sel_path)
    # Network conditions: condition of each sample, shared network and edges that differ
    stim_names = ['Stimulus'] if ns == 1 else [f'Stimulus_{i}' for i in range(ns)]
    model.save_network_conditions(cardamom_dir, gene_names=stim_names + list(adata.var_names))
    np.save(os.path.join(cardamom_dir, 'data_prot'), model.prot)
    np.save(os.path.join(cardamom_dir, 'data_rna'), model.rna)
    np.save(os.path.join(cardamom_dir, 'data_times'), model.times_data)
    np.save(os.path.join(cardamom_dir, 'data_samples'), model.samples_data)
    np.save(os.path.join(cardamom_dir, 'data_kon_theta'), model.kon_theta)
    np.save(os.path.join(cardamom_dir, 'data_kon_beta'), model.kon_beta)
    np.save(os.path.join(cardamom_dir, 'alpha'), model.alpha)
    ac_path = os.path.join(cardamom_dir, 'alpha_chrom.npy')  # multiome: switch fractions of the regions
    if getattr(model, 'alpha_c', None) is not None:
        np.save(ac_path, model.alpha_c)
    elif os.path.exists(ac_path):
        os.remove(ac_path)
    # Final basin of each training cell for each gene (EMD and network): infer_test learns from them; their levels
    # (kon), targets of refine_network_degradations
    np.save(os.path.join(cardamom_dir, 'basins_final'), model.basins.astype(np.int8))
    np.save(os.path.join(cardamom_dir, 'modes_final'), model.modes)
    chrom_path = os.path.join(cardamom_dir, 'chromatin_network.npz')  # multiome: chromatin network and speeds
    if model.chrom_net is not None:
        np.savez(chrom_path, modules=np.asarray(model.chrom_regions['modules'], dtype=str),
                 **{k: np.asarray(v) for k, v in model.chrom_net.items() if v is not None})
    elif os.path.exists(chrom_path):
        os.remove(chrom_path)
    gates_path = os.path.join(cardamom_dir, 'gates_final.npz')  # multiome: gates of the final joint basins
    if model.cell_gates is not None:
        np.savez(gates_path, hard=model.cell_gates, soft=model.cell_gates_soft)
    elif os.path.exists(gates_path):
        os.remove(gates_path)
    lv_path = os.path.join(cardamom_dir, 'chrom_levels_final.npy')  # multiome: region levels of the final joint basins
    if model.joint_states and model.cell_gates is not None:
        np.save(lv_path, model._region_levels(np.arange(model.cell_gates.shape[0])))
    elif os.path.exists(lv_path):
        os.remove(lv_path)
    # transit_destination_targets: network targets of the real cells and of their levels (refine_network_degradations)
    dest_path = os.path.join(cardamom_dir, 'destination_targets.npz')
    if model.modes_target is not None:
        np.savez(dest_path, modes_target=model.modes_target, level_targets=model.level_targets.astype(np.float32),
                 **({} if model.modes_soft_target is None else {'modes_soft_target': model.modes_soft_target}))
    elif os.path.exists(dest_path):
        os.remove(dest_path)
    # Context of the last iteration (Sinkhorn counter, mode-to-mode OT weight, basin probability weight)
    ctx = model.final_context
    np.save(os.path.join(cardamom_dir, 'n_iter_inference'),
            np.array([ctx['n_iter_reg'], ctx['weight_init'], ctx['weight_prob'], ctx['reg_factor']], dtype=float))
    # Multiome: scales of the chromatin term of the transport at the last iteration (ratio per interval), reused by the
    # single pass of infer_test
    cc_path = os.path.join(cardamom_dir, 'chrom_context.npz')
    ema = getattr(model, '_chrom_ratio_ema', None) or {}
    if ema:
        keys = np.array(list(ema.keys()), dtype=int).reshape(-1, 3)
        np.savez(cc_path, sample=keys[:, 0], t_from=keys[:, 1], t_to=keys[:, 2],
                 ratio=np.array(list(ema.values()), dtype=float))
    elif os.path.exists(cc_path):
        os.remove(cc_path)
    np.save(os.path.join(cardamom_dir, 'degradations'), model.d)
    if model.observed_prot is not None:
        np.save(os.path.join(cardamom_dir, 'protein_scale'), model.protein_scale)
    # Growth of the states (R_opt) and their prior rates (use_recomputed_proliferation = False downstream); files of an
    # earlier run removed when not recomputed
    for name, arr in (('data_R_opt', model.R_opt), ('data_R_prior', model.R_prior)):
        path = os.path.join(cardamom_dir, name + '.npy')
        if arr is not None:
            np.save(path, arr)
        elif os.path.exists(path):
            os.remove(path)
    # Transitions consistent with the plans of the samples with a transition constraint (diagnostic, report)
    tr_path = os.path.join(cardamom_dir, 'transition_rates_corrected.json')
    if getattr(model, 'transitions_corrected', None):
        import json
        json.dump(model.transitions_corrected, open(tr_path, 'w'), indent=1)
    elif os.path.exists(tr_path):
        os.remove(tr_path)
    # Real cell (row of data_<split>.h5ad) behind each trajectory state, -1 if none
    np.save(os.path.join(cardamom_dir, 'data_traj_real_idx'), model.traj_real_idx)
    # one_hot_probas = False: expected modes and posteriors updated by the network, per real cell (targets of
    # refine_network_degradations)
    soft_path = os.path.join(cardamom_dir, 'soft_modes.npz')
    if model.posteriors_soft is not None:
        np.savez(soft_path, modes_soft=model.modes_soft, posteriors_soft=model.posteriors_soft.astype(np.float32))
    elif os.path.exists(soft_path):
        os.remove(soft_path)
    # Final soft couplings, indexed by the rows of data_<split>.h5ad (cells never reached have no entry)
    if model.couplings:
        from CardamomOT.tools.velocity import save_couplings
        save_couplings(os.path.join(cardamom_dir, 'couplings.npz'), model.couplings)
    # Trajectory states at a timepoint observed for their sample (False: virtual state, copy of the previous one)
    np.save(os.path.join(cardamom_dir, 'data_traj_valid'), model._valid())
    # Cell type behind each trajectory state (stratifies the batches of infer_network_simul)
    ct_path = os.path.join(cardamom_dir, 'data_cell_types.npy')
    if model.traj_cell_types is not None:
        np.save(ct_path, model.traj_cell_types)
    elif os.path.exists(ct_path):
        os.remove(ct_path)

    print(f"[infer_network_structure] Successfully saved network inference results to {cardamom_dir}")


if __name__ == "__main__":
   main(sys.argv[1:])
