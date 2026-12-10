"""
infer_network_simul.py
----------------------
Adapt inferred network parameters for simulation.

Loads the inferred network structure and adapts parameters to enable
simulation of gene expression dynamics. Handles reference network loading
and parameter transformation for downstream simulation steps.

Usage:
    python infer_network_simul.py -i <project_path> [--stimulus <float>] [--prior <float>]
(proliferation_mlp with simulate_with_proliferation or protein_dilution: trains the proliferation MLP; model_parameters
sheet)

Required input files:
    - Data/data_<split>.h5ad: count matrix with temporal information
    - cardamom/inter.npy, basal.npy: inferred network parameters
    - cardamom/mixture_parameters.npy, mixture_transit_nodes.npy: burst kinetics parameters, transition levels
    - cardamom/modes_final.npy: final basins of the real cells (levels), from infer_network_structure
    - cardamom/gates_final.npz (multiome): gates of the final joint basins, from infer_network_structure
    - cardamom/destination_targets.npz: targets of the real cells other than their levels (transit_destination_targets,
      multiome), from infer_network_structure
    - cardamom/ref_network.csv: optional reference network (tab-separated)

Output files:
    - cardamom/basal_simul.npy, inter_simul.npy: simulation-ready parameters
    - cardamom/basal_t_simul.npy, inter_t_simul.npy: temporal parameters
    - cardamom/importance_simul.npy: signed importance of each regulation of the simulation network (reports)
    - cardamom/ratios.npy: parameter ratios
    - cardamom/degradations_temporal.npy: temporal degradation rates
    - cardamom/data_prot_ref.npy: unitary reference proteins of the refine SDE (ODE, protein-only PDMP with
      inference_mrnas_direct), those of the simulations and of the proliferation MLP, if any
    - cardamom/data_state_rates.npz: birth and death rates of the trajectory states, consistent with the net growth
      of the states (R_opt of fit_network, or the prior net rates: use_recomputed_proliferation) and closest to the
      prior ones (used for the dilution here and in the simulations, and as
      targets of the birth / death heads of the proliferation MLP)
"""
import sys; sys.path += ['../']
import numpy as np
from CardamomOT.inference.integration import load_dispersions
from CardamomOT import (NetworkModel as NetworkModel_beta, load_state_growth, read_stimulus_targets, stimulus_target_mask,
                        load_network_array)
from CardamomOT.inputs import input_dir
from CardamomOT.inference import signed_floor
from CardamomOT.run_options import parse_step_options, settings, configure
from CardamomOT.config import inference_schedule
from CardamomOT.schedules import sample_names
import anndata as ad
import pandas as pd
import os
import torch

verb = 1

def main(argv):
    """
    Adapt inferred network parameters for simulation.

    Args:
        argv: Command-line arguments (-i <project> and the options of run_options.STEP_OPTIONS).
    """
    opts = parse_step_options(argv, 'infer_network_simul', __doc__)
    p = opts.p
    split = settings(opts).split

    # Load gene expression data
    data_path = os.path.join(p, 'Data', 'data_{}.h5ad'.format(split))
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found at {data_path}")
        adata = ad.read_h5ad(data_path)
        print(f"[infer_network_simul] Loaded data from {data_path}")
    except FileNotFoundError as e:
        print(f"[infer_network_simul] Error: {e}")
        sys.exit(1)

    # ─── LOAD STIMULUS SCHEDULE (optional) ──────────────────────────────
    # Rows on the timepoints of the data, by their time when the workbook gives it
    sched_path = os.path.join(input_dir(p), 'stimulus_schedule_inference.txt')
    stim_sched = inference_schedule(input_dir(p), adata.obs['time'].values)
    if stim_sched is not None:
        print(f"[infer_network_simul] Loaded stimulus schedule from {sched_path}")
    else:
        print("[infer_network_simul] No stimulus schedule found, using default")

    # ─── DETECT n_stimuli FROM SCHEDULE ─────────────────────────────────
    _stim_arr = np.asarray(stim_sched) if stim_sched is not None else None
    n_stimuli = int(_stim_arr.shape[1]) if (_stim_arr is not None and _stim_arr.ndim == 2) else 1
    print(f"[infer_network_simul] n_stimuli detected: {n_stimuli}")

    model = NetworkModel_beta(adata.shape[1], n_stimuli=n_stimuli)
    configure(model, opts)  # workbook, then the command-line options
    print(f"[infer_network_simul] stimulus={model.stimulus}, prior_network_pen={model.prior_network_pen}")

    # Load inferred network parameters
    print("[infer_network_simul] Loading inferred network parameters...")
    try:
        model.d = np.load(os.path.join(p, 'cardamomOT', 'degradations.npy'))
        model.basal = load_network_array(os.path.join(p, 'cardamomOT', 'basal.npy'))
        model.inter = load_network_array(os.path.join(p, 'cardamomOT', 'inter.npy'))
        model.a = np.load(os.path.join(p, 'cardamomOT', 'mixture_parameters.npy'))
        model.c_levels = load_dispersions(os.path.join(p, 'cardamomOT'))  # rates per level (dispersion per mode), if any
        model.transit_nodes = np.load(os.path.join(p, 'cardamomOT', 'mixture_transit_nodes.npy'))
        gate_path = os.path.join(p, 'cardamomOT', 'gates_final.npz')  # multiome: gates of the final joint basins
        if os.path.exists(gate_path):
            # Multiome: joint states, regions and fragments, chromatin network of infer_network_structure
            from CardamomOT.multiome import attach_atac, load_chromatin_regions, load_joint_states
            model.set_joint_states(load_joint_states(os.path.join(p, 'cardamomOT'), list(adata.var_names),
                                                     model.n_stimuli), adata.n_obs, adata.shape[1] + model.n_stimuli)
            regions = load_chromatin_regions(os.path.join(p, 'cardamomOT'))
            if model.joint_states and regions is not None:
                atac = attach_atac(model, adata, p, verb=False)
                from CardamomOT.multiome.mixture import with_fragments
                model.chrom_regions = with_fragments(regions, atac)
                model.load_chrom_net(os.path.join(p, 'cardamomOT'))
            with np.load(gate_path) as z:  # gates of the final joint basins (after set_joint_states)
                model.cell_gates, model.cell_gates_soft = z['hard'], z['soft']
        model.modes = np.load(os.path.join(p, 'cardamomOT', 'modes_final.npy'))  # final basins (fit_network)
        model.prot = np.load(os.path.join(p, 'cardamomOT', 'data_prot.npy'))
        # Observed proteins (rescaled by infer_network_structure): references of the free-running fit, also for the ODE
        model.proteins_observed = os.path.exists(os.path.join(p, 'Data', 'data_prot.h5ad'))
        model.rna = np.load(os.path.join(p, 'cardamomOT', 'data_rna.npy'))
        model.times_data = np.load(os.path.join(p, 'cardamomOT', 'data_times.npy'))
        model.samples_data = np.load(os.path.join(p, 'cardamomOT', 'data_samples.npy'))
        model.load_network_conditions(os.path.join(p, 'cardamomOT'))  # one network per condition, if any
        model.set_gene_mask(adata)  # genes of each sample's condition (select_genes_per_condition), if any
        valid_path = os.path.join(p, 'cardamomOT', 'data_traj_valid.npy')
        model.traj_valid = np.load(valid_path) if os.path.exists(valid_path) else None
        model.kon_theta = np.load(os.path.join(p, 'cardamomOT', 'data_kon_theta.npy'))
        model.kon_beta = np.load(os.path.join(p, 'cardamomOT', 'data_kon_beta.npy'))
        model.alpha = np.load(os.path.join(p, 'cardamomOT', 'alpha.npy'))
        ct_path = os.path.join(p, 'cardamomOT', 'data_cell_types.npy')
        if os.path.exists(ct_path):
            cell_types = np.load(ct_path)
            if len(cell_types) == len(model.times_data):
                model.traj_cell_types = cell_types
        # Real cell behind each state and per-cell birth rates (dilution of the proteins)
        idx_path_ = os.path.join(p, 'cardamomOT', 'data_traj_real_idx.npy')
        if os.path.exists(idx_path_):
            model.traj_real_idx = np.load(idx_path_)
        soft_path = os.path.join(p, 'cardamomOT', 'soft_modes.npz')
        if os.path.exists(soft_path):  # one_hot_probas = False: targets of refine_network_degradations
            soft = np.load(soft_path)
            model.modes_soft = soft['modes_soft']
            model.posteriors_soft = soft['posteriors_soft'].astype(float)
        dest_path = os.path.join(p, 'cardamomOT', 'destination_targets.npz')
        if os.path.exists(dest_path):  # targets of the levels (destination, chromatin), from infer_network_structure
            dest = np.load(dest_path)
            model.modes_target = dest['modes_target']
            model.level_targets = dest['level_targets'].astype(float)
            model.modes_soft_target = dest['modes_soft_target'] if 'modes_soft_target' in dest else None
        model._load_ot_constraints(adata)
        model.set_real_cells(adata)  # observed modes and mRNA compared with the free-running fit
        # Per-sample schedules and source rates of the intervals, as in fit_network
        model.set_sample_names(sample_names(adata))
        model._stim_schedule = model._build_stimulus_schedule(np.sort(np.unique(model.times_data)), stim_sched)
        model._set_interval_rates(adata.obs['time'].values.astype(float) if 'time' in adata.obs
                                  else np.zeros(adata.n_obs),
                                  adata.obs['dataset_id'].astype(str).to_numpy(dtype=object) if 'dataset_id' in adata.obs
                                  else np.full(adata.n_obs, '0'))
        # Net growth of the states: R_opt of the growth pass, or the prior rates (use_recomputed_proliferation)
        model.R_states = load_state_growth(os.path.join(p, 'cardamomOT'), model.use_recomputed_proliferation)
        if model.R_states is not None:
            print("[infer_network_simul] Loaded the net growth of the states ("
                  + ("R_opt of the growth pass" if model.use_recomputed_proliferation else "prior rates") + ")")
        print("[infer_network_simul] Successfully loaded all network parameters")
    except FileNotFoundError as e:
        print(f"[infer_network_simul] Error: Missing parameter file: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[infer_network_simul] Error loading parameters: {e}")
        sys.exit(1)

    # Load reference network if available
    G_tot = model.inter.shape[-1]   # inter: ([n_samples,] G_tot, G_tot)
    ns = model.n_stimuli
    genes_only = [g.upper() for g in adata.var_names]   # no stimulus prefix
    model.ref_network = np.ones((G_tot, G_tot))
    ref_path = os.path.join(p, 'cardamomOT', 'ref_network.csv')
    if os.path.exists(ref_path):
        print(f"[infer_network_simul] Loading reference network from {ref_path}")
        try:
            ref_df = pd.read_csv(ref_path, index_col=0)
            ref_df.columns = ref_df.columns.astype(str)
            ref_df.index = ref_df.index.astype(str)
            # CSV contains only genes (no stimulus rows/cols)
            common_genes = [g for g in genes_only if g in ref_df.index]
            if common_genes:
                sub_df = ref_df.loc[common_genes, [c for c in common_genes if c in ref_df.columns]]
                print(f"[infer_network_simul] ref_network gene block = {sub_df.shape}")
                ref_mat = sub_df.to_numpy()  # signed: |v| > 1 forces the edge sign
                row_idxs = [ns + genes_only.index(g) for g in sub_df.index]
                col_idxs = [ns + genes_only.index(g) for g in sub_df.columns]
                for ii, ri in enumerate(row_idxs):
                    model.ref_network[ri, col_idxs] = ref_mat[ii, :]
                print(f"[infer_network_simul] Incorporated reference network with {len(common_genes)} genes")
            else:
                print("[infer_network_simul] Warning: no common genes found between CSV and data")
        except Exception as e:
            print(f"[infer_network_simul] Warning: Could not load reference network: {e}")
    else:
        print("[infer_network_simul] No reference network found, using inferred network only")

    # Effects of the inference stimuli on the net rate (perturbation_inference, RATEk): kept in the growth targets and
    # learned by the proliferation MLP from its stimulus inputs (file of an earlier version, if any, removed)
    stim_pkl = os.path.join(p, 'cardamomOT', 'stimulus_rates.pkl')
    if os.path.exists(stim_pkl):
        os.remove(stim_pkl)

    model.ref_network = signed_floor(model.ref_network, model.prior_network_pen)  # keeps signed priors
    model.ref_network[:ns, :] = model.stimulus
    # Possible targets of the stimuli (STIMk of the row all of perturbation_inference)
    model.stimulus_targets = stimulus_target_mask(read_stimulus_targets(input_dir(p)),
                                                  list(adata.var_names), ns)
    model._apply_stimulus_targets()
    # Information prior of the regulators, as in fit_network (posteriors of the mixture on the same cells)
    if model.regulator_information_penalty:
        model.compute_regulator_information(adata, proba=np.load(os.path.join(p, 'cardamomOT', 'proba_init.npy')))
    model.ref_network = model.information_prior(model.ref_network)

    # ─── LOAD INTER_SIMUL_REF (optional) ────────────────────────────────
    # Data/inter_simul_ref.npy or .csv — used as inter_ref in
    # refine_network_degradations (with final=0) instead of self.inter.
    # CSV: gene names in index/columns → named mapping; no gene names → positional
    # (assumes same gene order as adata.var_names, emits a warning).
    stim_labels = ['Stimulus'] if ns == 1 else [f'Stimulus_{i}' for i in range(ns)]
    genes_list = stim_labels + genes_only
    n_genes = G_tot - ns

    _sr_npy = os.path.join(p, 'Data', 'inter_simul_ref.npy')
    _sr_csv = os.path.join(p, 'Data', 'inter_simul_ref.csv')

    if os.path.exists(_sr_npy):
        arr_sr = np.load(_sr_npy)
        model.inter_simul_ref = arr_sr
        print(f"[infer_network_simul] Loaded inter_simul_ref from {_sr_npy} shape={arr_sr.shape} "
              f"— will be used as inter_ref with final=0")
    elif os.path.exists(_sr_csv):
        try:
            df_sr = pd.read_csv(_sr_csv, index_col=0)
            df_sr.columns = df_sr.columns.astype(str).str.upper()
            df_sr.index = df_sr.index.astype(str).str.upper()
            common_sr = [g for g in df_sr.index if g in genes_list]
            if common_sr:
                arr_sr = np.zeros((G_tot, G_tot))
                for row_g in common_sr:
                    for col_g in [c for c in df_sr.columns if c in genes_list]:
                        arr_sr[genes_list.index(row_g), genes_list.index(col_g)] = df_sr.loc[row_g, col_g]
                model.inter_simul_ref = arr_sr
                print(f"[infer_network_simul] Loaded inter_simul_ref from {_sr_csv} "
                      f"({len(common_sr)} genes matched) — will be used as inter_ref with final=0")
            else:
                # Positional fallback: no gene names recognised
                def _is_float(s):
                    try:
                        float(str(s).strip())
                        return True
                    except ValueError:
                        return False
                raw = pd.read_csv(_sr_csv, header=None, dtype=str)
                data = raw.values
                r0 = [str(v).strip() for v in data[0]]
                has_header = (not r0[0]) or not all(_is_float(v) for v in r0 if v)
                sr = 1 if has_header else 0
                if has_header and not r0[0]:
                    has_idx = True
                else:
                    c0 = [str(v).strip() for v in data[sr:, 0]]
                    has_idx = not all(_is_float(v) for v in c0 if v)
                sc = 1 if has_idx else 0
                vals = data[sr:, sc:].astype(float)
                if vals.shape == (G_tot, G_tot):
                    arr_sr = vals
                elif vals.shape == (n_genes, n_genes):
                    arr_sr = np.zeros((G_tot, G_tot))
                    arr_sr[ns:ns + n_genes, ns:ns + n_genes] = vals
                else:
                    print(
                        f"[infer_network_simul] ERROR: Data/inter_simul_ref.csv has no recognisable "
                        f"gene names and its shape {vals.shape} is inconsistent with {n_genes} genes "
                        f"(expected {n_genes}×{n_genes} without stimulus or {G_tot}×{G_tot} with "
                        f"stimulus). Add gene names as row/column headers or provide a matrix of the "
                        f"correct size."
                    )
                    arr_sr = None
                if arr_sr is not None:
                    import warnings as _warnings
                    _warnings.warn(
                        "Data/inter_simul_ref.csv has no gene names — assuming positional order "
                        "matches adata.var_names.",
                        UserWarning, stacklevel=2
                    )
                    print(
                        f"[infer_network_simul] WARNING: Data/inter_simul_ref.csv has no gene names "
                        f"— assuming gene order matches adata.var_names."
                    )
                    model.inter_simul_ref = arr_sr
                    print(f"[infer_network_simul] Loaded inter_simul_ref (positional) shape={arr_sr.shape} "
                          f"— will be used as inter_ref with final=0")
        except Exception as e:
            print(f"[infer_network_simul] Warning: could not load inter_simul_ref.csv: {e}")
    else:
        print("[infer_network_simul] No inter_simul_ref found in Data/, using inferred inter as reference")

    # Adapt parameters for simulation
    print("[infer_network_simul] Adapting parameters for simulation...")
    model.refine_network_degradations(stimulus_schedule=stim_sched)
    print("[infer_network_simul] Parameter adaptation completed")

    # Save adapted parameters
    cardamom_dir = os.path.join(p, 'cardamomOT')
    try:
        np.save(os.path.join(cardamom_dir, 'basal_simul'), model.basal)
        np.save(os.path.join(cardamom_dir, 'inter_simul'), model.inter)
        np.save(os.path.join(cardamom_dir, 'basal_t_simul'), model.basal_t)
        np.save(os.path.join(cardamom_dir, 'inter_t_simul'), model.inter_t)
        # Signed importance of each regulation of the simulation network (network shown in the reports)
        if model.importance_simul is not None:
            np.save(os.path.join(cardamom_dir, 'importance_simul'), model.importance_simul)
        stim_names = ['Stimulus'] if ns == 1 else [f'Stimulus_{i}' for i in range(ns)]
        model.save_network_conditions(cardamom_dir, gene_names=stim_names + list(adata.var_names), suffix='_simul')
        np.save(os.path.join(cardamom_dir, 'ratios'), model.ratios)
        np.save(os.path.join(cardamom_dir, 'degradations_temporal.npy'), model.d_t)
        if model._spec_grn() is not None:  # edge thresholds of the exact Herbach targets, learned again by a refit
            from CardamomOT.inference.sigma import save_sigma_spec_grn
            save_sigma_spec_grn(cardamom_dir, model._spec_grn())
        model.save_state_rates(cardamom_dir)  # birth / death of the states (consistent with R_states): dilution of the simulations
        model.save_prot_ref(cardamom_dir)  # unitary reference proteins of the simulations and of the MLP, if any
        model.save_chrom_net(cardamom_dir, simul=True)  # multiome: chromatin network of the refinement, if any
        # Proliferation model of an earlier run (single or per condition) removed before saving the new one
        import glob
        for f in glob.glob(os.path.join(cardamom_dir, 'prolif_network*.pt')) + [
                os.path.join(cardamom_dir, n) for n in ('prolif_network_n_proteins.npy', 'prolif_network_conditions.json',
                                                         'prolif_network_diagnostics.json')]:
            if os.path.exists(f):
                os.remove(f)
        if model.prolif_network is not None:
            from CardamomOT.inference.proliferations import ConditionProliferation
            if isinstance(model.prolif_network, ConditionProliferation):
                model.prolif_network.save(cardamom_dir)  # one MLP per condition (ProliferationMLP_per_condition)
            else:
                torch.save(model.prolif_network.state_dict(), os.path.join(cardamom_dir, 'prolif_network.pt'))
                np.save(os.path.join(cardamom_dir, 'prolif_network_n_proteins'),
                        np.array([model.prolif_network.net[0].in_features]))
            diag = getattr(model.prolif_network, 'diagnostics', None)
            if diag is not None:
                import json
                with open(os.path.join(cardamom_dir, 'prolif_network_diagnostics.json'), 'w') as fh:
                    json.dump(diag, fh, indent=1)
            print("[infer_network_simul] Saved proliferation network to prolif_network.pt")
        print(f"[infer_network_simul] Successfully saved adapted parameters to {cardamom_dir}")
    except Exception as e:
        print(f"[infer_network_simul] Error saving parameters: {e}")
        sys.exit(1)

if __name__ == "__main__":
   main(sys.argv[1:])
