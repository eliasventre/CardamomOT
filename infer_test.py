"""
infer_test.py
-------------
Infer trajectories and simulate on test set using pre-learned model parameters.

Held-out validation with everything learned on the training cells kept fixed:
1. basins of the test cells from the training mixture parameters (per sample): one EMD per gene with the
   masses of the test cells (force_basins), the network term of the training basin update
   replaced by a logistic regression of the final training basins (basins_final.npy) on the mixture probabilities;
2. protein trajectories in a single pass with the core network fixed (inter.npy / basal.npy): OT couplings
   with the final training regularization (n_iter_inference.npy), the alpha of each state copied from the
   nearest training state of the same time and sample (alpha.npy, data_prot.npy, data_kon_beta.npy);
3. trajectories and kon_theta recomputed with the simulation network (*_simul.npy), then
   simulation from the test cells at the first timepoint;
4. the arrays of the test stages (kon, trajectories, simulation, test cell behind each state; multiome: levels of the
   joint basins, chromatin of the simulation), from which check_test_to_train.py draws the counts and fragments
   compared to Data/data_test.h5ad, as check_sim_to_data.py for the training cells.
Per-sample parameters (mixtures, basals) are routed to the cells of each sample, never averaged.
Stimuli: stimulus_test_schedule (per-sample rows), else the inference schedule.

Samples with remove_from_inference (perturbation_inference) are validated separately: simulation from the
first-timepoint training states of their reference_sample (default: the largest training sample), with that
sample's mixture and basal and the removed sample's test schedule (e.g. an untreated control measured at a
single time), saved as cardamomOT/adata_sim_validation_<sample>_stim*_prior*.h5ad and compared to its cells
in the report (section 6).

Usage:
    python infer_test.py -i <project_path> [--stimulus <float>] [--prior <float>] [--force-basins <float>]
                         [--temporal-basins <0|1>]

Required input files (from training pipeline):
    - Data/data_test.h5ad: test count matrix with temporal information
    - cardamomOT/mixture_parameters.npy, mixture_transit_nodes.npy: mixture model parameters
    - cardamomOT/inter.npy, basal.npy: core inferred network (used for infer_test)
    - cardamomOT/basins_final.npy, proba_init.npy, alpha.npy, data_prot.npy, data_kon_beta.npy, data_times.npy,
      data_samples.npy, data_traj_valid.npy: training basins and trajectories
    - cardamomOT/basal_simul.npy, inter_simul.npy: adapted network parameters
    - cardamomOT/basal_t_simul.npy, inter_t_simul.npy: temporal network parameters
    - cardamomOT/ratios.npy, degradations.npy, degradations_temporal.npy: kinetics

Output files:
    - cardamomOT/data_prot_test.npy: protein trajectories for test cells
    - cardamomOT/data_rna_test.npy: RNA trajectories for test cells
    - cardamomOT/data_times_test.npy, data_samples_test.npy: trajectory metadata
    - cardamomOT/data_kon_beta_test.npy, data_kon_theta_test.npy: kon parameters
    - cardamomOT/data_prot_simul_test.npy, data_kon_simul_test.npy: simulations
    - cardamomOT/simulation_times_test.npy: simulation timepoints
    - cardamomOT/data_traj_real_idx_test.npy: test cell behind each trajectory state; mixture_parameters_test.npy: the
      mixtures routed to the test samples
    - cardamomOT/chrom_levels_test.npy, data_chrom_simul_test.npy (multiome): levels of the joint basins of the test
      cells, chromatin of the test simulation

Multiome (chromatin_mixture.npz): the joint states (u, c) of the test cells come from their joint posteriors under the
training mixture (masses of the test cells per time, EMD basins), the single pass uses the chromatin network of
infer_network_structure with the scales of its term at the last iteration (chrom_context.npz), and the kon of the
network of the genes with regions is gated by the chromatin network at the proteins of the states.
"""
import sys; sys.path += ['../']
import os
import pickle
import numpy as np
import anndata as ad
import pandas as pd
from CardamomOT.inference.depth_model import nb_numpy_params
from CardamomOT import NetworkModel as NetworkModel_beta, find_data_file, load_network_array, load_simul_parameters
from CardamomOT.inputs import input_dir, removed_samples
from CardamomOT.inference.integration import nb_cell_parameters, load_dispersions, dispersion_factor
from CardamomOT.inference.seeding import common_uniforms, common_nb
from CardamomOT.run_options import parse_step_options, settings, configure
from CardamomOT.config import n_inference_stimuli
from CardamomOT.schedules import StimulusSchedule, sample_names, test_pass_rows, held_out_schedule


def main(argv):
    """
    Infer test-set trajectories and produce all comparison AnnData objects.

    Args:
        argv: Command-line arguments (--input).
    """
    opts = parse_step_options(argv, 'infer_test', __doc__)
    p = opts.p
    cardamom_dir = os.path.join(p, 'cardamomOT')

    # ─── LOAD TEST DATA ──────────────────────────────────────────────────
    data_path = os.path.join(p, 'Data', 'data_test.h5ad')
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Test data file not found at {data_path}")
        adata = ad.read_h5ad(data_path)
        print(f"[infer_test] Loaded test data from {data_path}")
        print(f"[infer_test] Dataset: {adata.shape[0]} cells, {adata.shape[1]} genes")
    except FileNotFoundError as e:
        print(f"[infer_test] Error: {e}")
        sys.exit(1)
    if 'time' not in adata.obs:
        print("[infer_test] Error: data_test.h5ad has no obs['time']")
        sys.exit(1)

    # Samples removed from the inference (perturbation_inference): validation pass; the others: test pass
    removed, refs = ([], {})
    if 'dataset_id' in adata.obs:
        removed, refs = removed_samples(p, present=adata.obs['dataset_id'].astype(str).unique())
    is_removed = (adata.obs['dataset_id'].astype(str).isin(removed).to_numpy() if removed
                  else np.zeros(adata.n_obs, dtype=bool))
    adata_removed = adata[is_removed].copy()
    adata = adata[~is_removed].copy()

    if adata.n_obs and len(np.unique(adata.obs['time'])) > 1:
        test_pass(p, opts, adata, cardamom_dir, removed)
    elif adata.n_obs:
        print("[infer_test] Warning: held-out cells of the training samples at a single timepoint: test pass skipped")
    if removed:
        validation_pass(p, opts, adata_removed, removed, refs, cardamom_dir)
    elif not adata.n_obs or len(np.unique(adata.obs['time'])) <= 1:
        print("[infer_test] Error: no held-out cells over several timepoints and no sample removed from the inference")
        sys.exit(1)
    print("[infer_test] Test set inference and simulation completed successfully")


def test_pass(p, opts, adata, cardamom_dir, removed=()):
    """Trajectories and simulation of the held-out cells of the training samples (network fixed)."""
    times_obs = adata.obs['time'].values
    print(f"[infer_test] Test pass: {adata.n_obs} cells, timepoints {sorted(np.unique(times_obs))}")

    # ─── STIMULUS SCHEDULES ──────────────────────────────────────────────
    # Held-out cells: stimulus_test_schedule (per sample), else the inference schedule; also for the simulation
    n_stimuli = n_inference_stimuli(input_dir(p))
    # Without a test schedule, the inference one is carried from the inference times to the test ones
    inference_times = np.unique(np.load(os.path.join(cardamom_dir, 'data_times.npy')))
    # (the same as the state rates of these cells in get_proliferation_rates, schedules.test_pass_schedule)
    stim_sched, test_overrides = test_pass_rows(p, n_stimuli, times_obs, inference_times, removed)
    stim_sched_simul = stim_sched

    # ─── INITIALIZE MODEL AND LOAD TRAINING PARAMETERS ──────────────────
    model = NetworkModel_beta(adata.shape[1], n_stimuli=n_stimuli)
    configure(model, opts)  # workbook, then the command-line options
    print(f"[infer_test] Initialized model with {adata.shape[1]} genes, "
          f"stimulus={model.stimulus}, prior_network_pen={model.prior_network_pen}, "
          f"force_basins={model.force_basins}, temporal_basins={model.temporal_basins}")

    try:
        model.a = np.load(os.path.join(cardamom_dir, 'mixture_parameters.npy'))
        model.c_levels = load_dispersions(cardamom_dir)  # rates per level (dispersion per mode), if any
        model.transit_nodes = np.load(os.path.join(cardamom_dir, 'mixture_transit_nodes.npy'))
        model.d = np.load(os.path.join(cardamom_dir, 'degradations.npy'))
        pi_init_path = os.path.join(cardamom_dir, 'pi_init.pkl')
        if os.path.exists(pi_init_path):
            with open(pi_init_path, 'rb') as f:
                model.pi_init = pickle.load(f)
            print(f"[infer_test] Loaded pi_init (training mode proportions) from {pi_init_path}")
        print(f"[infer_test] Loaded mixture and degradation parameters")
    except FileNotFoundError as e:
        print(f"[infer_test] Error: Missing mixture parameter file: {e}")
        sys.exit(1)

    # ─── TRAINING SAMPLES OF THE TEST CELLS (per-sample parameters) ────────
    # Per-sample arrays follow the sorted dataset_id of the training cells; keep the test samples' rows
    test_ids = np.sort(adata.obs['dataset_id'].unique()) if 'dataset_id' in adata.obs else np.array([0])
    train_ids = test_ids
    train_path = os.path.join(p, 'Data', 'data_train.h5ad')
    if os.path.exists(train_path) and 'dataset_id' in adata.obs:
        train_ids = np.sort(ad.read_h5ad(train_path, backed='r').obs['dataset_id'].unique())
    missing_s = [s for s in test_ids if s not in set(train_ids)]
    if missing_s:
        print(f"[infer_test] Error: test samples {missing_s} absent from the training cells")
        sys.exit(1)
    rows_s = [int(np.flatnonzero(train_ids == s)[0]) for s in test_ids]
    # Per-sample schedules of the held-out cells (sample indices follow the sorted test samples)
    model._stim_overrides = test_overrides
    model.set_sample_names(test_ids)

    def _sample_rows(arr, axis=0):
        # Rows of the test samples when arr has one entry per training sample along axis
        arr = np.asarray(arr)
        if arr.ndim > axis and arr.shape[axis] == len(train_ids) and len(train_ids) > 1:
            return np.take(arr, rows_s, axis=axis)
        return arr

    if model.a.ndim == 3:
        model.a = _sample_rows(model.a)
        model.transit_nodes = _sample_rows(model.transit_nodes)

    # ─── LOAD CORE NETWORK (raw CardamomOT infer_network output) ────────────
    # inter.npy / basal.npy are the main result of CardamomOT inference and
    # are used for trajectory coupling on test cells.  The "simul" variants are
    # post-processed versions adapted for simulation and are loaded separately.
    try:
        inter_core = load_network_array(os.path.join(cardamom_dir, 'inter.npy'))
        basal_core = load_network_array(os.path.join(cardamom_dir, 'basal.npy'))
        print(f"[infer_test] Loaded core inferred network (inter.npy, basal.npy)")
    except FileNotFoundError:
        print(f"[infer_test] Warning: core network files (inter.npy / basal.npy) not found; "
              f"falling back to simul parameters for trajectory inference")
        inter_core = None
        basal_core = None

    # ─── LOAD POST-PROCESSING SIMULATION PARAMETERS ─────────────────────────
    try:
        prm = load_simul_parameters(cardamom_dir)  # outputs of infer_network_simul
        basal_simul, inter_simul = prm['basal'], prm['inter']
        basal_t_simul, inter_t_simul = prm['basal_t'], prm['inter_t']
        ratios, d_t = prm['ratios'], prm['d_t']
        print(f"[infer_test] Loaded post-processing simulation parameters")
    except FileNotFoundError as e:
        print(f"[infer_test] Error: Missing simulation parameter file: {e}")
        sys.exit(1)

    # ─── SET CORE NETWORK FOR TRAJECTORY INFERENCE ──────────────────────────
    # infer_test uses the raw inferred network (inter/basal), not the simul ones;
    # basal (n_samples, G_tot): rows of the test samples
    def _inter_rows(arr, axis=0):
        # Per-sample interactions (network conditions: one more axis) take the test samples' rows too
        return _sample_rows(arr, axis) if np.ndim(arr) == 3 + axis else arr

    if inter_core is not None and basal_core is not None:
        model.basal = _sample_rows(basal_core)
        model.inter = _inter_rows(inter_core)
    else:
        model.basal = _sample_rows(basal_simul)
        model.inter = _inter_rows(inter_simul)
    basal_simul = _sample_rows(basal_simul)
    basal_t_simul = _sample_rows(basal_t_simul, axis=1)  # (T-1, n_samples, G_tot)
    inter_simul = _inter_rows(inter_simul)
    inter_t_simul = _inter_rows(inter_t_simul, axis=1)   # (T-1, [n_samples,] G_tot, G_tot)
    # Kinetics per network condition (stored per sample): rows of the test samples too
    if np.ndim(d_t) == 4:
        d_t = _sample_rows(d_t, axis=2)                   # (T-1, 2, n_samples, G_tot)
    if np.ndim(ratios) == 3:
        ratios = _sample_rows(ratios, axis=1)             # (T-1, n_samples, G_tot)

    # Context of the last training iteration (regularization, mode-to-mode OT weight, basin probability weight)
    it_path = os.path.join(cardamom_dir, 'n_iter_inference.npy')
    context = None
    if os.path.exists(it_path):
        it_saved = np.atleast_1d(np.load(it_path)).astype(float)
        n_reg = int(it_saved[0])
        context = {'n_iter_reg': n_reg, 'weight_init': it_saved[1] if len(it_saved) > 1 else 0.0,
                   'weight_prob': it_saved[2] if len(it_saved) > 2 else max(.96**(n_reg - 1), .1),
                   'reg_factor': it_saved[3]}
    else:
        print("[infer_test] Warning: n_iter_inference.npy not found (older run): "
              f"context of iteration {model.min_n_loops}")

    # Training arrays of the single-pass test inference (basin calibration, alphas of the nearest states)
    train = load_train_arrays(p, cardamom_dir, train_ids if 'dataset_id' in adata.obs else None)

    # d_t and ratios are needed by estimate_trajectories inside infer_test
    model.ratios = ratios
    model.d_t = d_t
    model.train_times = np.sort(np.unique(train['times_data']))  # intervals of d_t (transferred to the test times)

    # Set ref_network (all ones = no structural prior for test)
    G_tot = adata.shape[1] + model.n_stimuli
    model.ref_network = np.ones((G_tot, G_tot))

    # Build stimulus schedule
    times_unique = np.sort(np.unique(times_obs))
    model._stim_schedule = model._build_stimulus_schedule(times_unique, stim_sched)

    # ─── LOAD OPTIONAL PER-SAMPLE KO/OV PRIOR ───────────────────────────
    basal_ref_test = None
    kov_path = os.path.join(input_dir(p), 'KO_OV_inference.txt')
    if os.path.exists(kov_path) and 'dataset_id' in adata.obs:
        try:
            ns = model.n_stimuli
            G_tot_test = adata.shape[1] + ns
            stim_labels = ['Stimulus'] if ns == 1 else [f'Stimulus_{i}' for i in range(ns)]
            genes_only = [g.upper() for g in adata.var_names]

            df_kov = pd.read_csv(kov_path, sep='\t', dtype=str).fillna('')
            df_kov.columns = [c.strip().upper() for c in df_kov.columns]
            if 'DATASET_ID' in df_kov.columns:
                df_kov = df_kov.rename(columns={'DATASET_ID': 'SAMPLE_ID'})

            unique_samples = np.sort(adata.obs['dataset_id'].unique())
            n_samp = len(unique_samples)
            sample_to_idx = {str(s): i for i, s in enumerate(unique_samples)}

            basal_ref_test = np.zeros((n_samp, G_tot_test))

            def _parse_genes(cell):
                if not cell or cell in ('0', 'nan', 'NAN'):
                    return []
                return [g.strip().upper() for g in cell.split(',') if g.strip()]

            for _, row in df_kov.iterrows():
                sid = str(row.get('SAMPLE_ID', '')).strip()
                if sid not in sample_to_idx:
                    continue
                s_idx = sample_to_idx[sid]
                for gene in _parse_genes(row.get('KO', '')):
                    if gene in genes_only:
                        gi = ns + genes_only.index(gene)
                        basal_ref_test[s_idx, gi] = -100.0
                for gene in _parse_genes(row.get('OV', '')):
                    if gene in genes_only:
                        gi = ns + genes_only.index(gene)
                        basal_ref_test[s_idx, gi] = 100.0
            print(f"[infer_test] Loaded per-sample KOV prior from {kov_path}")
        except Exception as e:
            print(f"[infer_test] Warning: could not load KO_OV_inference.txt: {e}")
            basal_ref_test = None

    # ─── LOAD OPTIONAL TRANSITION RATES ─────────────────────────────────
    from CardamomOT.inputs import load_transition_rates, load_transition_effects
    transition_rates_test = load_transition_rates(p)  # {'default': matrix or None, dataset_id: matrix}, or None
    transition_effects = load_transition_effects(p)   # TRANSk of perturbation_inference
    if transition_rates_test is not None:
        _m = transition_rates_test
        print(f"[infer_test] Loaded transition rates: " + (f"shape={_m.shape}" if hasattr(_m, 'shape') else
              "default " + ('yes' if _m.get('default') is not None else 'no') + ", own matrix for " +
              (', '.join(k for k in _m if k != 'default') or 'no sample')))

    # ─── MULTIOME: JOINT STATES OF THE TRAINING, FRAGMENTS OF THE TEST CELLS ──
    # Joint states (u, c) of the test cells from their joint posteriors under the training mixture; chromatin network
    # of infer_network_structure and the scales of its term in the transport at the last iteration
    joint = test_joint_inputs(p, model, adata, cardamom_dir)

    # ─── TRAJECTORY INFERENCE ON TEST SET ────────────────────────────────
    # Classifies cells into modes (fixed kz/c) then infers OT couplings with
    # the core inferred network (compute_theta=False, basins updated).
    print(f"[infer_test] Running mixture classification and trajectory inference...")
    try:
        model.infer_test(adata, verb=1, stimulus_schedule=stim_sched,
                         basal_ref=basal_ref_test,
                         transition_rates=transition_rates_test, transition_effects=transition_effects,
                         context=context, train=train, joint=joint)
        print(f"[infer_test] Test trajectory inference completed")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[infer_test] Error during inference: {e}")
        sys.exit(1)

    # ─── RESTORE SIMUL NETWORK FOR POST-PROCESSING ───────────────────────
    # Trajectory couplings were inferred with the core network; now load the
    # post-processed simul parameters so that estimate_trajectories and
    # kon_theta are computed with the simulation network.
    model.basal = basal_simul
    model.inter = inter_simul
    model.basal_t = basal_t_simul
    model.inter_t = inter_t_simul
    model.ratios = ratios
    model.d_t = d_t
    cr_test = getattr(model, 'chrom_regions', None) if joint is not None else None
    model.load_chromatin(cardamom_dir)  # chromatin regions of the simulations, if any
    if getattr(model, 'chrom_regions', None) is not None:
        # Inferred chromatin: level posteriors, fragments and captures of the test cells (joint posteriors of the test
        # pass; without joint states, from their fragments with the training cells of their time as prior)
        cr = model.chrom_regions
        if cr_test is not None:
            model.chrom_regions = dict(cr, **{k: cr_test[k] for k in ('post_c', 'capture', 'Ym')})
        else:
            from CardamomOT.multiome.fragments import Fragments, fragment_posteriors
            fr_t = Fragments(p, list(adata.var_names), copies=model.atac_copies)
            Y_t, q_t = fr_t.cells(adata.obs_names, adata.obs)
            model.chrom_regions = dict(cr, post_c=fragment_posteriors(
                fr_t.mem.loglik(Y_t, q_t, cr['levels']), cr['levels'], cr['post_c'], train['cell_times'],
                adata.obs['time'].to_numpy(dtype=float)))

    # ─── RESTRICTED POST-PROCESSING: ESTIMATE TRAJECTORIES + KON_THETA ──
    # Runs only the estimate_trajectories step (updates protein paths along the
    # inferred OT couplings) and recomputes kon_theta with the simul network.
    # No network inference, MLP training, or degradation update is performed.
    print(f"[infer_test] Running restricted post-processing (estimate_trajectories + kon_theta)...")
    # Net growth of the test states as in the training (R_states, use_recomputed_proliferation): the growth pass, else
    # the prior rates of their real cells (birth / death of the dilution, fit_birth_death_to_growth)
    try:
        model.refine_network_degradations(test=True, stimulus_schedule=stim_sched)
        print(f"[infer_test] Restricted post-processing completed")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[infer_test] Error during restricted post-processing: {e}")
        sys.exit(1)

    # ─── SAVE TRAJECTORY OUTPUTS ─────────────────────────────────────────
    try:
        np.save(os.path.join(cardamom_dir, 'data_prot_test'), model.prot)
        np.save(os.path.join(cardamom_dir, 'data_rna_test'), model.rna)
        np.save(os.path.join(cardamom_dir, 'data_times_test'), model.times_data)
        np.save(os.path.join(cardamom_dir, 'data_samples_test'), model.samples_data)
        np.save(os.path.join(cardamom_dir, 'data_kon_beta_test'), model.kon_beta)
        np.save(os.path.join(cardamom_dir, 'data_kon_theta_test'), model.kon_theta)
        print(f"[infer_test] Saved test trajectory outputs")
    except Exception as e:
        print(f"[infer_test] Error saving trajectory outputs: {e}")
        sys.exit(1)

    real_idx_test = np.asarray(model.traj_real_idx).copy()  # test cell behind each trajectory state

    # ─── SIMULATION TIMES ────────────────────────────────────────────────
    # Simulated at the test timepoints (compared with the test cells); the rates of the training intervals are
    # transferred to them as for times_simulation (train_times)
    sim_times = sorted(np.unique(model.times_data).tolist())
    print(f"[infer_test] Simulation at the test timepoints: {sim_times} (training: {model.train_times.tolist()})")

    # ─── NETWORK SIMULATION ───────────────────────────────────────────────
    # Same simulation as for the training cells: proliferation MLP (branching, birth rate of the dilution)
    if model.simulate_with_proliferation or model.protein_dilution:
        from simulate_network import attach_proliferation
        attach_proliferation(model, p, tag='[infer_test]', branching=model.simulate_with_proliferation)
        from CardamomOT.inference.proliferations import ConditionProliferation
        if isinstance(model.prolif_network, ConditionProliferation) and len(model.prolif_network.sample_cond) == len(train_ids):
            # Conditions of the test samples (their indices follow the sorted test samples)
            model.prolif_network.sample_cond = model.prolif_network.sample_cond[rows_s]
    print(f"[infer_test] Simulating network dynamics on test set...")
    try:
        model.simulate_network(sim_times, stimulus_schedule=stim_sched_simul)
        print(f"[infer_test] Network simulation completed")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[infer_test] Error during simulation: {e}")
        sys.exit(1)

    times_simulation_test = model.times_simul

    try:
        np.save(os.path.join(cardamom_dir, 'data_prot_simul_test'), model.prot)
        np.save(os.path.join(cardamom_dir, 'data_kon_simul_test'), model.kon_theta)
        np.save(os.path.join(cardamom_dir, 'simulation_times_test'), times_simulation_test)
        print(f"[infer_test] Saved simulation outputs")
    except Exception as e:
        print(f"[infer_test] Error saving simulation outputs: {e}")
        sys.exit(1)

    # ─── ARRAYS OF THE TEST STAGES (counts and fragments drawn by check_test_to_train) ──────────
    try:
        np.save(os.path.join(cardamom_dir, 'data_traj_real_idx_test'), real_idx_test)
        np.save(os.path.join(cardamom_dir, 'mixture_parameters_test'), model.a)  # mixtures of the test samples
        # Multiome: levels of the joint basins of the test cells, chromatin of the test simulation
        lv_path = os.path.join(cardamom_dir, 'chrom_levels_test.npy')
        cs_path = os.path.join(cardamom_dir, 'data_chrom_simul_test.npy')
        multi = bool(model.joint_states) and os.path.exists(os.path.join(cardamom_dir, 'chromatin_mixture.npz'))
        for path, arr in ((lv_path, model._region_levels(np.arange(adata.n_obs)) if multi else None),
                          (cs_path, model.chrom_simul if multi else None)):
            if arr is not None:
                np.save(path, arr)
            elif os.path.exists(path):
                os.remove(path)  # of an earlier multiome run
        print("[infer_test] Saved the arrays of the test stages (drawn by check_test_to_train)")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[infer_test] Error saving the arrays of the test stages: {e}")
        sys.exit(1)


def test_joint_inputs(p, model, adata, cardamom_dir):
    """
    Multiome inputs of the test pass (NetworkModel.infer_test, argument joint): joint states of the training and
    regions of the mixture (chromatin_mixture.npz), fragments and captures of the test cells, chromatin network of
    infer_network_structure (chromatin_network.npz) and the ratios of the scales of its term in the transport at the
    last iteration (chrom_context.npz); None without multiome or joint states.
    """
    from CardamomOT.multiome import load_joint_states, load_chromatin_regions
    from CardamomOT.multiome.fragments import Fragments
    if not model.multiome or not os.path.exists(os.path.join(cardamom_dir, 'chromatin_mixture.npz')):
        return None
    states = load_joint_states(cardamom_dir, list(adata.var_names), model.n_stimuli)
    if not states:
        return None
    regions = load_chromatin_regions(cardamom_dir)
    Ym, q = Fragments(p, list(adata.var_names), copies=model.atac_copies).cells(adata.obs_names, adata.obs)
    model.chrom_regions = regions
    net = model.chrom_net if model.load_chrom_net(cardamom_dir) else None
    ratio = {}
    cc = os.path.join(cardamom_dir, 'chrom_context.npz')
    if os.path.exists(cc):
        z = np.load(cc)
        ratio = {(int(a), int(b), int(c)): float(r) for a, b, c, r in zip(z['sample'], z['t_from'], z['t_to'], z['ratio'])}
    print(f"[infer_test] Multiome: {len(states)} genes with chromatin modules, {len(regions['levels'])} modules "
          f"({Ym.shape[1]} member peaks); chromatin network "
          + ("of infer_network_structure" if net is not None else "absent") + f", {len(ratio)} interval scales")
    return dict(states=states, regions=regions, Ym=Ym, q=q, net=net, ratio=ratio)


def load_train_arrays(p, cardamom_dir, train_ids):
    """
    Training arrays used by the test inference (final basins, trajectories, alphas); exits if the run predates
    them or does not match data_train.h5ad.
    """
    names = {'prot': 'data_prot', 'kon_beta': 'data_kon_beta', 'alpha': 'alpha', 'times_data': 'data_times',
             'samples_data': 'data_samples', 'valid': 'data_traj_valid', 'proba_init': 'proba_init',
             'basins_final': 'basins_final'}
    paths = {k: os.path.join(cardamom_dir, v + '.npy') for k, v in names.items()}
    missing = [os.path.basename(v) for v in paths.values() if not os.path.exists(v)]
    train_path = os.path.join(p, 'Data', 'data_train.h5ad')
    if missing or not os.path.exists(train_path):
        print(f"[infer_test] Error: {', '.join(missing) or 'data_train.h5ad'} missing (rerun infer_network_structure)")
        sys.exit(1)
    train = {k: np.load(v) for k, v in paths.items()}
    obs = ad.read_h5ad(train_path, backed='r').obs
    train['cell_times'] = obs['time'].to_numpy(dtype=float)
    if len(train['cell_times']) != train['basins_final'].shape[0]:
        print("[infer_test] Error: training basins do not match data_train.h5ad (rerun infer_network_structure)")
        sys.exit(1)
    train['sample_ids'] = list(np.sort(obs['dataset_id'].unique())) if 'dataset_id' in obs and train_ids is not None else [0]
    # Sample of each training cell: calibration of the test basins on the training cells of the same sample
    train['cell_samples'] = obs['dataset_id'].astype(str).to_numpy() if 'dataset_id' in obs else None
    return train


def _restrict_slots(model, keep):
    """Model trajectories restricted to the slots `keep` (bool (N,)), every timepoint."""
    T = len(np.unique(model.times_data))
    n = len(model.times_data)  # length before any restriction (times_data itself is restricted in the loop)
    for attr in ('prot', 'rna', 'kon_beta', 'kon_theta', 'traj_real_idx', 'R_opt', 'R_prior', 'R_states', 'samples_data',
                 'state_birth', 'state_death', 'state_stim_birth', 'state_stim_death', 'traj_valid', 'times_data'):
        arr = getattr(model, attr, None)
        if arr is not None and np.ndim(arr) >= 1 and len(arr) == n:
            arr = np.asarray(arr)
            setattr(model, attr, arr.reshape((T, -1) + arr.shape[1:])[:, keep].reshape((-1,) + arr.shape[1:]))


def validation_pass(p, opts, adata_rem, removed, refs, cardamom_dir):
    """
    Samples removed from the inference: simulation from the first-timepoint training states of their reference
    sample (its mixture and basal), with their stimulus_test_schedule, compared to their observed cells.
    """
    import copy
    from simulate_network import load_simulation_model
    split = settings(opts).split
    train = ad.read_h5ad(os.path.join(p, 'Data', f'data_{split}.h5ad'))
    names = sample_names(train)
    base, _ = load_simulation_model(p, opts, train, tag='[infer_test]')
    base.c_levels = load_dispersions(os.path.join(p, 'cardamomOT'))  # NB draws: rates per level, if any
    ns = base.n_stimuli
    T_tr = np.sort(np.unique(base.times_data))
    N = int(np.sum(base.times_data == T_tr[0]))
    sd = (np.asarray(base.samples_data).astype(int)[:N] if base.samples_data is not None
          else np.zeros(N, dtype=int))
    counts = train.obs['dataset_id'].astype(str).value_counts() if 'dataset_id' in train.obs else None
    tag = f'stim{base.stimulus}_prior{base.prior_network_pen}'

    for r in removed:
        cells = adata_rem[adata_rem.obs['dataset_id'].astype(str) == r]
        ref = refs.get(r)
        if ref is None:
            ref = str(counts.index[0]) if counts is not None else names[0]
            print(f"[infer_test] Warning: no reference_sample for removed sample {r}: '{ref}' (largest training sample)")
        if ref not in names:
            print(f"[infer_test] Warning: reference sample '{ref}' of {r} not in the training samples: {r} skipped")
            continue
        ref_idx = names.index(ref)
        keep = sd == ref_idx if len(names) > 1 else np.ones(N, dtype=bool)
        if not keep.any():
            print(f"[infer_test] Warning: no training trajectory of sample '{ref}': {r} skipped")
            continue
        m = copy.deepcopy(base)
        _restrict_slots(m, keep)

        # Simulated times: training times up to the last observed time of r, and the observed times of r
        t_obs = np.sort(np.unique(cells.obs['time'].astype(float)))
        sim_times = sorted({float(t) for t in T_tr if t <= t_obs[-1]} | {float(t) for t in t_obs} | {float(T_tr[0])})
        sched = held_out_schedule(p, ns, T_tr, sim_times)  # as the rates of its cells (get_proliferation_rates)
        m._stim_schedule = StimulusSchedule({t: sched.at(t, r) for t in sim_times})
        print(f"[infer_test] Validation of removed sample {r} ({cells.n_obs} cells at {t_obs.tolist()}) from the "
              f"first-timepoint states of '{ref}' ({int(keep.sum())} trajectories); schedule "
              + ', '.join(f'{t:g}: {np.round(v, 3).tolist()}' for t, v in m._stim_schedule.items()))
        try:
            m.simulate_network(list(sim_times))
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[infer_test] Error during the validation simulation of {r}: {e}")
            continue

        # mRNA drawn from the simulated kon with the reference sample's mixture (depth of the observed cells)
        kon = m.kon_theta + 1e-6
        n_sim = kon.shape[0]
        k1c, cc = nb_cell_parameters(m.a, np.full(n_sim, ref_idx))
        depth = None
        if m.use_depth_factor and 'depth_factor' in cells.obs:
            # Per simulated time, depths of the cells of r at that time (nearest observed time of r otherwise)
            s_obs, t_cells = cells.obs['depth_factor'].to_numpy(dtype=float), cells.obs['time'].to_numpy(dtype=float)
            t_sim = np.asarray(m.times_simul, dtype=float)
            depth = np.empty(n_sim)
            rng_d = np.random.default_rng(m._simulation_seed())
            for t in np.unique(t_sim):
                rows = t_sim == t
                depth[rows] = rng_d.choice(s_obs[t_cells == t_obs[np.argmin(np.abs(t_obs - t))]], int(rows.sum()))
        sd_ = 1.0 if depth is None else depth[:, None]
        f = dispersion_factor(m.a, kon, m.c_levels)  # rate c(sigma) / c_high (1: shared)
        n_param, p_param = nb_numpy_params((k1c + 1e-6) * kon * f, cc * f, sd_, m.depth_model)
        n_param = np.maximum(n_param[:, ns:], 1e-6)
        p_param = np.clip(np.broadcast_to(p_param, (n_sim, p_param.shape[-1]))[:, ns:], 1e-6, 1 - 1e-6)
        x = common_nb(n_param, p_param, common_uniforms(m._simulation_seed(), n_param.shape, 18))
        a = ad.AnnData(X=x.astype(float))
        if depth is not None:  # depth of the draw (representation of the report)
            a.obs['depth_factor'] = depth
        a.var = train.var.copy()
        a.obs['time'] = m.times_simul
        a.obs['dataset_id'] = r
        from CardamomOT.condition_genes import mask_stage
        mask_stage(a, adata_rem)  # genes outside the condition of r (select_genes_per_condition): 0
        a.uns['reference_sample'] = ref
        a.uns['observed_times'] = t_obs
        if m.log_population is not None:
            a.uns['log_population'] = np.asarray(m.log_population)
            a.uns['simulated_times'] = np.array(sim_times)
        out = os.path.join(cardamom_dir, f'adata_sim_validation_{r}_{tag}.h5ad')
        a.write(out)
        print(f"[infer_test] Saved {os.path.basename(out)}")


if __name__ == "__main__":
    main(sys.argv[1:])
