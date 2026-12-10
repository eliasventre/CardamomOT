"""
check_test_to_train.py
----------------------
Validate test-set inference by comparing predicted dynamics with observations.

Draws the counts and fragments of the test stages from the arrays of infer_test.py, as check_sim_to_data.py for the
training cells (draw_test_stages: NB counts of the mixture, network and simulation at the depth of the test cells they
mimic; multiome: fragments of the regions of the model, test cell behind each state, levels of the joint basins, the
chromatin network at the proteins, simulation), then generates distribution comparison plots between the real test
data and the inferred / simulated trajectories.

Usage:
    python check_test_to_train.py -i <project_path> [--stimulus <float>] [--prior <float>]

The reference is always the held-out data Data/data_test.h5ad (-s is kept for compatibility).

Required input files (produced by infer_test.py):
    - Data/data_test.h5ad: observed test data
    - cardamomOT/data_{kon_beta,kon_theta,kon_simul,rna,prot,prot_simul,times,samples,traj_real_idx}_test.npy,
      simulation_times_test.npy, mixture_parameters_test.npy
    - multiome: cardamomOT/chrom_levels_test.npy, data_chrom_simul_test.npy

Output files:
    - cardamomOT/adata_{beta,theta,sim,rna_traj,prot_traj,prot_simul}_test_stim<s>_prior<p>.h5ad: test stages
    - cardamomOT/adata_atac_{traj,beta,theta,sim}_test_stim<s>_prior<p>.h5ad (multiome): fragments of the regions of
      the model, obs['capture_factor'] the capture factor of each draw
    - Check/test_to_train_stim<s>_prior<p>/: distribution comparison plots
    - Check/altogether_test_stim<s>_prior<p>/: UMAP comparison plots
"""
import numpy as np
import sys
from CardamomOT.run_options import parse_step_options, settings
import anndata as ad
from CardamomOT import plot_data_distrib, plot_data_umap_altogether
import scipy.sparse
import os


def draw_test_stages(p, opts, adata, cardamom_dir):
    """
    Counts and fragments of the test stages (held-out cells adata of the training samples, rows of the arrays of
    infer_test.py): adata_{beta,theta,sim,rna_traj,prot_traj,prot_simul}_test_<tag>.h5ad and, multiome,
    adata_atac_{traj,beta,theta,sim}_test_<tag>.h5ad, drawn with the random streams of the test (the same draws
    whenever the arrays are the same).
    """
    from CardamomOT import NetworkModel
    from CardamomOT.run_options import configure
    from CardamomOT.inference.integration import nb_cell_parameters, load_dispersions, dispersion_factor
    from CardamomOT.inference.depth_model import nb_numpy_params
    from CardamomOT.inference.depth import state_depth, simulation_depth
    from CardamomOT.inference.seeding import common_uniforms, common_nb
    from CardamomOT.condition_genes import mask_stage
    from CardamomOT.multiome.fragments import (run_fragments, state_capture, simulation_atac, simulation_levels,
                                               states_levels, network_open, gated_kon, STREAM_TEST)

    def load(name):
        return np.load(os.path.join(cardamom_dir, f'{name}.npy'), allow_pickle=True)

    G = adata.shape[1]
    model = configure(NetworkModel(G), opts)
    seed = model._simulation_seed()
    kon_beta_test, kon_theta_test, kon_sim = (load(f'data_kon_{k}_test') for k in ('beta', 'theta', 'simul'))
    times_data_test, times_simulation_test = load('data_times_test'), load('simulation_times_test')
    rna_test, prot_traj_test, prot_simul = load('data_rna_test'), load('data_prot_test'), load('data_prot_simul_test')
    real_idx_test = load('data_traj_real_idx_test').astype(int)
    a = load('mixture_parameters_test')
    c_levels = load_dispersions(cardamom_dir) if np.ndim(a) == 2 else None  # rates per level of the shared mixture
    s_raw = load('data_samples_test')
    s_test = None if s_raw.dtype == object else np.asarray(s_raw).astype(int)
    ns = rna_test.shape[1] - G
    test_ids = np.sort(adata.obs['dataset_id'].unique()) if 'dataset_id' in adata.obs else np.array([0])
    tag = f'stim{model.stimulus}_prior{model.prior_network_pen}'

    vect_kon_beta = kon_beta_test + 1e-6        # (N_traj, G_tot)
    vect_kon_theta = kon_theta_test + 1e-6
    vect_kon_sim = kon_sim + 1e-6               # (N_sim, G_tot)

    def _nb_sample(kon, sample_idx=None, depth=None, key=0):
        # NB counts (G, N) (per-sample mixtures if any) at the depths of the test cells mimicked
        k1c, cc = nb_cell_parameters(a, sample_idx)
        sd = 1.0 if depth is None else depth[:, None]  # depth_model: NB(k s, c) or NB(k, c / s)
        f = dispersion_factor(a, kon, c_levels)  # rate c(sigma) / c_high (dispersion per mode; 1: shared)
        n_param, p_param = nb_numpy_params((k1c + 1e-6) * kon * f, cc * f, sd, model.depth_model)
        n_param, p_param = n_param[:, ns:].T, np.broadcast_to(p_param, n_param.shape)[:, ns:].T  # (G, N)
        n_param = np.maximum(n_param, 1e-6)
        p_param = np.clip(p_param, 1e-6, 1 - 1e-6)
        return common_nb(n_param, p_param, common_uniforms(seed, n_param.shape, 17, key))

    # Multiome: chromatin of the test states. Mixture (beta): levels of their joint basins; network modes (theta): the
    # chromatin network (that of the refinement if any, as the kon of the network) at their proteins, drawn, the basin
    # levels for the regions it does not fit, and the kon of the genes with regions gated by it
    fr = run_fragments(p, list(adata.var_names), model)
    lv_beta = lv_theta = None
    lv_path = os.path.join(cardamom_dir, 'chrom_levels_test.npy')
    if fr is not None and os.path.exists(lv_path):
        lv_beta = states_levels(np.load(lv_path), real_idx_test, times_data_test)
        simul_c = os.path.exists(os.path.join(cardamom_dir, 'chromatin_network_simul.npz'))
        p_open = network_open(cardamom_dir, prot_traj_test, simul=simul_c)
        lv_theta = lv_beta
        if p_open is not None:
            u_c = common_uniforms(seed, lv_beta.shape, STREAM_TEST, 3)
            lv_theta = np.where(np.isfinite(p_open), (u_c < np.nan_to_num(p_open)).astype(float), lv_beta)
        vect_kon_theta = gated_kon(vect_kon_theta, fr.gates(lv_theta, G), fr.genes_with_regions, a, s_test)
    elif fr is not None:
        print("[check_test_to_train] Warning: chrom_levels_test.npy missing (rerun infer_test.py): no fragments of "
              "the mixture and network stages")
    N0 = int(np.sum(times_simulation_test == times_simulation_test[0]))
    s_sim = None if s_test is None else np.tile(s_test[:N0], len(times_simulation_test) // N0)
    # Depth factors: states / simulated cells drawn at the depth of the test cells they mimic
    depth_cells = (adata.obs['depth_factor'].values.astype(float)
                   if (model.use_depth_factor and 'depth_factor' in adata.obs) else None)
    d_tr = state_depth(depth_cells, real_idx_test)
    d_sim = simulation_depth(depth_cells, real_idx_test, times_data_test, times_simulation_test)
    s_rows = s_test[:len(vect_kon_beta)] if s_test is not None else None
    counts = {'beta': _nb_sample(vect_kon_beta, s_rows, d_tr, key=0),
              'theta': _nb_sample(vect_kon_theta, s_rows, d_tr, key=1),
              'sim': _nb_sample(vect_kon_sim, s_sim, d_sim, key=2)}
    # Depth each draw was taken at: the report divides data and draws by it (cell_depth_for_representation)
    depth_of = {k: np.ravel(v) for k, v in (('beta', d_tr), ('theta', d_tr), ('sim', d_sim)) if v is not None}
    rna_traj = rna_test[:, ns:].T.copy()
    if d_tr is not None:  # counts of the real test cells (the inference works at the reference depth)
        rna_traj *= np.ravel(d_tr)[None, :]

    def _make_adata(matrix_2d, obs_times, suffix, rows_s=None):
        # matrix_2d: (G, N) - rows = genes, columns = cells; rows_s: test sample index of each column
        A = ad.AnnData(X=matrix_2d.T)
        A.var = adata.var.copy()
        A.obs['time'] = obs_times
        if rows_s is not None and len(rows_s) == A.n_obs:
            A.obs['dataset_id'] = np.asarray(test_ids).astype(str)[np.minimum(np.asarray(rows_s, dtype=int),
                                                                               len(test_ids) - 1)]
            mask_stage(A, adata, model_draws=suffix != 'rna_traj')  # genes outside each sample's condition: 0
        if suffix in depth_of:
            A.obs['depth_factor'] = depth_of[suffix]
        if suffix == 'rna_traj' and d_tr is not None:
            A.obs['depth_factor'] = np.ravel(d_tr)  # depth of the real test cell behind each state
        A.write(os.path.join(cardamom_dir, f'adata_{suffix}_test_{tag}.h5ad'))

    _make_adata(counts['beta'], times_data_test, 'beta', s_test)
    _make_adata(counts['theta'], times_data_test, 'theta', s_test)
    _make_adata(counts['sim'], times_simulation_test, 'sim', s_sim)
    _make_adata(rna_traj, times_data_test, 'rna_traj', s_test)
    _make_adata(prot_traj_test[:, ns:].T, times_data_test, 'prot_traj')
    _make_adata(prot_simul[:, ns:].T, times_simulation_test, 'prot_simul')
    print(f"[check_test_to_train] Counts of the test stages: adata_{{beta,theta,sim,rna_traj,prot_traj,prot_simul}}"
          f"_test_{tag}.h5ad")

    # Multiome: fragments of the regions of the model, test cell behind each state (traj), mixture, network modes
    # and simulation
    if fr is not None:
        Y_cells, q_cells = fr.cells(adata.obs_names, adata.obs)
        q_states = state_capture(q_cells, real_idx_test, fr.q_ref)
        ids = np.asarray(test_ids).astype(str)
        obs_t = dict(time=times_data_test)
        if s_test is not None and len(s_test) == len(times_data_test):
            obs_t['dataset_id'] = ids[np.minimum(s_test, len(ids) - 1)]
        ok = real_idx_test >= 0
        Y_ref = np.zeros((len(real_idx_test), fr.n_members), dtype=np.int32)
        Y_ref[ok] = Y_cells[real_idx_test[ok]]
        written = ['traj']
        fr.adata(Y_ref, obs_t, q_states / fr.q_ref).write(os.path.join(cardamom_dir, f'adata_atac_traj_test_{tag}.h5ad'))
        for name, lv, sub in (('beta', lv_beta, 1), ('theta', lv_theta, 2)):
            if lv is not None:
                Y, f = fr.draw(lv, q_states, seed, STREAM_TEST, sub)
                fr.adata(Y, obs_t, f).write(os.path.join(cardamom_dir, f'adata_atac_{name}_test_{tag}.h5ad'))
                written.append(name)
        lv_sim = simulation_levels(cardamom_dir, fr.n_regions, 'test')
        if lv_sim is not None and len(lv_sim) == len(times_simulation_test):
            obs_s = dict(time=times_simulation_test)
            if s_sim is not None:
                obs_s['dataset_id'] = ids[np.minimum(s_sim, len(ids) - 1)]
            simulation_atac(fr, lv_sim, q_states, times_data_test, times_simulation_test, obs_s, seed,
                            STREAM_TEST).write(os.path.join(cardamom_dir, f'adata_atac_sim_test_{tag}.h5ad'))
            written.append('sim')
        print(f"[check_test_to_train] Fragments of the {fr.n_regions} chromatin modules of the model: "
              + ', '.join(f'adata_atac_{w}_test_{tag}.h5ad' for w in written)
              + f" (capture_depth_for_representation = {fr.rep})")


def main(argv):
    """
    Validate test-set inference using pre-built AnnData objects from infer_test.py.

    Loads trajectory and simulation AnnData objects, converts them to array format,
    and generates comparison plots against real observed test data.

    Args:
        argv: Command-line arguments (-i <project>, --stimulus, --prior).
    """
    opts = parse_step_options(argv, 'check_test_to_train', __doc__)
    p = opts.p
    m = settings(opts)
    stim, prior = m.stimulus, m.prior_network_pen
    inputfile = p  # plots write to <project>/Check
    cardamom_dir = os.path.join(p, 'cardamomOT')

    # ─── LOAD OBSERVED TEST DATA ─────────────────────────────────────────
    # Held-out cells, whatever the split of the run (the test predictions are compared to them)
    data_path = os.path.join(p, 'Data', 'data_test.h5ad')
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Test data file not found at {data_path}")
        adata = ad.read_h5ad(data_path)
        print(f"[check_test_to_train] Loaded test data from {data_path}")
        print(f"[check_test_to_train] Dataset: {adata.shape[0]} cells, {adata.shape[1]} genes")
    except FileNotFoundError as e:
        print(f"[check_test_to_train] Error: {e}")
        sys.exit(1)

    # Samples removed from the inference: validation simulations (adata_sim_validation_<sample>_*)
    from CardamomOT.inputs import removed_samples
    removed = (removed_samples(p, present=adata.obs['dataset_id'].astype(str).unique())[0]
               if 'dataset_id' in adata.obs else [])
    tag = f'stim{stim}_prior{prior}'
    for r in removed:
        cells = adata[adata.obs['dataset_id'].astype(str) == r]
        fpath = os.path.join(cardamom_dir, f'adata_sim_validation_{r}_{tag}.h5ad')
        if not os.path.exists(fpath):
            print(f"[check_test_to_train] Warning: {os.path.basename(fpath)} not found (run infer_test.py)")
            continue
        sim = ad.read_h5ad(fpath)
        X_obs = cells.X.toarray() if scipy.sparse.issparse(cells.X) else np.asarray(cells.X)
        X_sim = sim.X.toarray() if scipy.sparse.issparse(sim.X) else np.asarray(sim.X)
        try:
            plot_data_distrib(np.vstack([cells.obs['time'].values, X_obs.T]).astype(float),
                              np.vstack([sim.obs['time'].values, X_sim.T]).astype(float),
                              sorted(np.unique(cells.obs['time']).tolist()), sorted(np.unique(sim.obs['time']).tolist()),
                              adata.var_names, inputfile, 'Check', f'validation_{r}_{tag}')
            print(f"[check_test_to_train] Validation plots of removed sample {r} in Check/validation_{r}_{tag}/")
        except Exception as e:
            print(f"[check_test_to_train] Warning: Error generating the validation plots of {r}: {e}")
    if removed:
        adata = adata[~adata.obs['dataset_id'].astype(str).isin(removed)].copy()
        if not adata.n_obs or len(np.unique(adata.obs['time'])) <= 1:
            print("[check_test_to_train] No held-out cells of the training samples over several timepoints: done")
            return

    if scipy.sparse.issparse(adata.X):
        data_rna_extracted = adata.X.T.toarray().astype(float)
    else:
        data_rna_extracted = np.asarray(adata.X.T, dtype=float)

    try:
        times = adata.obs['time'].values
        if len(np.unique(times)) <= 1:
            raise ValueError("Dataset must contain temporal information with multiple timepoints")
        print(f"[check_test_to_train] Found {len(np.unique(times))} unique timepoints")
    except (KeyError, ValueError) as e:
        print(f"[check_test_to_train] Error: {e}")
        sys.exit(1)

    data_real = np.vstack([times, data_rna_extracted]).astype(float)

    # ─── COUNTS AND FRAGMENTS OF THE TEST STAGES ─────────────────────────
    try:
        draw_test_stages(p, opts, adata, cardamom_dir)
    except FileNotFoundError as e:
        print(f"[check_test_to_train] Error: {e} (run infer_test.py first)")
        sys.exit(1)

    # ─── LOAD THE TEST STAGES ────────────────────────────────────────────
    tag = f'stim{stim}_prior{prior}'
    adata_files = {
        'beta':  f'adata_beta_test_{tag}.h5ad',
        'theta': f'adata_theta_test_{tag}.h5ad',
        'sim':   f'adata_sim_test_{tag}.h5ad',
    }

    adatas = {}
    try:
        for key, fname in adata_files.items():
            fpath = os.path.join(cardamom_dir, fname)
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"Required AnnData file not found: {fpath}\n"
                                        "Run infer_test.py first.")
            adatas[key] = ad.read_h5ad(fpath)
        print(f"[check_test_to_train] Loaded pre-built AnnData objects")
    except FileNotFoundError as e:
        print(f"[check_test_to_train] Error: {e}")
        sys.exit(1)

    # Convert adatas to array format expected by plotting functions
    # data_* shape: (G+1, N_cells) — row 0 = times, rows 1: = gene expressions
    def _adata_to_array(a):
        X = a.X.toarray() if scipy.sparse.issparse(a.X) else np.asarray(a.X)
        return np.vstack([a.obs['time'].values, X.T])

    data_ref = data_real  # use original observed data (not deconvolved trajectories)
    data_beta = _adata_to_array(adatas['beta'])
    data_netw_theta = _adata_to_array(adatas['theta'])
    data_sim = _adata_to_array(adatas['sim'])

    names = adata.var_names
    t_data = sorted(np.unique(adatas['beta'].obs['time'].values).tolist())
    t_simul = sorted(np.unique(adatas['sim'].obs['time'].values).tolist())
    print(f"[check_test_to_train] Trajectory timepoints: {t_data}")
    print(f"[check_test_to_train] Simulation timepoints: {t_simul}")

    # ─── GENERATE PLOTS ──────────────────────────────────────────────────
    tag = f'stim{stim}_prior{prior}'
    print(f"[check_test_to_train] Generating validation plots (stim={stim}, prior={prior})...")
    try:
        plot_data_distrib(data_real, data_sim, t_data, t_simul, names,
                          inputfile, 'Check', f'test_to_train_{tag}')
        plot_data_umap_altogether(data_real, data_ref, data_beta, data_netw_theta,
                                  data_sim, t_data, t_simul, inputfile, 'Check',
                                  f'altogether_test_{tag}')
        print(f"[check_test_to_train] Generated comparison plots in Check/test_to_train_{tag}/")
    except Exception as e:
        print(f"[check_test_to_train] Warning: Error generating plots: {e}")

    print("[check_test_to_train] Test set validation completed successfully")


if __name__ == "__main__":
    main(sys.argv[1:])
