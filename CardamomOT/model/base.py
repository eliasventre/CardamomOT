
"""
Core implementation of the NetworkModel used for inference and simulation.

This module defines the :class:`NetworkModel` class which encapsulates
parameters, state, and algorithms for fitting gene regulatory networks
from single-cell expression data, performing stochastic or deterministic
simulations, and managing mixture models. All documentation and comments
are maintained in English.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
from time import perf_counter
import warnings
from functools import partial
import numpy as np
import ot
import seaborn as sns
import multiprocessing as mp
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.cluster import MiniBatchKMeans
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from ..config import resolve_cell_type_obs, CELL_TYPE_OBS_KEYS
from ..inference.trajectory import (ks_of, s1_of, s1_rows, inter_of, birth_alpha, prot_bridge, prot_bridge_end)
from ..inference.mixture import (fit_grid_mixture, grid_weights_fixed, high_mode_bound, initial_modes, initialisation_cells,
                                 mixture_criterion, single_mode, transit_groups, central_starts)
from ..inference.network import (cost_any, cost_code, cost_curvature, cost_gene_weights, null_deviance, dist_term,
                                 _dist_loss_grad, learn_mixed_variances, ordinal_targets, ordinal_cost_w,
                                 gated_targets, GATE_MIN, information_factors, information_prior)
from ..inference.sigma import (SPEC_PHI, SPEC_LINK, PHI_IDENTITY, LINK_LOGISTIC, LINK_NAMES, phi_code, link_code,
                               default_spec, is_herbach, herbach_code, START_M, PHI_HERBACH,
                               edge_thresholds, reset_edge_thresholds, chrom_spec, chrom_features,
                               SPEC_KAPPA, SPEC_PBAR, SPEC_THRESH)
from ..inference.trajectory import fm_fraction, prot_chrom_override, chrom_gates_rows, SCALINGS, _term_scale
from ..inference.simulations import simulate_next_mrna_pdmp, ChromatinModel, chrom_gate, chrom_values, Simulation
from ..inference import (inference_network_multi, active_regulators, PathProt, signed_floor, sigmoid_amplitudes,
                        sigmoid_target,
                        minimal_repetition_choice, find_next_prot, find_next_prot_dilution, my_otdistance, count_errors,
                        kon_ref_vector, inference_alpha, inference_alpha_1thread,
                        predict_resp,
                        simulate_next_prot_ode, simulate_next_prot_pdmp,
                        train_proliferation_mlp, quadrature,
                        seed_everything, seeded_call, task_seed, common_uniforms, common_nb, common_poisson,
                        stratified_order, grouped_partition)
from ..inference.depth_model import set_depth_model, burst_frequency
from ..inference.integration import dispersion_factor, burst_delta

np.set_printoptions(precision=3, suppress=True)
EPS=1e-16

# Parameters that moved: a value for all samples would claim an information that is not known for all
# Former names of parameters (workbooks written before the renaming are still read)
RENAMED_PARAMETERS = {'cell_depth_for_embeddings': 'cell_depth_for_representation',
                      'simulate_full_with_harissa': 'simulation_mrnas_direct',
                      'condition_kinetics': 'degradation_rates_per_condition',
                      'grid_levels': 'max_grid_levels', 'network_bic_pruning': 'network_bic_pruning_end'}

REMOVED_PARAMETERS = {
    'protein_noise': 'the network term reads sigma at the mean proteins of the mRNA bridges (their noise brought no gain)',
    'ot_temperature': 'the trajectory OT is always annealed (the likelihood temperature in nats brought no gain)',
    'sde_bptt': 'windows over the whole time course backpropagate over sde_max_horizon intervals',
    'fit_network_balance': 'the network fit is the maximum likelihood, without reweighting of the extreme modes',
    'n_chromatin_genes': 'select_genes selects on the RNA only (multiome: select_regions chooses the peaks of the selected genes)',
    'link_evidence_weight': 'select_genes selects on the RNA only (multiome: the links set the peaks of the genes and the chromatin prior)',
    'mrna_bridge': 'renamed inference_mrnas_direct (proteins from the linear mRNA bridges; the shrunk-mRNA forcing is removed)',
    'sde_unitary_for_protonly': 'always: with inference_mrnas_direct, the ODE and the protein-only PDMP are refined on the unitary proteins with the network refitted on them (no rescaled proteins)',
    'chrom_rna_gate': 'the lag of the mRNA behind the chromatin goes through the transitions of the joint mixture (transit_destination_targets)',
    'chrom_bic_change_rate': 'no segments of change in the chromatin fits: the EBIC path follows the order of the first fit, from no regulator when the basal is the anchor',
    'network_bic_time': 'the EBIC path follows the order of the first fit (no segments of change: too dependent on their threshold)',
    'network_bic_memory_anchor': 'the anchor of the refits is the self-regulation when the first fit keeps it, else the basals',
    'network_bic_change_rate': 'no segments of change in the network fits',
    'network_bic_anchor_floor': 'no memory-like anchor: the anchor is the self-regulation, else the basals',
    'network_bic_debias_ridge': 'c_e and c_h are always computed with the ridge, as the refits they bound',
    'network_counterfactual_autoregulation': 'the network fits read the proteins of the trajectories, as the simulations',
    'chrom_counterfactual_autoregulation': 'the chromatin fits read the proteins of the trajectories, as the simulations',
    'network_bic_anchor_share': 'no ceiling on the share within the segments: the anchor is the edge of smallest share above network_bic_anchor_floor, held at its debiased value',
    'network_anchor': 'the anchor of the refits is the self-regulation when the first fit keeps it, else the basal (GRN and chromatin); the refit ordering the EBIC path has none',
    'network_gauge': 'the scale of the refits is held by the anchor (self-regulation, else basal)',
    'mixture_transit_selection': 'the transitions are always there (mixture_transit_nodes), free in the criteria',
    'mixture_transit_profile': 'the mass of each transition is spread evenly on its levels (uniform on the logit scale)',
    'mixture_transit_rho_prior': 'removed with mixture_transit_profile (transitions uniform on the logit scale)',
    'fit_likelihood': 'the network fits, the OT and the stopping errors use the costs of fit_network_cost and fit_ot_cost on the targets',
    'mixture_middle_nodes': 'replaced by mixture_transit_nodes: levels in each interval between adjacent modes (the transitions; the central mode stays a single NB)',
    'filter_network': 'the edges below seuil_min_network_intensity are set to 0 after every network fit (the QUT sets the sparsity)',
    'seuil_min_network_variations': 'the edges below seuil_min_network_intensity are set to 0 after every network fit (the QUT sets the sparsity)',
    'model_learning_form_selection': 'the forms of model_learning_herbach_form are candidates of the same selection as m (form and m selected together)',
    'model_learning_prior_start': 'every target starts as a sigmoid of a linear input, the family selected from model_learning_start on',
    'model_learning_prior_weight': 'the families are selected by their scores alone',
    'model_learning_prior_scale': 'the families are selected by their scores alone',
    'continuous_targets': 'the mixture is always the continuous model of the counts with 2..max_grid_levels levels (max_grid_levels = 2: two modes)',
    'nb_likelihood': 'the mixture is always the continuous model of the counts (max_grid_levels)',
    'min_mode_weight': 'the number of modes is chosen by mixture_selection_criterion (min_mixture_components = 1 lets a gene keep one mode)',
    'min_mode_ratio': 'the number of modes is chosen by mixture_selection_criterion (min_mixture_components = 1 lets a gene keep one mode)',
    'min_mode_weight_integration': 'the number of modes is chosen by mixture_selection_criterion',
    'n_network_fits': 'the network sub-sample fits cover every state at every update (no cap on their number)',
    'network_bic_separate': 'the EBIC pruning is always per sub-sample fit',
    'min_mode_ratio_integration': 'the number of modes is chosen by mixture_selection_criterion',
    'soft_em_refinement': 'removed with the soft EM: the grids (fit_grid_mixture) fit the modes from the initialization',
    'hard_em': 'removed: the grids (fit_grid_mixture) fit the modes from the initialization',
    'max_iter_softEM': 'removed: the grids (fit_grid_mixture) fit the modes from the initialization',
    'max_iter_kinetics': 'removed: the grids (fit_grid_mixture) fit the modes from the initialization',
    'preserve_mean_values': 'removed with the hard EM of the NB mixture',
    'mean_forcing_em': 'removed with the hard EM of the NB mixture',
    'late_protein_for_autoregulation': 'removed: no lag of the regulators',
    'late_protein_lag': 'removed: the lag of the own protein alone biased the self-regulation of the simulations',
    'targets_accounting_late_mrna': 'removed: the late mRNA of the cells in transition is handled by transit_destination_targets',
    'late_mrna_nodes': 'removed with targets_accounting_late_mrna (transit_destination_targets)',
    'late_mrna_classes': 'removed with targets_accounting_late_mrna (transit_destination_targets)',
    'inference_stochastic': 'the network fits never average kon over the protein noise (modes, or inference_mrnas_direct)',
    'model_learning': 'renamed model_learning_grn (model_learning_chrom for the chromatin opening function)',
    'n_networks': 'a single network: kon is a sigmoid between the lowest and the highest mode',
    'adapt_size_network': 'a single network: kon is a sigmoid between the lowest and the highest mode',
    'compute_with_proba': 'the network is always fitted on the kon values',
    'report_net_index': 'a single network',
    'loss_norm': 'the network is always fitted with the cross-entropy on kon',
    'update_modes': 'the basins are always updated',
    'transform_proba': 'the mixture posteriors are never modified',
    'recompute_degradations': 'the degradation rates are always refitted for the simulations',
    'mrna_driven_proteins': 'set by simulation_stochastic: stochastic simulations keep the trajectories and network of fit_network',
    'finish_by_determinist': 'simulations are entirely stochastic or entirely deterministic (simulation_stochastic)',
    'bridge_mode_ridge': 'the equivalent modes of the bridges are no longer used by refine_network_degradations',
    'lambda_ratio_lit': 'd0 / d1 is learned by the free-running fit of refine_network_degradations',
    'noise_aware_degradations': 'always used for the stochastic simulations',
    'fit_degradations_in_loop': 'renamed refine_in_loop (free-running fit of the rates, and the network with refine_theta_with_sde)',
    'deg_loop_period': 'renamed refine_in_loop_period',
    'deg_loop_fixed': 'd1 and d0 / d1 are both learned by refine_in_loop',
    'lambda_deg_loop1': 'rappel of the rates of refine_in_loop: sde_lambda_rates',
    'network_interval_scale': 'the scale of theta is learned with d1 in the free-running fit (fit_scale_theta), never in the network fit',
    'batch_size_degradations': 'the free-running fit of refine_network_degradations draws sde_batch_size trajectories',
    'lambda_scale': 'rappel of the scale of theta: sde_lambda_rates',
    'lambda_deg0': 'rappel of d0 / d1: sde_lambda_rates',
    'lambda_deg1': 'rappel of d1: sde_lambda_rates',
    'smooth_degradations_sigma': 'the temporal rates of the free-running fit are not smoothed (rappel sde_lambda_rates)',
    'smooth_degradations_strength': 'the temporal rates of the free-running fit are not smoothed (rappel sde_lambda_rates)',
    'use_scBoolSeq': 'the NB mixture is always fitted by EM',
    'bridge_sampling': 'the end proteins of the mRNA bridges are always their conditional means',
    'seuil_zero_min_ref': 'single threshold seuil_min_network_intensity (absent references, min |theta| of the kept signs)',
    'weight_prev': 'renamed weight_flow_matching',
    'exact_flow_matching': 'single flow matching: flow_matching_nodes nodes in each interval, placed by '
                           'flow_matching_nodes_position',
    'scale_pen': 'sparsity of the network fits set by qut_level (quantile universal threshold), scale of the effects by network_ridge',
    'pi_zinb': 'the mixture is a pure NB (no zero inflation)',
}


def drop_network_axis(arr):
    """Network array without the former trailing network axis of size 1 (basal/inter files of earlier runs)."""
    arr = np.asarray(arr)
    return arr[..., 0] if arr.ndim >= 2 and arr.shape[-1] == 1 else arr


def load_network_array(path):
    """np.load of a basal / inter file, compatible with the files of earlier runs (trailing network axis)."""
    return drop_network_axis(np.load(path))


def load_simul_parameters(cardamom_dir):
    """Simulation parameters of infer_network_simul: {basal, inter, basal_t, inter_t, d_t, ratios}, with the trajectories
    of fit_network (prot, kon_theta: its network on them), the only saved ones."""
    path = lambda name: os.path.join(cardamom_dir, name)
    return dict(basal=load_network_array(path('basal_simul.npy')), inter=load_network_array(path('inter_simul.npy')),
                basal_t=load_network_array(path('basal_t_simul.npy')),
                inter_t=load_network_array(path('inter_t_simul.npy')),
                d_t=np.load(path('degradations_temporal.npy')), ratios=np.load(path('ratios.npy')),
                prot=np.load(path('data_prot.npy')), kon_theta=np.load(path('data_kon_theta.npy')))


def load_state_growth(cardamom_dir, use_recomputed=True):
    """Net growth rate of each trajectory state for the steps after infer_network_structure: R_opt of the growth
    pass (data_R_opt.npy) with use_recomputed_proliferation, else the prior rates of the real cells
    (data_R_prior.npy), also when R_opt was not computed (observed proteins: no growth pass); None if absent."""
    opt, prior = (os.path.join(cardamom_dir, f) for f in ('data_R_opt.npy', 'data_R_prior.npy'))
    if use_recomputed and os.path.exists(opt):
        return np.load(opt)
    if use_recomputed and os.path.exists(prior):
        print("[CardamomOT] No growth pass (data_R_opt.npy): prior net rates of the trajectory states used")
    return np.load(prior) if os.path.exists(prior) else None


def plan_targets(P):
    """Effective number of targets per source of a plan P (n1, n2): exp of the entropy of each row normalised, mean
    over the rows."""
    rp = np.maximum(P, 0.0) / np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
    return float(np.mean(np.exp(-np.sum(rp * np.log(np.maximum(rp, 1e-300)), axis=1))))


def _rows(x, idx):
    """Rows idx of a per-row array (2-D), or x itself when shared (1-D)."""
    return x[idx] if np.ndim(x) == 2 else x


def observed_times(vect_t, vect_samples_id, times, samples_id):
    """(S, T) bool: sample s has cells at times[t] (samples may have different timepoints)."""
    return np.array([[np.any((vect_t == t) & (vect_samples_id == s)) for t in times] for s in samples_id])


def valid_rows(observed, N_full):
    """(T * N_tot,) bool: trajectory state of a sample at a time where it has cells (else a virtual state)."""
    S, T = observed.shape
    return np.concatenate([np.repeat(observed[:, t], N_full) for t in range(T)])


def trajectory_pairs(valid, T):
    """
    [(a, b, slots)]: trajectory slots whose consecutive observed timepoints are times[a] -> times[b]
    (b = a + 1 when every sample is observed at every time); valid: (T * N,) bool.
    """
    V = np.asarray(valid, dtype=bool).reshape(T, -1)
    groups = {}
    for n in range(V.shape[1]):
        obs = np.flatnonzero(V[:, n])
        for a, b in zip(obs[:-1], obs[1:]):
            groups.setdefault((int(a), int(b)), []).append(n)
    return [(a, b, np.array(sl)) for (a, b), sl in sorted(groups.items())]


def prot_along(d1, P0, mode_init, mode_end, alpha, s, delta_t, tau, d1_end=None, alpha_b=None):
    """Protein at time tau in [0, delta_t] of the flow of find_next_prot (switch of the modes at alpha * delta_t), or
    with dilution (d1_end given) of find_next_prot_dilution (rate d1 -> d1_end at alpha_b * delta_t)."""
    if d1_end is None:
        t_sw = alpha * delta_t
        p_sw = mode_init * s + (P0 - mode_init * s) * np.exp(-d1 * np.minimum(tau, t_sw))
        return np.where(tau <= t_sw, p_sw, mode_end * s + (p_sw - mode_end * s) * np.exp(-d1 * np.maximum(tau - t_sw, 0)))
    alpha_b = alpha if alpha_b is None else alpha_b
    t1, t2 = np.minimum(alpha, alpha_b) * delta_t, np.maximum(alpha, alpha_b) * delta_t
    f = 1.0 * (alpha < alpha_b)  # 1: the modes switch first
    mode_mid = f * (mode_end * d1_end / d1) + (1.0 - f) * (mode_init * d1 / d1_end)
    rate_mid = f * d1 + (1.0 - f) * d1_end
    p1 = mode_init * s + (P0 - mode_init * s) * np.exp(-d1 * np.minimum(tau, t1))
    p2 = mode_mid * s + (p1 - mode_mid * s) * np.exp(-rate_mid * np.clip(tau - t1, 0, t2 - t1))
    return mode_end * s + (p2 - mode_end * s) * np.exp(-d1_end * np.maximum(tau - t2, 0))


# Unitary reference proteins of the trajectory states (infer_network_simul), read by the simulations and the report
PROT_REF_FILE = 'data_prot_ref.npy'


def _match_scale(d):
    """Scale of a matching term: its median over the pairs, its mean if the median is 0 (discrete states mostly
    equal), 1 if the term is 0 everywhere (as _median_scale of the OT cost)."""
    m = float(np.median(d))
    if m <= 1e-2:
        m = float(np.mean(d))
    return m if m > 1e-2 else 1.0


def match_distance(prot, kon, prot_ref, kon_ref, w_kon=0.5, chrom=None, chrom_ref=None):
    """Distance between states (proteins and kon) and reference states: w_kon x the L1 distance of the discrete state +
    (1 - w_kon) x that of the proteins, each term brought to its scale (_match_scale; units not mixed). Discrete state:
    the kon, or (multiome, chrom / chrom_ref region levels, NaN = unknown, counted 0) the mean of the kon and chromatin
    terms."""
    dp = cdist(prot, prot_ref, 'cityblock')
    dk = cdist(kon, kon_ref, 'cityblock')
    ds = dk / _match_scale(dk)
    if chrom is not None and chrom_ref is not None and np.shape(chrom)[1] > 0:
        dc = cdist(np.nan_to_num(chrom), np.nan_to_num(chrom_ref), 'cityblock')
        ds = 0.5 * (ds + dc / _match_scale(dc))
    return (1 - w_kon) * dp / _match_scale(dp) + w_kon * ds


def fill_virtual(arrays, valid, T, inside=True):
    """States of the virtual rows copied from the previous observed row of their slot (else the next one);
    inside=False: only the virtual rows before the first or after the last observed time of their slot."""
    V = np.asarray(valid, dtype=bool).reshape(T, -1)
    if V.all():
        return
    N = V.shape[1]
    for n in np.flatnonzero(~V.all(axis=0)):
        obs = np.flatnonzero(V[:, n])
        if not len(obs):
            continue
        for t in np.flatnonzero(~V[:, n]):
            if not inside and obs[0] < t < obs[-1]:
                continue
            prev = obs[obs < t]
            src = prev[-1] if len(prev) else obs[0]
            for arr in arrays:
                arr[t * N + n] = arr[src * N + n]


def _sample_values(entry, t, samples):
    """Value at time t of a perturbation stimulus for each sample index (its own schedule if given)."""
    samples = np.asarray(samples)
    out = np.full(len(samples), float(entry['schedule'](t)))
    for s, fn in (entry.get('sample_schedules') or {}).items():
        out[samples == s] = float(fn(t))
    return out



def _sinkhorn_log(mu, nu, C, reg, reg_m=None, tol=1e-7, n_iter=100000):
    """Sinkhorn in the log domain, same formulation as POT: balanced (kernel exp(-C / reg)), or unbalanced with KL
    marginals of weights reg_m = (source, target) and entropy relative to mu nu^T; stops when the log-potentials
    change by less than tol. Fallback of _solve_ot (slower, never underflows)."""
    la, lb = np.log(np.maximum(mu, 1e-300)), np.log(np.maximum(nu, 1e-300))
    lK = -C / reg
    f1, f2 = 1.0, 1.0
    if reg_m is not None:
        lK = lK + la[:, None] + lb[None, :]
        f1, f2 = reg_m[0] / (reg_m[0] + reg), reg_m[1] / (reg_m[1] + reg)
    f, g = np.zeros(len(mu)), np.zeros(len(nu))
    for _ in range(n_iter):
        f_new = f1 * (la - logsumexp(lK + g[None, :], axis=1))
        g_new = f2 * (lb - logsumexp(lK + f_new[:, None], axis=0))
        done = max(np.max(np.abs(f_new - f)), np.max(np.abs(g_new - g))) < tol
        f, g = f_new, g_new
        if done:
            break
    return np.exp(f[:, None] + lK + g[None, :])

class NetworkModel:
    """
    Encapsulates the state and parameters of a regulatory network.

    The class stores kinetic, mixture and network parameters as well as
    trajectories produced during inference. It provides methods for
    initialization, calibration and simulation used by the higher-level
    pipeline script.
    """
    def __init__(self, n_genes=None, n_stimuli=1, times=None):
        # Infos
        self.loss_trajectory = []
        self.theta_trajectory = []
        # Kinetic parameters
        self.d = None
        self.d_t = None # temporal cinetic parameters
        self.d_literature = None # literature (d0, d1) (2, G), rappel target of refine_in_loop in fit_network (set at its start)
        self.d1_eff_t = None # stochastic simulations: effective d1 (T-1, G) fitted on the ODE
        self.train_times = None # infer_test: times of the training intervals of d_t (transfer to the test intervals)
        # Mixture parameters
        self.weights = None
        self.rna = None
        self.kon_beta = None
        self.modes = None
        self.alpha = None
        self.pi_init = None
        self.transit_nodes = None  # (G_tot,) or (S, G_tot): transition levels per interval between the modes of each gene (mixture_transit_nodes; 0: modes only)
        # Network parameters
        self.kon_theta = None
        self.a = None
        self.c_levels = None  # (M, G_tot) rates of the NB of each level with mixture_dispersion_per_mode (cardamomOT/mixture_dispersions.npy), None: the shared rate a[-1]
        self.ref_network = None
        self.stimulus_targets = None  # (n_stimuli, n_genes) allowed stimulus -> gene edges (Data/stimulus_targets.txt)
        self.perturbation_stimulus = None  # KO/OV/Stim simulations: list of dict(signs=(G_tot,), schedule=t -> value)
        self.rate_perturbation = None      # RATE effects of the KO/OV/Stim simulations: list of dict(weights=(G,) or None, scale=(G,), delta, schedule)
        self.log_population = None         # log population size per simulated time (branching simulation), relative to t0
        self.basal = None
        self.inter = None
        self.inter_t = None
        self.basal_tmp = None
        self.inter_tmp = None
        self.importance = None             # signed importance of each regulation of fit_network (_network_importance), as inter
        self.edge_identifiability = None   # local identifiability of the regulations of fit_network (_edge_identifiability): z, se, corr, lam_min, flat
        self.importance_simul = None       # same for the simulation network (refine_network_degradations)
        self.ratios = None
        self.times_data = None
        self.times_simul = None
        self.samples_data = None
        self.prot = None
        self.proba_init = None
        self.regulator_info = None  # (G_tot,) individual information of the counts of each gene (compute_regulator_information)
        self.basins = None   # basin (mode index) of each cell and gene, (N_cells, G_tot) int
        self.modes_soft = None  # one_hot_probas = False: expected mode of each cell and gene under the posteriors updated by the network (targets of the network fit and of the network term of the OT)
        self._target_mix = 0.0  # one_hot_probas = False: weight of the EMD basins in the network targets (1 at the first iteration of fit_network, 0 from min_n_loops)
        self._gw_start = 1  # iteration (counter of the OT) where the ramp of the gene weights starts (u = 0), set by the loops of fit_network
        self.posteriors_soft = None # one_hot_probas = False: posteriors updated by the network (N_cells, G_tot, M), targets of the free-running fit (mode expected under them)
        # transit_destination_targets: network targets of the real cells (kon) of their basin and under their posteriors,
        # and target (kon) of each level for each cell (N_cells, G_tot, L); None: the levels themselves
        self.modes_target, self.modes_soft_target, self.level_targets = None, None, None

        self.n_stimuli = n_stimuli
        self._stim_schedule = None
        self._stim_overrides = {}   # per-sample stimulus schedules {dataset_id: (times or None, values)}
        self.traj_valid = None      # (T * N,) bool: trajectory state at a time observed for its sample (None = all)
        self.couplings = None       # final soft couplings of the trajectories (list of sparse blocks, growth pass)
        self.proteins_observed = False  # Data/data_prot.h5ad given (set by the steps after infer_network_structure): the rescaled observed proteins are the references of the free-running fit, also for the ODE
        self.observed_prot = None   # (N_cells, G_tot) observed proteins of the real cells (Data/data_prot.h5ad, any unit per gene): EM without trajectories (fit_observed_proteins); None = latent
        self.protein_scale = None   # (G,) value of the deterministic high mode of each observed protein in its units (_protein_scale)
        self._sample_names = None   # sorted dataset_id of the run (index of a sample -> its label)
        self.sample_conditions = None  # (n_samples,) network condition index of each sample (None: one common network)
        self.mixed_tau = None          # mixed_effect_model_conditions: (tau2 (G,), tau2_basal) learned at the end of the burn-in of fit_network, then fixed
        self.mixed_tau_pooled = None   # mixed_effect_model_conditions: tau2 pooled over the targets
        self.mixed_z = None            # mixed_effect_model_conditions: (C, G, G) posterior z of the deviations of each patient
        self.condition_names = None    # labels of the network conditions (obs['network_condition'])
        self.gene_mask = None          # (n_samples, G_tot) bool: genes active in each sample (select_genes_per_condition); None = all
        self.growth_cols = None        # genes (indices without the stimuli) read by the proliferation rates (var['growth_gene'] of select_genes); None = all
        self.d_samples = None          # (n_samples, 2, G_tot) rates of each sample in fit_network (refine_in_loop per condition); None = self.d

        ### Pipeline (run.sh / cardamomot pipeline): data and steps, fixed per project in Data/CardamomOT_inputs.xlsx
        self.CardamomOT_method = 'temporal'      # 'temporal': current pipeline; 'stat': CardamomOT-stat (stationary snapshot per sample, times only for the mixture; automatic without obs['time']); 'stat+temporal': to be specified
        self.split = 'train'                     # 'train': train/test split of the cells (train_rate per sample and time); 'full': all cells
        self.train_rate = 0.7                    # share of the cells of each (sample, time) in the train split (at least 100); the test keeps at most as many
        self.select_genes = False                # select_genes (on the train cells of split_dataset): gene selection (queries, entropy genes, global network, Steiner selection); False = all genes kept
        self.build_prior_network = False         # literature prior cardamomOT/ref_network.csv: built by the gene selection if select_genes, literature_selection and prior_network_pen = 0, else by build_reference_network
        self.estimate_proliferation_rates = True  # get_proliferation_rates: obs['proliferation_net_rate'] from gene signatures, anchored to Data/proliferation_rates
        self.run_classical_OT = True             # run_classical_OT: Waddington-OT-style analysis (every gene, train cells) before CardamomOT, 2 report pages
        self.classical_ot_max_cells = 5000       # run_classical_OT: at most this many cells per (sample, time) in the couplings (others: kernel regression)
        self.run_test = True                    # infer_test + check_test_to_train on the held-out cells (needs split = 'train')
        self.simulate_perturbations = True       # simulate_network_KOV + check_KOV_to_sim (perturbation_simulation sheet)
        self.species = 'auto'                    # 'auto' (from gene names), 'human' or 'mouse': degradation rates, proliferation signatures, literature prior
        self.senescence_gating = True            # get_proliferation_rates: the senescence signature gates the proliferation score
        self.overwrite_degradation_rates = False  # get_degradation_rates: replace the d0/d1 already stored in the AnnData files
        self.report_normalize = False            # report UMAPs: counts normalised per cell
        self.report_log1p = True                 # report UMAPs: log1p of the counts
        self.report_n_umap = 4000                # report: maximal number of cells per stage in the UMAPs (0 = all)
        self.cell_depth_for_representation = True    # report, cell-type classifiers: counts / depth factor (if computed) for data and model draws (drawn at the depth of the cells they mimic); False = raw counts
        self.capture_depth_for_representation = True  # multiome, check steps and report: fragments of the model drawn at the reference capture (median, capture factor 1) and data fragments / capture factor (q / q_ref); False = model drawn at the capture of the cells they mimic, data raw
        self.embedding_method_visualization = 'umap'           # report: 2-D embeddings with 'umap', 'pca' or 'phate'
        self.classifier_method = 'logistic'  # cell types of the model outputs (report, notebooks): 'random_forest' or 'logistic'
        self.classifier_balance = 0.5  # exponent gamma in [0, 1] of the class weights of these classifiers: each cell weighted by 1 / count^gamma of its type in its sample, so that a type of frequency f weighs f^(1 - gamma): 0 = frequencies of the data (rare types under-predicted), 1 = every type alike (rare types over-predicted), between = imbalance compressed

        ### Default behaviour
        self.seed = None # Random seed for reproducibility (main process and parallel workers); None = not seeded (runs vary), except the simulations (WT, KO/OV, test, count draws), always seeded (0 if None) so that they share their random numbers

        ## Compute mixture parameters
        self.force_basins = 1.0 # Do we want to ensure the means to be preserved by the NB mixture ? It may not preserve multistability
        self.temporal_basins = 1 # Is it preserved temporally ?
        self.seuil = 1e-2 # minimum for beta mixture parameters (second parameters)
        self.batch_size_mixture = 4096 # NB mixture: at most this many cells per time for its initialization (initial_modes, single_mode; None: all); the grids use every cell

        # Observation model of the network terms
        self.min_mixture_components = 1 # NB mixture: minimal number of modes (1: a gene without separated modes keeps a single one)
        self.mixture_min_percentage = 5 # NB mixture: second start of each grid at the mixture_min_percentage and 100 - mixture_min_percentage percentiles of the non-zero counts (at the reference depth), the first being the modes of the initialization, the start of best likelihood being kept for each number of levels; and upper bound of the mean of the high mode: the value above which lie the mixture_min_percentage % highest cells of the gene, at the time where it is the highest (so that the high mode does not drift to the tail of the counts). 0: first start only, no bound
        self.criterion_weights_per_time = False # mixture_selection_criterion: False = the level weights counted once (permissive: the weights of the times are pulled together by their Dirichlet prior), True = once per time
        self.mixture_transit_nodes = 1 # >= 1: every number of modes of two or more has the transitions between adjacent modes, this many levels in each interval (regular on the logit scale of sigma, the mass of each transition per time spread evenly on them: uniform on the logit scale), free in the criteria (always there, nearly empty for a gene that hardly switches: they must not penalise its modes); with central modes, one transition from the lowest to the highest mode for the choice of the number of modes (a central mode = an accumulation on top of it), freed per interval once chosen; 0: modes only
        self.mixture_selection_criterion = 'bic' # number of modes (2..max_grid_levels, central plateaus) of each gene, NB alone: 'icl' = BIC + 2 x entropy of the posteriors (penalises overlapping modes: stringent on the plateaus), 'bic' = -2 loglik + p log n; each number of modes with its transitions; one mode against two always by BIC
        self.mixture_central_position = None # three modes: position sigma of the central mode between the extremes, fixed (0.5: the middle; more modes: evenly spaced central modes); None: learned in the M-step within [0.05, 0.95]
        self.max_grid_levels = 2 # >= 2: the mixture of each gene is the continuous model of the counts, NB of the burst frequency k_low + (k_high - k_low) sigma at the depth of the cell, sigma on two extreme modes and up to max_grid_levels - 2 central modes at positions learned between them, with weights per time (fit_grid_mixture, from the modes of the initialization and from percentiles of the counts); its levels are the modes of the whole inference (basins, forcing, targets of the network); one mode against more is chosen per gene by BIC, the number of modes among 2..max_grid_levels by mixture_selection_criterion, each with the transitions between its modes (mixture_transit_nodes).
        self.multiome = False # infer_mixture: joint mixture of the RNA and of the ATAC fragments of the regions linked to each gene (Data/atac.h5ad, CardamomOT/multiome; genes with regions: 2 modes of sigma, or 3 with a central one when max_grid_levels >= 3, the other intermediate stable levels from the chromatin); False: RNA only
        self.max_chrom_levels = 2 # multiome: >= 2 accessibility levels per region (0, 1 and learned intermediate levels, start np.linspace), chosen per region by BIC on the joint likelihood, with the RNA transitions in the fit; several regions per gene give intermediate gates with 2 levels already
        self.max_regions_per_gene = 3 # multiome: genes with at most this many selected peaks are first fitted with each peak as a module of its own (layer 1), then grouped into max_modules_per_gene modules by the within-time correlation of their levels; genes with more peaks are grouped directly from their fragments alone (pairwise co-occurrence per time)
        self.max_modules_per_gene = 1 # multiome: at most this many chromatin modules per gene (one switch each, read through its peaks with loadings learned in the mixture), their number chosen by BIC; 1 = a single chromatin variable per gene
        self.estimate_gate_offset = False # multiome: gate offset g0 of each gene (transcription with closed chromatin, k_low + dk g0) learned in the mixture against g0 = 0 by BIC; False = g0 = 0 (closed chromatin transcribes at k_low)
        self.max_chrom_states = 8 # multiome: at most this many chromatin states per gene (product of the levels of its modules, or of its peaks in layer 1); a level that would exceed it is not tried
        self.compute_atac_capture = True # multiome, estimate_atac_capture: capture q_n of each cell from reference peaks always open (whole peak set of Data/atac.h5ad), written to obs['atac_capture']; False = only reads an existing one (never removed)
        self.atac_capture_reference_peaks = 1000 # multiome, estimate_atac_capture: number of reference peaks (most detected, then most homogeneous across the groups sample / time / cell type)
        self.atac_copies = 2 # multiome: copies of each region, moving together: fragments ~ Binomial(atac_copies, level x capture + (1 - level) x eps)
        self.atac_eps_max = 0.1 # multiome: upper bound of the background eps of each region (fragment probability of a closed copy)
        self.atac_eps_prior = 0.01 # multiome: mean of the weak prior on eps of each region; var['atac_eps_prior'] of Data/atac.h5ad per region where given (e.g. from the fragments outside peaks)
        self.atac_eps_prior_count = 10 # multiome: weight of that prior, in closed copies seen (0: no prior); sets eps where a region is never closed
        self.mixture_dispersion_per_mode = True # NB mixture: dispersion per mode, rates c_l = c e^{delta (1 - sigma_l)} of the levels of each gene (c that of the high mode, the means of the modes unchanged; 0 <= delta <= dispersion_max_share log(k_high / k_low): bursts at least as large in the high mode, the frequency carrying most of the change of the level, with the same switch as kon), kept for a gene if its BIC drops by more than dispersion_bic_margin (cardamomOT/mixture_dispersions.npy); used by the posteriors of the modes, the NB draws of the checks, the burst sizes of the mRNA bridges, and the bursts of the refine SDE and of the PDMP simulations (f = e^{delta (1 - sigma)} times more frequent and smaller, sigma read from kon); shared mixtures only (not per-sample mixtures nor multiome genes with regions)
        self.dispersion_bic_margin = 20 # mixture_dispersion_per_mode: BIC drop required to keep the dispersion per mode of a gene (one parameter more)
        self.mixture_weights_by_cell_type = True # NB mixture: weights of the modes per (time, cell type) (cell types of the gene selection) in the whole fit of each gene (initialization, choice of the grid, dispersion per mode), each pulled towards the weights of its cell type over all the times by mixture_type_min_cells cells (Dirichlet prior: a type of a few cells at a time takes the weights of its type, not those of the time, which mix the types): the posteriors of the modes (proba_init) take the weights of the cell's type at its time, so that the other genes (through the cell type) settle the ambiguous cells; the EMD masses and pi_init stay per time (mean over the cells); per time without cell types
        self.mixture_type_min_cells = 30 # mixture_weights_by_cell_type: strength (cells) of the prior pulling the weights of each (time, cell type) towards those of its type over all the times (themselves pulled towards the weights of all the cells), and smallest (time, cell type) group of the initialization (groups of extreme modes)
        self.dispersion_max_share = 0.5 # mixture_dispersion_per_mode: largest share of the log change of the level k_high / k_low carried by the burst size (0 <= delta <= share log(k_high / k_low)); the low modes, nearly Poisson, sit at this bound, which sets their burst size in the dynamics (refine SDE, PDMP)
        self.dispersion_max = 9.0 # NB mixture: cap of the rate c of the counts NB(k, c) (Fano factor 1 + 1 / c at least 1 + 1 / dispersion_max), applied while fitting (initialization, single mode, levels of the grid): Poisson-like genes would otherwise drift towards c -> infinity at fixed k / c
        self.grid_network_precision_max = 100 # upper bound of the precision kappa of the network prior on the levels in the basin updates (kappa_estimation), estimated per sample and gene at each update for every gene of two levels or more, at least 1
        self.kappa_estimation = 'moments' # precision kappa of the network prior on the levels (basin updates, score 'marginal'), per sample and gene, every gene of two levels or more included (a tempered Bernoulli for two levels), within [1, grid_network_precision_max]: 'moments' = moment matching, exp(-kappa C) taken as locally Gaussian (mean (1 / C'') / mean (level - sigma)^2; underestimates kappa for the ordinal prior); 'likelihood' = the kappa maximising the likelihood of the counts of the cells under the prior at the current sigma, sum_i log sum_l exp(ll_il) p(l | sigma_i; kappa) (grid in log kappa)

        ## Basins of the cells (EM of fit_network)
        self.one_hot_probas = True # basin of each cell (forcing of the trajectories) = mass-constrained assignment (EMD) of the mixture posteriors under the mode masses, then of the costs with the network term (ramped, weighted per gene) in fit_network, in both cases; True: network fit on these basins (classification EM); False: network fit on the expected modes under the posteriors updated by the network, entropic OT of regularization 1 under the same masses with the network term at full weight (E-step: posterior x network prior x mass factors), the targets going from the EMD basins at the first iteration to these expected modes at min_n_loops
        self.transit_destination_targets = True # True: the network target of a cell on a transition level is that of the mode it is going to, P(rise) x upper mode + (1 - P(rise)) x lower mode, P(rise) per cell from its trajectories (prior share of rises pi: the moves up and down of the trajectories landed on the cell, from the previous state and to the next one, with one pseudo-move at the position of the level, the moves weighted from 0 at the first iteration to 1 at min_n_loops: from the targets of False to the trajectories) and the network term of the basin updates at the cell's proteins, the level costing -log((1 - pi) exp(-lambda C_low) + pi exp(-lambda C_up)) (basins, soft posteriors, score 'marginal'); False: the position of the level; not with weight_network_distribution
        self.weight_network_distribution = 0 # one_hot_probas = False, targets of more than two levels: weight of the distribution term of the network fit and of the stopping error, sum over (sample, time) of sum_i (sigma_(i) - q_i)^2 (sorted sigmas against the quantiles of the levels under the mean posterior of the cells: 1-D Wasserstein-2), so that the network keeps the spread of the targets and not only their mean per cell; ~2 x the weight of the cross-entropy near sigma = 0.5; 0: not computed

        self.weight_flow_matching = 1/3 # weight of the flow-matching term of the network fits (end-state term: 1 - weight), ramped from 0 at the first iteration to this value at min_n_loops
        self.flow_matching_nodes = 1 # flow matching: number of nodes in each interval, equally weighted, placed by flow_matching_nodes_position; the regulators at their protein states there and each target at its kon in force (mode of the start state before its switch alpha, of the end state after it)
        self.flow_matching_nodes_position = 'mean' # 'mean': around the mean switch a of the state (alphas of the genes that change mode): a itself if the number of nodes is odd, then as many nodes equally spaced inside [0, a] as inside [a, 1] (1: a; 2: a / 2, (1 + a) / 2; 3: the three); None: equally spaced inside the interval, (q + 1) / (Q + 1)
        self.flow_matching_in_ot = False # True: the network term of the OT cost also has the flow-matching term, at the weight of the network fits (same ramp), on the nodes of each pair (same bridge as its end protein); much more computation
                   
        # Per-cell sequencing depth
        self.depth_model = 'mean' # with depth factors: 'burst_frequency' = the depth multiplies the burst frequency, NB(k s, c) (Fano factor independent of the depth); 'mean' = it multiplies only the mean, NB(k, c / s) (dispersion k fixed, as scVI)
        self.use_depth_factor = True   # use obs['depth_factor'] (estimate_cell_depth) in the NB model and simulations; False = s_i = 1 (an existing factor is kept but ignored)
        self.compute_depth_factor = True # estimate_cell_depth computes the diagnostic and writes obs['depth_factor'] if needed; False = only reads an existing factor (never removed)
        self.allow_depth_correction = True  # estimate_cell_depth: apply the per-cell depth factor s_i when the diagnostic recommends it
        self.depth_method = 'poissonian'  # depth factor: 'group_median', 'poissonian' (Fang & Pachter, 2025), or <project>/depth_methods/<name>.py
        self.depth_method_params = {'reference': 'sample_pairwise'}       # parameters of the depth method
        self.depth_by_cell_type = False     # estimate s_i within (sample, time, cell type) groups; False = (sample, time) only:
                                            # cell types derive from expression, normalising within them pulls cells to their type (circular)
        ## Infer network (single network: kon = sigmoid between the lowest and the highest mode of each gene)
        
        # Loop for the inference
        self.min_n_loops = 10 # minimal number of iterations in inference loops
        self.fit_ot_cost = 'ce' # network term of the OT cost of the trajectories: 'ce' = cross-entropy KL(tau || sigma), genes weighted by w = 1 - k_low / k_high; 'euclidean' = 2 (sigma - tau)^2 (uniform resolution of the levels, while the cross-entropy resolves the extreme levels finely and the intermediate ones coarsely), genes weighted by w^2 (kon in units of the highest mode); 'ordinal' = cross-entropy through two monotone warps of [0, 1] sending the central main mode (three main modes; with more, the central one nearest to 1/2) to 1 - 0.05 and 0.05, so that it is resolved as finely as the extreme modes (the cross-entropy with two main modes), genes weighted by w; with soft targets (one_hot_probas = False), against the expected warped targets of the levels E_q[T_k(tau_l)] (the network fit, the OT, the stopping errors, the score and the free-running fit: a cell split between the extreme modes is not taken for the central one); the stopping errors use the same cost and gene weights
        self.ot_cost_scaling = 'median' # OT cost of the trajectories: estimator of the scale of each term; reference: the scale of the excess of the network term (prediction) over the best source of each target, to which are brought the chromatin term (prediction, on its excess) and the mRNA (with the gates) and protein terms (displacements between the two times, on themselves); the entropic regularization, the unbalanced relaxation and the transition penalty relative to the scale of the excess of the total cost (the plans only see the differences between the sources of a target); classical OT: scale of the distances. 'median' = median over the pairs; 'spread' = spread over the sources of each target (q90 - q10, median over the targets), which sets the influence of each term on the plans (their weights then act as such); 'mean' = mean over the pairs, the term clipped for each target at its quantile ot_cost_clip over the sources (on an excess, no collapse when most sources tie, unlike the median)
        self.ot_cost_clip = 0.8 # ot_cost_scaling 'mean': quantile over the sources of each target at which the term is clipped (robust to the pairs of very large cost, which the plans exclude anyway); 1: plain mean
        self.fit_network_cost = 'ce' # data term of the network fit (and its QUT, and the 'ce' score of model_learning_score) and network prior on the levels of the basin updates (and the 'marginal' score), so that the EM is coherent: 'ce' = cross-entropy (logistic regression on tau, convex), prior exp(-kappa KL(tau_l || sigma)) ~ Binomial(kappa tau_l; kappa, sigma) (Bernoulli of sigma for two levels); 'euclidean' = 2 (sigma - tau)^2 (non-convex), Gaussian prior exp(-2 kappa (tau_l - sigma)^2); 'ordinal' = the ordinal cost of fit_ot_cost (non-convex), prior exp(-kappa ordinal(sigma, tau_l)), soft targets the expected warped levels; 'ordinal' not with mixed_effect_model_conditions. Multiome (genes with regions): every network cost compares sigma with u = RNA position / gate (target of sigma), weighted by the gate (g C(sigma, u)), the central mode of the ordinal cost being that of sigma (mu), never a gate
        self.ot_gene_weight_schedule = True # gene weights of the network term of the OT and of the EMD basins stay at 1 - k_low / k_high (squared for the euclidean OT) until min_n_loops (with model_learning_grn, the last iteration of its family selection), then go to their end weights over min_n_loops iterations, a single geometric ramp, same sum: equal weights for the EMD basins, and for the OT with False; True: for the OT, 1 / null deviance of the gene in fit_ot_cost (mean cost of the best constant prediction over the basins of the real cells of the sample, 2 Var(tau) for the euclidean cost, floored at that of a gene of std 0.05: each gene weighs as the fraction of its deviance explained, a population missed costing the same whatever its share); False: equal weights at the end; in both, the stopping counter starts at the end of the ramp. The free-running fit of the refine uses the weights of the end of this schedule (on the hard modes of each sample, in its cost sde_mode_cost)
        self.count_max = 5 # Stopping criteria
        self.max_iter = 40 # max iteration for main loop
        
        # Trajectory inference with OT
        self.stopThr_init = 1e-7 # initial tolerance for sinkhorn algorithm
        self.batch_size_traj = 1024 # Maximum number of cells used per time point per sample for solving EOT problems in the inference.
        self.batch_size_traj_exp = 1024 # Target size of the real (experimental) cell batches matched against each reconstruction batch; decoupled from batch_size_traj so the OT target pool can stay well-sized even when batch_size_traj is kept small for cost.
        self.n_strata_traj = 5 # Real-cell batches are stratified by cell type if available, else by this number of k-means clusters (0 = uniform batches)
        self.transition_constraint_weight = 0.5 # samples with transition_rates / TRANSk: their OT plans keep, for each source cell type, the split of its mass among the target types of the model of the types (rows of exp(G dt), G = transitions + net rates of the interval), by a KL penalty of weight w x typical excess cost, in the units of unbalanced_reg (trajectory OT: exponent fixed at every iteration as the target relaxation) and of growth_reg_source (growth pass: not annealed); w below them: a composition of the targets off the model goes mostly into the splits rather than into the target marginal or the growth (R_opt); inf: exact split, 0: no constraint (the growth of each type stays with the marginals)
        self.unbalanced_reg = 10.0 # UOT relaxation of the target marginal if > 0: exponent f = reg_m / (reg_m + reg) of its value for reg_m = unbalanced_reg x typical excess cost and the entropic regularization of min_n_loops, fixed at every iteration; OT if 0. Higher = more constrained marginals (uncertainty of the proliferation rates)
        self.init_entropic_noise = 1.0 # Initial entropic regularization of the OT, relative to the typical excess cost of a pair (decreasing with the iteration)
        self.ot_fraction_final = None # sharpness of the trajectory plans at the end: None = annealed regularization init_entropic_noise x typical excess cost x n^-(1 - 1/n) throughout; a value in (0, 1] = fraction of the target cells within reach of a source (effective number of targets per source, exp of the entropy of its row of the plan, over the number of targets of the batch: independent of the number of cells): annealed until the end of the family selection of the GRN (model_learning_grn; min_n_loops without), then the fraction of each (sample, interval) decreases geometrically to this one until the end of the ramps of the transport (gene weights of the OT with ot_gene_weight_schedule, warm-up of the chromatin network and its family selection; min_n_loops more iterations without), then held (the iterations converge at a fixed temperature, as the stopping errors compare); an interval whose plans reach it earlier is held there; the regularization of each interval set at every iteration by a secant on its history (at most two Sinkhorn solves); one temperature per interval, the sharpness of each source following its costs; the test set at this fraction
        self.ot_fit_pairs = 3 # pairs of the trajectory OT plan per trajectory state in the network fits: each trajectory still follows one target drawn from its row of the plan, and K - 1 more targets drawn from the same row (own random stream: the trajectories do not change with K) add rows to the network fits (end proteins and flow-matching nodes on their bridges), each of the K pairs with weight 1 / K (Monte Carlo of the M-step on the whole plan); the samples, the sparsity levels and the EBIC count the rows with their weights; the basins, the alphas and the stopping errors stay on the followed pairs; 1: the followed pair only
        self.intensity_prior = 100 # mRNA term of the OT cost while n_iter <= intensity_prior (decreasing weight); < 1: random couplings at the first iteration, then network term only
        self.quant_samples = .95 # Quantile of cells number per sample to use for inference
        
        # Protein trajectories: forcing by the modes or the observed mRNA, scales
        self.inference_mrnas_direct = True # True: fit_network proteins from the linear mRNA bridges between observed mRNAs (prot_bridge_end, d0 >= min_ratio d1); False: driven by the modes only
        self.scale_proteins = 1 # Eventually rescale protein values (recommended:1-2)
        self.scale_mrnas = 100 # Eventually rescale mRNA values (recommended:100)
        
        # Inference of alpha = switch moment between each timepoint and modes
        self.alpha_threshold = .6 # max = 1, thershold for important transition to update alpha full
        self.n_pas = 20 # number of timesteps between timepoints for inference of alpha
        self.force_n_pas = False # if True, use n_pas as-is instead of auto-flooring it to the inter-timepoint interval length
        
        # Network inference with scipy
        self.qut_level = 0.05 # network fits: sparsity level = quantile universal threshold, level-quantile of the largest gradient at the null model under permuted targets (probability that no null edge enters a target without regulator); first fit, and refinement (garrote: its own threshold, theta of the first fit fixed)
        self.qut_n_perm = 20 # network fits: permutations of the target per fit for the quantile universal threshold
        self.network_ridge = 20 # network fits: Gaussian prior on the effect of each edge on the logit (w theta sd of the regulator), sd 2 logit(1 - 1/network_ridge); bounds the edges of nearly separable targets; kept in every refit (refinement, order refit and path of the EBIC; their deviance on the data terms only), without the L1 of the QUT there
        self.regulator_information_penalty = True # network fits: the outgoing edges of a gene cost more when its counts sort its cells poorly beyond the weights of their mixture group (regulator_information.csv of infer_mixture): its row of the prior times min(1, information / regulator_information_ref)
        self.regulator_information_ref = 0.2 # information (1 - mean entropy of the posteriors / mean entropy of the group weights) from which a regulator is not penalised
        self.network_relaxed = True # network fits: refinement without penalty (relaxed lasso): the first fit (QUT + ridge) sets the support and signs, the refinement re-estimates the effects on it without the L1 shrinkage, keeping the ridge (network_ridge) and the bounds; False: adaptive lasso at its own QUT
        self.max_bound = 10 # network fits of the loops: bound of the corrections c_e (theta_e = c_e theta_tmp_e) at the first iteration, decreasing linearly to refine_max_bound at min_n_loops (_refine_max_bound), relaxed or not; chromatin fits: corrections of the adaptive-lasso refinement (network_relaxed False) in [0, max_bound]
        self.refine_max_bound = 1 # network fits: corrections c_e (theta_e = c_e theta_tmp_e) in [0, refine_max_bound] in the loops from min_n_loops (end of the ramp from max_bound), in the EBIC path (network_bic_in_loop / _end; no transfer of the removed edges) and in every fit out of the loops (final refit); chromatin fits: relaxed refinement (network_relaxed True) and EBIC path
        self.network_bic_pruning_end = True # end of fit_network: regulators of each target selected by an extended BIC along the path of their strengths (|theta|, the proteins being normalised per gene), refits without L1 on the k strongest; the strongest always kept; always per sub-sample of the network fits (each fit pruned on its own states, then averaged: n of the same order everywhere, edges kept by some fits only shrink in the mean), the path from the first fit of each (core_inference, corrections up to refine_max_bound) in place of its refinement (from the current network if it changed since the fits); skipped when network_bic_in_loop pruned the network in the loop; refine_network_degradations keeps this support (refinement by the free-running fit
        self.network_bic_in_loop = True # EBIC pruning of every network update of the EM loop from min_n_loops + 1 on, once the family selection of model_learning_grn is over (trajectories, basins and alphas then built on the pruned network): the path from the first fit (core_inference) replaces the refinement (corrections up to refine_max_bound, its point with every candidate being the relaxed refinement); when it ran, no end pass (network_bic_pruning_end)
        self.network_bic_debias_bound = True # network fits of the loops and final refit: per-edge bounds of the corrections times c_e >= 1 = network_bic_debias_steps Newton steps (BFGS-updated Hessian) on the data terms of the refits from the first fit (the shrinkage left by its penalties; network_bic_debias_joint): refine_max_bound c_e in the EBIC path, max_bound c_e (adaptive lasso) or refine_max_bound c_e (network_relaxed) in the refinement of the loops, refine_max_bound c_e in the final refit; same in the fits of the chromatin regions (fit_region, with the speed profiled too); c_e in network_bic_selection.csv (debias, GRN); False: c_e = 1
        self.network_bic_debias_steps = 5 # network_bic_debias_bound: number of Newton steps (BFGS-updated Hessian after the first) computing c_e, GRN and chromatin regions; 1 = one plain Newton step (smaller c_e), more = closer to the optimum of the unpenalised refit
        self.network_bic_debias_joint = True # network_bic_debias_bound: c_e of all the edges together with the free basals (and the speed for the chromatin regions), the Hessian damped where nearly collinear (smallest eigenvalue of its correlation form lifted to 0.01), a correction going below 1 kept at 1 without refitting the others (no transfer of effects); False: each edge alone with the free basals profiled out (the others at 1; overestimates c_e of correlated regulators of the same sign)
        self.network_bic_ordered = True # EBIC path (GRN and chromatin regions): bound factors of its refits (refine_max_bound, times c_e with network_bic_debias_bound) non-increasing along its order: each edge at most the smallest factor of the edges before it, so that the ratios of the largest values allowed never exceed those of the first fit (an edge entering later never allowed more relative growth than those before it); no constraint within a tie group (network_bic_tie); signed priors at their rank (value inferred, never removed), the anchor out; limits the maximum allowed, not the fitted values
        self.network_bic_gamma = 0.8 # EBIC pruning: k log(real cells) + 2 gamma log C(K, k) for k regulators among the K candidates of the first fit (Chen & Chen 2008)
        self.network_bic_max_regulators = 10 # hard cap of the regulators of each target gene and chromatin region after every network fit, before the EBIC pruning too (sparse network for the OT from the start): refinement on the strongest of the first fit (order and tie groups of the EBIC path; anchor and signed priors kept, not counted), mean of the sub-sample fits capped on its |theta|, EBIC path stopped there (the weaker candidates removed); None: no cap; off with hard_forcing_ref
        self.network_bic_tie = 0.8 # EBIC pruning: a regulator of the path at least this fraction as strong as the previous one (score of the order: |theta| of the first fit) enters or leaves with it (chains split into pairs; None: off)
        self.network_batches = True # network fits (EM loop, family selection, EBIC, final refit): True = fits on stratified sub-samples (batches) of the trajectory states, then their mean (sizes: network_batch_states_per_param); False = one fit on all the states, no split nor mean
        self.network_batch_states_per_param = 20 # Trajectory states per parameter of a target-gene fit: network sub-sample size = network_batch_states_per_param x parameters (stratified by time and sample), parameters = effective regulators x network conditions + per-sample basals, effective regulators = min(K, max(s log K, largest first-fit support)) for K candidates and s = network_bic_max_regulators (lasso-type rate s log K), capped at half of the states of the update
        self.network_min_batches = 4 # network fits with network_batches: minimal number of sub-samples of an update (stratified, overlapping when the states would fill fewer), each of at most half of its states
        
        self.chrom_self_regulation = False # multiome, chromatin network: True: the protein of the gene of a region among its regulators, free in the first fit, then held at its value as the anchor of the scale of the refits when the first fit keeps it, the basal held otherwise (as in the GRN); False: left out (the basal then the anchor) (the protein of a gene is a lagged copy of the accessibility of its regions, which can stand for their memory)
        self.weight_chromatin_cost = 1.0 # multiome: weight of the chromatin term of the transport cost (-log p(fragments of the target | source, chromatin bridge) summed over the fitted regions, relative to the best source of each target and brought to the scale of the excess of the network term over the best source of each target (ot_cost_scaling)) added to the network term (gated cross-entropy); 0: none
        self.chrom_network_mode = 'delayed' # multiome, network fits: 'full': chromatin network from the first iteration (its term in the transport cost, the switches of the trajectories and the ancestors of the E-step ramped in over min_n_loops); 'delayed': the gates of the cells only until min_n_loops (transport, network fits and errors gated, no chromatin network, no chromatin term nor interpolation), then the chromatin network as in 'full', its terms ramped in over min_n_loops from its start, and with model_learning_grn not before the families of the GRN are selected; in both, the switches of the regions inside the intervals (alpha_c) from the first iteration, under the initial chromatin network (theta = 0, basal of the mean accessibility, speeds of the mRNA clock: switch times under constant rates) until its first fit; 'gates': the gates only (ablation without chromatin network)
        self.chrom_fit_period = 1 # multiome: the chromatin network is refitted every chrom_fit_period iterations while the GRN is still fitted, at every iteration once the GRN is frozen
        self.chrom_error_mode = 'joint' # multiome, stopping: 'separate': an error and a counter per network, the GRN error (network term of the transport, gated) before / after its fit and the chromatin error (chromatin term of the transport, -log p(fragments of the target | source, two-node bridge) in excess of its floor -log max(L0, L1), per pair of the plans) before / after its fit; each network frozen (no more fits, kept in the transport) when its counter reaches count_max, the loop stopping when both are; 'joint': one error, the GRN error + the chromatin error at the scale of its term in the transport of the iteration (chrom_scale x the ratio of the scales, per unit of gene weight as the GRN error), both networks stopping together; the scale of the chromatin term frozen once the terms are ramped in, so that the errors of the iterations compare.
        self.chrom_ratio_smoothing = 0.3 # multiome: weight of the current iteration in the ratio of the scales of the network and chromatin terms of the transport (geometric moving average per interval over the iterations; 1: no smoothing), frozen per interval once the chromatin terms are ramped in (end of the ramp)
        self.chrom_qut_level = 0.1 # multiome, chromatin network fits: QUT level of the L1 (as qut_level for the GRN; higher: sparser)
        self.chrom_min_level_fraction = 0.02 # multiome, chromatin network fits: a region whose minority level (closed or open, posterior > 0.5) holds less than this fraction of the cells has no regulators (basal and speed only), as a gene with a single mode in the GRN
        self.chrom_network_ridge = 10 # multiome, chromatin network fits: ridge of the edge effects (as network_ridge for the GRN; lower: stronger)
        self.chrom_speed_clock = True # multiome: speeds of the regions from the mRNA clock of infer_mixture (independent of the trajectories: contrast of the mRNA of the gene between open and closed cells, open read on the fragments alone, over the span of its basins, rho = d0 / (d0 + kbar) with the d0 of the data): values of the loop (fixed unless chrom_kbar_fit) and centres of the speed priors; False: the prior centre of the sampling times
        self.chrom_kbar_fit = True # multiome: False = speeds of the regions fixed in the loop at those of the mRNA clock of infer_mixture (at least the lower bound of the mean accessibility), as d0 and d1 (they set the persistence of the plans), recalibrated by the free-running fit only; True = refitted in the loop (chrom_kbar_period, chrom_kbar_prior_weight); with chrom_self_regulation, by the fit without the self-regulation, then held in the fit with it
        self.chrom_kbar_period = 3 # multiome, with chrom_kbar_fit: the speeds are held at their start values while the chromatin terms are ramped in, then fitted every chrom_kbar_period chromatin fits (held in between)
        self.chrom_kbar_prior_weight = 10.0 # multiome, with chrom_kbar_fit: weight of the log-normal speed prior of the loop fits (variance tau0^2 / weight, tau0 = log 10), constant over the iterations
        self.chrom_rna_readout = True # multiome: the data of a cell on its binary regions read by the joint mixture (fragments and mRNA of the gated genes: its open posterior over the mean posterior of its sample and time) in the chromatin network fits, the chromatin term of the transport and the chromatin error (QUT null: cells of the same sample and time drawn by their posterior of the drawn state); False: the fragments alone; the mRNA clock always reads the fragments alone; the free-running fit reads the fragments alone with explicit mRNA (sde2: its simulated mRNA is compared with the data), this readout otherwise (ODE, sde1)
        self.chrom_stationary_start = True # multiome, chromatin network fits: the cells of the first time of each sample also read at the stationary law of their regions under their proteins (open probability sigma(Z(P)), the system at rest before the first time), with the weight of their intervals; False: the first time only as sources of the intervals
                
        # Penalization/prior information
        self.stimulus = 1.0 # 1 if we simulate with a stimulus. If not we can penalize the stimulus with a value between 1 and 0: 0 = no sitmulus
        self.prior_network_pen = 1.0 # 1 if we don't use prior information. If not we can penalize the non-existing age in prior network with values between 1 and 0: 0 = impossible edge
        self.constrain_basal_uniform = 1.0 # >= 0 penalty strength that pushes per-sample basals to be equal (ignores samples pinned by KO/OV basal_ref)
        self.network_condition_pen = 1.0 # >= 0, with >= 2 values of obs['network_condition']: L1 penalty on the deviations of each condition's network from the shared one (minus those of inter_ref from its mean), relative to their quantile universal threshold (1 = shared network and deviations each at their QUT; large = reference deviations, i.e. a common network without per-condition inter_ref; 0 = independent networks)
        self.mixed_effect_model_conditions = False # with >= 2 values of obs['network_condition'], each one a patient: mixed model psi_p = theta_mean + eps_p of the network (eps_p ~ N(0, tau2), one tau2 per target gene shrunk towards the pooled one) and random effect on the patient means of the basals; burn-in with network_condition_pen until min_n_loops, variances solved there on the frozen trajectories (Laplace REML) and fixed for the rest of the inference, which replaces network_condition_pen, constrain_basal_uniform and alpha
        self.hard_forcing_ref = False # if True, constrain all network params to ±ref_constraint_pct around inter_ref
        self.ref_constraint_pct = 0.01 # fractional tolerance around inter_ref values for bounds (used when hard_forcing_ref=True)
        # Filtering
        self.seuil_min_network_intensity = 1e-2 # |effective theta| below = absent edge: set to 0 after every network fit (every use of the network, sigma skipping the zero edges; the only filter of the network, its sparsity being set by the QUT), support of the free-running fit, references (inter_ref) below are ignored; min |theta| of the kept signs (inter_ref above it, ref_network < -1 or > 1)

        ## Model learning of the regulation functions (inference/sigma.py)
        # GRN: regulation function sigma of the burst frequency
        self.model_learning_grn = True # True: the family of the GRN regulation function sigma of each target gene is selected in fit_network among model_learning_link x model_learning_phi, and sigma_spec_grn (saved as cardamomOT/sigma_spec_grn.npy) is used by every later step; False: logistic of a linear input for every gene (default model, sigma_spec_grn ignored)
        self.model_learning_link = ['logistic'] # with model_learning_grn: candidate links of sigma (logistic only for now)
        self.model_learning_phi = ['herbach'] # with model_learning_grn: candidate transformations of the regulators, phi(P) = P ('identity', sigmoid of a linear input, not a default candidate: within 0.09-0.14 of the Herbach type of m = 2 on [0, Pbar], and unbounded beyond Pbar), log(1 + P / kappa) (Hill type, graded) or the Herbach type (saturating, 0 at P = 0, theta at saturation, Hill transition of coefficient m around the threshold s halfway between its low and high protein levels; form set by model_learning_herbach_form; one candidate per m of model_learning_herbach_m); a single link and phi (and m): that family is forced for every gene and the whole pipeline (no selection, no extra cost), e.g. ['logarithm'] for Hill functions; 'logarithm' is not a default candidate, as it matches the Herbach type of m = 1 on [0, Pbar] within 0.04-0.08
        self.herbach_threshold_sd = 1.0 # exact Herbach targets: the threshold s_ij of each edge is learned in the refinement of the network fits (Gaussian prior of this sd on log s_ij around the threshold s_j of the regulator, s_ij within [0.01, 2] x Pbar), a lower threshold lifting the repression bound -log(1 + (Pbar / s_ij)^m) of a fixed one; self-regulations keep theirs; None / 0: thresholds fixed at s_j. The approximate form keeps s_j (linear in theta, its threshold would mimic m)
        self.model_learning_herbach_form = ['approximate'] # with model_learning_grn: forms of the Herbach candidates, 'approximate' = linear in theta, phi(P) = Pbar h(P / s) / h(Pbar / s), h(x) = x^m / (1 + x^m) (theta times a Hill step: the contribution of Herbach et al. to first order in theta), or 'exact' = psi(t, P / s) = log((1 + e^t (P/s)^m) / (1 + (P/s)^m)), nonlinear in theta (theta Pbar = its effect at the high mode); the first form is the base form, with which m is selected in [model_learning_start, model_learning_freeze); with a second form, a form window of the same length follows, in which each target compares its base family (m*) with the second form at m* (and its neighbours with model_learning_form_neighbours) (BIC of the learned thresholds, model_learning_threshold_bic); the current family of each target sets sigma everywhere
        self.herbach_threshold = 0.5 # Herbach targets: threshold s_g of each regulator at the position x between the lowest and highest modes of its mixture kept, s_g = Pbar (lo + (1 - lo) x), lo = k_low / k_high: None = x of its central mode (with several, the one nearest to halfway), whose state then gives about half the effect (an intermediate state passed on to the targets), x = 0.5 with two modes (binary effect); a value in [0, 1] = that x for every gene (0.5: halfway between the low and high levels); [min, max] = the x of None clipped to [min, max]
        self.model_learning_form_neighbours = False # with model_learning_grn, form window: the second Herbach form is tried at the m* of the target only (False) or also at the neighbours of m* in model_learning_herbach_m (True: up to two more fits per update)
        self.model_learning_herbach_m = [1, 2, 4] # with model_learning_grn: Hill coefficients m of the Herbach candidates (one candidate family each, m of the target selected with its family)
        self.model_learning_kappa = 0.1 # with model_learning_grn: kappa of every regulator (phi = log) relative to the protein level Pbar of its highest mode (scale_proteins); phi is normalised so that phi(Pbar) = Pbar
        self.model_learning_start = None # with model_learning_grn: first iteration of the selection (None = min_n_loops), before it every target is of the Herbach type of the m of model_learning_herbach_m closest to 2 (the first candidate if no Herbach one), while the targets ramp from the EMD basins to the posteriors
        self.model_learning_freeze = None # with model_learning_grn: end of the window of the base form (None = model_learning_start + 3), followed by the form window of the same length when model_learning_herbach_form has a second form; the families are then fixed and the loop converges with them (it stops only after the windows)
        self.model_learning_period = 1 # with model_learning_grn: iterations between two selections from model_learning_start (> 1: the network is refitted with the current families in between; the last cycle is completed before stopping)
        self.model_learning_margin = 0.01 # with model_learning_grn: a target changes family when the score of another one is lower by this relative margin at two consecutive selections
        self.model_learning_threshold_bic = True # with model_learning_grn and herbach_threshold_sd: the score of an exact Herbach family is penalised by (k / 2) log N / N per state (BIC of its k learned edge thresholds, N states scored), since the families are scored on all the data (validation on the test set); False: no penalty
        self.model_learning_score = 'marginal' # with model_learning_grn: score of the families on all the states (mean fit of each family; validation on the test set), 'marginal' = negative log-likelihood of the counts under the network prior on the levels, -log sum_l NB(x | k_l) p(l | sigma) (likelihood maximised by the EM), 'ce' = cross-entropy against the expected levels under the current posteriors (EM Q function; favours the current family through the cells whose counts do not discriminate the levels)
        self.sigma_spec_grn = None # with model_learning_grn: (G_tot, N_SPEC + G_tot) phi, link and Hill coefficient of each gene as a target, scale kappa, high-mode level and threshold as a regulator, thresholds of the edges (inference/sigma.py), set by the selection; None = all logistic
        # Chromatin: opening function of the regions (independent of the GRN sigma)
        self.model_learning_chrom = True # multiome: the opening function sigma_c of each region is selected in fit_network as the GRN sigma (model_learning_grn): the candidates of model_learning_link x model_learning_phi linear in theta (Herbach of form 'approximate', Hill coefficients model_learning_herbach_m; regulators with the kappa, Pbar and thresholds of the GRN), every region of the start family of the GRN, selected per region (chromatin term of the transport, model_learning_margin at two consecutive selections) in a window of the length of the GRN one starting min_n_loops iterations after the introduction of the chromatin network; the chromatin network then stops only after it; kept in sigma_spec_chrom (simulations); False: logistic of a linear input
        self.sigma_spec_chrom = None # with model_learning_chrom: families of the regions and their regulators (sigma.chrom_spec: rows r < R (phi, link, m), rows R + g (kappa, Pbar, threshold)), set by fit_network; None = all logistic of a linear input

        ## Refine: kinetic rates (and network) by the free-running fit of the simulation model (refine_network_degradations, inference/sde.py)
        self.traj_cell_types = None # Cell type of the real cell behind each trajectory state (set by fit_network)
        self.use_temporal_degradations = 1 # If so, compute temporal degradation rates for simulations ?
        self.degradation_rates_per_condition = True # with network conditions: network, d1, d0 / d1 and the scale of theta refined separately per condition (its samples and genes, its network as rappel; stored per sample); False: one shared fit from the mean network (forced True with select_genes_per_condition)
        self.fit_scale_theta = True # refine: scale of theta per target gene (and interval with use_temporal_degradations) learned in the free-running fit (within [1/5, 5]); False: scale 1
        self.sde_refit_network = False # refine with refine_theta_with_sde: True = network refitted (final = 1) on the reference proteins of the free-running fit before it; False = the network of fit_network, refined in it (always refitted on the unitary proteins of the ODE and the protein-only PDMP with inference_mrnas_direct)
        self.sde_free_theta = False # refine with refine_theta_with_sde: network and basal learned from scratch (start 0, every entry with its sign; no rappel; L1 on theta at the QUT), windows from the first observed time only over the whole time course (only the initial proteins are used): as if everything was learned from the output of infer_mixture
        self.sde_adaptive_lasso = False # with sde_free_theta: second pass, adaptive lasso (weights 1 / |theta| of the first pass, on its support) at its QUT per target, from the null model of that target given the first pass (its column of theta at 0, its basal refitted, its observations permuted)
        self.sde_qut_reps_adaptive = 10 # with sde_adaptive_lasso: replicates of the null models of the targets given the first pass (QUT of the second pass)
        self.sde_qut_cells = 512 # free-running fit with sde_free_theta: QUT on a fixed subsample of sde_qut_cells trajectories per window and observed cells per time, its level rescaled by sqrt(sde_qut_cells / n) (n the median number of observed cells per time); None = all cells
        self.refine_theta_with_sde = True # refine: starting network = that of fit_network, refitted (final = 1) on the unitary trajectories on the modes when those are the reference proteins and come from the mRNA bridges (ODE and protein-only PDMP with inference_mrnas_direct); True = that network refined (support and signs kept, self-regulations included; those of the chromatin network held: its anchor) with d1, d0 / d1 and the scale of theta by the free-running fit of the simulation model (ODE / SDE) on the observed modes; False = that network fixed in that fit
        self.min_ratio = 1.01 # lower bound of d0 / d1: bursting regime, imposed on the literature rates at the start of fit_network / infer_test (with a warning), then kept by the refine
        self.max_ratio = 50.0 # upper bound of d0 / d1 in the refine and the simulations: beyond, the simulations are nearly deterministic and only slower
        # Free-running fit (ODE / SDE)
        self.sde_epochs = 30 # free-running fit: optimizer steps per horizon of the curriculum (windows of 1, sde_horizon_growth, sde_horizon_growth^2, ... observed intervals of each sample, up to sde_max_horizon)
        self.sde_lr = 5e-2 # free-running fit: Adam learning rate of the network (theta, basal)
        self.sde_lr_rates = 1e-2 # free-running fit: Adam learning rate of the log rates (d1, d0 / d1) and of the log scale of theta
        self.sde_lr_decay = 1.0 # free-running fit: peak learning rates x sde_lr_decay at each new horizon of the curriculum (warm restarts)
        self.sde_lr_min_frac = 1.0 # free-running fit: cosine decay of the learning rates within each horizon, down to sde_lr_min_frac x the peak (1 = constant)
        # free-running fit: theta anchored to the starting network by the relative L2 sde_lambda_theta (no L1); with sde_free_theta, L1 on theta at the QUT simulated by permutation (qut_level), no anchor; the basal from its starting value, without rappel
        self.sde_lambda_theta = 0.1 # free-running fit (not with sde_free_theta): anchor of theta to the starting network, relative L2 sum (theta - theta_start)^2 / sum theta_start^2 on its support
        self.sde_lambda_rates = 1.0 # free-running fit: rappel of log d1, log(d1 / d0) and log scale towards their starting values (literature)
        self.sde_mode_cost = None # free-running fit: None = fit_ot_cost; 'ce' / 'ordinal' = entropic OT whose ground cost is the network cost of fit_network (cross-entropy, or ordinal with the central modes) between the simulated sigma and the observed modes; 'euclidean' = debiased Sinkhorn on the unit modes (simulated kon read on the grid of levels)
        self.sde_kon_weight = 1.0 # free-running fit: weight of the term on the modes, and of the cross-entropy of the initial states against their modes
        self.sde_mrna_weight = 0.1 # free-running fit with simulation_mrnas_direct: weight of the debiased Sinkhorn on the normalised mRNA (refinement: the modes dominate)
        self.sde_chrom_weight = 1.0 # multiome, free-running fit: weight of the chromatin term (-log p(fragments of the observed cells | open probability of the simulated ones), in the transport of the modes), relative to the spread of the mode term at the start
        self.sde_protein_weight = 0.25 # free-running fit: weight of the protein term at each reached observed time, under the coupling of the term on kon (its OT plan): 1/2 |P - Y|^2 per gene in units of the standard deviation of the reference proteins, between each simulated cell and the reference proteins (trajectories of fit_network, unitary proteins for the ODE, or observed proteins; mean over the trajectory states of each cell) of the observed cells it is coupled to, the cells reached by no state unconstrained; relative to the term on kon; 0: kon (and mRNA) only
        self.sde_n_sub = 10 # free-running fit: integration steps per interval
        self.sde_horizon_growth = 1 # free-running fit: geometric curriculum, each horizon (observed intervals) the previous one x sde_horizon_growth (at least + 1) up to sde_max_horizon; 1 = every horizon
        self.sde_max_horizon = 10 # free-running fit: longest window of the curriculum, in observed intervals of each sample (a sample with fewer takes its whole time course); windows starting at every observed time, from the reference proteins (those of the starting network); with sde_free_theta: whole time course from the first observed time only. Windows over the whole time course (sde_free_theta, sde_from_start) backpropagate over sde_max_horizon intervals (states detached in between)
        self.sde_from_start = 'final' # free-running fit (not sde_free_theta), time courses of more than sde_max_horizon observed intervals: 'final' = after the curriculum of windows from the reference proteins, sde_epochs steps on the whole time course from the first observed time (the windows never start from the states the model carries from one window to the next, as the simulations do); 'only' = windows from the first observed time only, lengthened up to the whole time course; None = windows from the reference proteins only
        self.sde_windows = 10 # free-running fit: window starts drawn at each step (None = all; bounds the cost with many timepoints)
        self.sde_batch_size = 128 # free-running fit: trajectories per sample and window at each step (and observed cells per time)
        # Within the inference loop (refine_in_loop)
        self.refine_in_loop = False # True: in fit_network, between the network fit and alpha, refine_in_loop_epochs steps of the free-running fit of refine_network_degradations on its longest windows (explicit mRNA with inference_mrnas_direct or simulation_mrnas_direct, else the model of the simulations: protein-only PDMP with simulation_stochastic, else ODE): constant d1 (d1_eff) and d0 / d1 (rappel sde_lambda_rates towards the literature), no scale, the network too with refine_theta_with_sde; the rates (converted to the full d0, d1) then drive the trajectories
        self.refine_in_loop_start = 3 # with refine_in_loop: first iteration of the updates
        self.refine_in_loop_period = 3 # with refine_in_loop: iterations between two updates (the last cycle is completed before stopping)
        self.refine_in_loop_epochs = 10 # with refine_in_loop: optimizer steps at each update (windows of sde_max_horizon only)
        self.refine_in_loop_decay = 0.95 # with refine_in_loop: rappel towards the literature sde_lambda_rates x decay^k at the k-th update (k = 0 first), so that the network learned along the iterations can correct wrong literature rates; 1 = constant rappel

        ## Simulations
        self.simulation_stochastic = True # 1 if we simulate Bursty-like proteins, 0 if deterministic limit for proteins
        self.simulation_mrnas_direct = False  # True: the PDMP simulations carry explicit mRNA (mRNA bursts, proteins translated from them) and return mRNA counts; refine then fits d1 on mRNA-driven trajectories and d0 from d1_eff (protein-only fit on the modes). The ODE (simulation_stochastic = 0) stays on the proteins
        self.atac = None  # multiome: ATAC data of the mixture (multiome.atac.AtacData), set by infer_mixture
        self.chrom_mixture = None  # multiome: chromatin outputs of the mixture (chromatin_mixture.npz)
        self.cell_gates = None  # multiome: (N_cells, G_tot) gate of the chromatin state of the joint basin (u, c) of each gene in each cell (1 without regions): the network costs compare sigma with u = RNA position / gate, weighted by the gate (gate x C(sigma, u))
        self.cell_gates_soft = None  # multiome: expected gate under the joint posteriors (updated by the network in fit_network), used with one_hot_probas = False
        self.joint_states = None  # multiome: joint states (u, c) of the genes with regions {g: multiome.joint_state}, basins by EMD under the masses pi_t(u) pi_t(c)
        self.chrom_regions = None  # multiome: regions of the mixture (levels, eps, open posteriors post_c, capture) and their fragments Y, copies
        self.chrom_net = None  # multiome: chromatin network along the final trajectories (multiome.chromatin_fit)
        self.ref_network_chrom = None  # multiome: prior weights (G_tot, R) of the regulators on the regions of chrom_regions (ref_network_chrom.csv, as ref_network: |v| <= 1 weight, |v| > 1 sign forced); None = no prior
        self.chrom_kbar_t = self.chrom_scale_t = None  # multiome: speeds and scales of Z_c per interval (refine SDE)
        self.chromatin = None  # Chromatin regions of the simulations: dict(w (G, R), basal_c (R,), inter_c (G, R), kbar_c (R,), optional k_close_const, c_levels, diploid, c0), see ChromatinModel; None = no region

        ## Gene selection (select_genes.py, select_genes = True): terminals + global network + prize-collecting Steiner selection
        self.num_max_genes = 100         # budget: number of selected genes (stimuli excluded)
        self.n_query_genes = 10          # at most this many genes of genes_queries (gene_lists sheet) (round robin over time/cell-type DE groups)
        self.n_driver_genes = 20         # fate drivers of run_classical_OT (classical_OT/fate_drivers.csv) required in the selection (0 = none); n_query + n_driver + n_entropy < num_max_genes
        self.entropy_preselection = True  # queries, fate drivers and network genes (Steiner paths, growth) kept only among the entropy candidates (n_top_entropy) and the perturbed genes
        self.n_entropy_genes = 30        # at least this many entropy genes (Gandrillon KD & MDE), same round robin; n_query + n_entropy < num_max_genes
        self.n_top_entropy = 300         # top genes per transition for KD and for MDE (Gandrillon's TOP_N)
        self.n_cells_entropy = 5000      # cells per timepoint for the BUB entropy (its matrices are (N+1)^2)
        self.n_hvg_selection = 5000      # highly variable genes forming the network universe (terminals always kept)
        self.network_method = 'otvelo_granger'  # global network: 'otvelo_granger', 'otvelo_corr', 'wot_granger' (through the run_classical_OT couplings), or <project>/network_methods/<name>.py
        self.network_method_params = {}  # parameters of the network method (otvelo: n_cells, n_pcs, eps, alpha; granger: + k_candidates, en_alpha ('auto' = min(1, sqrt(50 / G))), l1_ratio, scale, stim_weight)
        self.k_in_steiner = 20           # strongest incoming edges kept per gene in the Steiner graph
        self.k_stim_steiner = 20         # direct targets kept per stimulus in the Steiner graph
        self.min_edge_prob = 0.05        # edges with probability (1 - FDR against the permuted-data network) below are dropped
        self.edge_prior = 0.9            # each Steiner edge is real with probability prob * edge_prior (paths and anchoring): favours short paths among equally probable ones
        self.null_network = 'hybrid'     # edge probabilities vs permuted data: 'hybrid' (gene edges within (sample, time), stimulus all cells), 'within_time', 'all_cells'
        self.select_genes_per_condition = False  # with >= 2 network conditions: genes selected separately per condition (data = union, uns['condition_genes']); each condition fitted on its own genes, fused penalty on the shared edges only
        self.sample_network_combination = 'auto'  # several samples, gene selection: 'consensus' (edge probabilities averaged, shared network), 'any' (probabilistic OR + closure balanced over the samples, independent condition networks); 'auto' = 'any' with >= 2 network conditions and network_condition_pen = 0
        self.selection_edge_prob = 0.6   # gene_selection_report: is_regulated_by / regulates list the edges inside the selection with probability >= this (and literature-feasible)
        self.closure_min = 0.5           # cost of a gene in the growth of the Steiner selection: the gene worth the most (sum of its w towards the selected genes + anchoring it brings to the terminals) is added while worth >= this
        self.literature_selection = True  # gene selection: edge probabilities reweighted by OmniPath feasibility, whatever the prior
        self.literature_depth = 3        # max path length in the literature graph (last edge TF -> target)
        self.literature_weight = 1.0     # exponent on the data-calibrated literature likelihood ratio (0 = data only)
        self.min_entropy_change = 0.1    # variability floor of the selection: max BUB-entropy change between consecutive times (bits, Gandrillon MDE)
        self.min_nb_separation = 0.1    # ... and separation of the extreme NB modes at the mixture initialization (times / cell types, batch_size_mixture cells per time)
        self.max_free_params = int(self.num_max_genes ** 2)     # change=1 with ref=1 and prior 0 (hard prior): gene budget set so that the literature prior leaves this many free network parameters
        self.literature_resources = 'extended'  # 'extended' (OmniPath, CollecTRI + PathwayExtra, KinaseExtra, LigRecExtra, DoRothEA A-D, TFtarget) or 'core' (OmniPath + CollecTRI)
        self.signed_priors_from_link_signs = False  # multiome: signs of the TF-region links of the inputs (tf_peak_links: SCENIC+ cistromes, Dictys footprints...) used as signed priors (existence and sign constrained, value inferred) in ref_network_chrom (build_reference_network), for the links whose score reaches signed_priors_link_score_quantile within their method; links with force = True always; False: the links only allow their edges
        self.signed_priors_link_score_quantile = 0.9  # with signed_priors_from_link_signs: quantile of the scores of its method a link must reach for its sign to be a signed prior

        ## Multi-sample integration of the mixture (obs['dataset_id']; no effect with a single sample)
        self.integrate_samples = False           # True: the counts of each sample are projected, mode by mode (level by level for more than two levels), on the mixture of the reference sample, whose parameters every sample takes; False: each sample keeps its own fit and raw counts
        self.ref_sample_integration = None       # dataset_id of the reference sample; None = the first fitted sample (sorted dataset_id)
        self.min_cells_integration = 200         # smaller samples are not fitted alone (raw counts, classified with the reference modes)
        self.integration = None                  # per-sample parameters and integrated genes, set by fit_mixture_samples

        ## Proliferation
        self.simulate_with_proliferation = True # apply branching process in simulate_trajectories
        self.n_proliferation_markers = 10  # with protein_dilution or simulate_with_proliferation: genes always selected so that R(P) of the proliferation MLP can tell the proliferation states apart, half separating the labels of obs['cell_type_proliferation'], half predicting the prior net rate (non-redundant); 0 = none
        self.n_death_markers = 5  # with protein_dilution or simulate_with_proliferation: genes of the death signature (get_proliferation_rates) always selected, those best predicting the death rate of the cells (obs['proliferation_death_rate'], else the signature score; non-redundant), so that the proliferation rates read some death genes; 0 = none
        self.match_kon_weight = 0.99  # nearest-state matching (re-assignment of alpha in fit_network and the test set, rates of the nearest trajectory states in the refine SDE and the simulations): weight of the L1 distance of the kon (forcing modes kon_beta; kon(P) of the simulated states against them), 1 - weight for the proteins, each brought to its median
        self.proliferation_mlp = False  # True: ProliferationMLP R(u, P) (P: proteins of the genes of the proliferation rates, var['growth_gene'] of select_genes) trained in refine_network_degradations (infer_network_simul) on R_states, its net rate drives the branching and its birth head the dilution in the refine SDE and the simulations; False: no MLP, each simulated cell takes at the start of each interval the rates of the nearest trajectory state of its sample (_nearest_states: observed states of the same time in the refine SDE, of the nearest end of the inference interval in the simulations, of the nearest observed time of the sample when it is not observed there; match_distance of the kon of the simulated state at the stimulus of its time against the forcing modes kon_beta, on the genes of the proliferation rates): birth of the dilution (mean of its two ends) and net growth of that trajectory over the interval (R_states; birth - death without interval), both corrected by the effects of the difference between the simulated stimulus and that of the interval of the state
        self.ProliferationMLP_per_condition = True  # with network conditions: one proliferation MLP per condition (its samples and genes); False: one shared MLP (forced True with select_genes_per_condition)
        self.protein_dilution = True             # proteins diluted at the birth rate b of each cell: dP/dt = d1 u - (d1 + b) P (obs['proliferation_birth_rate']; independent of simulate_with_proliferation)
        self.mrna_dilution = False               # with protein_dilution: mRNA relaxing at d0 + b (same b), the observed levels (kz, modes) unchanged (burst rate kz (d0 + b)): mRNA bridges, explicit mRNA of the refine (sde2) and of the simulations (simulation_mrnas_direct); d0 = literature rate minus the growth of its source cell lines (uns['degradation_rates']['mrna_growth_rate'])
        self.depth_growth_share = 0.0            # with protein_dilution and depth factors: share rho in [0, 1] of the association log s_i = log tau_i + beta b_i of the depth factors with the birth rate (beta: estimate_cell_depth, within (sample, time) groups) attributed to the mRNA content of growing cells (a per-cell s0): proteins synthesised at g = exp(rho beta b) times the reference (g = 1 at b = 0, s1 per gene unchanged; the mixture and the mRNA keep s_i), in the trajectories, the refine and the simulations; 0 = none
        self.sde_learn_proliferation = True      # with proliferation_mlp: the birth and death heads of the ProliferationMLP (pretrained on the trajectory states) learned in the refine SDE, with the network and kinetics: its net rate b - delta weights the branching windows (gradient through the transport plans of the modes) and its birth dilutes the simulated proteins, anchored on its pretraining loss; False: pretrained only
        self.sde_proliferation_anchor = 0.01     # weight of that anchor, relative to the term on the modes (a mean per cell): squared errors of the log mass gain of each trajectory state over its interval (net growth R_states along its path) and of the population growth per interval (x 10), and relative squared errors of the prior birth and death of the states; synthetic test (two states, 50/50 -> 70/30 in 24 h): 0.01 recovers ~85 % of the growth difference, 0.1 ~10 %; the mean level stays that of the anchor (the modes only see relative growth)
        self.prolif_uses_stimulus = True         # inference stimuli are inputs of the ProliferationMLP, R(u, P): it learns their effects on the rates (RATEk of perturbation_inference, included in the targets), the simulations feeding it their schedule; False: those effects are averaged out (no effect if the stimulus is constant over the intervals)
        self.prot_ref = None                     # (T N, G_tot) unitary reference proteins of the refine SDE (ODE; protein-only PDMP with inference_mrnas_direct): those of the simulations (starts, nearest states) and of the proliferation MLP; None: the fit_network proteins
        self.prolif_network = None               # ProliferationMLP trained in refine_network_degradations (proliferation_mlp, with simulate_with_proliferation or protein_dilution), not a parameter
        self.use_recomputed_proliferation = True # after the growth pass: net growth of the trajectory states (R_states) = R_opt of the growth pass (True) or the prior rates of their real cells over the interval (False, data_R_prior.npy): proliferation MLP, birth / death of the states (dilution), branching of the simulations, test set and report; R_opt is then never used
        self.R_prior = None                      # prior net rate of each trajectory state (interval rate of its real cell, same layout as R_opt)
        self.R_opt = None                        # net growth rate of each trajectory state over the next interval (NaN from the last observed time of its sample, 0 before its first), from the final growth OT pass
        self.R_states = None                     # net growth of the trajectory states used after the growth pass: R_opt with use_recomputed_proliferation, else R_prior (set by fit_network, loaded by the scripts with load_state_growth)
        self.growth_reg_source = 2.0             # source-marginal relaxation (x typical excess cost of the batch) of the growth OT pass: small = data-driven but noisy, large = prior kept
        self.n_growth_iter = 1                   # WOT-style growth iterations (source weights <- row marginals); more iterations amplify the noise
        self.n_growth_nodes = 5                  # quadrature nodes per interval to integrate R along paths (MLP training and branching simulation)
        self.inter_simul_ref = None              # optional inter reference for the network refits of refine_network_degradations

        if n_genes is not None:
            G = n_genes + n_stimuli
            # Default degradation rates
            self.d = np.zeros((2,G))
            self.d[0] = np.log(2)/9 # mRNA degradation rates
            self.d[1] = np.log(2)/46 # protein degradation rates
            # Default network parameters
            self.a = np.zeros((3,G))
            self.basal = np.zeros((1, G))
            self.inter = np.zeros((G, G))
            self.inter_t = np.zeros((1, G, G))
            self.ref_network = np.ones((G, G))
        

    def _parse_input(self, data, time_key='time', scale_depth=False):
        """(N, 1 + G_tot) array [time, stimuli padding, counts]; scale_depth: counts divided by the
        per-cell depth factors (obs['depth_factor']), i.e. brought to the reference depth."""
        try:
            import anndata
            import scipy.sparse
            if isinstance(data, anndata.AnnData):
                # Missing time column = stationary data (single timepoint 0)
                vect_t = (data.obs[time_key].values.astype(float) if time_key in data.obs
                          else np.zeros(data.n_obs))
                X = data.X.toarray() if scipy.sparse.issparse(data.X) else np.asarray(data.X, dtype=float)
                depth = self._depth_factors(data) if scale_depth else None
                if depth is not None:
                    X = X / depth[:, None]
                if self.n_stimuli > 1:
                    X = np.hstack([np.zeros((X.shape[0], self.n_stimuli - 1), dtype=float), X])
                return np.column_stack([vect_t, X])
        except (ImportError, AttributeError):
            pass
        return data

    @staticmethod
    def _type_groups(vect_t, types):
        """Group (N,) of each cell for the weights of the modes per (time, cell type), every type present at a time
        (the small ones pulled towards the weights of their type by the prior, mixture_type_min_cells); None without
        types or if every time has a single type."""
        if types is None:
            return None
        vect_t, types = np.asarray(vect_t), np.asarray(types).astype(str)
        groups = np.unique(np.char.add(np.char.add(vect_t.astype(str), '|'), types), return_inverse=True)[1]
        return None if len(np.unique(groups)) <= len(np.unique(vect_t)) else groups

    def _type_weight_kw(self, vect_w, types):
        """Keywords of the shrinkage of the weights per (time, cell type) towards those of the type over all the times
        (fit_grid_mixture, grid_weights_fixed); empty with weights per time."""
        return {} if vect_w is None else dict(shrink_types=np.asarray(types).astype(str),
                                              shrink_alpha=float(self.mixture_type_min_cells))

    @staticmethod
    def _time_masses(weights, vect_w, vect_t):
        """Masses per time {t: (L,)} of weights per group {group: (L,)}: mean over the cells of each time."""
        out = {}
        for t in np.unique(vect_t):
            gr, n = np.unique(np.asarray(vect_w)[np.asarray(vect_t) == t], return_counts=True)
            out[t] = np.sum([w * weights[k] for k, w in zip(gr, n)], axis=0) / n.sum()
        return out

    @staticmethod
    def _cell_type_labels(data):
        """Per-cell identity cell types (str), those of the gene selection (cell_type, or cell_type_selection): they
        initialise and sub-sample the mixture and stratify every batch of the inference; None if unavailable.
        cell_type_proliferation / cell_type_transition only group the proliferation and transition rates."""
        obs = getattr(data, 'obs', None)
        if obs is None:
            return None
        key = resolve_cell_type_obs(data, 'selection')
        return None if key is None else obs[key].values.astype(str)

    def compute_regulator_information(self, data, time_key='time', sample_key='dataset_id', proba=None):
        """Individual information of the counts of each gene on its level beyond the weights of its mixture group
        (sample, time and, with mixture_weights_by_cell_type, cell type) and purity of these weights
        (inference.mixture.regulator_information), from the posteriors proba (None: self.proba_init) of the cells of
        data: self.regulator_info (smoothly credited by purity), self.regulator_info_raw, self.regulator_purity (G_tot,),
        1 for the stimuli."""
        from ..inference.mixture import regulator_information
        proba = self.proba_init if proba is None else proba
        vect_t = self._parse_input(data, time_key)[:, 0]
        if proba is None or len(proba) != len(vect_t):
            raise ValueError(f"regulator information: posteriors of {None if proba is None else len(proba)} cells for "
                             f"{len(vect_t)} cells in the data (rerun infer_mixture on these cells)")
        obs = getattr(data, 'obs', None)
        labels = np.char.add(vect_t.astype(str), '|')
        if obs is not None and sample_key in obs:
            labels = np.char.add(np.char.add(obs[sample_key].values.astype(str), '|'), labels)
        types = self._cell_type_labels(data)
        if self.mixture_weights_by_cell_type and self._type_groups(vect_t, types) is not None:
            labels = np.char.add(labels, np.asarray(types).astype(str))
        ns = self.n_stimuli
        active = None  # genes of each sample's condition (select_genes_per_condition): groups of one sample each
        if obs is not None and sample_key in obs:
            from ..condition_genes import gene_mask
            ids = sorted(obs[sample_key].astype(str).unique())
            gm = gene_mask(data, ids, ns)
            if gm is not None:
                active = gm[np.searchsorted(ids, obs[sample_key].values.astype(str))][:, ns:]
        info, raw, purity = (np.ones(proba.shape[1]) for _ in range(3))
        info[ns:], raw[ns:], purity[ns:] = regulator_information(proba[:, ns:], labels, active)
        self.regulator_info, self.regulator_info_raw, self.regulator_purity = info, raw, purity
        names = getattr(data, 'var_names', None)
        self.regulator_names = None if names is None else list(names)

    def information_prior(self, ref, data=None, time_key='time', verb=True):
        """Prior of the network (literature prior after prior_network_pen) times the information prior of the
        regulators (regulator_information_penalty): row of gene j times min(1, regulator_info[j] /
        regulator_information_ref); self-loops, stimuli and signed priors unchanged. regulator_info computed from
        self.proba_init and the cells of data when not set (compute_regulator_information). Applied once per model."""
        if not self.regulator_information_penalty or getattr(self, '_information_applied', False):
            return ref
        if self.regulator_info is None and data is not None:
            self.compute_regulator_information(data, time_key)
        if self.regulator_info is None:
            raise ValueError("regulator_information_penalty: no regulator information (posteriors of the mixture and "
                             "cells needed); set regulator_information_penalty = False to fit without it")
        ns = self.n_stimuli
        f = information_factors(np.asarray(self.regulator_info, dtype=float)[ns:], self.regulator_information_ref)
        self._information_applied = True
        if verb:
            low = np.flatnonzero(f < 1)
            names = getattr(self, 'regulator_names', None)  # gene names set by the scripts
            lab = (lambda j: str(names[j])) if names is not None and len(names) == len(f) else (lambda j: f'gene {j}')
            print(f"[CardamomOT] Information prior of the regulators (regulator_information_ref = "
                  f"{self.regulator_information_ref:g}): {len(low)} genes penalised"
                  + (": " + ", ".join(f"{lab(j)} x{1 / f[j]:.1f}" for j in low[np.argsort(f[low])]) if len(low) else ""))
        return information_prior(ref, f, ns)

    def set_real_cells(self, data, time_key='time'):
        """Real cells of the data as in fit_network (time, sample index, counts at the reference depth): observed modes
        and mRNA compared with the free-running fit (refine_network_degradations), with the basins self.modes."""
        data_rna = self._parse_input(data, time_key, scale_depth=True)
        samples = data.obs['dataset_id'].values if 'dataset_id' in data.obs else np.zeros(data.n_obs)
        self._real_t, self._real_rna = data_rna[:, 0], data_rna
        self._real_depth = self._depth_factors(data)  # depth of the real cells: Poisson sampling in the bridges
        self._real_sample_idx = np.searchsorted(np.sort(np.unique(samples)), samples)

    def set_sample_names(self, names):
        """Sorted dataset_id of the run: labels of the sample indices (per-sample schedules); overrides of
        samples absent from the data are dropped with a warning."""
        from ..schedules import keep_present
        self._sample_names = [str(s) for s in names]
        self._stim_overrides = keep_present(self._stim_overrides, self._sample_names, 'stimulus schedule')
        if self._stim_schedule is not None:
            self._stim_schedule.sample_names = self._sample_names
            self._stim_schedule.overrides = self._stim_overrides

    def set_gene_mask(self, adata, sample_ids=None, verb=True):
        """Genes active in each sample (uns['condition_genes'] of select_genes_per_condition, sorted dataset_id or
        sample_ids); None when every gene is shared."""
        from ..condition_genes import gene_mask
        self.gene_mask = gene_mask(adata, sample_ids, self.n_stimuli)
        if verb and self.gene_mask is not None:
            print("[CardamomOT] Genes per condition: active genes per sample "
                  f"{(self.gene_mask[:, self.n_stimuli:]).sum(axis=1).tolist()} of {self.gene_mask.shape[1] - self.n_stimuli}")
        # Genes read by the proliferation rates (var['growth_gene'] of select_genes): None = every gene
        var = getattr(adata, 'var', None)
        g = None if var is None or 'growth_gene' not in var else np.flatnonzero(var['growth_gene'].to_numpy(dtype=bool))
        self.growth_cols = g if g is not None and len(g) else None
        if verb and var is not None and 'growth_gene' in var:
            print(f"[CardamomOT] Proliferation rates read {len(g)} genes (var['growth_gene']): "
                  + (', '.join(map(str, np.asarray(adata.var_names)[g])) if len(g) else 'none listed, every gene used'))
        return self.gene_mask

    def active_genes(self, s_idx):
        """(G_tot,) bool: genes active in sample s_idx (all without per-condition genes)."""
        if self.gene_mask is None:
            return None
        return self.gene_mask[min(int(s_idx), len(self.gene_mask) - 1)]

    def cell_gene_mask(self, samples):
        """(N, G_tot) bool: genes active for each row of sample indices samples; None without per-condition genes."""
        if self.gene_mask is None:
            return None
        return self.gene_mask[np.minimum(np.asarray(samples).astype(int), len(self.gene_mask) - 1)]

    def per_condition_fits(self):
        """(degradation_rates_per_condition, ProliferationMLP_per_condition) in force: both with select_genes_per_condition."""
        forced = bool(self.select_genes_per_condition) or self.gene_mask is not None
        return forced or bool(self.degradation_rates_per_condition), forced or bool(self.ProliferationMLP_per_condition)

    def set_network_conditions(self, vect_samples_id, samples_id, vect_conditions=None, verb=True):
        """
        Network condition of each sample (obs['network_condition'] per cell; several dataset_id may share
        one). With >= 2 conditions, each has its own network (inter per sample, see network_condition_pen);
        otherwise sample_conditions = None (one common network).
        """
        self.sample_conditions, self.condition_names = None, None
        self.mixed_tau, self.mixed_tau_pooled, self.mixed_z = None, None, None
        if vect_conditions is None:
            return
        vect_conditions = np.asarray(vect_conditions).astype(str)
        labels = []
        for sample in samples_id:
            c = np.unique(vect_conditions[np.asarray(vect_samples_id) == sample])
            if len(c) != 1:
                raise ValueError(f"dataset_id {sample} has several network_condition values: {list(c)}")
            labels.append(c[0])
        names, idx = np.unique(labels, return_inverse=True)
        if len(names) < 2:
            return
        self.sample_conditions, self.condition_names = idx.astype(int), [str(n) for n in names]
        if verb:
            print("[fit_network] Network conditions (network_condition_pen = "
                  f"{self.network_condition_pen}): " + '; '.join(
                      f"{n}: {[str(s) for s, i in zip(samples_id, idx) if i == k]}" for k, n in enumerate(names)))

    def condition_networks(self, inter):
        """{condition label: (G, G) network} of a per-sample inter (S, G, G); {None: inter} if common."""
        if np.ndim(inter) < 3:
            return {None: inter}
        if self.sample_conditions is None:
            return {str(s): inter[k] for k, s in enumerate(self._sample_names or range(len(inter)))}
        first = {c: int(np.flatnonzero(self.sample_conditions == k)[0]) for k, c in enumerate(self.condition_names)}
        return {c: inter[k] for c, k in first.items()}

    def save_network_conditions(self, cardamom_dir, gene_names=None, inter=None, suffix=''):
        """
        With network conditions: network_conditions.json (condition of each sample), inter_shared<suffix>.npy
        (median network over the conditions, mean with the mixed model) and network_differences<suffix>.csv (edges whose
        value differs between conditions, one column per condition). Removes them otherwise.
        """
        import json
        import pandas as pd
        inter = self.inter if inter is None else inter
        files = [os.path.join(cardamom_dir, f) for f in
                 ('network_conditions.json', f'inter_shared{suffix}.npy', f'network_differences{suffix}.csv')]
        if self.sample_conditions is None or np.ndim(inter) < 3:
            for f in files[(1 if suffix else 0):]:
                if os.path.exists(f):
                    os.remove(f)
            return
        if not suffix:   # written by the inference (infer_network_structure) only
            with open(files[0], 'w') as fh:
                json.dump({'samples': list(self._sample_names or []), 'conditions': self.condition_names,
                           'sample_conditions': [int(c) for c in self.sample_conditions],
                           'network_condition_pen': float(self.network_condition_pen),
                           'mixed_effect_model': bool(self.mixed_tau is not None),
                           'tau_network': None if self.mixed_tau is None else float(np.sqrt(self.mixed_tau_pooled)),
                           'tau_network_gene': None if self.mixed_tau is None else np.sqrt(self.mixed_tau[0]).tolist(),
                           'tau_basal': None if self.mixed_tau is None else float(np.sqrt(self.mixed_tau[1]))},
                          fh, indent=1)
            z_path = os.path.join(cardamom_dir, 'network_deviation_z.npy')
            if self.mixed_z is not None:
                np.save(z_path, self.mixed_z)  # (C, G, G) posterior z of the deviations, last network update
            elif os.path.exists(z_path):
                os.remove(z_path)
        nets = self.condition_networks(inter)
        stack = np.stack(list(nets.values()))          # (C, G, G)
        # Edges existing in each condition (both genes selected there, select_genes_per_condition); NaN elsewhere
        if self.gene_mask is not None:
            first = [int(np.flatnonzero(self.sample_conditions == k)[0]) for k in range(len(nets))]
            act = self.gene_mask[first]
            stack = np.where(act[:, :, None] & act[:, None, :], stack, np.nan)
        exists = np.isfinite(stack)
        # Median over the conditions; the mean network of the mixed model is the mean over the patients
        shared_of = np.nanmean if self.mixed_tau is not None else np.nanmedian
        np.save(files[1], np.nan_to_num(shared_of(np.where(exists.any(axis=0), stack, 0.0), axis=0)))
        names = list(gene_names) if gene_names is not None else [str(g) for g in range(stack.shape[1])]
        rows = []
        # Edges compared over the conditions where they exist (at least two)
        lo, hi = np.nanmin(np.where(exists, stack, np.inf), axis=0), np.nanmax(np.where(exists, stack, -np.inf), axis=0)
        differ = (exists.sum(axis=0) >= 2) & (hi - lo > 0)
        for i, j in zip(*np.nonzero(differ)):
            if i == j:  # self-regulations (often artefacts) are not compared
                continue
            rows.append({'regulator': names[i], 'target': names[j],
                         **{f'{c}': float(v) for c, v in zip(nets, stack[:, i, j])},
                         'sign_change': bool(lo[i, j] < 0 < hi[i, j])})
        pd.DataFrame(rows).to_csv(files[2], index=False)

    def load_network_conditions(self, cardamom_dir):
        """Network conditions saved by save_network_conditions (None if the run had one common network)."""
        import json
        path = os.path.join(cardamom_dir, 'network_conditions.json')
        self.sample_conditions, self.condition_names = None, None
        if os.path.exists(path):
            info = json.load(open(path))
            self.sample_conditions = np.asarray(info['sample_conditions'], dtype=int)
            self.condition_names = list(info['conditions'])
            if info.get('tau_network') is not None:
                self.mixed_tau = (np.asarray(info['tau_network_gene']) ** 2, float(info['tau_basal']) ** 2)
                self.mixed_tau_pooled = float(info['tau_network']) ** 2

    def apply_project_parameters(self, project, verb=True):
        """
        Override attributes with the values filled in the model_parameters sheet of
        Data/CardamomOT_inputs.xlsx; the command-line options are applied after it and
        dominate (run_options.configure). Values are cast to the type of the current value.
        Returns the set of overridden attributes.
        """
        import ast
        from ..inputs import project_parameters
        values = project_parameters(project)
        done, changed = {}, {}
        for name, v in values.items():
            if name in RENAMED_PARAMETERS:
                print(f"[CardamomOT] Warning: model_parameters: '{name}' is now '{RENAMED_PARAMETERS[name]}'; "
                      "rename the row of the workbook")
                name = RENAMED_PARAMETERS[name]
            if name in REMOVED_PARAMETERS:
                print(f"[CardamomOT] Warning: model_parameters: '{name}' was removed ({REMOVED_PARAMETERS[name]}); ignored")
                continue
            if not hasattr(self, name):
                print(f"[CardamomOT] Warning: model_parameters: unknown parameter '{name}' ignored")
                continue
            cur = getattr(self, name)
            try:
                if isinstance(cur, bool):
                    val = v if isinstance(v, bool) else str(v).strip().lower() in ('true', '1', 'yes')
                elif isinstance(cur, int) and not isinstance(cur, bool):
                    val = int(float(v))
                elif isinstance(cur, float):
                    val = float(v)
                elif isinstance(cur, str):
                    val = str(v)
                else:  # None, dict, list...: Python literal, else string
                    try:
                        val = ast.literal_eval(v) if isinstance(v, str) else v
                    except (ValueError, SyntaxError):
                        val = v
            except (TypeError, ValueError):
                try:  # a numeric default may also take None or a list (e.g. herbach_threshold [min, max])
                    val = ast.literal_eval(v) if isinstance(v, str) else v
                    if not (val is None or isinstance(val, (list, tuple))):
                        raise ValueError
                except (ValueError, SyntaxError):
                    print(f"[CardamomOT] Warning: model_parameters: invalid value {v!r} for '{name}', ignored")
                    continue
            setattr(self, name, val)
            done[name] = val
            if repr(val) != repr(cur):
                changed[name] = val
        self._project_overrides = set(done)
        if changed and verb and not getattr(NetworkModel, '_printed_overrides', False):
            print(f"[CardamomOT] Parameters of Data/CardamomOT_inputs.xlsx (override the defaults): {changed}")
            NetworkModel._printed_overrides = True
        return set(done)

    def overridden(self, name):
        """True if the attribute was set by the model_parameters sheet of the project."""
        return name in getattr(self, '_project_overrides', set())

    def _add_perturbation_stimulus(self, basal_t, inter_t, times):
        """
        Perturbation stimuli of the KO/OV/Stim simulations (self.perturbation_stimulus = list of
        dict(signs=(G_tot,) in {-1, 0, 1}, schedule=t -> value)): on each simulated interval, the
        value of each stimulus at the end of the interval times w_g is added to the input of each
        of its targets g, with w_g = sign_g (100 + sum of the |interactions| received by g), i.e.
        stimuli whose interactions dominate the others (as a KO/OV), each with its own schedule;
        their effects add up.
        """
        perts = getattr(self, 'perturbation_stimulus', None) or []
        if isinstance(perts, dict):
            perts = [perts]
        for pert in perts:
            signs = np.asarray(pert['signs'], dtype=float)
            targets = np.flatnonzero(signs)
            if pert.get('sample_schedules') and basal_t.ndim != 3:
                print("[simulate] Warning: per-sample perturbation schedules need per-sample basal: default schedule used")
            for cnt in range(len(times) - 1):
                if not len(targets):
                    continue
                # (n_targets,), or (n_samples, n_targets) with per-sample interactions
                w = signs[targets] * (100 + np.abs(inter_t[cnt][..., targets]).sum(axis=-2))
                if basal_t.ndim == 3:
                    # Each sample with its own schedule of the stimulus
                    u = _sample_values(pert, times[cnt + 1], np.arange(basal_t.shape[1]))
                    basal_t[cnt][:, targets] += u[:, None] * (w if w.ndim == 2 else w[None])
                else:
                    basal_t[cnt][targets] += float(pert['schedule'](times[cnt + 1])) * w

    def _apply_stimulus_targets(self):
        """Forbid the stimulus -> gene edges outside self.stimulus_targets ((n_stimuli, n_genes) mask)."""
        mask = getattr(self, 'stimulus_targets', None)
        if mask is None:
            return
        ns = self.n_stimuli
        self.ref_network[:ns, ns:] = self.ref_network[:ns, ns:] * np.asarray(mask, dtype=float)

    def _depth_factors(self, data):
        """Per-cell depth factors s_i (obs['depth_factor'], estimate_cell_depth.py), or None (also if not use_depth_factor)."""
        obs = getattr(data, 'obs', None)
        if not self.use_depth_factor or obs is None or 'depth_factor' not in obs:
            return None
        return np.asarray(obs['depth_factor'].values, dtype=float)

    def _t0_cell_types(self, vect_t, vect_samples_id, sample, t0=None):
        """Cell types of the first-timepoint cells of a sample (its own first time by default; None if unavailable)."""
        ct = getattr(self, '_strata_labels', None)
        if ct is None:
            return None
        m = vect_samples_id == sample
        t0 = np.min(vect_t[m]) if t0 is None else t0
        return ct[(vect_t == t0) & m]

    def _valid(self):
        """Validity of the trajectory states (all valid when no sample misses a timepoint)."""
        return np.ones(len(self.times_data), dtype=bool) if self.traj_valid is None else np.asarray(self.traj_valid, bool)

    def _load_ot_constraints(self, data, transition_rates=None, transition_effects=None):
        """
        Load the optional OT constraints from AnnData: per-cell net proliferation
        rates, lineage barcodes, and cell-type transition rates with their grouping
        (`resolve_cell_type_obs(data, 'transition')`, read only if
        `transition_rates` or `transition_effects` is given), plus the effects of the inference
        stimuli on them (inputs.load_transition_effects). transition_rates: {'default': matrix or None,
        dataset_id: matrix} (inputs.load_transition_rates), or a single matrix (default of every sample);
        see _load_sample_transitions.
        """
        self._prolif_net_rate = None
        self._birth_rate = self._death_rate = None    # rates over the interval that starts at each cell (_set_interval_rates)
        self._state_net_rate = self._state_birth_rate = None  # rates of each cell at its own time (state)
        self._nat_birth_rate = self._nat_death_rate = None    # rates without the inference stimuli
        self._stim_birth = self._stim_death = None  # (cells, n_stimuli) effects per unit of each inference stimulus
        self._cell_types = None
        self._transition_rates = None
        self._transition_rates_samples = {}   # {dataset_id: matrix}: transition rates of the samples with their own
        self._transition_type_labels = None
        self._transition_type_idx = None      # index of the transition type of each cell
        self.transition_flows = []            # block masses of the final plans of the constrained samples
        self._transition_effects = {}         # {'default' or dataset_id: {stimulus index: matrix}} (TRANSk)
        self._lineage = None
        self._lineage_known = None
        # Cell types (if any) stratify every batch built from the data
        self._strata_labels = self._cell_type_labels(data)
        obs = getattr(data, 'obs', None)
        # Association beta of the depth factors with the birth rate (estimate_cell_depth), per sample, if the factors
        # are used: {dataset_id: beta} and the beta of each cell of the data
        dg = (getattr(data, 'uns', None) or {}).get('depth_growth')
        used = dg is not None and self.use_depth_factor and obs is not None and 'depth_factor' in obs
        self.growth_betas = {str(u): float(r['beta']) for u, r in dict(dg.get('per_sample', {})).items()} if used else {}
        self.growth_beta_pooled = float(dg['beta']) if used else 0.0
        self._growth_beta_cells = None if not used else self._growth_betas_of(
            obs['dataset_id'].astype(str).to_numpy(dtype=object) if 'dataset_id' in obs else np.full(len(obs), '0'))
        if obs is not None:
            if 'proliferation_net_rate' in obs:
                self._prolif_net_rate = obs['proliferation_net_rate'].values.astype(float)
            # Birth and death rates of each cell (dilution of its proteins); without them, max(±net, 0)
            if 'proliferation_birth_rate' in obs:
                self._birth_rate = np.maximum(obs['proliferation_birth_rate'].values.astype(float), 0.0)
                self._death_rate = np.maximum(obs['proliferation_death_rate'].values.astype(float), 0.0) \
                    if 'proliferation_death_rate' in obs else np.maximum(self._birth_rate - self._prolif_net_rate, 0.0)
            elif self._prolif_net_rate is not None:
                self._birth_rate = np.maximum(self._prolif_net_rate, 0.0)
                self._death_rate = np.maximum(-self._prolif_net_rate, 0.0)
            # Effects per unit of each inference stimulus (RATEk, get_proliferation_rates): birth part (positive
            # effects) and death part (negative ones)
            cols = lambda part: [f'proliferation_stimulus_{part}_{k + 1}' for k in range(self.n_stimuli)]
            if self.n_stimuli and any(c in obs for c in cols('birth') + cols('death')):
                self._stim_birth, self._stim_death = (
                    np.stack([obs[c].to_numpy(dtype=float) if c in obs else np.zeros(len(obs)) for c in cols(part)],
                             axis=1) for part in ('birth', 'death'))
            # obs: rates of the state of each cell at its time (get_proliferation_rates), and without the stimuli
            if self._prolif_net_rate is not None:
                self._state_net_rate = self._prolif_net_rate.copy()
                self._state_birth_rate = None if self._birth_rate is None else self._birth_rate.copy()
                if self._birth_rate is not None and 'proliferation_birth_rate_base' in obs:
                    self._nat_birth_rate = np.maximum(obs['proliferation_birth_rate_base'].to_numpy(dtype=float), 0.0)
                    self._nat_death_rate = np.maximum(obs['proliferation_death_rate_base'].to_numpy(dtype=float), 0.0)
            if 'lineage' in obs:
                self._lineage_known = obs['lineage'].notna().values
                self._lineage = obs['lineage'].astype(str).to_numpy(dtype=object)

        if transition_effects and (transition_effects['default'] or transition_effects['samples']) \
                and transition_rates is None:
            transition_rates = {'default': None}
        if transition_rates is None:
            return
        if not isinstance(transition_rates, dict):  # a single matrix: the default of every sample
            transition_rates = {'default': transition_rates}
        self._load_sample_transitions(data, transition_rates, transition_effects)

    def _set_interval_rates(self, vect_t, vect_samples_id):
        """
        Rates of the observed cells over the interval that starts at their time: rates without the inference stimuli +
        effects per unit of each stimulus (get_proliferation_rates) x its value over the interval, i.e. at the next
        observed time of the cell's sample (own value at its last one), in the schedule of the sample: the stimulus
        acts from the first interval it is on, on the cells that start it (t0 included). They are the source rates of
        the intervals (growth marginals and pass, source dilution and prior rates of the states): _birth_rate,
        _death_rate, _prolif_net_rate. obs holds the rates of each cell at its own time (state: target side of the
        intervals, _state_*_rate). Without stimulus effects the two coincide.
        """
        if self._nat_birth_rate is None or self._stim_birth is None or self._stim_schedule is None:
            return
        from ..stimulus_rates import next_times
        samples = np.asarray(vect_samples_id).astype(str)
        t_next = next_times(vect_t, samples)
        U = np.zeros((len(vect_t), self.n_stimuli))
        for t in np.unique(t_next):
            m = t_next == t
            U[m] = np.asarray(self._stim_schedule.per_cell(float(t), samples[m]), dtype=float)[:, :self.n_stimuli]
        k = min(U.shape[1], self._stim_birth.shape[1])
        self._birth_rate = np.maximum(self._nat_birth_rate + (U[:, :k] * self._stim_birth[:, :k]).sum(axis=1), 0.0)
        self._death_rate = np.maximum(self._nat_death_rate + (U[:, :k] * self._stim_death[:, :k]).sum(axis=1), 0.0)
        self._prolif_net_rate = self._birth_rate - self._death_rate

    def _load_sample_transitions(self, data, transition_rates, transition_effects=None):
        """
        Transition rate matrices {'default': DataFrame or None, dataset_id: DataFrame} (inputs.load_transition_rates):
        each matrix must hold every cell type of the grouping (else it is ignored with a warning, the sample then
        takes the default matrix, or no transition constraint without one). All matrices are aligned on the sorted
        cell types. An empty rate (NaN) is unknown: the split of its source type is left free in the OT
        (inference.transition_constraint). transition_effects (TRANSk): matrices of the effects of each inference
        stimulus, added to the rates of a sample (0 without them) in proportion to its schedule (_transition_matrix).
        """
        ct_col = resolve_cell_type_obs(data, 'transition')
        if ct_col is None:
            print("Warning: transition_rates given but adata.obs has none of "
                  f"{list(CELL_TYPE_OBS_KEYS['transition'])}; OT run without transition constraint")
            return
        cell_types = data.obs[ct_col].values.astype(str)
        labels = list(np.unique(cell_types))
        mats = {}
        for name, df in transition_rates.items():
            if df is None:
                continue
            df = df.copy()
            df.index, df.columns = df.index.astype(str), df.columns.astype(str)
            missing = sorted(set(labels) - set(df.index) | set(labels) - set(df.columns))
            if missing:
                print(f"Warning: cell type(s) {missing} of adata.obs['{ct_col}'] not found in the transition_rates of "
                      f"{'the default' if name == 'default' else 'sample ' + str(name)}: ignored")
                continue
            M = np.clip(df.loc[labels, labels].to_numpy().astype(float), 0.0, None)   # NaN kept: unknown rate
            np.fill_diagonal(M, 0.0)   # diagonal ignored (an empty one does not free its type)
            mats[name] = M
        present = {str(s) for s in (data.obs['dataset_id'].astype(str).unique() if 'dataset_id' in data.obs else [])}
        absent = sorted(set(mats) - {'default'} - present)
        if absent:
            print(f"Warning: transition_rates given for sample(s) {absent} absent from the data: ignored")
        self._cell_types = cell_types
        self._transition_type_labels = labels
        self._transition_type_idx = np.searchsorted(labels, cell_types)
        self._transition_rates = mats.get('default')
        self._transition_rates_samples = {k: v for k, v in mats.items() if k != 'default' and k in present}

        def effect_matrices(entries, where):
            out = {}
            for k, effs in entries.items():
                if k > self.n_stimuli:
                    print(f"Warning: TRANS{k} of {where}: no inference stimulus {k}: ignored")
                    continue
                E = np.zeros((len(labels), len(labels)))
                low = {l.lower(): i for i, l in enumerate(labels)}   # types matched case-insensitively (as RATEk)
                for a, b, d in effs:
                    i, j = low.get(str(a).lower()), low.get(str(b).lower())
                    if i is None or j is None or i == j:
                        print(f"Warning: TRANS{k} of {where}: {a} > {b} is not a transition between the types {labels}: ignored")
                        continue
                    E[i, j] += float(d)
                out[k - 1] = E
            return out

        if transition_effects:
            eff = {'default': effect_matrices(transition_effects['default'], 'the row all')}
            for sid, e in transition_effects['samples'].items():
                if sid in present:
                    eff[sid] = effect_matrices(e, f'sample {sid}')
                else:
                    print(f"Warning: TRANS effects given for sample {sid} absent from the data: ignored")
            self._transition_effects = {k: v for k, v in eff.items() if v}
        if self._transition_rates is not None or self._transition_rates_samples or self._transition_effects:
            print(f"Transition rates anchored on adata.obs['{ct_col}']: default "
                  f"{'yes' if self._transition_rates is not None else 'no'}, own matrix for "
                  f"{sorted(self._transition_rates_samples) or 'no sample'}"
                  + (f", stimulus effects for {sorted(self._transition_effects)}" if self._transition_effects else ''))

    def _transition_matrix(self, s_idx, t=None, clip=True):
        """Transition rate matrix of sample index s_idx (its own, else the default, else None), plus at time t the
        effects of the inference stimuli (TRANSk: those of the sample, else of the row all) times their values at t
        (value over the interval ending at t), clipped at 0 (clip=False: the raw sum)."""
        names = getattr(self, '_sample_names', None)
        name = names[int(s_idx)] if names is not None and 0 <= int(s_idx) < len(names) else None
        own = getattr(self, '_transition_rates_samples', None) or {}
        base = own[name] if name in own else getattr(self, '_transition_rates', None)
        effects = getattr(self, '_transition_effects', None) or {}
        eff = {**effects.get('default', {}), **effects.get(name, {})}
        if t is None or not eff:
            return base
        u = np.asarray(self._stim_schedule.at(t, s_idx), dtype=float)
        M = np.zeros_like(next(iter(eff.values()))) if base is None else np.array(base, dtype=float)
        for k, E in eff.items():
            if k < len(u):
                M = M + u[k] * E
        return np.clip(M, 0.0, None) if clip else M

    def _build_stimulus_schedule(self, times_unique, stimulus_schedule=None, times_ref=None):
        """Default schedule {t: values} with the per-sample overrides (StimulusSchedule)."""
        from ..schedules import StimulusSchedule
        return StimulusSchedule(self._build_default_schedule(times_unique, stimulus_schedule, times_ref),
                                self._stim_overrides, self._sample_names)

    def _build_default_schedule(self, times_unique, stimulus_schedule=None, times_ref=None):
        if stimulus_schedule is None:
            t_min = times_unique[0]
            return {t: (np.zeros(self.n_stimuli) if t == t_min else np.ones(self.n_stimuli))
                    for t in times_unique}
        stim = np.asarray(stimulus_schedule, dtype=float)
        if stim.ndim == 1:
            stim = stim[:, None]

        if times_ref is not None and len(times_ref) > 0:
            # Step-function interpolation: each row of stim corresponds to times_ref[i].
            # For each simulation time, use the value from the most recent reference time
            # that is <= simulation time (hold-last semantics).
            times_ref_sorted = np.sort(np.asarray(times_ref, dtype=float))
            n_ref = len(times_ref_sorted)
            if stim.shape[0] < n_ref:
                stim = np.vstack([stim, np.tile(stim[-1], (n_ref - stim.shape[0], 1))])
            stim_mapped = np.empty((len(times_unique), stim.shape[1]))
            for i, t_sim in enumerate(times_unique):
                idx = int(np.searchsorted(times_ref_sorted, t_sim + 1e-9, side='right')) - 1
                idx = max(0, min(idx, n_ref - 1))
                stim_mapped[i] = stim[idx]
            stim = stim_mapped
        else:
            # Direct mapping: rows correspond 1-to-1 to times_unique (inference mode)
            n_rows, n_tp = stim.shape[0], len(times_unique)
            if n_rows < n_tp:
                stim = np.vstack([stim, np.tile(stim[-1], (n_tp - n_rows, 1))])
            elif n_rows > n_tp:
                raise ValueError(
                    f"stimulus_schedule has {n_rows} rows but only {n_tp} unique timepoints"
                )

        if stim.shape[1] == 1 and self.n_stimuli > 1:
            stim = np.tile(stim, (1, self.n_stimuli))
        if stim.shape[1] != self.n_stimuli:
            raise ValueError(
                f"stimulus_schedule has {stim.shape[1]} column(s) but model was created with "
                f"n_stimuli={self.n_stimuli}. Pass n_stimuli={stim.shape[1]} to the model "
                f"constructor (e.g. NetworkModel(n_genes, n_stimuli={stim.shape[1]}))."
            )
        return {t: stim[i] for i, t in enumerate(times_unique)}


    def core_binarization(self, data_rna, gene_names, vect_t, G_tot, min_components=2,
                          verb=True, kov_cell_mask=None, strata=None,
                          depth=None):
        """
        Parameters
        ----------
        strata : (N_cells,) array or None
            Cell types stratifying the per-timepoint sub-sample of the mixture fit.
        depth : (N_cells,) array or None
            Per-cell depth factors: counts modelled as NB(k, c / s_i), parameters at the reference depth.
        kov_cell_mask : (N_cells, G_tot) int8 array or None
            Per-cell KO/OV constraints derived from KO_OV_inference.

            - -1: gene is KO for this cell (force to lowest mode)
            - +1: gene is OV for this cell (force to highest mode)
            - 0: no constraint
        """

        # Get kinetic parameters
        N_cells = np.size(data_rna, 0)
        ns = self.n_stimuli
        frequency_modes_smooth = np.zeros((N_cells, G_tot), dtype=float)
        for t in np.unique(vect_t):
            frequency_modes_smooth[vect_t == t, :ns] = self._stim_schedule[t]

        ks = []
        proba_init = []
        basins_genes = []
        pi_init = []
        transits = []
        c = np.ones(G_tot)
        n_components = 0
        max_levels = max(int(self.max_grid_levels), 2)
        times_all = np.unique(vect_t)
        wpt = self.criterion_weights_per_time
        free_mid = self.mixture_central_position is None
        n_tr = max(int(self.mixture_transit_nodes or 0), 0)
        # Multiome: genes with peaks get the joint grids of their RNA and ATAC (CardamomOT/multiome): two modes of
        # sigma, or three with a central one (max_grid_levels >= 3), the other intermediate stable levels from the
        # chromatin, transitions in every fit; their peaks grouped into chromatin modules (two layers)
        # Weights of the modes per (time, cell type) in the whole fit of each gene, pulled towards those of the type
        # (mixture_weights_by_cell_type); lab: labels of the weights (times or groups)
        vect_w = self._type_groups(vect_t, strata) if self.mixture_weights_by_cell_type else None
        lab, wkw = (vect_t if vect_w is None else vect_w), self._type_weight_kw(vect_w, strata)
        prod_min = None if vect_w is None else int(self.mixture_type_min_cells)
        if verb and self.mixture_weights_by_cell_type:
            print('[core_binarization] Mode weights per ' + ('time (no cell types)' if vect_w is None else
                  f'(time, cell type): {len(np.unique(vect_w))} groups for {len(times_all)} times, pulled towards '
                  f'the weights of their type by {self.mixture_type_min_cells} cells'))
        atac = self.atac
        n_genes_of, same_set = None, set()  # multiome: genes of each peak (a shared peak alone stays binary)
        if atac is not None:
            n_genes_of = atac.genes_of_peaks()
            sets = [frozenset(int(i) for i in idx_r) for idx_r, _w in atac.regions.values()]
            same_set = {k for k in sets if sets.count(k) > 1}  # peak sets of several genes: one binary module
        mo_kw = dict(seuil=self.seuil, c_max=self.dispersion_max, max_chrom=int(self.max_chrom_levels),
                     max_states=int(self.max_chrom_states), copies=int(self.atac_copies), eps_max=self.atac_eps_max,
                     eps_count=float(self.atac_eps_prior_count or 0), n_transit=n_tr,
                     weights_per_time=wpt, max_grid=int(self.max_grid_levels),
                     criterion=self.mixture_selection_criterion,
                     mid=None if free_mid else float(np.ravel(self.mixture_central_position)[0]),
                     max_regions=int(self.max_regions_per_gene), max_modules=int(self.max_modules_per_gene),
                     estimate_g0=bool(self.estimate_gate_offset))

        def run_main_loop_for_gene(g):
            if verb: print("Calibrating gene", g)
            x = data_rna[:, g]
            # Number of modes (stable states) chosen with the transitions, by mixture_criterion on the soft likelihood: each
            # number of modes with its transitions (mixture_transit_nodes, free in the criteria), so that late mRNA is not
            # read as a central mode; with central modes, one transition from the lowest to the
            # highest mode (span 'extremes'), so that a central mode is an accumulation on top of that continuum, not a
            # way of making the transitions asymmetric; one mode against two by BIC, then 2..max_grid_levels by
            # mixture_selection_criterion; the modes chosen, their transitions freed per interval (span 'adjacent'). Each
            # number of modes fitted by fit_grid_mixture from the modes of the initialization (initial_modes) and from
            # percentiles of the non-zero counts (best likelihood kept), the central modes at learned positions
            xi = np.asarray(x).astype(int)
            modes = {}  # number of modes -> (levels, c, weights, posteriors, transition levels)
            score = lambda f, crit='bic', span='adjacent': mixture_criterion(
                x, lab, f[0], f[1], f[2], s=depth, criterion=crit, weights_per_time=wpt, transit=f[4],
                free_mid=free_mid, span=span, n_weight_sets=len(times_all))[0]
            span_of = {}  # number of modes -> span of its transitions
            mean_max, starts_of = None, None
            if xi.min() == xi.max():  # constant gene: one mode at its value (no kon information)
                single_fit = lambda: (max(float(xi[0]), self.seuil), 1.0)
            else:
                cells = initialisation_cells(vect_t, self.batch_size_mixture, strata)  # at most batch_size_mixture per time
                sub = lambda v: None if v is None else np.asarray(v)[cells]
                init = initial_modes(xi[cells], vect_t[cells], range(2, max_levels + 1), sub(strata), self.seuil,
                                     sub(depth), self.dispersion_max, product_min_cells=prod_min)
                # One mode: its maximum likelihood (the initialization would keep the lowest mode of the groups)
                single_fit = lambda: single_mode(xi[cells], self.seuil, sub(depth), self.dispersion_max)
                ks2, c2 = init[2]
                starts = [(ks2[0], ks2[-1])]
                pct = float(self.mixture_min_percentage or 0)
                xs = x if depth is None else x / np.asarray(depth, dtype=float)
                nz = xs[xs > 0]
                if pct > 0 and len(nz) > 1:
                    q_lo, q_hi = np.percentile(nz, [pct, 100 - pct])
                    if q_hi > q_lo:  # shapes of NB means q (mean k / c at the reference depth)
                        starts.append((max(q_lo * c2, self.seuil), q_hi * c2))
                    mean_max = high_mode_bound(xs, vect_t, pct)  # the high mode is not the tail of the counts

                def starts_of(K):
                    """Starts (k_low, k_high, c, central positions) of the grid of K modes."""
                    if K == 2:
                        return [(k_lo, k_hi, c2, 0.5) for k_lo, k_hi in starts]
                    ksK, cK = init[K]
                    return ([(ksK[0], ksK[-1], cK, (ksK[1:-1] - ksK[0]) / max(ksK[-1] - ksK[0], EPS))]
                            + [(k_lo, k_hi, c2, central_starts((), K)) for k_lo, k_hi in starts[1:]])
            if atac is not None and g in atac.regions:  # multiome: joint grids of the RNA and of the gene's modules
                from ..multiome.mixture import fit_gene_multiome, joint_state
                Yg, wg, idx = atac.gene(g)
                ks, c, pi, proba, transit, chrom = fit_gene_multiome(
                    x, Yg, atac.q, wg, vect_t, depth, starts_of, single_fit,
                    mean_max=mean_max,
                    eps_prior=None if atac.eps_prior is None else atac.eps_prior[idx],
                    min_components=min_components, binary=n_genes_of[np.asarray(idx, dtype=int)] > 1,
                    shared_set=frozenset(int(i) for i in idx) in same_set, **mo_kw)
                # Joint basins (u, c): EMD of the joint posteriors under the masses pi_t(u) pi_t(c); the modules get
                # their global indices in collect_chromatin
                chrom['peaks'] = np.asarray(idx, dtype=int)
                chrom['regions'] = np.arange(len(chrom['members']))
                basins_g, chrom['basin_c'], chrom['basin_u'] = self._joint_basins(joint_state(chrom), vect_t)
                return ks, c, proba, basins_g, pi, transit, chrom
            def grid_from(fit, K, span):
                """Grid of K modes with the transitions (span), from the modes of fit."""
                main = fit[0][::int(fit[4] or 0) + 1]  # modes without the transition levels
                return fit_grid_mixture(x, lab, main[0], main[-1], fit[1], s=depth, seuil=self.seuil, n_grid=K,
                                        c_max=self.dispersion_max, n_transit=n_tr,
                                        mid=(main[1:-1] - main[0]) / (main[-1] - main[0]), mean_max=mean_max,
                                        free_mid=free_mid, span=span, **wkw)

            def with_transits(fit, K):
                """The grid of K modes fit with the transitions (from its fit); fit if they cannot be fitted or end
                below it in likelihood (nested: with transitions it should be at least as good)."""
                if fit is None or K < 2 or not n_tr:
                    return fit
                span = 'extremes' if K > 2 else 'adjacent'
                grid = grid_from(fit, K, span)
                if grid is None or score(grid, 'loglik', span) > score(fit, 'loglik'):
                    return fit
                span_of[K] = span
                return grid

            if starts_of is not None:
                best_of = lambda K, sts: self._best_grid(x, lab, depth, K, sts, mean_max, wkw)
                if min_components <= 2:
                    best2 = best_of(2, starts_of(2))
                    if best2 is not None:
                        modes[2] = with_transits(best2, 2)
                for K in range(3, max_levels + 1):
                    bestK = best_of(K, starts_of(K))
                    if bestK is not None:
                        modes[K] = with_transits(bestK, K)
                if not modes and min_components <= 2:  # no grid could be fitted: the modes of the initialization
                    resp2 = predict_resp(x, ks2, c2, s=depth)[0]
                    modes[2] = (ks2, c2, {t: resp2[lab == t].mean(axis=0) for t in np.unique(lab)}, resp2, 0)
            if min_components <= 1 or not modes:
                k1, c1 = single_fit()
                modes[1] = (np.array([k1]), c1, {t: np.ones(1) for t in np.unique(lab)}, np.ones((len(x), 1)), 0)
            several = [k for k in modes if k > 1]
            first = 2 if 2 in modes else (min(several) if several else None)  # one mode against two, by BIC
            sc = lambda k, crit='bic': score(modes[k], crit, span_of.get(k, 'adjacent'))
            if first is None or (1 in modes and sc(1) <= sc(first)):
                K = min(modes)
            else:
                K = min(several, key=lambda k: sc(k, self.mixture_selection_criterion))
            best = modes[K]
            span_b = span_of.get(K, 'adjacent')
            if span_of.get(K) == 'extremes':  # number of modes chosen: transitions freed per interval
                free = grid_from(best, K, 'adjacent')
                if free is not None and score(free, 'loglik') <= sc(K, 'loglik'):
                    best, span_b = free, 'adjacent'
            if self.mixture_dispersion_per_mode and len(best[0]) > 1:
                # Dispersion per mode (one parameter, from the shared rate), kept if the BIC drops by the margin
                main = best[0][::int(best[4] or 0) + 1]
                alt = fit_grid_mixture(x, lab, main[0], main[-1], best[1], s=depth, seuil=self.seuil,
                                       n_grid=len(main), c_max=self.dispersion_max, n_transit=best[4],
                                       mid=(main[1:-1] - main[0]) / (main[-1] - main[0]), mean_max=mean_max,
                                       free_mid=free_mid, span=span_b, fit_delta=True,
                                       delta_max_share=float(self.dispersion_max_share), **wkw)
                if alt is not None and \
                        score(alt, 'bic', span_b) < score(best, 'bic', span_b) - float(self.dispersion_bic_margin):
                    best = alt
            ks, c, pi, proba, transit = best
            if vect_w is not None:  # masses per time of the basins: mean of the weights of the groups over the cells
                pi = self._time_masses(pi, vect_w, vect_t)
            # Initial basins: EMD of the mixture posteriors under the masses of the modes and transitions
            return ks, c, proba, self._basins_from_posteriors(proba, vect_t, pi,
                                                              groups=self._level_groups(len(ks), transit)), pi, transit, None

        results = Parallel(n_jobs=-1)(
        delayed(seeded_call)(task_seed(self.seed, 1, g), run_main_loop_for_gene, g) for g in range(ns, G_tot)
        )

        chroms = {}  # multiome: chromatin results of the genes with regions
        c_lv = {}  # rates per level of the genes with a dispersion per mode
        for idx, g in enumerate(range(ns, G_tot)):

            kg, cg, probag, basinsg, pi_initg, transit_g, chrom_g = results[idx]  # rate c within dispersion_max (capped while fitting)
            if chrom_g is not None:
                chroms[g] = chrom_g
            frequency_modes_smooth[:, g] = kg[basinsg]
            if verb and g - ns < len(gene_names):
                chrom_lv = '' if chrom_g is None else \
                    ' chromatin = ' + ' '.join(str(np.round(np.asarray(lv, dtype=float), 3)) for lv in chrom_g['levels'])
                print(f'Gene {g}-{gene_names[g - ns]} calibrated... modes = {kg} dispersion = {cg}{chrom_lv}')
            if len(kg) > n_components:
                n_components = len(kg)
            ks.append(kg)
            proba_init.append(probag)
            basins_genes.append(basinsg)
            if np.ndim(cg):  # dispersion per mode: rate of the high mode in a, those of the levels apart
                c_lv[g] = np.asarray(cg, dtype=float)
                cg = c_lv[g][-1]
            c[g] = cg
            pi_init.append(pi_initg)
            transits.append(transit_g)
        self.chrom_mixture = None
        self.set_joint_states(None, N_cells, G_tot)
        if atac is not None:
            from ..multiome.mixture import collect_chromatin, joint_state
            self.chrom_mixture = collect_chromatin(chroms, atac, vect_t)
            for g in self._shared_basins(chroms, self.chrom_mixture['post_c'], self.chrom_mixture['shared'], vect_t,
                                         verb=verb):  # basins of the RNA grid seen alone
                b = np.asarray(chroms[g]['view'])[chroms[g]['basin_u'], chroms[g]['basin_c']]
                basins_genes[g - ns] = b
                frequency_modes_smooth[:, g] = ks[g - ns][b]
            self.set_joint_states({g: joint_state(ch) for g, ch in chroms.items()}, N_cells, G_tot)

        n_components = max(n_components, min_components)  # same number of mode rows whatever the genes kept
        self.a = np.zeros((n_components+1, G_tot)) + self.seuil / 10
        frequency_proba_init = np.zeros((N_cells, G_tot, n_components))
        for s in range(ns):
            for t in np.sort(np.unique(vect_t)):
                mask = vect_t == t
                if self._stim_schedule[t][s] < 0.5:
                    frequency_proba_init[mask, s, 0] = 1
                else:
                    frequency_proba_init[mask, s, -1] = 1
        frequency_basins = np.argmax(frequency_proba_init, axis=-1).astype(np.int8)
        for s in range(ns):
            self.a[:, s] = 1
        self.transit_nodes = np.zeros(G_tot, dtype=int)
        for g in range(ns, G_tot):
            g_idx = g - ns
            self.transit_nodes[g] = transits[g_idx]
            self.a[:len(ks[g_idx]), g] = ks[g_idx][:]
            # Fewer modes (e.g. a single one when the modes are not separated): the missing ones at the highest mode,
            # without cells (lowest = highest: no information on kon)
            self.a[len(ks[g_idx]):n_components, g] = ks[g_idx][-1]
            frequency_proba_init[:, g, :len(ks[g_idx])] = proba_init[g_idx]
            frequency_proba_init[:, g, len(ks[g_idx]):] = 0
            frequency_basins[:, g] = basins_genes[g_idx]
        self.a[-1, :] = c[:]
        self.pi_init = pi_init
        # Rates of the levels (mixture_dispersion_per_mode; padding rows at the highest level, shared genes constant)
        self.c_levels = None
        if c_lv:
            self.c_levels = np.repeat(self.a[-1:, :], n_components, axis=0)
            for g, cl in c_lv.items():
                self.c_levels[:len(cl), g] = cl
            if verb:
                print(f'Dispersion per mode kept for {len(c_lv)} genes out of {G_tot - ns}')

        scale_max = np.max(self.a[:-1, :], axis=0)
        frequency_modes_smooth /= np.maximum(scale_max, EPS)  # all-zero modes would give 0/0

        # ── Force KO/OV cells to the correct mode after binarization ─────────
        if kov_cell_mask is not None:
            for g in range(ns, G_tot):
                g_idx = g - ns
                n_modes = len(ks[g_idx])
                ko_cells = kov_cell_mask[:, g] < 0
                ov_cells = kov_cell_mask[:, g] > 0
                if np.any(ko_cells):
                    frequency_proba_init[ko_cells, g, :] = 0
                    frequency_proba_init[ko_cells, g, 0] = 1
                    frequency_basins[ko_cells, g] = 0
                    frequency_modes_smooth[ko_cells, g] = self.a[0, g] / (scale_max[g] + EPS)
                if np.any(ov_cells):
                    frequency_proba_init[ov_cells, g, :] = 0
                    frequency_proba_init[ov_cells, g, n_modes - 1] = 1
                    frequency_basins[ov_cells, g] = n_modes - 1
                    frequency_modes_smooth[ov_cells, g] = self.a[n_modes - 1, g] / (scale_max[g] + EPS)

        if verb: print('Mean proba = ', np.mean(np.max(frequency_proba_init[:, ns:, :], axis=-1)))

        return frequency_modes_smooth, frequency_proba_init, frequency_basins



    def _best_grid(self, x, vect_t, depth, K, starts, mean_max=None, wkw=None):
        """Grid of K levels (fit_grid_mixture, mean of the high mode at most mean_max) of best likelihood among the starts
        (k_low, k_high, c, positions of the central modes); None if none could be fitted. vect_t: labels of the weights
        (times, or (time, cell type) groups with the shrinkage keywords wkw)."""
        best = None
        for k_lo, k_hi, c_s, mid in starts:
            fixed = self.mixture_central_position is not None
            grid = fit_grid_mixture(x, vect_t, k_lo, k_hi, c_s, s=depth, seuil=self.seuil, n_grid=K,
                                    c_max=self.dispersion_max, mid=self.mixture_central_position if fixed else mid,
                                    mean_max=mean_max, free_mid=not fixed, **(wkw or {}))
            if grid is None:
                continue
            # Same number of parameters: the lowest BIC is the best likelihood
            bic = mixture_criterion(x, vect_t, grid[0], grid[1], grid[2], s=depth, criterion='bic',
                                    weights_per_time=self.criterion_weights_per_time, free_mid=not fixed)[0]
            if best is None or bic < best[0]:
                best = (bic, grid)
        return None if best is None else best[1]

    def fit_mixture(self, data, gene_names=np.arange(1, 50000), min_components=None, verb=True, stimulus_schedule=None,
                    time_key='time', kov_cell_mask=None):
        """
        Fit the mixture model parameters to the data: from min_components (None: min_mixture_components) to
        max_grid_levels modes (initial_modes) and the transitions between them (core_binarization).
        """
        min_components = self.min_mixture_components if min_components is None else min_components
        set_depth_model(self.depth_model)
        seed_everything(self.seed)
        data_rna = self._parse_input(data, time_key)
        N_cells, G_tot = data_rna.shape
        vect_t = data_rna[:, 0]
        self._stim_schedule = self._build_stimulus_schedule(np.sort(np.unique(vect_t)), stimulus_schedule)

        frequency_modes_smooth, frequency_proba_init, frequency_basins = self.core_binarization(
                                        data_rna, gene_names, vect_t, G_tot,
                                        min_components=min_components,
                                        verb=verb,
                                        kov_cell_mask=kov_cell_mask,
                                        strata=self._cell_type_labels(data),
                                        depth=self._depth_factors(data))

        self.modes = frequency_modes_smooth
        self.proba_init = frequency_proba_init
        self.basins = frequency_basins
        self.compute_regulator_information(data, time_key)
        if getattr(self, 'atac', None) is not None and self.chrom_mixture is not None:  # multiome: mRNA clock
            self.chrom_mixture['clock_rho'], self.chrom_mixture['clock_kbar'] = self._clock_speeds_mixture(
                data, data_rna, vect_t, verb=verb)

    def _clock_speeds_mixture(self, data, data_rna, vect_t, verb=True):
        """mRNA clock of the binary regions of the mixture (multiome.chromatin_fit.mrna_clock_rho, clock_speeds), one
        column per link gene - region: rho from the counts of the gene at the reference depth, its top and bottom
        basins (modes of the cells, gate between them from the RNA levels of the joint states: k_low + dk gate) and the
        weight of the region in its gate (regions of a gene regressed jointly), and the speed kbar = d0 (1 / rho - 1)
        with the d0 of the gene (var['d0'] of the data, the turnover of the literature, else self.d); per region the
        mean over its genes (a shared region: several). NaN for the other regions and those without variability
        (chrom_min_level_fraction), and for the speeds without d0. With the net proliferation rates of the cells
        (obs['proliferation_net_rate']), the shift of selective growth or death is removed from the speeds
        (mrna_clock_rho)."""
        from ..multiome.chromatin_fit import mrna_clock_rho, clock_speeds
        from ..multiome import chromatin_regions
        cr = chromatin_regions(self)
        genes, regs = np.asarray(cr['link_gene'], dtype=int), np.asarray(cr['link_region'], dtype=int)
        cols = self.n_stimuli + genes  # one column per link
        depth = self._depth_factors(data)
        x = np.asarray(data_rna, dtype=float)[:, cols]
        if depth is not None:
            x = x / np.asarray(depth, dtype=float)[:, None]
        md = np.asarray(self.modes, dtype=float)[:, cols]
        top, bottom = md >= md.max(axis=0) - 1e-12, md <= md.min(axis=0) + 1e-12
        gate_span = np.ones(len(cols))  # gate between the top and bottom basins: RNA level of their joint basins
        for k, g in enumerate(cols):
            J = (self.joint_states or {}).get(int(g))
            if J is None or J.get('basin_c') is None:
                continue
            rna = np.asarray(J['rna'], dtype=float)
            lvl = rna[np.asarray(J['basin_u'], dtype=int), np.asarray(J['basin_c'], dtype=int)]
            lo, hi = float(rna.min()), float(rna.max())
            if hi > lo:
                gate_span[k] = (lvl[top[:, k]].mean() - lvl[bottom[:, k]].mean()) / (hi - lo)
        p_open = np.asarray(cr['post_c'][:, :, 1], dtype=float)  # binary regions with variability (_chrom_constant)
        varying = (np.sum(np.isfinite(cr['levels']), axis=1) == 2) & (np.minimum(
            np.mean(p_open > 0.5, axis=0), np.mean(p_open < 0.5, axis=0)) >= float(self.chrom_min_level_fraction))
        from ..multiome.mixture import with_fragments
        from ..multiome.modules import members_of
        crf = with_fragments(cr, self.atac)
        L0, L1 = members_of(crf).likelihoods(crf['Ym'], crf['capture'])  # fragments alone, closed / open
        obs = data.obs if hasattr(data, 'obs') else None
        rates = None
        if obs is not None and 'proliferation_net_rate' in obs and len(obs) == len(x):
            rates = obs['proliferation_net_rate'].to_numpy(dtype=float)
        rho_l, shift_l = mrna_clock_rho(L0[:, regs], L1[:, regs], x, top, bottom, vect_t, w=cr['link_w'], gene=genes,
                                        varying=varying[regs], gate_span=gate_span, rates=rates)
        var = data.var if hasattr(data, 'obs') else None  # AnnData (numpy arrays have a var method)
        if var is not None and 'd0' in var:
            d0 = np.asarray(var['d0'].values, dtype=float)[genes]
        elif self.d is not None:
            d0 = np.asarray(self.d, dtype=float)[0, cols]
        else:
            d0 = np.full(len(rho_l), np.nan)
        kbar_l = clock_speeds(rho_l, d0, shift=None if rates is None else shift_l)
        R = len(cr['levels'])
        rho, kbar = np.full(R, np.nan), np.full(R, np.nan)
        for r in range(R):  # mean over the genes of the region
            k = np.flatnonzero((regs == r) & np.isfinite(rho_l))
            if len(k):
                rho[r] = float(np.mean(rho_l[k]))
                kb = kbar_l[k][np.isfinite(kbar_l[k])]
                kbar[r] = float(np.mean(kb)) if len(kb) else np.nan
        if verb:
            print("[multiome] speeds of the regions from the mRNA clock (rho = d0 / (d0 + kbar)): " + ', '.join(
                f"region {r} {kbar[r]:.3g} ({rho[r]:.2f})" for r in np.flatnonzero(np.isfinite(rho))))
            if rates is not None:
                sh = {r: float(np.mean(shift_l[(regs == r) & np.isfinite(rho_l)])) for r in np.flatnonzero(np.isfinite(rho))}
                print("[multiome] mRNA clock: shift of selective growth removed (kbar_clock - kbar): " + ', '.join(
                    f"region {r} {v:+.3g}" for r, v in sh.items()))
        return rho, kbar

    def _chromatin_model(self, G_tot):
        """ChromatinModel of self.chromatin (template of every simulated cell, levels at c0), else of the inferred
        chromatin network (_inferred_chromatin); None without regions. Default c0: regions open by default (basal_c > 0)
        at their top level, others closed."""
        par = self.chromatin if self.chromatin is not None else self._inferred_chromatin(G_tot)
        if par is None:
            return None
        par = dict(par)
        w = np.asarray(par['w'], dtype=float)
        if w.shape[0] != G_tot:
            raise ValueError(f"chromatin['w'] must have {G_tot} rows (stimuli and genes), got {w.shape}")
        if w.shape[1] == 0:
            return None
        c0 = par.get('c0')
        if c0 is None:
            c0 = np.where(np.asarray(par['basal_c']) > 0, 10 ** 6, 0)
        # Families of the regions: those given with them, else those of the fit when they are its regions
        spec_c = par.get('spec_c', self._spec_chrom())
        if spec_c is not None and np.shape(spec_c)[0] not in (w.shape[1], w.shape[1] + G_tot):
            print("[CardamomOT] Warning: the families of the chromatin opening function do not match the regions of "
                  "the simulations: logistic of a linear input")
            spec_c = None
        return ChromatinModel(w, par['basal_c'], par['inter_c'], par['kbar_c'], c_levels=par.get('c_levels'),
                              k_close_const=par.get('k_close_const'), diploid=bool(par.get('diploid', False)),
                              c0=np.asarray(c0).astype(np.int64), spec_c=spec_c, g0=par.get('g0'))

    def _inferred_chromatin(self, G_tot):
        """Chromatin of the simulations from the inferred network (chrom_net, multiome; as self.chromatin): regions of the
        mixture with their weights and the gate offsets g0 of their genes, regulators, basals and speeds (the regions
        out of the network never jump: speed 0),
        their families; 'inferred' marks it (speeds and scales per interval, initial levels from the real cells). None
        without a fitted chromatin network."""
        net, cr = getattr(self, 'chrom_net', None), self.chrom_regions
        if net is None or cr is None or not np.any(net.get('fitted', False)) or net.get('initial'):
            return None
        ns, R = self.n_stimuli, len(cr['levels'])
        fit = np.zeros(R, bool)
        fit[self._chrom_binary()] = True
        fit &= np.asarray(net['fitted'], dtype=bool)
        from ..multiome.mixture import gate_matrix
        w, g0 = gate_matrix(cr, G_tot, ns)
        return dict(w=w, g0=g0, basal_c=np.where(fit, np.nan_to_num(net['basal_c']), 0.0),
                    inter_c=np.where(fit[None, :], np.nan_to_num(net['inter_c']), 0.0),
                    kbar_c=np.where(fit, np.nan_to_num(net['kbar']), 0.0), c_levels=np.asarray(cr['levels'], float),
                    spec_c=net.get('spec_c'), c0=0, inferred=True)

    def _chrom_interval(self, chrom0, cnt):
        """Chromatin template of the simulated interval cnt: the inferred network with its speeds chrom_kbar_t and the
        scales chrom_scale_t of that interval (refine), else chrom0 unchanged."""
        kt, st = getattr(self, 'chrom_kbar_t', None), getattr(self, 'chrom_scale_t', None)
        if chrom0 is None or self.chromatin is not None or kt is None:
            return chrom0
        i = min(int(cnt), len(kt) - 1)
        ch = copy.copy(chrom0)
        fit = chrom0.kbar_c > 0
        ch.kbar_c = np.where(fit, np.nan_to_num(np.asarray(kt[i], dtype=float)), 0.0)
        sc = np.ones(ch.R) if st is None else np.asarray(st[i], dtype=float)
        ch.basal_c, ch.inter_c = chrom0.basal_c * sc, np.ascontiguousarray(chrom0.inter_c * sc[None, :])
        ch.region_bound = ch._region_bound()
        return ch

    def _initial_chrom_levels(self, lvl, starts, N, seed):
        """Initial chromatin levels (rows, A, R) of the simulated cells of the inferred chromatin: drawn from the
        posteriors of the levels of the real cell of each start state (their mean at that time without one)."""
        ri_all = getattr(self, 'traj_real_idx', None)
        post = np.asarray(self.chrom_regions['post_c'], dtype=float)
        rng = np.random.default_rng(seed)
        for dst, src, _, _ in starts:
            ri = None if ri_all is None else np.asarray(ri_all[src:src + N], dtype=int)
            if ri is not None and len(ri) and ri.max() >= len(post):  # real cells of another set (test): no posteriors
                ri = None
            P = post.mean(axis=0)[None].repeat(N, axis=0) if ri is None else \
                np.where((ri >= 0)[:, None, None], post[np.maximum(ri, 0)], post.mean(axis=0)[None])
            P = np.nan_to_num(P) / np.maximum(np.nan_to_num(P).sum(axis=2, keepdims=True), 1e-300)
            u = rng.random((N, lvl.shape[1], P.shape[1]))
            lvl[dst:dst + N] = (u[..., None] > np.cumsum(P, axis=2)[:, None]).sum(axis=-1)
        return lvl

    def _mixture_terms(self):
        """
        Normalised mixture amplitudes ks (G, M), mRNA-to-protein factors s1 (G - ns,) and max burst
        rates k1 (G,) from self.a; with per-sample mixtures (a 3-D), each gets a leading sample axis.
        """
        ns = self.n_stimuli
        kz, c = self.a[..., :-1, :], self.a[..., -1, :]
        k1 = np.max(kz, axis=-2)
        ks = np.swapaxes(kz / np.clip(k1[..., None, :], EPS, None), -1, -2)
        s1 = c[..., ns:] / np.maximum(k1[..., ns:], EPS)
        return ks, s1, k1

    def _initial_basins(self, proba, vect_t=None, masses=None, groups=None):
        """Posteriors (unchanged) and initial basins (_basins_from_posteriors), as in core_binarization."""
        return proba, self._basins_from_posteriors(proba, vect_t, masses, groups=groups)

    @staticmethod
    def _level_groups(n_levels, transit):
        """Groups (n_levels,) of the levels of a gene with transit transition levels per interval between its modes
        (transit_groups): the masses of the modes and transitions alone are constrained (the cells are free within a
        transition); None without transitions."""
        if not transit:
            return None
        return transit_groups(n_levels, int(transit))

    def _transit_level_groups(self, g, s_idx, n_levels):
        """_level_groups of gene g in sample s_idx (transit_nodes of the mixture)."""
        tr = self.transit_nodes
        if tr is None:
            return None
        tr = np.asarray(tr)
        return self._level_groups(n_levels, tr[min(int(s_idx), len(tr) - 1), g] if tr.ndim == 2 else tr[g])

    @staticmethod
    def _grouped_emd(mu, nu, dist, groups):
        """Argmax of the EMD coupling of the cells with the groups of levels (masses nu summed per group), at the
        lowest cost of each group, each cell taking its best level within its group."""
        members = [np.flatnonzero(groups == k) for k in range(int(groups.max()) + 1)]
        nu_g = np.array([nu[m].sum() for m in members])
        cost = np.stack([dist[:, m].min(axis=1) for m in members], axis=1)
        best = np.stack([m[np.argmin(dist[:, m], axis=1)] for m in members], axis=1)
        grp = np.argmax(ot.emd(mu, nu_g / nu_g.sum(), cost, numItermax=int(1e7)), axis=1)
        return best[np.arange(len(mu)), grp]

    @staticmethod
    def _grouped_sinkhorn(mu, nu, dist, groups):
        """Rows (cells x levels) of the entropic coupling of regularization 1 with the masses of the groups of levels
        only: coupling with the groups at the soft-min costs -log sum exp(-dist), split within each group by
        exp(-dist)."""
        members = [np.flatnonzero(groups == k) for k in range(int(groups.max()) + 1)]
        nu_g = np.array([nu[m].sum() for m in members])
        cost = np.stack([-logsumexp(-dist[:, m], axis=1) for m in members], axis=1)
        coupling = ot.sinkhorn(mu, nu_g / nu_g.sum(), cost, reg=1.0, method='sinkhorn_log', numItermax=10000,
                               stopThr=1e-7)
        coupling = coupling / np.maximum(coupling.sum(axis=1, keepdims=True), EPS)
        post = np.zeros_like(dist, dtype=float)
        for k, m in enumerate(members):
            w = np.exp(-(dist[:, m] - dist[:, m].min(axis=1, keepdims=True)))
            post[:, m] = coupling[:, k:k + 1] * w / w.sum(axis=1, keepdims=True)
        return post

    def _target_masses(self, post, pi_t):
        """Target mode masses of a group of cells: masses pi_t of the mixture (force_basins) mixed with the mean of the
        posteriors post (cells x modes), normalised."""
        K = post.shape[1]
        p = post / np.maximum(post.sum(axis=1, keepdims=True), EPS)
        nu = np.asarray(pi_t, dtype=float)[:K] * self.force_basins + p.mean(axis=0) * (1 - self.force_basins)
        return nu / np.maximum(nu.sum(), EPS)

    def _emd_basins(self, proba, vect_t, masses, level_groups=None):
        """Basins from the posteriors (cells x modes) under the mode masses (dict time -> masses): EMD of the costs
        -log posterior, per time (temporal_basins) or on all the cells (time-weighted masses); level_groups: masses
        of the groups of levels only (_level_groups)."""
        P = np.maximum(np.asarray(proba, dtype=float), 0.0)
        dist = np.clip(-np.log(np.maximum(P / np.maximum(P.max(axis=1, keepdims=True), EPS), EPS)), 0, 100)
        times = np.sort(np.unique(vect_t))
        groups = [vect_t == t for t in times] if self.temporal_basins else [np.ones(len(P), bool)]
        out = np.zeros(len(P), dtype=int)
        for m in groups:
            n = int(m.sum())
            if not n:
                continue
            pi_t = masses[vect_t[m][0]] if self.temporal_basins else \
                np.sum([np.asarray(masses[t], dtype=float)[:P.shape[1]] * np.mean(vect_t == t) for t in times], axis=0)
            nu = self._target_masses(P[m], pi_t)
            out[m] = np.argmax(ot.emd(np.ones(n) / n, nu, dist[m], numItermax=int(1e7)), axis=1) \
                if level_groups is None else self._grouped_emd(np.ones(n) / n, nu, dist[m], level_groups)
        return out

    def _basins_from_posteriors(self, proba, vect_t=None, masses=None, groups=None):
        """Initial basin of each cell from its posteriors (cells x modes): EMD under the mode masses per time
        (_emd_basins, groups: masses of the groups of levels only; argmax without masses)."""
        if masses is not None:
            return self._emd_basins(proba, np.asarray(vect_t), masses, level_groups=groups)
        return np.argmax(proba, axis=1)

    def _assign_from_costs(self, mu, nu, dist, dist_soft=None, groups=None):
        """Basins of the cells (rows) from the costs dist = -log of their posterior + network term, with mode masses
        nu: argmax of the EMD coupling (forcing of the trajectories: right masses and ranks, deterministic), and, with
        one_hot_probas = False, the rows of the entropic coupling of regularization 1 of the costs dist_soft (dist if
        None): posteriors updated by the network, posterior x one factor per mode so that the masses are nu; else
        None. groups (_level_groups): the masses of the groups of levels only (transitions: the cells are distributed
        within a transition by their costs alone)."""
        if groups is not None:
            idx = self._grouped_emd(mu, nu, dist, groups)
            return idx, (None if self.one_hot_probas else
                         self._grouped_sinkhorn(mu, nu, dist if dist_soft is None else dist_soft, groups))
        idx = np.argmax(ot.emd(mu, nu, dist, numItermax=int(1e7)), axis=1)
        if self.one_hot_probas:
            return idx, None
        # Marginal tolerance 1e-7 (the default 1e-9 of POT is not reached within the iterations with levels of small
        # masses, for differences of the posteriors below 1e-4)
        coupling = ot.sinkhorn(mu, nu, dist if dist_soft is None else dist_soft, reg=1.0, method='sinkhorn_log',
                               numItermax=10000, stopThr=1e-7)
        return idx, coupling / np.maximum(coupling.sum(axis=1, keepdims=True), EPS)

    def _floor_mrna_degradation(self, verb=True):
        """Bursting regime: d0 >= min_ratio x d1 for every gene (and sample rates), set once on the rates of the
        literature before any use of d0 (trajectories, lags, refine, simulations), with a warning."""
        ns = self.n_stimuli
        for name in ('d', 'd_samples', 'd_literature'):
            d = getattr(self, name, None)
            if d is None:
                continue
            d = np.array(d, dtype=float)
            low = d[..., 0, ns:] < self.min_ratio * d[..., 1, ns:]
            if not low.any():
                continue
            d[..., 0, ns:] = np.where(low, self.min_ratio * d[..., 1, ns:], d[..., 0, ns:])
            setattr(self, name, d)
            if verb and name == 'd':
                genes = np.flatnonzero(np.any(low.reshape(-1, low.shape[-1]), axis=0)) + ns
                print(f"[CardamomOT] Warning: d0 < min_ratio x d1 (min_ratio = {self.min_ratio}) for {len(genes)} "
                      f"gene(s) (indices {genes.tolist()}): d0 set to min_ratio x d1 (bursting regime)")

    def _spec_grn(self):
        """Families of the GRN sigma used everywhere (inference and simulations): sigma_spec_grn with
        model_learning_grn, else None (logistic)."""
        return self.sigma_spec_grn if self.model_learning_grn else None

    def _mixed_prior(self):
        """(tau2 (G,), tau2_basal) of the mixed model once learned (_learn_mixed_variances); None during its burn-in
        (penalties of network_condition_pen) and without mixed_effect_model_conditions or network conditions."""
        if not self.mixed_effect_model_conditions or self.sample_conditions is None:
            return None
        return self.mixed_tau

    def _check_mixed(self, hard_forcing_ref):
        """Unsupported settings of the mixed model, raised before the burn-in."""
        if self.mixed_effect_model_conditions and self.sample_conditions is not None and (
                self.gene_mask is not None or hard_forcing_ref):
            raise ValueError("the mixed model does not support select_genes_per_condition nor hard_forcing_ref yet")

    def _mixed_due(self, n_iter, min_n_loops):
        """True at min_n_loops (max_iter - 1 if earlier, so that one fit of the mixed model remains), end of its burn-in
        (penalties of network_condition_pen)."""
        if not self.mixed_effect_model_conditions or self.sample_conditions is None or self.mixed_tau is not None:
            return False
        return n_iter >= min(min_n_loops, self.max_iter - 1)

    def _mixed_d0(self):
        """Prior of the tau2 of a target: as much weight as half an edge (one entry per patient and edge)."""
        return 0.5 * (int(np.max(self.sample_conditions)) + 1)

    def _log_mixed_tau(self, verb):
        if verb:
            t = np.sqrt(self.mixed_tau[0][self.n_stimuli:])
            print(f"[mixed model] tau network = {np.sqrt(self.mixed_tau_pooled):.3f} (per target: {t.min():.3f} to "
                  f"{t.max():.3f}), tau basal = {np.sqrt(self.mixed_tau[1]):.3f}")

    def _learn_mixed_variances(self, fit, verb=False):
        """End of the burn-in: variances of the mixed model solved on the frozen trajectories, fixed for the rest of the
        inference; fit(): one network fit on all the states at the current mixed_tau."""
        def stats(tau2, tau2_b):
            self.mixed_tau = (tau2, tau2_b)
            return fit()[5][0]
        tau2, tau2_b, self.mixed_tau_pooled = learn_mixed_variances(stats, self.inter.shape[-1], self._mixed_d0())
        self.mixed_tau = (tau2, tau2_b)
        self._log_mixed_tau(verb)

    def _refine_max_bound(self, n_iter):
        """Bound of the refinement corrections at iteration n_iter of the loops, relaxed refinement or adaptive lasso:
        linear from max_bound (n_iter = 0) to refine_max_bound at min_n_loops, then refine_max_bound."""
        if n_iter >= self.min_n_loops:
            return self.refine_max_bound
        else:
            q = n_iter / self.min_n_loops
            return float(self.max_bound * (1 - q) + self.refine_max_bound * q)

    def _debias_settings(self):
        """Settings of the refinement of the network fits without EBIC path (inference_network_multi debias): bounds
        max_bound x c_e (network_bic_debias_bound), None when off."""
        if not self.network_bic_debias_bound:
            return None
        return dict(steps=int(self.network_bic_debias_steps), joint=bool(self.network_bic_debias_joint))

    def _bic_settings(self, sels, y_real, **mode):
        """Settings of bic_prune_gene for each sub-sample sels (index arrays of the states): ratio = real cells behind
        its states (n of its EBIC), mode: fit / core (main_loop_inference); bound of the path from a first fit:
        refine_max_bound (its point with every candidate being the relaxed refinement)."""
        y_real = np.asarray(y_real)

        def ratio(sel):
            rr = y_real[sel]
            return len(np.unique(rr[rr >= 0])) / max(len(sel), 1)
        bic = dict(gamma=self.network_bic_gamma, tie=self.network_bic_tie,
                   max_regulators=self.network_bic_max_regulators,
                   max_bound=float(self.refine_max_bound),
                   debias=bool(self.network_bic_debias_bound),
                   debias_steps=int(self.network_bic_debias_steps),
                   debias_joint=bool(self.network_bic_debias_joint),
                   ordered=bool(self.network_bic_ordered), **mode)
        return [dict(bic, ratio=ratio(sel), n=ratio(sel) * len(sel)) for sel in sels]

    def _bic_collect(self, fits, bic, inits=None, tmps=None, verb=True):
        """Fits of inference_network_multi with bic_prune (settings bic per fit) -> (basal, inter, basal_tmp, inter_tmp,
        edge thresholds, None), the selections in self.network_bic_table. inits: network given to the pruning of each
        fit, tmps: its (basal_tmp, inter_tmp) (None: the first fit of the fit itself, 'fit' mode); the pruned edges are
        removed from inter_tmp."""
        self.network_bic_table = [dict(r, fit=k) for k, f in enumerate(fits) for r in (f[5] or [])]
        out = []
        for k, f in enumerate(fits):
            init = f[3] if inits is None else inits[k]
            b_tmp, i_tmp = (f[2], f[3]) if tmps is None else tmps[k]
            inter_new = f[1]
            if np.ndim(init) == 3 and np.ndim(inter_new) == 2:
                inter_new = np.repeat(inter_new[None], np.shape(init)[0], axis=0)
            removed = (np.asarray(init) != 0) & (inter_new == 0)
            out.append((f[0], inter_new, b_tmp, np.where(np.broadcast_to(removed, np.shape(i_tmp)), 0.0, i_tmp),
                        f[4], None))
        if verb:
            n_c = sum(r['n_candidates'] for r in self.network_bic_table)
            n_k = sum(r['k'] for r in self.network_bic_table)
            n = np.mean([b['n'] for b in bic])
            print(f"[fit_network] EBIC pruning{f' of {len(fits)} sub-sample fits' if len(fits) > 1 else ''}: {n_k} "
                  f"edges kept out of {n_c} (n = {n:.0f} real cells{' per fit' if len(fits) > 1 else ''})")
        return out

    def _bic_due(self, n_iter, min_n_loops, model_learning, ml_freeze, hard_forcing_ref, verb=True):
        """True when the GRN fit of iteration n_iter is pruned (network_bic_in_loop): after min_n_loops (ramp of the
        targets over) and the family selection of model_learning_grn (whatever the chromatin
        network, pruned after its own selection); never with hard_forcing_ref or the mixed model."""
        due = self.network_bic_in_loop and n_iter > min_n_loops and (not model_learning or n_iter >= ml_freeze)
        if due and (hard_forcing_ref or self._mixed_prior() is not None):
            if verb:
                print("[fit_network] EBIC pruning skipped (hard_forcing_ref or mixed model)")
            return False
        return due

    def _bic_end_due(self, pruned_in_loop, verb=True):
        """True when the end pass of the EBIC pruning runs (network_bic_pruning_end): not when the loop pruned the
        network already (network_bic_in_loop), which would prune it twice."""
        if not self.network_bic_pruning_end:
            return False
        if pruned_in_loop and verb:
            print("[fit_network] EBIC pruning at the end skipped: the network was pruned in the loop")
        return not pruned_in_loop

    def _bic_prune_network(self, rows, y_samples, targets, y_prot, ks, basal, inter, inter_tmp, samples_id, y_real,
                           basal_ref, inter_ref, hard_forcing_ref, ref_constraint_pct, y_prot_mod=None,
                           weight_fm=0.0, dist_targets=None, verb=True, pairs=None):
        """EBIC pruning at the end of fit_network: regulators of each target selected by an extended BIC
        (bic_prune_gene) with the data terms of the network fits (flow matching y_prot_mod at weight_fm, distribution
        term dist_targets), n = the real cells behind the states. Always per sub-sample (n of the same order
        everywhere): each sub-sample fit of the last update (_last_fits) pruned on its
        own states from its first fit (core_inference, the path in place of its refinement: corrections up to
        refine_max_bound), then averaged (_mean_fit); when the network changed since these fits (model
        learning, refine_in_loop), the current network pruned on each of these sub-samples (corrections up to 1);
        without sub-sample fits of these states, the network pruned on the states rows.
        Selections in self.network_bic_table. Returns (basal, inter, inter_tmp), the pruned edges also removed from
        inter_tmp. pairs: sub-samples -> (sub-samples with the extra pairs of the plan, their per-row arrays)
        (ot_fit_pairs), n of the EBIC from the states."""
        self.network_bic_table = None
        if hard_forcing_ref or self._mixed_prior() is not None:
            print("[fit_network] EBIC pruning skipped (hard_forcing_ref or mixed model)")
            return basal, inter, inter_tmp
        last = getattr(self, '_last_fits', None)
        separate = last is not None and last[0] == len(y_samples)
        if not separate:
            print("[fit_network] EBIC pruning: no sub-samples of these states, network pruned on all of them")
        sels = last[1] if separate else [np.asarray(rows)]
        core = separate and last[2] is not None  # first fits of the last update available
        nets = last[2] if core else [(basal, inter, basal, inter_tmp)] * len(sels)
        b_init = [f[2] if core else f[0] for f in nets]
        i_init = [f[3] if core else f[1] for f in nets]
        bic = self._bic_settings(sels, y_real, core=core)
        row_weights = row_groups = None
        if pairs is not None:  # with the extra pairs of the plan (ot_fit_pairs)
            sels, R = pairs(sels)
            y_samples, targets, y_prot, y_prot_mod, y_real = R['samples'], R['targets'], R['prot'], R['path'], R['real']
            dist_targets = self._distribution_targets(R['kon'], y_real, y_samples, R['t'], ks, R['dist'])
            row_weights, row_groups = R['weights'], R['groups']
        fits = inference_network_multi(
            list(sels), y_samples, targets, y_prot, y_prot_mod if weight_fm > 0 else None, ks,
            n_stimuli=self.n_stimuli, samples_id=samples_id,
            ref_network=self.ref_network, basal_init=b_init, inter_init=i_init,
            basal_ref=basal_ref, inter_ref=inter_ref,
            weight_flow_matching=weight_fm, final=0, constrain_basal_uniform=self.constrain_basal_uniform,
            hard_forcing_ref=hard_forcing_ref, ref_constraint_pct=ref_constraint_pct,
            seuil_min_network_intensity=self.seuil_min_network_intensity,
            sample_conditions=self.sample_conditions, condition_pen=self.network_condition_pen,
            gene_mask=self.gene_mask, sigma_spec_grn=self._spec_grn(),
            dist_targets=dist_targets, bic_prune=bic, row_weights=row_weights, row_groups=row_groups,
            **self._penalty_kw(ks, y_real, targets, y_samples))
        pruned = self._bic_collect(fits, bic, inits=i_init, tmps=[(f[2], f[3]) for f in nets], verb=verb)
        if separate:
            self._last_fits = (last[0], last[1], pruned)
        basal_new, inter_new, _, inter_tmp_new = self._mean_fit(pruned)  # edges below the threshold removed
        return basal_new, inter_new, inter_tmp_new

    def _network_importance(self, rows, y_samples, targets, y_prot, ks, basal, inter, samples_id, y_real, basal_ref,
                            inter_ref, verb=True, tag='fit_network', row_gates=None, pairs=None):
        """Signed importance of each regulation of the network (basal, inter) on the states rows (importance_gene: share
        of the deviance left by the basals and self-regulation of its target
        that the regulators explain, split among them in proportion to |theta|: comparable between targets and families
        of sigma), with the sign of the regulation; laid out as inter. Every edge of the network is scored, in ref_network or not (hard_forcing_ref).
        row_gates (multiome, states without real cell): gates of the rows, in place of those of their real cells.
        pairs: as in _bic_prune_network (ot_fit_pairs)."""
        sels, row_weights = [np.asarray(rows)], None
        if pairs is not None:  # with the extra pairs of the plan (ot_fit_pairs)
            sels, R = pairs(sels)
            y_samples, targets, y_prot, y_real, row_weights = R['samples'], R['targets'], R['prot'], R['real'], \
                R['weights']
        present = np.asarray(inter, dtype=float) != 0
        present = present.any(axis=0) if present.ndim == 3 else present
        ref = np.where(present & (self.ref_network == 0), 1.0, self.ref_network)
        imp = inference_network_multi(
            sels, y_samples, targets, y_prot, None, ks, n_stimuli=self.n_stimuli, samples_id=samples_id,
            ref_network=ref, basal_init=basal, inter_init=inter, basal_ref=basal_ref, inter_ref=inter_ref,
            weight_flow_matching=0.0, final=0, constrain_basal_uniform=self.constrain_basal_uniform,
            seuil_min_network_intensity=self.seuil_min_network_intensity,
            sample_conditions=self.sample_conditions, condition_pen=self.network_condition_pen,
            gene_mask=self.gene_mask, sigma_spec_grn=self._spec_grn(),
            importance=True, row_weights=row_weights, **dict(self._penalty_kw(ks, y_real, targets, y_samples),
                                    **({} if row_gates is None else dict(row_gates=row_gates))))[0][5]
        imp = np.sign(np.asarray(inter, dtype=float)) * np.nan_to_num(np.broadcast_to(imp, np.shape(inter)))
        if verb:
            a = np.abs(imp).copy()
            idx = np.arange(a.shape[-1])
            a[..., idx, idx] = 0.0  # self-regulations left out of the summary
            nz = a[a > 0]
            print(f"[{tag}] Importance of the regulations (self-regulations aside): {nz.size} edges, median "
                  f"{np.median(nz) if nz.size else 0:.3f}, max {nz.max() if nz.size else 0:.3f}")
        return imp

    def _edge_identifiability(self, rows, y_samples, targets, y_prot, ks, basal, inter, samples_id, y_real, basal_ref,
                              inter_ref, pairs=None):
        """Local identifiability of the regulations of the network (basal, inter) on the states rows (Guan et al. 2026,
        APPEX, Theorem 6; identifiability_gene): Fisher information of the network fit of each target in the effective
        interactions of its candidate regulators, the basals profiled out, with the ridge of the fit. dict(z, se
        (C, G, G) [condition, regulator, target]: |theta| / standard error, corr (C, G, G, G) [condition, target,
        regulator, regulator]: correlations of the estimates (near -1: substitutes), lam_min (C, G): smallest eigenvalue
        of the normalised Fisher of each target, flat (C, G, G): its eigenvector), C the network conditions (1
        without); None with the mixed model. pairs: as in _bic_prune_network (ot_fit_pairs)."""
        if self._mixed_prior() is not None:
            return None
        sels, row_weights, row_groups = [np.asarray(rows)], None, None
        if pairs is not None:  # with the extra pairs of the plan (ot_fit_pairs)
            sels, R = pairs(sels)
            y_samples, targets, y_prot, y_real = R['samples'], R['targets'], R['prot'], R['real']
            row_weights, row_groups = R['weights'], R['groups']
        present = np.asarray(inter, dtype=float) != 0
        present = present.any(axis=0) if present.ndim == 3 else present
        ref = np.where(present & (self.ref_network == 0), 1.0, self.ref_network)
        return inference_network_multi(
            sels, y_samples, targets, y_prot, None, ks, n_stimuli=self.n_stimuli, samples_id=samples_id,
            ref_network=ref, basal_init=basal, inter_init=inter, basal_ref=basal_ref, inter_ref=inter_ref,
            weight_flow_matching=0.0, final=0, constrain_basal_uniform=self.constrain_basal_uniform,
            seuil_min_network_intensity=self.seuil_min_network_intensity,
            sample_conditions=self.sample_conditions, condition_pen=self.network_condition_pen,
            gene_mask=self.gene_mask, sigma_spec_grn=self._spec_grn(), identifiability=True,
            row_weights=row_weights, row_groups=row_groups,
            **self._penalty_kw(ks, y_real, targets, y_samples))[0][5]

    def _simulation_importance(self, ks, samples_id, verb=True):
        """Signed importance of the regulations of the simulation network (_network_importance): the network of the
        intervals inter_t, basal_t (scale of theta included) averaged over them, on the trajectories of the free-running
        fit at each observed time (self._sde_states: simulated proteins, targets = the observed kon transported on them
        by the plan of the fit, initial states against their own cells), drawn by their branching weights. Laid out as
        inter; None without these trajectories."""
        states = getattr(self, '_sde_states', None)
        if not states or self.inter_t is None:
            return None
        rng = np.random.default_rng(task_seed(self.seed, 11))
        Y, K, S, Gt = [], [], [], []
        for e in states:
            n = len(e['P'])
            w = np.asarray(e['w'], dtype=float)
            idx = rng.choice(n, n, p=w / w.sum()) if w.sum() > 0 else np.arange(n)
            Y.append(e['P'][idx]), K.append(e['kon'][idx]), S.append(np.full(n, int(e['sample'])))
            Gt.append(np.asarray(e['gate'])[idx] if e.get('gate') is not None else np.ones_like(e['kon'][idx]))
        Y, K, S, Gt = np.concatenate(Y), np.concatenate(K), np.concatenate(S), np.concatenate(Gt)
        basal_eff, inter_eff = np.mean(self.basal_t, axis=0), np.mean(self.inter_t, axis=0)
        return self._network_importance(np.arange(len(Y)), S, K, Y, ks, basal_eff, inter_eff, samples_id,
                                        np.full(len(Y), -1), None, None, verb=verb, tag='refine_network_degradations',
                                        row_gates=Gt if self.cell_gates is not None else None)

    def _penalty_kw(self, ks, y_real=None, y_kon=None, y_samples=None):
        """Penalties and data term of the network fits (inference_network_multi; ks: mixtures of the fit, for the
        central modes of the ordinal cost; y_real, y_kon, y_samples: real cell, target kon and sample index of each
        state): fit_network_cost (ordinal cost with soft targets: the expected warped targets, _warped_targets)."""
        cost = self.fit_network_cost
        ordinal_u = None
        if cost == 'ordinal' and y_kon is not None and y_samples is not None:
            ordinal_u = self._warped_targets(y_kon, y_real, y_samples, ks)
        mb = getattr(self, '_max_bound_now', None)  # schedule of the loops (_refine_max_bound), else the floor
        return dict(max_bound=float(self.refine_max_bound if mb is None else mb), regulator_cap=self._regulator_cap(),
                    qut_level=self.qut_level, qut_n_perm=self.qut_n_perm, network_ridge=self.network_ridge,
                    network_relaxed=self.network_relaxed, herbach_threshold_sd=self.herbach_threshold_sd,
                    network_cost=cost, ordinal_u=ordinal_u,
                    row_gates=self._gates_of(y_real),
                    ordinal_mid=self._central_modes(ks, self._n_central(ks)) if cost == 'ordinal' else None)

    def _warped_targets(self, y_kon, y_real, rows_samples, ks, lam=None):
        """Expected warped targets (u1, u2) (N, G_tot) of the ordinal cost of the states (one_hot_probas = False):
        E_q[T_k(tau_l)] over the levels of the real cell of each state under its posteriors updated by the network,
        mixed with the warps of its EMD basin as the network targets (lam, default _target_mix; the ordinal cost is
        linear in its warped targets: the M-step of the EM, where T_k(E_q[tau]) would take a cell split between the
        extreme modes for the central one); states without real cell at the warps of their y_kon. rows_samples: sample
        index of each state. None without posteriors (hard targets: the warps of the targets). Genes with regions
        (multiome): targets of sigma, E_q[g T_k(u)] / E_q[g] (u = tau / g, g the gate of each level, _level_gates; the
        basin at its gate), the expectation of the gate-weighted cost per unit of the gate of the row."""
        out = self._posterior_levels(y_kon, y_real, rows_samples, ks)
        if out is None:
            return None
        P, lev = out
        ks = np.asarray(ks, dtype=float)
        rs = np.asarray(rows_samples, dtype=int)
        kb = sigmoid_amplitudes(ks)
        kb = kb[rs] if ks.ndim == 3 else kb[None]
        tau_l = sigmoid_target(lev, kb[..., :1], kb[..., 1:])  # (N, G, L)
        N, G, L = tau_l.shape
        gl = self._level_gates_rows(y_real, L)  # multiome: gates of the levels, targets of sigma
        if gl is not None:
            tau_l, P = gated_targets(tau_l, gl), P * gl
        mid = self._central_modes(ks, self._n_central(ks))
        mid = mid[np.minimum(rs, len(mid) - 1)]  # (N, G)
        w1, w2 = ordinal_targets(np.ascontiguousarray(tau_l, dtype=float).ravel(),
                                 np.ascontiguousarray(np.repeat(mid, L, axis=1), dtype=float).ravel())
        u1, u2, den = (P * w1.reshape(N, G, L)).sum(axis=2), (P * w2.reshape(N, G, L)).sum(axis=2), P.sum(axis=2)
        lam = self._target_mix if lam is None else lam
        if lam > 0:  # EMD basins of the real cells, as _soft_target_modes
            r = np.flatnonzero(np.asarray(y_real) >= 0)
            tb = sigmoid_target(self._hard_targets()[np.asarray(y_real)[r]],
                                kb[r if len(kb) > 1 else [0], :, 0],
                                kb[r if len(kb) > 1 else [0], :, 1])
            gb = np.ones_like(tb) if gl is None else self.cell_gates[np.asarray(y_real)[r]]
            b1, b2 = ordinal_targets(np.ascontiguousarray(gated_targets(tb, gb) if gl is not None else tb,
                                                          dtype=float).ravel(),
                                     np.ascontiguousarray(mid[r], dtype=float).ravel())
            u1[r] = lam * gb * b1.reshape(len(r), G) + (1 - lam) * u1[r]
            u2[r] = lam * gb * b2.reshape(len(r), G) + (1 - lam) * u2[r]
            den[r] = lam * gb + (1 - lam) * den[r]
        if gl is not None:  # per unit of gate (the gate of the row weighs the cost)
            u1, u2 = (np.where(den > GATE_MIN, a / np.maximum(den, GATE_MIN), 0.0) for a in (u1, u2))
        return u1, u2

    def _ot_net_targets(self, cell_idx, s_idx, ks, kb_s):
        """Targets (tau_end, tau_end2) of the network term of the OT (my_otdistance) for the real cells cell_idx of
        sample s_idx (bounds kb_s): the sigmoid targets of the network targets (soft with one_hot_probas = False) and no
        second array, or with the ordinal cost on soft targets (_ordinal_soft) the expected warped targets (u1, u2);
        multiome: targets of sigma (gated_targets at the gates of the cells, gate_end of the OT)."""
        ns = self.n_stimuli
        if self._ordinal_soft():
            u1, u2 = self._warped_targets(self.modes[cell_idx], cell_idx, np.full(len(cell_idx), s_idx), ks)
            return np.ascontiguousarray(u1[:, ns:]), np.ascontiguousarray(u2[:, ns:])
        kon = self._hard_targets()[cell_idx] if self.modes_soft is None else self._soft_target_modes(cell_idx)
        tau = sigmoid_target(kon[:, ns:], kb_s[ns:, 0], kb_s[ns:, 1])
        if self.cell_gates is not None:
            tau = gated_targets(tau, self._gates_of(cell_idx)[:, ns:])
        return np.ascontiguousarray(tau), np.zeros((0, 0))

    def _fm_ot_kwargs(self, n_iter, context, kon_src, kb_s, src_real):
        """Flow-matching arguments of my_otdistance (flow_matching_in_ot): weight of the network fits (ramped to
        weight_flow_matching at min_n_loops; full outside the training loop), nodes and their position, sigmoid targets
        of the sources (their kon) and, multiome, their gates; {} without it."""
        if not self.flow_matching_in_ot or self.weight_flow_matching <= 0:
            return {}
        w = self.weight_flow_matching * (1.0 if context is not None
                                         else min(1.0, (n_iter - 1) / max(self.min_n_loops, 1)))
        if w <= 0:
            return {}
        ns = self.n_stimuli
        tau = sigmoid_target(np.asarray(kon_src, dtype=float), kb_s[ns:, 0], kb_s[ns:, 1])
        out = dict(fm_weight=float(w), fm_nodes=int(self.flow_matching_nodes), fm_centred=self._fm_centred())
        if self.cell_gates is not None:  # multiome: targets of sigma of the sources, their gates as weights
            gate = self._gates_of(src_real)[:, ns:]
            out['gate_fm_init'] = np.ascontiguousarray(gate, dtype=np.float64)
            tau = gated_targets(tau, gate)
        out['tau_init'] = np.ascontiguousarray(tau, dtype=np.float64)
        return out

    def _ordinal_soft(self):
        """True when the network cost of the OT and of the stopping errors is the ordinal cost on soft targets (expected
        warped targets, _warped_targets)."""
        return self._ot_metric() == 'ordinal' and not self.one_hot_probas and \
            self.posteriors_soft is not None

    def _state_error(self, y_prot, kon_beta, ks, inter, basal, samples_id, samples_data, real):
        """Stopping error of the states with the network term of the OT (gene weights _error_gene_weights): ordinal cost
        on soft targets (_ordinal_soft), against the expected warped targets (_warped_targets; multiome: of sigma,
        times the gates). Weighted mean over the genes, mean over the states."""
        ns = self.n_stimuli
        sd = self.samples_data if samples_data is None else samples_data
        sid = np.sort(np.unique(sd)) if samples_id is None else np.asarray(samples_id)
        sig = self._sigma_bar(y_prot, ks, inter, basal, sid, sd)[:, ns:]
        pos = np.searchsorted(sid, sd)
        gw = self._error_gene_weights(ks, sid)[pos][:, ns:]
        mids = self._central_modes(ks, len(sid))[pos][:, ns:]
        u1, u2 = self._warped_targets(kon_beta, real, pos, ks)
        err = ordinal_cost_w(np.ascontiguousarray(sig).ravel(), np.ascontiguousarray(u1[:, ns:]).ravel(),
                             np.ascontiguousarray(u2[:, ns:]).ravel(),
                             np.ascontiguousarray(mids).ravel()).reshape(sig.shape)
        gates = self._gates_of(real)
        if gates is not None:  # multiome: targets of sigma, the gate weighs the cost
            err = err * gates[:, ns:]
        return float(np.mean(np.sum(gw * err, axis=1) / np.maximum(gw.sum(axis=1), EPS)))

    def _ot_metric(self):
        """Network cost of the OT, its gene weights and the stopping errors (fit_ot_cost)."""
        return self.fit_ot_cost

    def _kappa_ml(self, ll, C, n_grid=60):
        """Precision kappa of the prior exp(-kappa C) on the levels maximising the mean log-likelihood of the counts of
        the cells, mean_i log sum_l exp(ll_il) p(l | sigma_i; kappa) (ll (n, L) log-likelihoods at the levels, -inf
        beyond those of the gene; C (n, L) the network cost of each level at the sigma of the cell), on a grid in log
        kappa within [1, grid_network_precision_max]."""
        ok = np.isfinite(ll)
        grid = np.exp(np.linspace(0.0, np.log(max(self.grid_network_precision_max, 1.0 + EPS)), n_grid))
        best, k_best = -np.inf, 1.0
        for k in grid:
            lp = np.where(ok, -k * C, -np.inf)
            lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
            v = float(np.mean(np.logaddexp.reduce(np.where(ok, ll + lp, -np.inf), axis=1)))
            if v > best:
                best, k_best = v, float(k)
        return k_best

    def _prior_code(self):
        """Code (COST_CODES) of the network prior on the levels in the basin updates: that of fit_network_cost
        (coherent EM)."""
        return cost_code(self.fit_network_cost)

    def _spec_chrom(self):
        """Families of the chromatin opening function: sigma_spec_chrom with model_learning_chrom, else None
        (logistic)."""
        return self.sigma_spec_chrom if self.model_learning_chrom else None

    def _central_modes(self, ks, n):
        """Position tau (n, G_tot) of the central main mode of each gene in the samples 0..n-1 (mixtures ks, levels the
        modes and the transit_nodes transitions between them; with several central modes, the one nearest to 1/2), -1
        without central mode: the cut of the ordinal cost. Genes with regions (multiome): the central mode mu of sigma
        of their joint states (the costs compare sigma with its targets), -1 without; the gates are not modes."""
        return np.stack([self._central_modes_of(ks_of(ks, k), k) for k in range(n)]) if n else \
            np.zeros((0, np.shape(ks)[-2]))

    def _central_modes_of(self, ks_s, s_idx):
        """_central_modes (G_tot,) of sample s_idx, of mixtures ks_s (G_tot, n_modes)."""
        tr = None if self.transit_nodes is None else np.asarray(self.transit_nodes)
        ks_s = np.asarray(ks_s, dtype=float)
        L = self._n_levels(ks_s)
        n_tr = np.zeros(len(L), int) if tr is None else (tr[min(s_idx, len(tr) - 1)] if tr.ndim == 2 else tr)
        out = np.full(len(L), -1.0)
        for g in range(len(L)):
            step = int(n_tr[g]) + 1
            n_main = (L[g] + step - 1) // step
            if (L[g] + step - 1) % step == 0 and n_main >= 3:  # central main modes: every step-th level inside
                tau = sigmoid_target(ks_s[g, step:(n_main - 1) * step:step], ks_s[g, 0], ks_s[g].max())
                out[g] = float(tau[np.argmin(np.abs(tau - 0.5))])
        for g, J in (self.joint_states or {}).items():  # multiome: central mode of sigma, not of the gated levels
            out[g] = -1.0 if J.get('mid') is None else float(J['mid'])
        return out

    def _n_central(self, ks):
        """Number of samples of the central modes of ks (_central_modes)."""
        tr = None if self.transit_nodes is None else np.asarray(self.transit_nodes)
        return max(ks.shape[0] if np.ndim(ks) == 3 else 1, len(tr) if tr is not None and tr.ndim == 2 else 1)

    def _schedule_u(self, n_iter, context=None, start=None):
        """Position u in [0, 1] of the gene weights of the network terms (ot_gene_weight_schedule): (n_iter - start) /
        min_n_loops clipped to [0, 1], start = _gw_start (set by the loop) by default; 1 for the test set (context)."""
        if context is not None:
            return 1.0
        start = self._gw_start if start is None else start
        return min(max(n_iter - start, 0) / max(self.min_n_loops, 1), 1.0)

    def _ot_gene_weights(self, ks_s, s_idx, n_iter, vect_samples_id, samples_id, context):
        """Gene weights (G - ns,) of the network term of the OT of sample s_idx, at u (_schedule_u), on the genes of two
        distinct modes, with the sum of w_c = cost_gene_weights of fit_ot_cost (1 - k_low / k_high, squared for the
        euclidean cost): a single geometric ramp from w_c (u = 0) to equal weights (u = 1), or with
        ot_gene_weight_schedule to 1 / null deviance in fit_ot_cost (u = 1; _null_deviance of the positions of the
        basins of the real cells of the sample: each gene weighs as the fraction of its deviance explained, a
        population missed costing the same whatever its share; 1 / (2 Var(tau)) for the euclidean cost)."""
        self._weights_cells = (np.asarray(vect_samples_id), np.asarray(samples_id))  # for the stopping errors
        return self._gene_weights_at(ks_s, s_idx, self._schedule_u(n_iter, context), vect_samples_id, samples_id)

    def _gene_weights_at(self, ks_s, s_idx, u, vect_samples_id, samples_id):
        """Gene weights (G - ns,) of the OT of sample s_idx at u (_ot_gene_weights); vect_samples_id: sample of each
        row of self.modes (real cells), None: towards equal weights (no null deviance)."""
        ns = self.n_stimuli
        w_k = cost_gene_weights(ks_s, cost_code(self._ot_metric()))[ns:]
        u = min(max(float(u), 0.0), 1.0)
        on = w_k > 0
        w_end = np.ones_like(w_k)  # end of the ramp: equal weights, or 1 / null deviance
        if self.ot_gene_weight_schedule and vect_samples_id is not None and u > 0:
            kb = sigmoid_amplitudes(ks_s)
            cells = np.asarray(vect_samples_id) == samples_id[s_idx]
            tau = sigmoid_target(np.asarray(self._hard_targets(), dtype=float)[cells][:, ns:], kb[ns:, 0],
                                 kb[ns:, 1])
            mid = self._central_modes_of(ks_s, s_idx)[ns:]
            gw = None if self.cell_gates is None else self.cell_gates[cells][:, ns:]  # multiome: targets of sigma
            w_end = 1.0 / self._null_deviance(tau if gw is None else gated_targets(tau, gw),
                                              cost_code(self._ot_metric()), mid, gw)
        w = np.where(on, np.power(np.maximum(w_k, EPS), 1.0 - u) * np.power(w_end, u), 0.0)
        return w * w_k.sum() / max(w.sum(), EPS)

    def _null_deviance(self, tau, mode, mid, w=None):
        """null_deviance (G',) of the positions tau (n, G') of the basins in the network cost of code mode (central
        modes mid (G',); w (n, G'), multiome: the gates, tau the targets of sigma), cached per (positions, cost)."""
        key = (hash(np.ascontiguousarray(tau).tobytes()), int(mode), hash(np.ascontiguousarray(mid).tobytes()),
               None if w is None else hash(np.ascontiguousarray(w).tobytes()))
        cache = self.__dict__.setdefault('_null_dev_cache', {})
        if key in cache:
            return cache[key]
        out = null_deviance(tau, mode, mid, w)
        if len(cache) > 64:
            cache.clear()
        cache[key] = out
        return out

    def _error_gene_weights(self, ks, sid):
        """Gene weights (len(sid), G_tot) of the stopping errors, row k for the sample of index k: those of the OT
        (_gene_weights_at) at the position _err_u of the loop (the end of the schedule by default), on the real cells
        of the last OT (_weights_cells); 0 on the stimuli."""
        ns, u = self.n_stimuli, getattr(self, '_err_u', 1.0)
        cells, ids = getattr(self, '_weights_cells', (None, None))
        out = np.zeros((len(sid), np.shape(ks)[-2]))
        for k in range(len(sid)):
            ok = cells is not None and k < len(ids) and len(cells) == len(self.modes)
            out[k, ns:] = self._gene_weights_at(ks_of(ks, k), k, u, cells if ok else None, ids)
        return out

    @staticmethod
    def _mode_network_cost(kon_pred, obj, code=0, mid=-1.0, u=None, gate=None):
        """Network term of the basin costs, -log p(mode | network) up to kappa (cells x modes): the network cost of
        code (_prior_code: KL(tau_m || sigma), 2 (tau_m - sigma)^2 or the ordinal cost with the central mode mid)
        between sigma and tau_m, the sigmoid targets of the predicted kon and of the modes obj; and the gene weight of the EMD basins (cells x 1), w = 1 - k_low / k_high for both costs (a
        stability weight, not a unit: the scale is kappa), so that weakly separated genes keep a weak network term in
        the forcing; at u (_schedule_u), w^(1 - u) up to equal weights from u = 1 on (no null-deviance stage: the
        basins are one EMD per gene, whose network term is scaled by the precision kappa). Multiome, gate (n,) or
        (n, L): gate x the cost against the targets of sigma tau_m / gate (cost_any). Returns (cost, w)."""
        k_lo, k_hi = obj[:, :1], obj.max(axis=1, keepdims=True)
        sig = sigmoid_target(np.asarray(kon_pred, dtype=float)[:, None], k_lo, k_hi)
        tau = sigmoid_target(obj, k_lo, k_hi)
        sig_b = np.ascontiguousarray(np.broadcast_to(sig, tau.shape), dtype=float).ravel()
        if gate is not None:  # multiome: gate (n,) of the cells or (n, L) of the levels, gate x C(sigma, tau / gate)
            gate = np.asarray(gate, dtype=float)
            gate = np.ascontiguousarray(np.broadcast_to(gate[:, None] if gate.ndim == 1 else gate, tau.shape)).ravel()
        kl = cost_any(sig_b, np.ascontiguousarray(tau, dtype=float).ravel(), code, mid, gate=gate).reshape(tau.shape)
        w = np.clip(1.0 - k_lo / np.maximum(k_hi, EPS), 0.0, 1.0)
        if u is not None:
            w = np.where(w > 0, np.power(np.maximum(w, EPS), max(1.0 - u, 0.0)), 0.0)
        return kl, w

    @staticmethod
    def _transit_ends(grp):
        """Lower and upper main levels (L,) of each level of the groups grp (transit_groups: a main level is its own)
        and the transition levels (L,) bool."""
        grp = np.asarray(grp)
        first = {int(k): int(np.flatnonzero(grp == k)[0]) for k in np.unique(grp)}
        tr = grp % 2 == 1
        lo = np.array([first[int(k) - 1] if t else i for i, (k, t) in enumerate(zip(grp, tr))], dtype=int)
        hi = np.array([first[int(k) + 1] if t else i for i, (k, t) in enumerate(zip(grp, tr))], dtype=int)
        return lo, hi, tr

    @staticmethod
    def _two_target_terms(lam, C_a, C_b, pi, mix):
        """Network term (..., L) of levels whose target is one of two (costs C_a, C_b (..., L) of the network sigma
        against them, pi the prior weight of the second, mix (..., L) bool): -log((1 - pi) exp(-lam C_a) + pi
        exp(-lam C_b)) on mix, lam C_a elsewhere; and the posterior weight of the second target (..., L), 0 off mix."""
        lam = np.asarray(lam, dtype=float)
        a = np.log(np.clip(1.0 - pi, EPS, 1.0)) - lam * C_a
        b = np.log(np.clip(pi, EPS, 1.0)) - lam * C_b
        m = np.logaddexp(a, b)
        return np.where(mix, -m, lam * C_a), np.where(mix, np.exp(b - m), 0.0)

    @staticmethod
    def _target_cost(kon_pred, obj, tau, code=0, mid=-1.0, gate=None):
        """Network cost (n, L) between the sigma of the predicted kon (n,) (its position between the extreme levels of
        obj (n, L)) and the targets tau (n, L); multiome, gates (n,) of the cells or (n, L) of the levels: gate x the
        cost against the targets of sigma tau / gate (cost_any)."""
        k_lo, k_hi = obj[:, :1], obj.max(axis=1, keepdims=True)
        sig = sigmoid_target(np.asarray(kon_pred, dtype=float)[:, None], k_lo, k_hi)
        sig_b = np.ascontiguousarray(np.broadcast_to(sig, np.shape(tau)), dtype=float).ravel()
        if gate is not None:
            gate = np.asarray(gate, dtype=float)
            gate = np.ascontiguousarray(np.broadcast_to(gate[:, None] if gate.ndim == 1 else gate,
                                                        np.shape(tau))).ravel()
        return cost_any(sig_b, np.ascontiguousarray(tau, dtype=float).ravel(), code, mid,
                        gate=gate).reshape(np.shape(tau))

    def _level_target_pairs(self, g, obj, grp, cells):
        """
        Targets of the transition levels of gene g with transit_destination_targets, for the real cells cells (n,),
        its levels obj (n, L) (groups grp, _transit_level_groups): (tau_a, tau_b, pi, mix) (n, L), the target being the
        position tau_a, or on the transition levels mix one of the positions of their two modes tau_a, tau_b with the
        prior weight pi of the upper one (_rise_prior), updated by the network term (_two_target_terms). None when
        every level keeps its position.
        """
        n, L = obj.shape
        if L < 2 or grp is None or not self.transit_destination_targets:
            return None
        lo_g, hi_g, tr_g = self._transit_ends(grp)
        if not tr_g.any():
            return None
        pos = sigmoid_target(obj, obj[:, :1], obj.max(axis=1, keepdims=True))
        tau_a, tau_b, pi, mix = pos.copy(), pos.copy(), np.zeros((n, L)), np.zeros((n, L), bool)
        tau_a[:, tr_g], tau_b[:, tr_g] = pos[:, lo_g[tr_g]], pos[:, hi_g[tr_g]]
        o = obj[0]
        share = ((o - o[lo_g]) / np.maximum(o[hi_g] - o[lo_g], EPS))[tr_g]  # position between the two modes
        pi[:, tr_g] = self._rise_prior(np.broadcast_to(share, (n, int(tr_g.sum()))), cells, g)
        mix[:, tr_g] = True
        return tau_a, tau_b, pi, mix

    def _target_pairs_rows(self, cells, row_samples, ks, tau):
        """_level_target_pairs (n, G_tot, L) of the real cells cells (n,) of samples row_samples (n,), the positions tau
        (n, G_tot, L) for the genes without; None when no gene has any."""
        if not self.transit_destination_targets:
            return None
        ks = np.asarray(ks, dtype=float)
        L = tau.shape[2]
        out = [np.array(tau, dtype=float), np.array(tau, dtype=float), np.zeros(tau.shape), np.zeros(tau.shape, bool)]
        for s_idx in np.unique(row_samples):
            rows = np.flatnonzero(row_samples == s_idx)
            k_s = ks_of(ks, int(s_idx))
            n_lev = self._n_levels(k_s)
            for g in range(self.n_stimuli, k_s.shape[0]):
                l_s = min(int(n_lev[g]), L)
                obj = np.broadcast_to(k_s[g, :l_s], (len(rows), l_s))
                tp = self._level_target_pairs(g, obj, self._transit_level_groups(g, int(s_idx), l_s), cells[rows])
                if tp is not None:
                    for k in range(4):
                        out[k][rows, g, :l_s] = tp[k]
        return tuple(out)

    @staticmethod
    def _trajectory_moves(y_kon, y_real, pairs, N_tot, n_cells):
        """Moves up and down (n_cells, G_tot) of the trajectories of each real cell: each interval (a, b) of a
        trajectory, compared by the levels (forcing modes y_kon) of its states, counts for the real cell of its start
        (towards the next state) and for that of its end (from the previous state)."""
        up, down = np.zeros((n_cells, y_kon.shape[1])), np.zeros((n_cells, y_kon.shape[1]))
        for a, b, slots in pairs:
            i0, i1 = N_tot * a + slots, N_tot * b + slots
            d = np.asarray(y_kon[i1], dtype=float) - np.asarray(y_kon[i0], dtype=float)
            for idx in (i0, i1):
                r = np.asarray(y_real)[idx]
                ok = r >= 0
                np.add.at(up, r[ok], (d[ok] > 1e-9).astype(float))
                np.add.at(down, r[ok], (d[ok] < -1e-9).astype(float))
        return up, down

    def _rise_prior(self, pos, cells, g=None):
        """Prior share of rises pi of the transition levels at positions pos ((n, L) for gene g, or (n, G_tot, L) for
        all genes) for the real cells cells (n,): (r up + pos) / (r (up + down) + 1), the moves of their trajectories
        (_traj_moves, weight r of the ramp) with one pseudo-move at the position; the position without moves."""
        mv = getattr(self, '_traj_moves', None)
        if mv is None or mv[2] <= 0:
            return pos
        up, down, r = mv
        up, down = (np.asarray(a)[cells][:, None] if g is not None else np.asarray(a)[cells][..., None]
                    for a in ((up[:, g], down[:, g]) if g is not None else (up, down)))
        return (r * up + pos) / (r * (up + down) + 1.0)

    def set_joint_states(self, joint, n_cells, G_tot):
        """Joint states (u, c) of the genes with regions {g: joint_state} (None or {}: none) and the gates of the
        cells: cell_gates that of the chromatin state of their joint basins, cell_gates_soft the expected one under the
        joint posteriors of the mixture; gates of the levels of the RNA grid seen alone (_joint_level_gates) under the
        joint posteriors of the mixture (_level_gates_mix, fixed) and under the posteriors of the network targets
        (_level_gates, updated by the basin updates)."""
        self.joint_states = joint or None
        self.cell_gates = self.cell_gates_soft = None
        self._level_gates, self._level_gates_mix = {}, {}
        if not joint:
            return
        self.cell_gates, self.cell_gates_soft = np.ones((n_cells, G_tot)), np.ones((n_cells, G_tot))
        for g, J in joint.items():
            post = np.asarray(J['post'], dtype=float)
            if len(post) != n_cells:
                raise ValueError('chromatin_mixture.npz does not match the cells of the data: rerun infer_mixture')
            self.cell_gates[:, g] = J['gate'][np.asarray(J['basin_c'], dtype=int)]
            self.cell_gates_soft[:, g] = np.einsum('nlm,m->n', post, J['gate']) / \
                np.maximum(post.sum(axis=(1, 2)), EPS)
            self._level_gates_mix[g] = self._joint_level_gates(J, post.reshape(n_cells, -1))
            self._level_gates[g] = self._level_gates_mix[g].copy()

    @staticmethod
    def _joint_level_gates(J, W):
        """Gates (n, L_v) of the levels of the RNA grid seen alone of a gene with regions: mean gate of its joint
        states (u, c) at each level under the weights W (n, L M) (state l M + m), 1 at a level without weight."""
        view = np.asarray(J['view'], dtype=int).ravel()
        to_view = np.eye(int(view.max()) + 1)[view]
        W = np.asarray(W, dtype=float)
        gflat = np.tile(np.asarray(J['gate'], dtype=float), W.shape[1] // len(J['gate']))
        den = W @ to_view
        return np.where(den > EPS, ((W * gflat) @ to_view) / np.maximum(den, EPS), 1.0)

    def _level_gates_rows(self, y_real, L, mixture=False):
        """Gates (n, G_tot, L) of the levels of the real cell of each row (-1: none, gate 1), 1 for the genes without
        regions: under the posteriors of the network targets (_level_gates), or of the mixture alone (mixture); None
        without joint states."""
        lg = getattr(self, '_level_gates_mix' if mixture else '_level_gates', None)
        if not self.joint_states or not lg:
            return None
        y_real = np.asarray(y_real, dtype=int)
        out = np.ones((len(y_real), self.cell_gates.shape[1], L))
        r = y_real >= 0
        for g, A in lg.items():
            k = min(L, A.shape[1])
            out[r, g, :k] = A[y_real[r], :k]
        return out

    def _gates_now(self):
        """Gates (N_cells, G_tot) of the network targets (None without regions): those of the joint basins, or
        (one_hot_probas = False) _target_mix x them + (1 - _target_mix) x the expected ones, as _soft_target_modes."""
        if self.cell_gates is None:
            return None
        if self.one_hot_probas or self.modes_soft is None or self.cell_gates_soft is None:
            return self.cell_gates
        lam = self._target_mix
        return self.cell_gates_soft if lam <= 0 else lam * self.cell_gates + (1 - lam) * self.cell_gates_soft

    def _gates_of(self, real):
        """Gates (n, G_tot) of the rows whose real cells are real (n,) (-1: none, gate 1): multiome, None otherwise."""
        gates = self._gates_now()
        if gates is None or real is None:
            return None
        real = np.asarray(real, dtype=int)
        if len(real) and real.max() >= len(gates):
            raise ValueError('the gates of the cells do not match the data: rerun infer_mixture')
        out = np.ones((len(real), gates.shape[1]))
        r = real >= 0
        out[r] = gates[real[r]]
        return out

    @staticmethod
    def _joint_groups(J):
        """Mass groups (L M,) of the joint states (u, c), state l M + m: (group of u, chromatin state); None without
        transitions (every state its own group)."""
        if not J['transit'].any():
            return None
        M = len(J['gate'])
        return (J['groups_u'][:, None] * M + np.arange(M)[None, :]).ravel()

    @staticmethod
    def _joint_masses(J, t):
        """Masses (L M,) of the joint states at time t: pi_t(u) pi_t(c)."""
        return np.outer(np.asarray(J['wu'][t], dtype=float), np.asarray(J['wc'][t], dtype=float)).ravel()

    def _joint_basins(self, J, vect_t):
        """Initial joint basins of the cells: EMD of the joint posteriors (_emd_basins) under the masses pi_t(u)
        pi_t(c) (mass groups _joint_groups). Returns the level of the RNA grid seen alone (N,), the chromatin state (N,)
        and the state of u (N,) of each cell."""
        post = np.asarray(J['post'], dtype=float)
        N, L, M = post.shape
        masses = {t: self._joint_masses(J, t) for t in J['wu']}
        idx = self._emd_basins(post.reshape(N, L * M), np.asarray(vect_t), masses, level_groups=self._joint_groups(J))
        return J['view'].ravel()[idx], idx % M, idx // M

    def _shared_basins(self, states, post_c, shared, vect_t, verb=True):
        """Joint basins of the genes sharing a region (multiome), consistent on it: the state of each shared region of
        shared per cell by EMD of its combined posterior (post_c (N, R, K)) under its mean posterior per time, then the
        joint basins of each of its genes ({g: joint states with post, combos, regions}) by EMD of its joint posteriors
        restricted to the states with the shared regions at these states, under their mean per time (basin_c, basin_u
        of states updated). Returns the genes updated."""
        if not shared:
            return []
        t = np.asarray(vect_t)
        post_c = np.asarray(post_c, dtype=float)
        state = {}
        for r in shared:
            P = np.maximum(post_c[:, r, :2], 1e-300)
            masses = {x: P[t == x].mean(axis=0) for x in np.unique(t)}
            state[r] = np.asarray(self._emd_basins(P, t, masses), dtype=int)
        done = []
        for g, ch in states.items():
            regs = np.asarray(ch['regions'], dtype=int)
            slots = [(j, int(r)) for j, r in enumerate(regs) if int(r) in state]
            if not slots:
                continue
            ok = np.ones((len(t), len(ch['combos'])), bool)  # chromatin states consistent with the shared regions
            for j, r in slots:
                ok &= np.asarray(ch['combos'])[None, :, j] == state[r][:, None]
            P = np.asarray(ch['post'], dtype=float) * ok[:, None, :]
            P /= np.maximum(P.sum(axis=(1, 2), keepdims=True), 1e-300)
            n, L, M = P.shape
            flat = P.reshape(n, L * M)  # masses of the consistent states: their mean posterior per time
            idx = np.asarray(self._emd_basins(flat, t, {x: flat[t == x].mean(axis=0) for x in np.unique(t)},
                                              level_groups=self._joint_groups(ch)), dtype=int)
            ch['basin_c'], ch['basin_u'] = idx % M, idx // M
            done.append(g)
        if verb:
            print(f"[multiome] {len(shared)} region(s) shared by several genes: one posterior from all their genes, "
                  "joint basins of the genes consistent on them")
        return done

    def _joint_target_pairs(self, g, J, pos, cells):
        """Destination targets (tau_a, tau_b, pi, mix) (n, L M) of the joint states of gene g (positions pos (n, L M)
        of their RNA levels) for the real cells cells: a transition state (l, m) goes to one of the stable levels its
        chromatin allows (u g_m, u in {0, (mu,) 1}) around its position, prior of the rise _rise_prior at its position
        between them; above g_m, to 0 or g_m with prior 1/2 (the RNA decays with the chromatin whatever u); None without
        transitions or the option."""
        if not self.transit_destination_targets or not J['transit'].any():
            return None
        n, S = pos.shape
        M = len(J['gate'])
        us = np.array([0.0] + ([] if J.get('mid') is None else [J['mid']]) + [1.0])
        R = us[:, None] * np.tile(J['gate'], S // M)[None, :]  # reachable stable positions (K, S), increasing
        K = len(us)
        mix = np.broadcast_to(np.repeat(J['transit'], M)[None, :], (n, S))
        k_lo = np.sum(R[None, :, :] <= pos[:, None, :] + 1e-12, axis=1) - 1  # highest reachable level below
        above = k_lo < K - 1  # a reachable level above: the transition moves between k_lo and k_lo + 1
        Rn = np.broadcast_to(R[None], (n, K, S))
        lo = np.take_along_axis(Rn, np.clip(k_lo, 0, K - 1)[:, None, :], axis=1)[:, 0]
        hi = np.take_along_axis(Rn, np.clip(k_lo + 1, 0, K - 1)[:, None, :], axis=1)[:, 0]
        lo, hi = np.where(above, lo, 0.0), np.where(above, hi, R[-1][None, :])
        tau_a, tau_b = np.where(mix, lo, pos), np.where(mix, hi, pos)
        share = np.clip((pos - lo) / np.maximum(hi - lo, EPS), 0.0, 1.0)
        pi = np.where(mix & above, self._rise_prior(share, cells, g), np.where(mix, 0.5, 0.0))
        return tau_a, tau_b, pi, mix.copy()

    def _hard_targets(self):
        """Network targets (kon) of the basins of the real cells: their levels, or with transit_destination_targets
        the targets of the modes they are going to."""
        return self.modes if self.modes_target is None else self.modes_target

    def _set_mode_soft(self, cells, g, m_idx):
        """Forced mode m_idx (scalar, or one per cell) of gene g for the cells (KO/OV): soft mode and one-hot posteriors
        (one_hot_probas = False)."""
        if self.modes_soft is None or not np.any(cells):
            return
        rows = np.flatnonzero(cells)
        self.modes_soft[rows, g] = self.modes[rows, g]
        self.posteriors_soft[rows, g, :] = 0.0
        self.posteriors_soft[rows, g, np.broadcast_to(m_idx, np.shape(cells))[rows]] = 1.0

    @staticmethod
    def _n_levels(ks):
        """Number of levels of each gene, up to the highest one (the padding repeats it): (G,), or (S, G) with
        per-sample mixtures (each sample has its own levels)."""
        return 1 + np.argmax(np.asarray(ks), axis=-1)

    def _level_masses_cells(self, g, s_idx, t_cells, n_levels):
        """Masses (n, n_levels) of the levels of gene g at the time of each cell (sample s_idx), floored: the posteriors
        of the mixture divided by them are the likelihoods of the levels (up to a constant per cell)."""
        out = np.empty((len(t_cells), n_levels))
        for t in np.unique(t_cells):
            out[t_cells == t] = np.asarray(self._pi_at(g, t, s_idx), dtype=float)[:n_levels]
        return np.maximum(out, EPS)

    def _pi_at(self, g, t, s_idx=0):
        """Mode masses of gene g at time t: those of sample s_idx with per-sample mixtures (one row per sample)."""
        p = np.asarray(self.pi_init[g - self.n_stimuli][t], dtype=float)
        return p[min(int(s_idx), len(p) - 1)] if p.ndim == 2 else p

    def _force_kov_modes(self, kov_cell_mask, ks, ks_cells, lev_cells):
        """KO cells at the lowest mode, OV cells at the highest one of their sample (lev_cells: (N, G) levels)."""
        for g in range(self.n_stimuli, ks.shape[-2]):
            top = np.asarray(lev_cells[:, g], dtype=int) - 1
            ko_cells = kov_cell_mask[:, g] < 0
            ov_cells = kov_cell_mask[:, g] > 0
            if np.any(ko_cells):
                self.basins[ko_cells, g] = 0
                self.modes[ko_cells, g] = ks_cells[ko_cells, g, 0] if ks_cells is not None else ks[g, 0]
            if np.any(ov_cells):
                self.basins[ov_cells, g] = top[ov_cells]
                self.modes[ov_cells, g] = (ks_cells[ov_cells, g, top[ov_cells]] if ks_cells is not None
                                           else ks[g, top[ov_cells]])
            self._set_mode_soft(ko_cells, g, 0)
            self._set_mode_soft(ov_cells, g, top)
            for cells in (ko_cells, ov_cells):  # destination targets: their forced mode
                for arr in (self.modes_target, self.modes_soft_target):
                    if arr is not None and np.any(cells):
                        arr[cells, g] = self.modes[cells, g]

    def _posterior_modes(self, P, ks, vect_samples_id, samples_id):
        """Expected mode (normalised kon) of each cell and gene under the posteriors P (N, G, M) (one_hot_probas =
        False: soft targets of the network fit)."""
        ks_c = ks[np.searchsorted(np.asarray(samples_id), vect_samples_id)] if np.ndim(ks) == 3 else np.asarray(ks)[None]
        M = min(P.shape[2], ks_c.shape[2])
        Pn = P[..., :M] / np.maximum(P[..., :M].sum(axis=2, keepdims=True), EPS)
        return (Pn * ks_c[..., :M]).sum(axis=2)

    def fit_mixture_samples(self, data, sample_key='dataset_id', kov_genes=None, stimulus_schedule=None,
                            time_key='time', verb=True, **kwargs):
        """
        Mixture fit with several samples (>= 2 in obs[sample_key]); with a single sample, identical to fit_mixture.

        Each sample (>= min_cells_integration cells) gets its own mixture fit (levels of the continuous model). The
        reference sample is ref_sample_integration (a dataset_id), else the first
        fitted sample; per gene, the first fitted sample where the gene is active when it is not active in the reference
        (select_genes_per_condition). With integrate_samples, the counts of every (sample, gene) pair are projected on
        the reference: each mode of the sample goes to the mode of the reference that best explains its cells
        (integration.projection_targets; groups of levels for more than two levels), and each cell, in the mode (level)
        of largest posterior in its sample, is quantile-matched from the NB of that mode to the NB of its target
        (integration.integrate_counts); every sample takes the parameters of the reference. Pairs left raw and classified with the parameters of the
        reference (_posteriors_and_masses): the perturbed ones (kov_genes: {dataset_id: set of genes}, so that the
        perturbation stays visible against the reference level), with integrate_samples the genes with a single mode in
        the reference (nothing to project on), and the cells of unfitted samples. Without
        integrate_samples, each sample keeps its own fit and raw counts. self.a is always (S, M+1, G), samples ordered
        as np.unique(obs[sample_key]) (= sample index of fit_network).

        Returns the integrated count matrix (N, n_genes), or None if counts were not changed.
        """
        set_depth_model(self.depth_model)
        from ..inference.integration import integrate_counts, projection_targets
        kwargs.pop('gene_names', None)  # names of the genes of each fitted subset (logs), from its var_names
        self.integration = None
        samples = data.obs[sample_key].values if sample_key in data.obs else None
        sample_ids = list(np.unique(samples)) if samples is not None else []
        if len(sample_ids) < 2:
            if len(sample_ids) == 1 and str(sample_ids[0]) in self._stim_overrides:
                # Single sample with its own schedule (stimulus_inference_schedule, sample_id rows)
                tt = np.sort(np.unique(np.asarray(data.obs[time_key], dtype=float)))
                sched = self._build_stimulus_schedule(tt, stimulus_schedule)
                stimulus_schedule = np.array([sched.at(t, sample_ids[0]) for t in tt])
            self.fit_mixture(data, gene_names=list(data.var_names), stimulus_schedule=stimulus_schedule,
                             time_key=time_key, verb=verb, **kwargs)
            return None
        integrate = bool(self.integrate_samples)

        ns = self.n_stimuli
        data_rna = self._parse_input(data, time_key)
        N, G_tot = data_rna.shape
        vect_t = data_rna[:, 0]
        times_all = np.sort(np.unique(vect_t))
        sched_full = self._build_stimulus_schedule(times_all, stimulus_schedule)
        gene_names = list(data.var_names)
        # Genes of each sample's condition (select_genes_per_condition); None: every gene in every sample
        gm = self.set_gene_mask(data, [str(x) for x in sample_ids], verb=verb)

        # --- 1. Independent fit per sample (on the genes of its condition) ---
        fits = []
        for s in sample_ids:
            m = samples == s
            if m.sum() < self.min_cells_integration:
                if verb:
                    print(f"[integration] sample {s}: {m.sum()} cells < {self.min_cells_integration}, not fitted alone")
                continue
            if verb:
                print(f"[integration] Fitting the mixture of sample {s} ({m.sum()} cells)")
            active = None if gm is None else gm[sample_ids.index(s)]
            sub = data[m] if active is None else data[m][:, active[ns:]]
            t_sub = np.sort(np.unique(vect_t[m]))
            self.fit_mixture(sub, gene_names=list(sub.var_names),
                             stimulus_schedule=np.array([sched_full.at(t, s) for t in t_sub]),
                             time_key=time_key, verb=verb, **kwargs)
            f = dict(id=s, mask=m, a=self.a.copy(), proba_init=self.proba_init.copy(), basins=self.basins.copy(),
                     pi_init=self.pi_init, active=active, transit_nodes=self.transit_nodes.copy())
            if active is not None:
                self._expand_inactive(f, active, t_sub)
            fits.append(f)
        if not fits:
            self.fit_mixture(data, gene_names=gene_names, stimulus_schedule=stimulus_schedule, time_key=time_key,
                             verb=verb, **kwargs)
            return None

        # Same number of modes for all samples (pad mode rows before the dispersion row)
        M = max(f['a'].shape[0] - 1 for f in fits)
        for f in fits:
            k = f['a'].shape[0] - 1
            if k < M:
                f['a'] = np.vstack([f['a'][:-1], np.full((M - k, G_tot), self.seuil / 10), f['a'][-1:]])
                f['proba_init'] = np.concatenate([f['proba_init'], np.zeros((f['mask'].sum(), G_tot, M - k))], axis=2)
            if f['active'] is not None:  # inactive genes: equal modes (no information on kon) after the padding
                f['a'][:, ~f['active']] = 1.0
        S = len(fits)
        a_samples = np.stack([f['a'] for f in fits])

        # --- 2. Reference sample of each gene, and the fate of each (sample, gene) pair ---
        ids = [str(f['id']) for f in fits]
        ref = 0
        if self.ref_sample_integration is not None:
            if str(self.ref_sample_integration) in ids:
                ref = ids.index(str(self.ref_sample_integration))
            elif verb:
                print(f"[integration] Warning: reference sample {self.ref_sample_integration} not among the fitted "
                      f"samples {ids}; using the first one ({ids[0]})")
        act_fit = np.stack([np.ones(G_tot, bool) if f['active'] is None else f['active'] for f in fits])
        ref_of = np.full(G_tot, -1)
        for g in range(ns, G_tot):
            cand = [ref] + [i for i in range(S) if i != ref]
            ref_of[g] = next((i for i in cand if act_fit[i, g]), -1)
        a = np.ones_like(a_samples[0])
        tr = np.zeros(G_tot, dtype=int)  # transitions of the reference
        for g in np.flatnonzero(ref_of >= 0):
            a[:, g] = a_samples[ref_of[g], :, g]
            tr[g] = fits[ref_of[g]]['transit_nodes'][g]
        one_mode = lambda a_s, g: a_s[:-1, g].max() <= a_s[:-1, g].min() * (1 + 1e-9)
        perturbed = np.zeros((S, G_tot), dtype=bool)  # KO/OV pairs of perturbation_inference: raw, reference modes
        proj = np.zeros((S, G_tot), dtype=bool)       # counts projected on the reference (integrate_samples)
        own = np.zeros((S, G_tot), dtype=bool)        # own fit and raw counts
        for i, f in enumerate(fits):
            for gene in (kov_genes or {}).get(str(f['id']), ()):
                if gene in gene_names:
                    perturbed[i, ns + gene_names.index(gene)] = True
            for g in range(ns, G_tot):
                if not act_fit[i, g] or perturbed[i, g]:
                    continue
                if not integrate or i == ref_of[g]:
                    own[i, g] = True
                elif not one_mode(a, g):
                    proj[i, g] = True

        # Genes active in no fitted sample: parameters of the pooled fit
        no_ref = np.flatnonzero(ref_of[ns:] < 0) + ns
        if len(no_ref):
            if verb:
                print(f"[integration] {len(no_ref)} genes active in no fitted sample: pooled mixture parameters")
            # One pooled fit per pattern of samples where the genes are active (all samples without per-condition genes)
            patterns = {}
            for g in no_ref:
                patterns.setdefault(tuple(np.ones(len(sample_ids), bool) if gm is None else gm[:, g]), []).append(g)
            for key, genes_p in patterns.items():
                cells = np.isin(samples, [sample_ids[k] for k in np.flatnonzero(key)])
                if not cells.any():
                    continue
                t_p = np.sort(np.unique(vect_t[cells]))
                sub = data if gm is None else data[cells][:, [gene_names[g - ns] for g in genes_p]]
                self.fit_mixture(sub, gene_names=list(sub.var_names), stimulus_schedule=stimulus_schedule if gm is None
                                 else np.array([sched_full[t] for t in t_p]), time_key=time_key, verb=verb, **kwargs)
                cols = genes_p if gm is None else list(range(ns, ns + len(genes_p)))
                k = min(M, self.a.shape[0] - 1)
                a[:, genes_p] = self.seuil / 10
                a[:k, genes_p] = self.a[:k, cols]
                a[-1, genes_p] = self.a[-1, cols]
                tr[genes_p] = self.transit_nodes[cols]
        a[:, :ns] = 1
        # Modes up to the highest one (padding rows are below it; the lowest level may be ~0)
        n_modes = np.full(G_tot, M)
        for g in range(ns, G_tot):
            n_modes[g] = max(2, 1 + int(np.argmax(a[:-1, g]))) if np.all(np.isfinite(a[:, g])) else M

        # --- 3. Projected counts and responsibilities ---
        rng = np.random.default_rng(self.seed)
        depth = self._depth_factors(data)
        X = data_rna.copy()
        proba_init = np.zeros((N, G_tot, M))
        basins = np.zeros((N, G_tot), dtype=np.int8)
        fitted = np.zeros(N, dtype=bool)
        dst = np.repeat(a[None, :-1], S, axis=0)  # target burst frequency of each mode of each sample
        tgt_all = np.repeat(np.arange(M)[None, :, None], S, axis=0).repeat(G_tot, axis=2)  # and its target mode
        for i, f in enumerate(fits):
            m = f['mask']
            fitted |= m
            for g in range(ns, G_tot):
                if proj[i, g]:
                    # Each mode (group of levels) of the sample goes to the reference mode that best explains its cells
                    z = np.argmax(f['proba_init'][:, g, :], axis=1)
                    n_src, n_ref = max(2, 1 + int(np.argmax(a_samples[i, :-1, g]))), n_modes[g]
                    pi_ref = fits[ref_of[g]]['pi_init'][g - ns]
                    w_ref = np.mean([np.pad(np.asarray(p, dtype=float), (0, M))[:n_ref] for p in pi_ref.values()], axis=0)
                    tgt = projection_targets(data_rna[m, g], z, n_src, a[:n_ref, g], a[-1, g], w_ref,
                                             s=None if depth is None else depth[m],
                                             grid=n_src > 2, ks_src=a_samples[i, :n_src, g])
                    dst[i, :n_src, g], tgt_all[i, :n_src, g] = a[tgt, g], tgt
                    X[m, g] = integrate_counts(data_rna[m, g], z, (a_samples[i, :-1, g], a_samples[i, -1, g]),
                                               (dst[i, :, g], a[-1, g]), rng, s=None if depth is None else depth[m])
                    # Posteriors and basins carried to the target modes
                    for l in range(n_src):
                        proba_init[m, g, tgt[l]] += f['proba_init'][:, g, l]
                    basins[m, g] = tgt[np.minimum(f['basins'][:, g], n_src - 1)]
                elif own[i, g]:
                    proba_init[m, g] = f['proba_init'][:, g]
                    basins[m, g] = f['basins'][:, g]
        # Raw pairs: classify the raw counts with the reference modes (posteriors and masses as a fit)
        raw_cells, raw_masses = {}, {}
        pos = np.searchsorted(np.asarray(sample_ids), samples)
        cell_active = None if gm is None else gm[pos]  # (N, G_tot)
        for g in range(ns, G_tot):
            ng = n_modes[g]
            raw = ~fitted.copy()
            for i, f in enumerate(fits):
                if act_fit[i, g] and not (proj[i, g] or own[i, g]):
                    raw |= f['mask']
            if cell_active is not None:
                raw &= cell_active[:, g]
            raw_cells[g] = raw
            raw_masses[g] = {}
            for k in np.unique(pos[raw]):  # each sample apart (its own masses per time)
                r = raw & (pos == k)
                resp, raw_masses[g][k] = self._posteriors_and_masses(
                    data_rna[r, g], vect_t[r], a[:ng, g], a[-1, g], depth=None if depth is None else depth[r],
                    transit=tr[g])
                proba_init[r, g, :ng], basins[r, g] = self._initial_basins(resp, vect_t[r], raw_masses[g][k],
                                                                           groups=self._level_groups(ng, tr[g]))
        for s in range(ns):
            for t in times_all:
                mt = vect_t == t
                proba_init[mt, s, :] = 0
                proba_init[mt, s, 0 if sched_full[t][s] < 0.5 else -1] = 1
        basins[:, :ns] = np.argmax(proba_init[:, :ns], axis=-1)
        if cell_active is not None:  # inactive pairs: a single mode
            off = ~cell_active
            proba_init[off] = 0.0
            proba_init[..., 0][off] = 1.0
            basins[off] = 0

        # --- 4. Mixture outputs, as fit_mixture would give on the projected data ---
        self._stim_schedule = sched_full
        # Reference parameters, except the pairs keeping their own fit
        a_per = np.repeat(a[None], len(sample_ids), axis=0)
        tr_per = np.repeat(tr[None], len(sample_ids), axis=0)
        for i, f in enumerate(fits):
            k = sample_ids.index(f['id'])
            a_per[k][:, own[i]] = a_samples[i][:, own[i]]
            tr_per[k][own[i]] = f['transit_nodes'][own[i]]
        if gm is not None:  # genes outside each sample's condition: equal modes
            for k in range(len(sample_ids)):
                a_per[k][:, ~gm[k]] = 1.0
                tr_per[k][~gm[k]] = 0
        self.a = a_per
        self.transit_nodes = tr_per
        if self.c_levels is not None:  # dispersion per mode: shared mixtures only
            print("[fit_mixture_samples] Warning: mixture_dispersion_per_mode not supported with per-sample mixtures: "
                  "shared rates kept")
        self.c_levels = None
        # Modes in units of the max burst rate of each cell's sample
        kz_cells = a_per[pos, :-1]                                   # (N, M, G)
        modes = (np.take_along_axis(kz_cells, basins[:, None, :].astype(int), axis=1)[:, 0]
                 / np.maximum(kz_cells.max(axis=1), EPS))
        for t in times_all:
            modes[vect_t == t, :ns] = sched_full[t]
        self.modes = modes
        self.proba_init = proba_init
        self.basins = basins
        # Mode masses per time of each sample (one row per sorted dataset_id): those of its own fit (carried to the
        # target modes of the projected pairs), or of its raw cells
        def masses_at(pi, t):
            p = np.asarray(pi[t] if isinstance(pi, dict) else pi, dtype=float)
            return np.pad(p, (0, M - len(p)))[:M]
        fit_of = {str(f['id']): i for i, f in enumerate(fits)}
        self.pi_init = []
        for g in range(ns, G_tot):
            pi_g = {}
            for t in times_all:
                mt = vect_t == t
                P = np.zeros((len(sample_ids), M))
                for k, sid in enumerate(sample_ids):
                    ms = mt & (pos == k)
                    i = fit_of.get(str(sid))
                    if i is not None and act_fit[i, g] and np.any(ms & ~raw_cells[g]):
                        P[k] += np.bincount(tgt_all[i, :, g], weights=masses_at(fits[i]['pi_init'][g - ns], t),
                                            minlength=M)
                    if np.any(raw_cells[g] & ms):
                        P[k] += masses_at(raw_masses[g][k], t)
                    if P[k].sum() <= 0:  # no active cell at t: single mode
                        P[k, 0] = 1.0
                pi_g[t] = P / (P.sum(axis=1, keepdims=True) + EPS)
            self.pi_init.append(pi_g)

        # Per-sample parameters, kept to project other files of the same samples
        self.integration = dict(
            sample_ids=[f['id'] for f in fits], a_samples=a_samples, pi_init_samples=[f['pi_init'] for f in fits],
            a=a, dst=dst, proj=proj, own=own, n_modes=n_modes, ref=fits[ref]['id'], sample_key=sample_key,
            integrate=integrate, all_sample_ids=sample_ids, gene_mask=gm)
        if verb:
            print(f"[integration] integrate_samples = {integrate}, reference sample {fits[ref]['id']}; genes projected "
                  "per sample: " + ", ".join(f"{f['id']}: {n}/{G_tot - ns}" for f, n in zip(fits, proj[:, ns:].sum(1))))
        self.compute_regulator_information(data, time_key, sample_key)
        return X[:, ns:] if proj.any() else None

    def _expand_inactive(self, f, active, times):
        """Fit f of a sample on its active genes brought to every gene (G_tot): inactive genes with a single mode
        (equal modes, posterior on the first one, basin 0, masses [1, 0, ...])."""
        G_tot, idx = len(active), np.flatnonzero(active)
        n, M = f['proba_init'].shape[0], f['proba_init'].shape[2]
        a = np.ones((f['a'].shape[0], G_tot))
        a[:, idx] = f['a']
        proba = np.zeros((n, G_tot, M))
        proba[:, ~active, 0] = 1.0
        proba[:, idx] = f['proba_init']
        basins = np.zeros((n, G_tot), dtype=f['basins'].dtype)
        basins[:, idx] = f['basins']
        ns = self.n_stimuli
        single = {t: np.eye(M)[0] for t in times}
        it = iter(f['pi_init'])
        tr = np.zeros(G_tot, dtype=int)
        tr[idx] = f['transit_nodes']
        f.update(a=a, proba_init=proba, basins=basins, transit_nodes=tr,
                 pi_init=[next(it) if active[g] else single for g in range(ns, G_tot)])

    def integrate_data(self, data, time_key='time'):
        """
        Projected counts (N, n_genes) of another AnnData of the same samples (e.g. data_test): each cell is classified
        with the mixture of its own sample (masses of its time), then quantile-matched on the target of its mode in
        the reference as in fit_mixture_samples. Cells of unfitted samples and pairs not projected keep raw counts.
        """
        from ..inference.integration import integrate_counts
        info = self.integration
        ns = self.n_stimuli
        data_rna = self._parse_input(data, time_key)
        X = data_rna.copy()
        vect_t = data_rna[:, 0]
        key = info['sample_key']
        if key not in data.obs or not info['integrate']:
            return X[:, ns:]
        samples = data.obs[key].values.astype(str)
        depth = self._depth_factors(data)
        rng = np.random.default_rng(None if self.seed is None else self.seed + 1)
        a_ref = info['a']
        for i, sid in enumerate(info['sample_ids']):
            m = samples == str(sid)
            if not m.any():
                continue
            a_s = info['a_samples'][i]
            for g in np.flatnonzero(info['proj'][i]):
                ng = max(2, 1 + int(np.argmax(a_s[:-1, g])))
                pi_t = info['pi_init_samples'][i][g - ns]
                z = np.zeros(m.sum(), dtype=int)
                for t in np.unique(vect_t[m]):
                    mt = vect_t[m] == t
                    prior = np.asarray(pi_t[t], dtype=float)[:ng] if t in pi_t else None
                    resp, _ = predict_resp(data_rna[m, g][mt], a_s[:ng, g], a_s[-1, g], pi=prior,
                                           s=None if depth is None else depth[m][mt])
                    z[mt] = np.argmax(resp, axis=1)
                X[m, g] = integrate_counts(data_rna[m, g], z, (a_s[:-1, g], a_s[-1, g]),
                                           (info['dst'][i, :, g], a_ref[-1, g]), rng,
                                           s=None if depth is None else depth[m])
        return X[:, ns:]

    def integration_report(self, gene_names):
        """DataFrame (sample, gene): mode means of the sample, of the reference and used, and whether the pair was
        projected on the reference."""
        import pandas as pd
        info = self.integration
        ns = self.n_stimuli
        rows = []
        gm = info.get('gene_mask')
        all_ids = list(info.get('all_sample_ids', info['sample_ids']))
        for i, sid in enumerate(info['sample_ids']):
            a_s = info['a_samples'][i]
            for g in range(ns, a_s.shape[1]):
                if gm is not None and not gm[all_ids.index(sid), g]:
                    continue  # gene outside the sample's condition
                ng = info['n_modes'][g]
                row = {'sample': sid, 'gene': gene_names[g - ns], 'integrated': bool(info['proj'][i, g]),
                       'integrate_samples': float(info['integrate']), 'reference': info['ref']}
                a_d = a_s if info['own'][i, g] else info['a']
                for z in range(ng):
                    row[f'mean_mode{z}_sample'] = a_s[z, g] / a_s[-1, g]
                    row[f'mean_mode{z}_global'] = info['a'][z, g] / info['a'][-1, g]
                    row[f'mean_mode{z}_used'] = a_d[z, g] / a_d[-1, g]
                rows.append(row)
        return pd.DataFrame(rows)


    @staticmethod
    def _mode_bands(mu, levels):
        """Band (lo, hi, level) of the level nearest to mu (N, G) among levels (N or 1, G, M; sorted, padding repeats
        the highest): from the midpoint with the level below to the midpoint with the level above; -inf below the
        lowest level, inf above the highest (left free)."""
        lv = np.broadcast_to(np.asarray(levels, dtype=float), mu.shape + (np.shape(levels)[-1],))
        top = np.argmax(lv, axis=-1)[..., None]
        m = np.minimum(np.argmin(np.abs(mu[..., None] - lv), axis=-1)[..., None], top)
        at = lambda k: np.take_along_axis(lv, k, axis=-1)[..., 0]
        cur, prev, nxt = at(m), at(np.maximum(m - 1, 0)), at(np.minimum(m + 1, top))
        lo = np.where(m[..., 0] > 0, (prev + cur) / 2, -np.inf)
        hi = np.where(m[..., 0] < top[..., 0], (cur + nxt) / 2, np.inf)
        return lo, hi, cur

    def adaptive_shrinkage_init(self, x, mu, levels=None, groups=None):
        """
        Initial proteins x scale_proteins, per group of cells (sample of per-sample mixtures; one group by default) and
        gene: each cell in the band of its mode (_mode_bands), at the quantile of its mRNA x among the cells of that
        mode in the group (order of the modes, then of the mRNA); the mRNA itself below the lowest level, and the band
        of the highest mode capped at its level (proteins <= highest level). levels (N or 1, G, M): levels of each cell
        (default: distinct values of mu over the group).
        """
        from scipy.stats import rankdata
        N, G = mu.shape
        res = mu * self.scale_proteins
        groups = np.zeros(N, dtype=int) if groups is None else np.asarray(groups)
        for grp in np.unique(groups):
            rows = np.flatnonzero(groups == grp)
            for g in range(G):
                if levels is None:
                    lv = np.sort(np.unique(mu[rows, g]))
                else:
                    lv = np.asarray(levels[rows[0] if len(levels) > 1 else 0, g], dtype=float)
                    lv = lv[:1 + int(np.argmax(lv))]
                mu_g = mu[rows, g][:, None]
                lo, hi, cur = (b[:, 0] for b in self._mode_bands(mu_g, lv[None, None, :]))
                xg = x[rows, g]
                free = (xg < cur) & np.isinf(lo)  # below the lowest mode: the mRNA itself
                lo, hi = np.where(np.isinf(lo), cur, lo), np.where(np.isinf(hi), cur, hi)
                assign = np.argmin(np.abs(mu_g - lv[None, :]), axis=1)
                for m in np.unique(assign):
                    ind = np.flatnonzero((assign == m) & ~free)
                    if len(ind):
                        q = (rankdata(xg[ind]) - 0.5) / len(ind)  # quantiles of the mRNA in the mode
                        res[rows[ind], g] = (lo[ind] + (hi[ind] - lo[ind]) * q) * self.scale_proteins
                res[rows[free], g] = xg[free] * self.scale_proteins
        return res
    

    def _bridge_d0(self):
        """mRNA degradation rates of the bridges, floored at min_ratio x d1 (None without inference_mrnas_direct)."""
        return self._bridge_rates()[0]

    def _bridge_rates(self, s_idx=None, samples=None):
        """(d0, d1 of production) of the mRNA bridges, d0 floored at min_ratio x d1 ((None, None) without
        inference_mrnas_direct):
        common (G,), of sample s_idx (G,), or per row of sample indices samples (N, G), with the rates of each sample
        (d_samples, refine_in_loop per condition) when they exist."""
        if not self.inference_mrnas_direct:
            return None, None
        ns = self.n_stimuli
        of = lambda d: (np.maximum(d[0, ns:], self.min_ratio * d[1, ns:]), d[1, ns:].copy())
        if self.d_samples is None or (s_idx is None and samples is None):
            return of(self.d)
        if s_idx is not None:
            return of(self.d_samples[min(int(s_idx), len(self.d_samples) - 1)])
        per = [of(d) for d in self.d_samples]
        rows = np.minimum(np.asarray(samples).astype(int), len(per) - 1)
        return np.stack([p[0] for p in per])[rows], np.stack([p[1] for p in per])[rows]

    def bridge_noise(self, real_idx, kon, samples=None, s_idx=None):
        """(k, u) (n, G - ns) of the mRNA bridges at the real cells real_idx (n,) (-1: none) in the modes kon
        (n, G_tot): Poisson sampling of their observed mRNA (counts / s), variance k x the level, k = c_high / s at the
        depth s of the cell (depth_model 'burst_frequency': c_high / s - u (1 - 1 / s), floored at 0), and the burst
        size u = c_high / c(sigma) of their mode relative to that of the high mode (mixture_dispersion_per_mode; 1
        without). samples (n,) or s_idx: sample of the rows (per-sample mixtures)."""
        ns = self.n_stimuli
        real_idx = np.asarray(real_idx, dtype=int)
        n = len(real_idx)
        a = np.asarray(self.a, dtype=float)
        if a.ndim == 3:
            rows = np.full(n, 0 if s_idx is None else int(s_idx)) if samples is None else np.asarray(samples, dtype=int)
            c = a[np.minimum(rows, len(a) - 1), -1, ns:]
        else:
            c = np.broadcast_to(a[-1, ns:], (n, a.shape[1] - ns))
        depth = getattr(self, '_real_depth', None)
        s = np.ones(n) if depth is None else np.where(real_idx >= 0, depth[np.clip(real_idx, 0, len(depth) - 1)], 1.0)
        f = dispersion_factor(a, np.asarray(kon, dtype=float), self.c_levels)
        u = np.ones(c.shape) if np.ndim(f) == 0 else 1.0 / np.asarray(f)[:, ns:]
        k = c / s[:, None]
        if burst_frequency(self.depth_model):
            k = np.maximum(k - u * (1.0 - 1.0 / s[:, None]), 0.0)
        return np.ascontiguousarray(k, dtype=np.float64), np.ascontiguousarray(u, dtype=np.float64)

    def burst_delta(self):
        """log(c_low / c_high) (G_tot,) of the dispersion per mode: the bursts of a gene at sigma are
        e^{delta (1 - sigma)} times more frequent and smaller than those of the high mode (refine SDE, PDMP
        simulations); None without."""
        return burst_delta(self.a, self.c_levels)

    def estimate_trajectories_given_model(self, vect_t, times, vect_samples_id,
                                      samples_id, vect_rna, y_prot_old, prot_formodes, y_kon_old, y_rna_old,
                                      alpha_old, vect_samples_id_modified,
                                      basal, inter, s1, ks, init_cells, R_opt_traj, to_keep_for_update, offset_init=[0],
                                      n_iter=1, N_full=[100], N_samples=[100], intensity_prior=10,
                                      real_cell_batches=None, batch_idx=None, sim_real_idx=None,
                                      growth_only=False, observed=None, context=None, alpha_pool=None, reg_factor=1.0,
                                      alpha_c_old=None):
        """
        Infer the protein trajectories when d1 is known and theta is not.
        reg_factor: factor of the entropic regularization of the OT (0.1 at the last iteration, max_iter).

        real_cell_batches[s_idx][t_idx] : list of index arrays partitioning the real
            cells available at times[t_idx + 1] for sample s_idx into batches, so that
            each batch of the reconstruction ensemble only targets its corresponding
            batch of real cells instead of the full experimental set.
        batch_idx : current batch index per sample (into real_cell_batches[s_idx]).
        sim_real_idx : (T * N_total,) int array or None, updated in place with the real
            cell behind each trajectory state (-1 = not yet assigned).
        growth_only : if True, trajectories are left untouched and only R_opt_traj is
            filled, from the growth OT pass (see _growth_log_mass) on the same costs.
        observed : (S, T) bool or None: timepoints of each sample (None: from vect_t). Each sample is
            transported between its consecutive observed timepoints; its states at the other
            timepoints are virtual (copies of its previous observed state).
        alpha_pool : dict or None (see _alpha_pool). Test set: the alphas are copied from the nearest
            training state of the same time and sample instead of the previous iteration's trajectories.
        alpha_c_old : (T - 1, N_total, R) or None (multiome): switch fractions of the regions, used with alpha in the
            flows (chromatin switches, _chrom_interp_active) and re-assigned with it, updated in place.
        """

        G = vect_rna.shape[1]
        T = len(times)
        N_total = np.sum(N_full)
        ns = self.n_stimuli

        rna_modified = y_rna_old
        prot_modified = y_prot_old
        kon_modified = y_kon_old
        alpha_modified = alpha_old
        prot_old_is_nonzero = y_prot_old.any()

        # Track which real cell (index into vect_rna) each simulated slot corresponds to.
        if sim_real_idx is None:
            sim_real_idx = np.full(rna_modified.shape[0], -1, dtype=int)
        if observed is None:
            observed = observed_times(vect_t, vect_samples_id, times, samples_id)
        first_t = [int(np.argmax(observed[s])) for s in range(len(samples_id))]
        # Next observed timepoint of each sample after each timepoint (None at its last one)
        next_t = [[next((b for b in range(a + 1, T) if observed[s, b]), None) for a in range(T)]
                  for s in range(len(samples_id))]

        # Growth pass: the final trajectories (t = 0 included) are kept as they are
        if not growth_only:
            # Set stimulus values per timepoint (schedule-based, per sample if it has its own schedule)
            sched = self._stim_schedule
            per_sample = getattr(sched, 'has_overrides', lambda: False)()
            slot_s = np.repeat(np.arange(len(samples_id)), N_full)[:N_total] if per_sample else None
            for t_idx, t_i in enumerate(times):
                sl = slice(t_idx * N_total, (t_idx + 1) * N_total)
                m_t = vect_t == t_i
                if per_sample:
                    val = sched.per_cell(t_i, slot_s)
                    prot_formodes[m_t, :ns] = sched.per_cell(t_i, vect_samples_id[m_t]) * self.scale_proteins
                else:
                    val = np.asarray(sched[t_i], dtype=float)
                    prot_formodes[m_t, :ns] = val * self.scale_proteins
                rna_modified[sl, :ns] = val * self.scale_mrnas
                prot_modified[sl, :ns] = val * self.scale_proteins
                kon_modified[sl, :ns] = (val >= 0.5)

            # Fill the initial state (first observed time of each sample) and sim_real_idx of those cells
            offset = 0
            start_rows, start_cells = [], np.zeros(len(vect_t), dtype=bool)
            for s, sample in enumerate(samples_id):
                cell_indices = (vect_t == times[first_t[s]]) & (vect_samples_id == sample)
                start_cells |= cell_indices
                global_cell_idx = np.flatnonzero(cell_indices)
                selected_init = init_cells[s]
                r0 = N_total * first_t[s] + offset + offset_init[s]
                rows = slice(r0, r0 + N_samples[s])
                start_rows.append(np.arange(r0, r0 + N_samples[s]))

                kon_modified[rows, ns:] = self.modes[cell_indices][selected_init, ns:]
                rna_modified[rows, ns:] = vect_rna[cell_indices][selected_init, ns:]
                sim_real_idx[rows] = global_cell_idx[selected_init]
                # Sample label of every trajectory slot, last timepoint included
                for t_idx in range(T):
                    vect_samples_id_modified[N_total * t_idx + offset:N_total * t_idx + offset + N_full[s]] = s

                offset += N_full[s]

            start_rows = np.concatenate(start_rows)
            s1_traj = s1_rows(s1, vect_samples_id_modified)
            # Initial proteins at the equilibrium compressed by the dilution, c = d1 / (d1 + b) (1 without)
            # Bands per sample and mode index (levels of the sample of the real cell), at the forcing mode of each cell
            def init_prot(x, mu, real):
                s_real = np.searchsorted(np.asarray(samples_id), vect_samples_id[real])
                levels = (ks[s_real] if np.ndim(ks) == 3 else np.asarray(ks)[None])[:, ns:]
                return self.adaptive_shrinkage_init(x, mu, levels=levels, groups=s_real)

            real_start = sim_real_idx[start_rows]
            prot_modified[start_rows, ns:] = init_prot(
                rna_modified[start_rows, ns:] * _rows(s1_traj, start_rows), kon_modified[start_rows, ns:], real_start) \
                * self._dilution(real_start, state=True)[1]
            if n_iter == 1:
                s1_cells = s1_rows(s1, vect_samples_id)
                cells = np.flatnonzero(start_cells)
                prot_formodes[start_cells, ns:] = init_prot(
                    vect_rna[start_cells, ns:] * _rows(s1_cells, start_cells), self.modes[start_cells, ns:], cells) \
                    * self._dilution(cells, state=True)[1]

        for t_idx, time in enumerate(times[:-1]):
            offset = 0
            for s_idx, sample in enumerate(samples_id):
                # Interval of this sample: from an observed time to its next observed time b
                b = next_t[s_idx][t_idx] if observed[s_idx, t_idx] else None
                if b is None:
                    offset += N_full[s_idx]
                    continue
                cell_idx = real_cell_batches[s_idx][b - 1][batch_idx[s_idx]]
                offset_init_s = offset + offset_init[s_idx]
                start_index = N_total * t_idx + offset_init_s
                next_index = N_total * b + offset_init_s
                N_sample = N_samples[s_idx]
                N_cells = len(cell_idx)

                if N_sample and N_cells:

                    current_indices = np.arange(start_index, start_index + N_sample)
                    next_indices = np.arange(next_index, next_index + N_sample)
                    alpha_indices = np.arange(offset_init_s, offset_init_s + N_sample)

                    # Old trajectories of this batch block at t+1 (not yet overwritten):
                    # candidate pool for the alpha re-assignment below
                    if alpha_pool is None and prot_old_is_nonzero and next_t[s_idx][b] is not None:
                        prot_old_blk = y_prot_old[next_indices, ns:]
                        kon_old_blk = y_kon_old[next_indices, ns:]
                        alpha_old_blk = alpha_old[b, alpha_indices]
                        # multiome: switch fractions and real cells (chromatin states) of the old trajectories
                        ac_old_blk = None if alpha_c_old is None else alpha_c_old[b, alpha_indices].copy()
                        real_old_blk = sim_real_idx[next_indices].copy()
                    else:
                        prot_old_blk = None

                    prot_init = prot_modified[current_indices, ns:]
                    alpha_init = alpha_modified[t_idx, alpha_indices]
                    if alpha_pool is not None and t_idx == first_t[s_idx]:
                        # Initial states: alpha of the nearest training state (later ones are matched below)
                        alpha_init = alpha_modified[t_idx, alpha_indices] = self._match_alpha(
                            alpha_pool, time, s_idx, prot_init, kon_modified[current_indices, ns:], G)
                    s1_s, ks_s = s1_of(s1, s_idx), ks_of(ks, s_idx)
                    # Sigmoid bounds and weights of the genes for the network term of the OT cost
                    kb_s = sigmoid_amplitudes(ks_s)
                    w_s = self._ot_gene_weights(ks_s, s_idx, n_iter, vect_samples_id, samples_id, context)
                    (d0_br, d1p_br), rna_to_x = self._bridge_rates(s_idx=s_idx), self.scale_proteins
                    noise_src = noise_tgt = (np.zeros((0, 0)), np.zeros((0, 0)))
                    if d0_br is not None:  # bridges: kon levels of the modes, mRNA in the same units
                        mode_init = kon_modified[current_indices, ns:] * self.scale_proteins
                        mode_end = self.modes[cell_idx, ns:] * self.scale_proteins
                        # Poisson sampling of the observed mRNA and burst sizes of the modes (k, u)
                        noise_src = self.bridge_noise(sim_real_idx[current_indices], kon_modified[current_indices],
                                                      s_idx=s_idx)
                        noise_tgt = self.bridge_noise(cell_idx, self.modes[cell_idx], s_idx=s_idx)
                    else:  # modes only, in mRNA units
                        mode_init = kon_modified[current_indices, ns:] * self.scale_proteins / s1_s
                        mode_end = self.modes[cell_idx, ns:] * self.scale_proteins / s1_s

                    basal_s = basal[min(s_idx, basal.shape[0] - 1)] if basal.ndim == 2 else basal
                    # Dilution at the birth rate of the real cell of the source before alpha, of the target after
                    # (rate d1 + b, targets c u)
                    rate_src, c_src, b_src = self._dilution(sim_real_idx[current_indices])
                    rate_tgt, c_tgt, b_tgt = self._dilution(cell_idx, state=True)
                    b_src = np.zeros(0) if b_src is None else b_src
                    b_tgt = np.zeros(0) if b_tgt is None else b_tgt
                    # Protein synthesis factors g of the sources and targets (beta of the sample of their real cell)
                    g_src_v, g_tgt_v = (np.ravel(self._growth(b_, r_)) if b_.shape[0] else np.zeros(0)
                                        for b_, r_ in ((b_src, sim_real_idx[current_indices]), (b_tgt, cell_idx)))
                    net_tau = self._ot_net_targets(cell_idx, s_idx, ks, kb_s)
                    chrom_kw = self._chrom_ot_kwargs(
                        sim_real_idx[current_indices], cell_idx, prot_modified[current_indices], times[b] - time,
                        stim=np.asarray(self._stim_schedule.at(times[b], s_idx), dtype=float) * self.scale_proteins)
                    diag = getattr(self, '_chrom_diag', None)
                    if diag is not None and 'chrom_L0' in chrom_kw:  # diagnostics: raw network and chromatin terms
                        chrom_kw['terms_out'] = np.zeros((2, len(current_indices), len(cell_idx)))
                    collect = getattr(self, '_chrom_collect', None)
                    if collect is not None and not growth_only:  # end proteins of every pair: soft plan (chromatin)
                        chrom_kw['prot_out'] = np.zeros((len(current_indices), len(cell_idx), G - ns))
                    factors = getattr(self, '_chrom_factors', None)
                    if factors is not None and 'chrom_L0' in chrom_kw and not growth_only:  # scale of the chromatin term
                        chrom_kw['chrom_factor_out'] = np.zeros(2)
                    if 'chrom_L0' in chrom_kw:  # ratio of the scales smoothed over the iterations (per interval),
                        # frozen once the chromatin terms are ramped in (_chrom_ratio_frozen)
                        prev = getattr(self, '_chrom_ratio_ema', None) or {}
                        chrom_kw['chrom_ratio_prev'] = float(prev.get((s_idx, t_idx, b), -1.0))
                        chrom_kw['chrom_ratio_beta'] = 0.0 if self._chrom_ratio_frozen() else \
                            float(self.chrom_ratio_smoothing)
                    # multiome: chromatin switches of the regions inside the interval (alpha_c)
                    chrom_sw = alpha_c_old is not None and self._chrom_interp_active()
                    ac_init = alpha_c_old[t_idx, alpha_indices] if chrom_sw else None
                    if chrom_sw:
                        lay = self._chrom_layout()
                        klow_s = self._chrom_klow(ks_s, [0], 1, s1_s, d0_br is not None)[0]
                        chrom_kw.update(ci_ac=np.ascontiguousarray(ac_init, dtype=np.float64),
                                        ci_c0=self._chrom_slots(sim_real_idx[current_indices]),
                                        ci_c1=self._chrom_slots(cell_idx), ci_reg=lay['reg'], ci_dims=lay['dims'],
                                        ci_gtab=lay['gtab'], ci_klow=np.ascontiguousarray(klow_s, dtype=np.float64),
                                        ci_tr0=self._chrom_transit(sim_real_idx[current_indices]),
                                        ci_tr1=self._chrom_transit(cell_idx))
                    pairwise_dist = my_otdistance(
                        kon_modified[current_indices, ns:], self.modes[cell_idx, ns:],
                        prot_init,
                        rna_modified[current_indices, ns:], vect_rna[cell_idx, ns:],
                        mode_init, mode_end,
                        alpha_init,
                        s1_s, self._d1_traj(s_idx=s_idx)[ns:], times[b] - time, basal_s, inter_of(inter, s_idx),
                        # Network term: same target as the network fit (soft with one_hot_probas = False), the forcing
                        # of the bridge and alpha keeping the forcing modes (EMD basins)
                        net_tau[0], w_s,
                        n_iter=n_iter, intensity_prior=intensity_prior,
                        n_stimuli=ns, stim_vals=np.asarray(self._stim_schedule.at(times[b], s_idx), dtype=np.float64),
                        scale_proteins=self.scale_proteins,
                        weight_fixed=-1.0 if context is None else context['weight_init'],
                        b_init=b_src, b_end=b_tgt, alpha_tol=self.alpha_threshold, g_init=g_src_v, g_end=g_tgt_v,
                        d0=np.zeros(0) if d0_br is None else d0_br, rna_to_x=rna_to_x,
                        mrna_dil=self.mrna_dilution_on(),
                        g_active=np.zeros(0) if self.gene_mask is None
                        else self.active_genes(s_idx)[ns:].astype(np.float64),
                        spec=self._spec_grn(),
                        net_mode=cost_code(self._ot_metric()),
                        net_mid=np.ascontiguousarray(self._central_modes(ks, s_idx + 1)[s_idx, ns:]),
                        tau_end2=net_tau[1],
                        gate_end=np.zeros((0, 0)) if self.cell_gates is None
                        else np.ascontiguousarray(self._gates_now()[cell_idx, ns:], dtype=np.float64),
                        cost_scaling=SCALINGS[self.ot_cost_scaling], scale_clip=float(self.ot_cost_clip),
                        **self._fm_ot_kwargs(n_iter, context, kon_modified[current_indices, ns:], kb_s,
                                             sim_real_idx[current_indices]),
                        bk_init=noise_src[0], bu_init=noise_src[1], bk_end=noise_tgt[0], bu_end=noise_tgt[1],
                        **chrom_kw,
                    )

                    delta_t = times[b] - time
                    src_real = sim_real_idx[current_indices]
                    if 'chrom_factor_out' in chrom_kw:  # per unit of gene weight, as the stopping error (count_errors)
                        factors.append(float(chrom_kw['chrom_factor_out'][0]) / max(float(np.sum(w_s)), 1e-12))
                        self._chrom_ratio_raw.setdefault((s_idx, t_idx, b), []).append(
                            float(chrom_kw['chrom_factor_out'][1]))
                    # Cost relative to the best source of each target (no target dropped for being poorly explained);
                    # scale tmp = typical excess cost (estimator ot_cost_scaling): entropic and unbalanced
                    # regularizations and transition penalty relative to it
                    pairwise_dist = pairwise_dist - pairwise_dist.min(axis=0, keepdims=True)
                    tmp = float(_term_scale(np.ascontiguousarray(pairwise_dist, dtype=np.float64),
                                            SCALINGS[self.ot_cost_scaling], float(self.ot_cost_clip), True))
                    it_reg = n_iter if context is None else context['n_iter_reg']  # final training regularization
                    reg = max(self.init_entropic_noise * tmp * (1 / it_reg)**(1 - 1/it_reg), 1e-6 * tmp) * reg_factor
                    # Unbalanced relaxation: exponent of the target marginal fixed at its value for the regularization
                    # of min_n_loops (reg_m follows the annealed reg)
                    m_ref = max(self.min_n_loops, 1)
                    reg_ref = max(self.init_entropic_noise * tmp * (1 / m_ref)**(1 - 1/m_ref), 1e-6 * tmp)  # reg at min_n_loops
                    if 'terms_out' in chrom_kw:  # spread over the sources of each target, median over the targets
                        spread = lambda x: float(np.median(np.quantile(x, 0.9, axis=0) - np.quantile(x, 0.1, axis=0)))
                        diag.append((spread(chrom_kw['terms_out'][0]), spread(chrom_kw['terms_out'][1]),
                                     chrom_kw['chrom_scale'], tmp, reg))

                    # --- Transition constraint: split of each source type among the target types ---
                    blocks = self._transition_blocks(s_idx, sample, src_real, cell_idx, time, times[b], vect_t,
                                                     vect_samples_id, tmp, reg_ref)

                    # --- Lineage constraint ---
                    # Cells sharing a clonal lineage barcode at t must map to a cell of
                    # the same lineage at t+1. Cells with no known lineage (NaN/empty)
                    # are left unconstrained. Cross-lineage pairs get a very large but
                    # finite penalty rather than np.inf, so Sinkhorn stays numerically
                    # stable even if a batch happens to contain no same-lineage target
                    # (real_cell_batches sub-samples the target cells per batch) —
                    # the constraint degrades gracefully instead of breaking convergence.
                    _lin = getattr(self, '_lineage', None)
                    _lin_known = getattr(self, '_lineage_known', None)
                    if _lin is not None:
                        lin_src = _lin[src_real]
                        lin_tgt = _lin[cell_idx]
                        known_src = _lin_known[src_real]
                        known_tgt = _lin_known[cell_idx]
                        mismatch = (lin_src[:, None] != lin_tgt[None, :]) & known_src[:, None] & known_tgt[None, :]
                        if mismatch.any():
                            penalty = pairwise_dist.max() * 1e3 + 1e6
                            pairwise_dist = np.where(mismatch, pairwise_dist + penalty, pairwise_dist)

                    if growth_only:
                        reg = self._fraction_reg((s_idx, t_idx), reg, tmp)  # final temperature (ot_fraction_final)
                        R_opt_traj[start_index:start_index + N_sample] = self._growth_log_mass(
                            pairwise_dist, src_real, delta_t, reg, tmp, time, times[b], sample, blocks=blocks) / delta_t
                        if self.couplings is not None:
                            self._record_coupling(pairwise_dist, src_real, cell_idx, delta_t, reg, tmp, reg_ref,
                                                  s_idx, time, times[b], blocks=blocks)

                # Trajectory update (skipped by the growth pass)
                if N_sample and N_cells and not growth_only:
                    # --- Growth-weighted OT marginals ---
                    # Symmetric convention (ours, not WOT's, which weights the source by exp(R·Δt) and keeps
                    # the target uniform): source and target corrected by exp(±R·Δt/2), the midpoint rule for
                    # the growth along the step — see docs/advanced.md#net-proliferation-rate--default-behaviour.
                    key_f = (s_idx, t_idx)
                    frac_on = self.ot_fraction_final is not None and tmp > 0
                    f_t = self._ot_fraction_target(n_iter, context, key_f) if frac_on else None
                    if f_t is None:  # annealed regularization
                        mu, nu, reg_m = self._traj_marginals(src_real, cell_idx, delta_t, reg, tmp, reg_ref)
                        coupling = self._solve_ot(mu, nu, pairwise_dist, reg, reg_m, blocks=blocks)
                        if frac_on:  # annealed ramp: sharpness of the plans, the interval held once at the final one
                            f_r = plan_targets(coupling) / len(cell_idx)
                            self.__dict__.setdefault('_otf_hist', {}).setdefault(key_f, []).append(
                                (float(np.log(reg / tmp)), float(np.log(max(f_r, 1e-12)))))
                            self.__dict__.setdefault('_otf_ramp_end', {})[key_f] = f_r
                            self.__dict__.setdefault('_otf_reg', {})[key_f] = reg / tmp
                            if f_r <= float(self.ot_fraction_final):
                                self.__dict__.setdefault('_otf_plateau', set()).add(key_f)
                    else:  # regularization of the target fraction of the cells within reach of a source
                        coupling, reg, f_r = self._solve_at_fraction(
                            lambda r: self._traj_marginals(src_real, cell_idx, delta_t, r, tmp, reg_ref), pairwise_dist,
                            blocks, f_t, key_f, reg, tmp, max_solves=2 if context is None else 4)
                        if context is None and f_t <= float(self.ot_fraction_final):
                            self.__dict__.setdefault('_otf_plateau', set()).add(key_f)
                    if frac_on and getattr(self, '_ot_frac', None) is not None:
                        self._ot_frac.append((f_r, float(key_f in getattr(self, '_otf_plateau', ()))))
                    eff = getattr(self, '_ot_eff', None)  # log of the loop: sharpness of the plans
                    if diag or eff is not None:  # effective number of targets per source of the plan: exp(entropy of its rows)
                        n_eff = plan_targets(coupling)
                        if diag:
                            diag[-1] = diag[-1] + (n_eff,)
                        if eff is not None:
                            eff.append(n_eff)
                    if 'prot_out' in chrom_kw:  # multiome: pairs of the plan with their weights (chromatin fit, E-step)
                        sp = self._chrom_soft_pairs(
                            coupling, src_real, cell_idx, prot_modified[current_indices], chrom_kw['prot_out'],
                            np.asarray(self._stim_schedule.at(times[b], s_idx), dtype=float) * self.scale_proteins,
                            delta_t)
                        if sp is not None:
                            collect.append(sp)

                    # Draw one target per trajectory from its coupling row (inverse CDF)
                    cdf = np.cumsum(coupling, axis=1)
                    u = np.random.random(N_sample) * cdf[:, -1]
                    m_idx = np.minimum((cdf < u[:, None]).sum(axis=1), N_cells - 1)
                    tgt = cell_idx[m_idx]

                    def pair_end(m_idx):
                        # End states of the pairs (sources, targets cell_idx[m_idx]): (end proteins, chromatin segments,
                        # bridge arguments or None, rates, compression and birth alpha at the end of the pairs)
                        tgt = cell_idx[m_idx]
                        br_args, c_end = None, None
                        if d0_br is not None:
                            rate_end = rate_src if b_tgt.shape[0] == 0 else rate_tgt[m_idx]
                            alpha_b = alpha_init if b_tgt.shape[0] == 0 else birth_alpha(
                                alpha_init, kon_modified[current_indices, ns:], self.modes[tgt, ns:],
                                self.alpha_threshold)
                            # mRNA and kon levels times the synthesis factor g of the source, of the target after alpha
                            g_src = self._growth(b_src, sim_real_idx[current_indices])
                            g_tgt = g_src if b_tgt.shape[0] == 0 else self._growth(b_tgt[m_idx], tgt)
                            x0 = rna_modified[current_indices, ns:] * s1_s * rna_to_x * g_src
                            x1 = vect_rna[tgt, ns:] * s1_s * rna_to_x * g_tgt
                            # mRNA rates of the source before alpha_b, of the target after (mrna_dilution)
                            d0_src = self._mrna_dil_rate(d0_br, b_src)
                            d0_end = d0_src if b_tgt.shape[0] == 0 else self._mrna_dil_rate(d0_br, b_tgt[m_idx])
                            br_args = (d1p_br, d0_src, d0_end, rate_src, rate_end, prot_init, x0, x1,
                                       mode_init * g_src, mode_end[m_idx] * g_tgt, alpha_init, alpha_b, delta_t,
                                       noise_src[0], noise_tgt[0][m_idx], noise_src[1], noise_tgt[1][m_idx])
                            next_prot = prot_bridge_end(*br_args)
                            chrom_p = self._chrom_rows(
                                src_real, tgt, ac_init, self._chrom_klow(ks_s, [0], N_sample,
                                                                         s1_s, True),
                                mode_init, mode_end[m_idx], g_src, g_tgt, rate_src, rate_end, s1_s, True, d1p=d1p_br,
                                d00=d0_src, d01=d0_end, x0=x0, x1=x1, P1=None, k0=noise_src[0],
                                k1=noise_tgt[0][m_idx]) if chrom_sw else None
                            next_prot = prot_chrom_override(next_prot, chrom_p, alpha_init, alpha_b, prot_init,
                                                            delta_t, delta_t)
                            if chrom_p is not None:
                                chrom_p['P1'] = next_prot
                            return next_prot, chrom_p, br_args, rate_end, c_end, alpha_b
                        if b_tgt.shape[0] == 0:  # no dilution
                            rate_end, c_end, alpha_b = None, c_src, None
                            next_prot = find_next_prot(
                                rate_src, prot_init, rna_modified[current_indices, ns:], vect_rna[tgt, ns:],
                                mode_init * c_src, mode_end[m_idx] * c_src, alpha_init, s1_s, delta_t)
                        else:
                            # Birth rate switched at birth_alpha in the equation of each gene (alpha itself unchanged)
                            rate_end, c_end = rate_tgt[m_idx], c_tgt[m_idx]
                            alpha_b = birth_alpha(alpha_init, kon_modified[current_indices, ns:], self.modes[tgt, ns:],
                                                  self.alpha_threshold)
                            next_prot = find_next_prot_dilution(
                                rate_src, rate_end, prot_init, mode_init * c_src, mode_end[m_idx] * c_end, alpha_init,
                                alpha_b, s1_s, delta_t)
                        chrom_p = None
                        if chrom_sw:  # deterministic flows: genes with a changing region
                            chrom_p = self._chrom_rows(
                                src_real, tgt, ac_init, self._chrom_klow(ks_s, [0], N_sample,
                                                                         s1_s, False),
                                mode_init, mode_end[m_idx], c_src, c_end, rate_src, rate_end, s1_s, False,
                                d1b=None if rate_end is None else rate_src - b_src[:, None])
                            next_prot = prot_chrom_override(next_prot, chrom_p, alpha_init,
                                                            alpha_init if alpha_b is None else alpha_b, prot_init,
                                                            delta_t, delta_t)
                        return next_prot, chrom_p, br_args, rate_end, c_end, alpha_b

                    # End states recomputed for the sampled pairs only
                    next_prot, chrom_p, br_args, rate_end, c_end, alpha_b = pair_end(m_idx)
                    if br_args is not None:
                        bridge_at = lambda tau: prot_chrom_override(prot_bridge(*br_args, tau, next_prot), chrom_p,
                                                                    alpha_init, alpha_b, prot_init, delta_t, tau)
                    # Network fits (ot_fit_pairs): K - 1 more targets per trajectory from the same row of the plan, on
                    # their own random stream (the trajectories are those of K = 1), with their end proteins
                    collect_p = getattr(self, '_pair_collect', None)
                    if collect_p is not None:
                        for _ in range(int(self.ot_fit_pairs) - 1):
                            u_x = self._pair_rng.random(N_sample) * cdf[:, -1]
                            m_x = np.minimum((cdf < u_x[:, None]).sum(axis=1), N_cells - 1)
                            collect_p.append(dict(src=current_indices, parent=next_indices, slot=alpha_indices,
                                                  a=t_idx, b=b, real=cell_idx[m_x], prot=pair_end(m_x)[0]))

                    # Timepoints missed by the sample inside the interval: proteins along the same flow
                    for k in range(t_idx + 1, b):
                        if d0_br is not None:
                            prot_modified[N_total * k + offset_init_s + np.arange(N_sample), ns:] = bridge_at(times[k] - time)
                            continue
                        prot_modified[N_total * k + offset_init_s + np.arange(N_sample), ns:] = prot_chrom_override(
                            prot_along(rate_src, prot_init, mode_init * c_src, mode_end[m_idx] * c_end, alpha_init, s1_s,
                                       delta_t, times[k] - time, d1_end=rate_end, alpha_b=alpha_b),
                            chrom_p, alpha_init, alpha_init if alpha_b is None else alpha_b, prot_init, delta_t,
                            times[k] - time)

                    kon_modified[next_indices] = self.modes[tgt]
                    rna_modified[next_indices, ns:] = vect_rna[tgt, ns:]
                    prot_modified[next_indices, ns:] = next_prot
                    prot_formodes[tgt, ns:] = next_prot
                    to_keep_for_update[tgt] = 1
                    sim_real_idx[next_indices] = tgt

                    # Re-assign alpha from the nearest old trajectory of the block (kon and proteins, match_kon_weight)
                    if prot_old_blk is not None:
                        # multiome: chromatin states (region levels of the real cells) in the matching too
                        ac_on = ac_old_blk is not None
                        d_match = match_distance(next_prot, kon_modified[next_indices, ns:], prot_old_blk, kon_old_blk,
                                                 self.match_kon_weight,
                                                 chrom=self._region_levels(tgt) if ac_on else None,
                                                 chrom_ref=self._region_levels(real_old_blk) if ac_on else None)
                        nearest = np.argmin(d_match, axis=1)
                        alpha_modified[b, alpha_indices] = alpha_old_blk[nearest]
                        if ac_on:
                            alpha_c_old[b, alpha_indices] = ac_old_blk[nearest]
                    elif alpha_pool is not None and next_t[s_idx][b] is not None:
                        alpha_modified[b, alpha_indices] = self._match_alpha(
                            alpha_pool, times[b], s_idx, next_prot, kon_modified[next_indices, ns:], G)
                        if alpha_c_old is not None:  # test set: from the alphas of the same states
                            alpha_c_old[b, alpha_indices] = self._init_alpha_c(alpha_modified[b, alpha_indices])

                offset += N_full[s_idx]

        if not growth_only and not observed.all():
            # Virtual states (timepoints a sample misses): copies of its previous observed state, proteins
            # along the flow inside an interval (above), copies before / after its observed times
            valid = valid_rows(observed, N_full)
            arrays = [rna_modified, kon_modified, sim_real_idx]
            fill_virtual(arrays, valid, T)
            fill_virtual([prot_modified], valid, T, inside=False)

        return prot_modified, prot_formodes, rna_modified, kon_modified, \
                alpha_modified, vect_samples_id_modified, R_opt_traj, to_keep_for_update

    @staticmethod
    def _weight_prob(n_iter):
        """Weight of the mixture posteriors in the basin costs at iteration n_iter (network term: 1 - weight_prob),
        0.95^(n_iter - 1) down to 0.1; the test set uses that of the last training iteration."""
        return max(.95 ** (n_iter - 1), .1)

    def _reg_factor(self, n_iter, context):
        """Factor of the entropic regularization of the OT: 0.1 at the last iteration (n_iter = max_iter) only when
        max_iter < min_n_loops (the regularization ramp then not completed), else 1; that of the last training
        iteration for the test set (context)."""
        if context is not None:
            return context['reg_factor']
        return 0.1 if (n_iter == self.max_iter and self.max_iter < self.min_n_loops) else 1.0

    def _alpha_pool(self, train, samples_id, train_sample_ids):
        """
        Training trajectories as a pool of (protein, kon, alpha) states per time, to give the test states
        the alpha of their nearest training state. train: dict of the saved training arrays (prot, kon_beta,
        alpha, times_data, samples_data, valid).
        """
        t = np.sort(np.unique(train['times_data']))
        T = len(t)
        shape = lambda a: np.asarray(a).reshape((T, -1) + np.shape(a)[1:])
        train_sample_ids = list(train_sample_ids)
        return dict(t=t, prot=shape(train['prot']), kon=shape(train['kon_beta']), alpha=np.asarray(train['alpha']),
                    slot_sample=np.asarray(train['samples_data']).reshape(T, -1)[0].astype(int),
                    valid=shape(train['valid']).astype(bool),
                    sample_map=[train_sample_ids.index(s) if s in train_sample_ids else 0 for s in samples_id])

    def _match_alpha(self, pool, t, s_idx, prot, kon, G):
        """Alpha of the nearest training state (match_distance on proteins and kon, as in training) at the time and
        sample of the states."""
        ns = self.n_stimuli
        k = min(int(np.argmin(np.abs(pool['t'] - t))), pool['alpha'].shape[0] - 1)
        rows = np.flatnonzero((pool['slot_sample'] == pool['sample_map'][s_idx]) & pool['valid'][k])
        if not len(rows):
            rows = np.flatnonzero(pool['valid'][k])
        d_match = match_distance(prot, kon, pool['prot'][k][rows, ns:], pool['kon'][k][rows, ns:], self.match_kon_weight)
        return pool['alpha'][k][rows[np.argmin(d_match, axis=1)]]

    def _traj_marginals(self, src_real, cell_idx, delta_t, reg, log_G, reg_ref=None):
        """
        Marginals (mu, nu) and unbalanced relaxation of the trajectory OT between source states and real cells. The
        target marginal is enforced with the exponent f = reg_m / (reg_m + reg) of the unbalanced Sinkhorn, fixed at
        every iteration at its value for reg_m = unbalanced_reg * log_G (log_G: typical excess cost of the batch, the
        scale of the cost) and reg = reg_ref (the entropic regularization of min_n_loops): reg_m follows the annealed
        reg, so that the relaxation does not vanish with it.
        """
        r = getattr(self, '_prolif_net_rate', None)
        if r is not None:
            # Rates of the interval: sources at its start (stimulus of the interval), targets at its end (their state)
            r_tgt = getattr(self, '_state_net_rate', None)
            r_tgt = r if r_tgt is None or len(r_tgt) != len(r) else r_tgt
            mu = np.exp(r[src_real] * delta_t / 2)
            nu = np.exp(-r_tgt[cell_idx] * delta_t / 2)
            mu, nu = mu / mu.sum(), nu / nu.sum()
        else:
            mu = np.ones(len(src_real)) / len(src_real)
            nu = np.ones(len(cell_idx)) / len(cell_idx)
        reg_m = None
        if self.unbalanced_reg:
            rm = self.unbalanced_reg * log_G
            if reg_ref is not None:
                rm *= reg / reg_ref  # f fixed at its value at min_n_loops
            reg_m = np.array([1e6, rm])
        return mu, nu, reg_m

    def _record_coupling(self, C, src_real, cell_idx, delta_t, reg, log_G, reg_ref, s_idx, t_from, t_to, top_k=50,
                         blocks=None):
        """
        Soft coupling of the final trajectories (same costs, marginals and transition constraint as the trajectory OT),
        kept sparse: the top_k targets of each source state; entries (real source cell, real target cell, mass), the
        mass of each state scaled to ~1 (batches of different sizes), summed later over duplicated states. With a
        transition constraint, the masses of the blocks of types of the full plan are kept (transition_flows).
        """
        mu, nu, reg_m = self._traj_marginals(src_real, cell_idx, delta_t, reg, log_G, reg_ref)
        P = self._solve_ot(mu, nu, C, reg, reg_m, blocks=blocks) * len(src_real)
        if blocks is not None:
            from ..inference.transition_constraint import block_masses
            st, tt, split, _, info = blocks
            self.transition_flows.append(dict(info, sample=s_idx, t_from=float(t_from), t_to=float(t_to),
                                              masses=block_masses(P, st, tt, len(split)), split=split))
        k = min(top_k, P.shape[1])
        cols = np.argpartition(-P, k - 1, axis=1)[:, :k]
        w = np.take_along_axis(P, cols, axis=1)
        keep = w > 1e-3 * np.maximum(w.max(axis=1, keepdims=True), 1e-300)
        rows = np.broadcast_to(np.arange(len(src_real))[:, None], cols.shape)
        self.couplings.append(dict(src=src_real[rows[keep]], tgt=cell_idx[cols[keep]], w=w[keep].astype(np.float32),
                                   sample=s_idx, t_from=float(t_from), t_to=float(t_to)))

    def _d1_traj(self, d=None, s_idx=None):
        """Protein rates (G,) of the fit_network trajectories: d1_eff = d0 d1 / (d0 + d1) without inference_mrnas_direct
        (trajectories on the modes: mean delay 1/d0 + 1/d1 of the mRNA-protein chain), d1 with it (explicit mRNA of the
        bridges). s_idx: rates of that sample (d_samples, refine_in_loop per condition)."""
        if d is None:
            d = self.d if self.d_samples is None or s_idx is None else self.d_samples[min(int(s_idx), len(self.d_samples) - 1)]
        if self.inference_mrnas_direct:
            return d[1].copy()
        return d[0] * d[1] / (d[0] + d[1])

    def _dilution(self, real_idx, state=False):
        """
        Protein relaxation of trajectory states with dilution at the birth rate b of their real cell (real_idx, -1:
        b = 0): dP/dt = d1 u - (d1 + b) P = (d1 + b)(c u - P). b over the interval that starts at the cell (source
        side), or with state at its own time (target side of the intervals, proteins at the time of the cell).
        Returns (rate d1 + b (N, G), factor c = g d1 / (d1 + b) (N, G), b (N,)) to use in place of (d1, 1) with the
        modes as targets, g = exp(rho beta b) the synthesis factor of growing cells (_growth, beta of the sample of the
        real cell); (d1, 1.0, None) exactly without dilution.
        """
        ns = self.n_stimuli
        d1 = self._d1_traj()[ns:]
        b = getattr(self, '_birth_rate', None)
        if state and getattr(self, '_state_birth_rate', None) is not None:
            b = self._state_birth_rate
        rs = getattr(self, '_real_sample_idx', None)
        if self.d_samples is not None and real_idx is not None and rs is not None:
            # Rates of each state's sample (refine_in_loop per condition), through the dilution form (b = 0 if none)
            real_idx = np.asarray(real_idx, dtype=int)
            per = np.stack([self._d1_traj(s_idx=k)[ns:] for k in range(len(self.d_samples))])
            d1 = np.where((real_idx >= 0)[:, None], per[rs[np.maximum(real_idx, 0)]], per.mean(axis=0)[None])
            bs = (np.where(real_idx >= 0, b[np.maximum(real_idx, 0)], 0.0) if self.protein_dilution and b is not None
                  else np.zeros(len(real_idx)))
            rate = d1 + bs[:, None]
            return rate, np.where(rate > 0, d1 / np.maximum(rate, 1e-300), 1.0) * self._growth(bs, real_idx), bs
        if not self.protein_dilution or b is None or real_idx is None:
            return d1, 1.0, None
        real_idx = np.asarray(real_idx, dtype=int)
        bs = np.where(real_idx >= 0, b[np.maximum(real_idx, 0)], 0.0)
        rate = d1[None, :] + bs[:, None]
        return rate, np.where(rate > 0, d1[None, :] / np.maximum(rate, 1e-300), 1.0) * self._growth(bs, real_idx), bs

    def _growth_betas_of(self, names):
        """Association beta (N,) of the depth factors with the birth rate of the samples names (estimate_cell_depth,
        per sample, else pooled)."""
        betas, pooled = getattr(self, 'growth_betas', {}), float(getattr(self, 'growth_beta_pooled', 0.0))
        return np.array([betas.get(str(u), pooled) for u in np.asarray(names)], dtype=float)

    def growth_kappas(self, samples):
        """kappa = rho beta (N,) of rows of sample indices samples (labels self._sample_names): synthesis factor
        g = exp(kappa b) of the proteins (depth_growth_share); 0 without dilution."""
        samples = np.asarray(samples, dtype=int)
        if not self.protein_dilution or not self.depth_growth_share:
            return np.zeros(len(samples))
        names = getattr(self, '_sample_names', None)
        labels = (np.asarray(names)[np.minimum(samples, len(names) - 1)] if names else np.full(len(samples), '0'))
        return float(self.depth_growth_share) * self._growth_betas_of(labels)

    def _growth(self, b, real_idx=None, samples=None):
        """Synthesis factor g = exp(rho beta b) (N, 1) of the proteins of rows of birth rates b (N,): mRNA content of
        growing cells, s1 per gene unchanged, beta of the sample of each row (real cells real_idx of the data, else
        sample indices samples); 1.0 without birth rates."""
        if b is None or np.size(b) == 0:
            return 1.0
        b = np.asarray(b, dtype=float)
        if not self.protein_dilution or not self.depth_growth_share:
            return np.ones((len(b), 1))
        cells = getattr(self, '_growth_beta_cells', None)
        if real_idx is not None and cells is not None:
            ri = np.asarray(real_idx, dtype=int)
            beta = np.where(ri >= 0, cells[np.maximum(ri, 0)], 0.0)
            return np.exp(float(self.depth_growth_share) * beta * b)[:, None]
        if samples is None:  # no sample of the rows (no factors of the cells): pooled beta
            return np.exp(float(self.depth_growth_share) * float(getattr(self, 'growth_beta_pooled', 0.0)) * b)[:, None]
        return np.exp(self.growth_kappas(samples) * b)[:, None]

    def mrna_dilution_on(self):
        """mRNA diluted at the birth rate of each cell: mrna_dilution, only with protein_dilution (same b)."""
        return bool(self.mrna_dilution and self.protein_dilution)

    def _mrna_dil_rate(self, d0, b):
        """mRNA relaxation rate of rows of birth rates b (N,): d0 + b with mrna_dilution, else d0 ((G,) or (N, G));
        the observed levels are unchanged (burst rate kz (d0 + b))."""
        if not self.mrna_dilution_on() or b is None or len(b) == 0:
            return d0
        return np.asarray(d0, dtype=float) + np.asarray(b, dtype=float)[:, None]

    def _prior_state_rate(self, attr='_birth_rate'):
        """Per-cell rate attr (birth or death, inference stimuli included) of the real cell of each trajectory state
        (traj_real_idx; 0 if none), or None if unavailable."""
        r, idx = getattr(self, attr, None), getattr(self, 'traj_real_idx', None)
        if r is None or idx is None or len(idx) != len(self.times_data):
            return None
        idx = np.asarray(idx, dtype=int)
        return np.where(idx >= 0, r[np.maximum(idx, 0)], 0.0)

    def _prior_state_birth(self):
        """Prior birth rate of each trajectory state, or None without dilution."""
        return self._prior_state_rate('_birth_rate') if self.protein_dilution else None

    STATE_RATES = ('state_birth', 'state_death', 'state_stim_birth', 'state_stim_death')

    def _state_stim_effects(self):
        """(birth part, death part) (T * N, n_stimuli) of the effects per unit of each inference stimulus on the real
        cell of each trajectory state (fit_birth_death_to_growth, or loaded for the simulations); (None, None) if
        unavailable."""
        b, d = getattr(self, 'state_stim_birth', None), getattr(self, 'state_stim_death', None)
        if b is not None and d is not None and len(b) == len(self.times_data):
            return np.asarray(b, dtype=float), np.asarray(d, dtype=float)
        out = []
        idx = getattr(self, 'traj_real_idx', None)
        for attr in ('_stim_birth', '_stim_death'):
            r = getattr(self, attr, None)
            if r is None or idx is None or len(idx) != len(self.times_data):
                return None, None
            idx = np.asarray(idx, dtype=int)
            out.append(np.where((idx >= 0)[:, None], r[np.maximum(idx, 0)], 0.0))
        return tuple(out)

    def _natural_proliferation(self, rows=None):
        """True when the proliferation MLP of the trajectory states rows (None: all) learns the natural rates: the
        inference stimuli have rate effects on them but are constant over their observed states (their effect cannot be
        learned); the simulations and the refine SDE then add their effects through the nearest trajectory state."""
        eb, ed = self._state_stim_effects()
        rows = slice(None) if rows is None else rows
        if not self.n_stimuli or eb is None or not (np.any(eb[rows]) or np.any(ed[rows])):
            return False
        u = self._state_stimuli()[1][rows][self._valid()[rows]]
        return bool(len(u) and np.all(np.ptp(u, axis=0) < 1e-12))

    def _state_stimuli(self):
        """(own, interval) (T * N, n_stimuli) values of the inference stimuli of each trajectory state, in schedule
        units: at its time, and over the interval that starts at it (next valid state of its slot, as the source rates
        of the intervals, _set_interval_rates)."""
        from ..inference.proliferations import interval_stimulus
        ns = self.n_stimuli
        valid = self.traj_valid if self.traj_valid is not None and len(self.traj_valid) == len(self.prot) else None
        own = np.asarray(self.prot, dtype=float)[:, :ns] / self.scale_proteins
        return own, interval_stimulus(self.prot, self.times_data, ns, valid=valid) / self.scale_proteins

    def fit_birth_death_to_growth(self, verb=True):
        """
        Birth and death rates of each trajectory state consistent with its net growth R_states (R_opt of the growth OT
        pass, or the prior net rates: use_recomputed_proliferation) and the closest to the prior rates of its real cell: the change of the net rate is shared in
        proportion to the prior birth and death (split_net_change), so that a non-dividing cell stays non-dividing.
        States without net growth (last time, no real cell) and those before the first observed time of their trajectory
        (virtual copies of growth 0) keep the prior. The rates include the effects of the inference
        stimuli (RATEk), learned by the proliferation MLP from its stimulus inputs. Sets the attributes STATE_RATES, used by
        refine_network_degradations (trajectories, network, d1 / d0, heads of the proliferation MLP) and saved for
        the simulations; prior rates (or None) when R_states is unavailable.
        """
        from ..tools.estimate_proliferation import split_net_change
        self.state_stim_birth = self.state_stim_death = None
        self.state_stim_birth, self.state_stim_death = self._state_stim_effects()  # of the real cells of the states
        b0, d0 = self._prior_state_rate('_birth_rate'), self._prior_state_rate('_death_rate')
        self.state_birth, self.state_death = b0, d0
        R = getattr(self, 'R_states', None)
        if not self.protein_dilution or b0 is None or d0 is None or R is None or len(R) != len(b0):
            if verb and self.protein_dilution and b0 is not None:
                print("[refine_network_degradations] No net growth of the states: prior birth and death rates kept")
            return
        R = np.asarray(R, dtype=float)
        T = len(np.unique(self.times_data))
        started = (np.cumsum(self._valid().reshape(T, -1), axis=0) > 0).ravel()
        ok = np.isfinite(R) & (np.asarray(self.traj_real_idx) >= 0) & started

        def fit(b, d, net):
            b, d = np.array(b, dtype=float), np.array(d, dtype=float)
            b[ok], d[ok] = split_net_change(b[ok], d[ok], net[ok] - (b[ok] - d[ok]))
            return b, d

        self.state_birth, self.state_death = fit(b0, d0, R)
        if verb:
            gap = np.abs(R[ok] - (b0[ok] - d0[ok]))
            print(f"[refine_network_degradations] Birth and death rates consistent with {self._growth_name()} "
                  f"({int(ok.sum())} states): "
                  f"birth {np.mean(b0[ok]):.4f} -> {np.mean(self.state_birth[ok]):.4f} h^-1, death "
                  f"{np.mean(d0[ok]):.4f} -> {np.mean(self.state_death[ok]):.4f} h^-1 (mean |R - prior net| "
                  f"{np.mean(gap):.4f} h^-1)")

    def _growth_name(self):
        """Name of the net growth of the states in the logs."""
        return 'R_opt' if self.use_recomputed_proliferation else 'the prior net rates'

    def _state_rates(self, any_dilution=False):
        """(birth, death) of each trajectory state: those of fit_birth_death_to_growth (or loaded for the simulations)
        when they match the states, else the prior of the real cells; (None, None) without dilution, unless
        any_dilution."""
        if not self.protein_dilution and not any_dilution:
            return None, None
        b, d = getattr(self, 'state_birth', None), getattr(self, 'state_death', None)
        if b is not None and d is not None and len(b) == len(self.times_data):
            return b, d
        return self._prior_state_rate('_birth_rate'), self._prior_state_rate('_death_rate')

    def save_state_rates(self, cardamom_dir):
        """Birth and death rates of the trajectory states (cardamomOT/data_state_rates.npz) for the simulations, with the
        association beta of the depth factors with the birth rate per sample (growth_beta_names / growth_beta_values)
        and pooled (growth_beta_pooled)."""
        path = os.path.join(cardamom_dir, 'data_state_rates.npz')
        arrs = {k: np.asarray(getattr(self, k)) for k in self.STATE_RATES if getattr(self, k, None) is not None}
        if arrs:
            betas = getattr(self, 'growth_betas', {})
            np.savez(path, growth_beta_names=np.array(list(betas), dtype=str),
                     growth_beta_values=np.array(list(betas.values()), dtype=float),
                     growth_beta_pooled=np.float64(getattr(self, 'growth_beta_pooled', 0.0)), **arrs)
        elif os.path.exists(path):
            os.remove(path)

    def load_state_rates(self, cardamom_dir):
        """Birth and death rates of the trajectory states saved by infer_network_simul (dilution of the simulations)."""
        path = os.path.join(cardamom_dir, 'data_state_rates.npz')
        if os.path.exists(path):
            with np.load(path) as f:
                for k in self.STATE_RATES:
                    setattr(self, k, f[k] if k in f else None)
                self.growth_betas = dict(zip(f['growth_beta_names'].tolist(), f['growth_beta_values'].tolist())) \
                    if 'growth_beta_names' in f else {}
                self.growth_beta_pooled = float(f['growth_beta_pooled']) if 'growth_beta_pooled' in f else 0.0

    def _sim_prot(self):
        """Trajectory proteins of the simulations and of the proliferation MLP: the unitary reference proteins of the
        refine SDE (prot_ref) when it used them, else self.prot."""
        ref = getattr(self, 'prot_ref', None)
        if ref is not None and len(ref) == len(self.prot):
            return np.asarray(ref, dtype=float)
        return np.asarray(self.prot, dtype=float)

    def save_prot_ref(self, cardamom_dir):
        """Unitary reference proteins of the simulations (cardamomOT/data_prot_ref.npy), removed when None. Own file:
        data_prot_simul.npy is the output of simulate_network, whose rows are not the trajectory states."""
        path = os.path.join(cardamom_dir, PROT_REF_FILE)
        if self.prot_ref is not None:
            np.save(path, np.asarray(self.prot_ref, dtype=float))
        elif os.path.exists(path):
            os.remove(path)

    def load_prot_ref(self, cardamom_dir):
        """Unitary reference proteins of the training trajectories saved by infer_network_simul (None if absent)."""
        path = os.path.join(cardamom_dir, PROT_REF_FILE)
        self.prot_ref = np.load(path) if os.path.exists(path) else None
        if self.prot_ref is None:
            print(f"[load_prot_ref] No {PROT_REF_FILE}: simulations from the trajectory proteins of fit_network")

    def load_chromatin(self, cardamom_dir):
        """Chromatin regions of the simulations (self.chromatin) from chromatin_simul.npz, if present; else (multiome)
        the chromatin network of the refinement (chromatin_network_simul.npz, load_chrom_net) with the regions of the
        mixture (chromatin_mixture.npz) and the real cells of the trajectory states (initial levels)."""
        path = os.path.join(cardamom_dir, 'chromatin_simul.npz')
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as f:
                self.chromatin = {k: f[k] for k in f.files}
            print(f"[CardamomOT] Chromatin regions of the simulations: {self.chromatin['w'].shape[1]} (chromatin_simul.npz)")
            return
        if not os.path.exists(os.path.join(cardamom_dir, 'chromatin_network_simul.npz')):
            return
        from ..multiome import load_chromatin_regions
        regions = load_chromatin_regions(cardamom_dir)
        if regions is None:
            return
        self.chrom_regions = regions
        self.load_chrom_net(cardamom_dir, simul=True)
        idx = os.path.join(cardamom_dir, 'data_traj_real_idx.npy')
        if getattr(self, 'traj_real_idx', None) is None and os.path.exists(idx):
            self.traj_real_idx = np.load(idx)
        print(f"[CardamomOT] Chromatin of the simulations: inferred network of {int(np.sum(self.chrom_net['fitted']))} "
              "regions (chromatin_network_simul.npz)")

    def save_chrom_net(self, cardamom_dir, simul=False):
        """Chromatin network (multiome) in chromatin_network.npz, or with simul that of the refinement with its speeds
        and scales per interval in chromatin_network_simul.npz; the file removed without a network."""
        path = os.path.join(cardamom_dir, 'chromatin_network_simul.npz' if simul else 'chromatin_network.npz')
        if self.chrom_net is None:
            if os.path.exists(path):
                os.remove(path)
            return
        extra = {} if not simul or self.chrom_kbar_t is None else dict(kbar_t=self.chrom_kbar_t,
                                                                         scale_t=self.chrom_scale_t)
        np.savez(path, modules=np.asarray(self.chrom_regions['modules'], dtype=str), **extra,
                 **{k: np.asarray(v) for k, v in self.chrom_net.items() if v is not None})

    def load_chrom_net(self, cardamom_dir, simul=False):
        """Chromatin network of save_chrom_net (simul: that of the refinement, with chrom_kbar_t, chrom_scale_t); False
        without the file."""
        path = os.path.join(cardamom_dir, 'chromatin_network_simul.npz' if simul else 'chromatin_network.npz')
        if not os.path.exists(path):
            return False
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        if 'modules' not in z:
            raise ValueError(f"{os.path.basename(path)} predates the chromatin modules: rerun the inference")
        if self.chrom_regions is not None and list(z.pop('modules')) != list(self.chrom_regions['modules']):
            raise ValueError(f"{os.path.basename(path)} and the modules of the mixture differ: rerun the inference")
        z.pop('modules', None)
        self.chrom_kbar_t, self.chrom_scale_t = z.pop('kbar_t', None), z.pop('scale_t', None)
        self.chrom_net = {k: (v.item() if v.ndim == 0 else v) for k, v in z.items()}
        return True

    def _state_birth(self, verb=False):
        """
        Birth rate of each trajectory state for the dilution in refine_network_degradations (trajectories, d1 refit):
        consistent with R_opt (fit_birth_death_to_growth), else the prior of its real cell. With b explicit in the
        refitted ODE, d1 stays a pure degradation rate. None without dilution.
        """
        b = self._state_rates()[0]
        if verb and b is not None:
            print(f"[refine_network_degradations] Dilution of the proteins: birth rate of the states, "
                  f"mean {np.mean(b):.4f} h^-1")
        return b

    def _birth_at_own_time(self, b):
        """Birth rate b (T * N,) of the trajectory states over the interval that starts at them, brought to their own
        time (end of the interval that reaches them: target side): stimulus of their time instead of that of their
        interval, through the effects per unit of their real cell; b itself without stimulus effects."""
        eb = self._state_stim_effects()[0]
        if b is None or eb is None or not self.n_stimuli or len(eb) != len(b) or len(self.prot) != len(b):
            return b
        own, itv = self._state_stimuli()
        k = min(eb.shape[1], own.shape[1])
        return np.maximum(np.asarray(b, dtype=float) + ((own[:, :k] - itv[:, :k]) * eb[:, :k]).sum(axis=1), 0.0)

    def _transition_blocks(self, s_idx, sample, src_real, cell_idx, t_from, t_to, vect_t, vect_samples_id, log_G,
                           reg_ref):
        """
        Transition constraint of an OT interval (inference.transition_constraint): (type of the sources, type of the
        targets, forward split P of the model of the types, exponent f_T, info), None without transitions for the sample
        or with transition_constraint_weight 0. Model: transitions of the sample over the interval (_transition_matrix,
        stimulus of the interval), net rate of each type = mean rate over the interval of its cells of the sample at
        t_from (_set_interval_rates). f_T = w log_G / (w log_G + reg_ref), fixed at every iteration as the target
        relaxation (penalty w log_G at reg_ref, then proportional to reg); the growth pass uses the penalty w log_G
        itself (_growth_log_mass), in the units of its source relaxation.
        """
        from ..inference.transition_constraint import forward_split
        w = float(self.transition_constraint_weight or 0.0)
        idx = getattr(self, '_transition_type_idx', None)
        Q_raw = self._transition_matrix(s_idx, t_to, clip=False)
        if not w or Q_raw is None or idx is None:
            return None
        Q = np.clip(Q_raw, 0.0, None)
        K = len(self._transition_type_labels)
        r = getattr(self, '_prolif_net_rate', None)
        ms = vect_samples_id == sample
        r_types = np.zeros(K)
        if r is not None:
            # Types absent at t_from (produced during the interval): their cells of the sample at the other times, else
            # of every sample at t_from, else of every cell
            for a in range(K):
                for ma in (ms & (vect_t == t_from) & (idx == a), ms & (idx == a), (vect_t == t_from) & (idx == a),
                           idx == a):
                    if ma.any():
                        r_types[a] = float(np.mean(r[ma]))
                        break
        f_T = 1.0 if np.isinf(w) else w * log_G / (w * log_G + reg_ref)
        base = self._transition_matrix(s_idx)
        # raw stimulus part (0 on the unknown rates)
        info = dict(rates=r_types, Q=Q, base=base, dt=t_to - t_from, penalty=w * log_G,
                    stim=np.nan_to_num(Q_raw - (0.0 if base is None else np.asarray(base, dtype=float))))
        return idx[src_real], idx[cell_idx], forward_split(Q, r_types, t_to - t_from), f_T, info

    def _ot_fraction_target(self, n_iter, context, key):
        """Target fraction of the target cells within reach of a source of the plans of the interval key at iteration
        n_iter (ot_fraction_final): the final one once the interval reached it (and for the test set, context); between
        the end of the annealed ramp and the end of the ramps of the transport (_otf_phases), geometric from its
        fraction at the end of the annealing to the final one. None: annealed regularization (ot_fraction_final None,
        the annealed ramp)."""
        if self.ot_fraction_final is None:
            return None
        f1 = float(self.ot_fraction_final)
        if context is not None or key in getattr(self, '_otf_plateau', ()):
            return f1
        m = max(int(self.min_n_loops), 1)
        a_end, c_end = getattr(self, '_otf_phases', (m, 2 * m))
        if n_iter <= a_end:
            return None
        f_m = getattr(self, '_otf_ramp_end', {}).get(key)
        if f_m is None or f_m <= f1:
            return f1
        u = min((n_iter - a_end) / max(c_end - a_end, 1), 1.0)
        return float(f_m ** (1 - u) * f1 ** u)

    @staticmethod
    def _fraction_step(pts, lt, lc0):
        """Next log(reg / typical excess) aiming at the log fraction lt: secant on the last two points (log reg ratio,
        log fraction) of pts (0.5 with a single point; held where the fraction no longer follows the regularization,
        slope below 0.05: target out of reach, e.g. ties of the costs), lc0 without any; steps of at most 4 in log,
        within [log 0.01, log 10] (the annealed endpoint ~0.03: never far colder, no underflow of the Sinkhorn)."""
        if not pts:
            return float(np.clip(lc0, np.log(0.01), np.log(10.0)))
        lc1, lf1 = pts[-1]
        slope = 0.5
        if len(pts) >= 2 and abs(lc1 - pts[-2][0]) > 1e-9:
            slope = (lf1 - pts[-2][1]) / (lc1 - pts[-2][0])
            if slope < 0.05:
                return float(np.clip(lc1, np.log(0.01), np.log(10.0)))
        slope = min(slope, 5.0)
        return float(np.clip(lc1 + (lt - lf1) / slope, max(lc1 - 4.0, np.log(0.01)), min(lc1 + 4.0, np.log(10.0))))

    def _solve_at_fraction(self, marginals, C, blocks, f_t, key, reg0, tmp, max_solves=2, tol=np.log(1.2)):
        """Trajectory plan whose mean fraction of the target cells within reach of a source is f_t (ot_fraction_final):
        log(reg / tmp) predicted by a secant on the history of the interval key, else from reg0, then corrected
        (at most max_solves Sinkhorn solves) until within a factor exp(tol); marginals(reg): (mu, nu, reg_m). Returns
        (plan, reg, fraction reached)."""
        hist = self.__dict__.setdefault('_otf_hist', {}).setdefault(key, [])
        lt = float(np.log(f_t))
        lc = self._fraction_step(hist, lt, np.log(max(reg0, 1e-300) / tmp))
        best = None
        for _ in range(max_solves):
            r = float(np.exp(lc) * tmp)
            mu, nu, reg_m = marginals(r)
            P = self._solve_ot(mu, nu, C, r, reg_m, blocks=blocks)
            lf = float(np.log(max(plan_targets(P) / C.shape[1], 1e-12)))
            hist.append((lc, lf))
            if best is None or abs(lf - lt) < abs(best[2] - lt):
                best = (P, r, lf)
            if abs(lf - lt) <= tol:
                break
            lc_next = self._fraction_step(hist, lt, lc)
            if abs(lc_next - lc) < 1e-9:  # out of reach: the closest plan
                break
            lc = lc_next
        del hist[:-4]
        self.__dict__.setdefault('_otf_reg', {})[key] = best[1] / tmp  # regularization of the plan kept
        return best[0], best[1], float(np.exp(best[2]))

    def _fraction_reg(self, key, reg, tmp):
        """Regularization of the last plan kept of the interval key (ot_fraction_final; reg without it): the final
        temperature, for the growth pass."""
        c = getattr(self, '_otf_reg', {}).get(key) if self.ot_fraction_final is not None else None
        return reg if c is None else float(c * tmp)

    def _solve_ot(self, mu, nu, C, reg, reg_m=None, blocks=None):
        """
        Entropic OT plan (unbalanced if reg_m is given), as POT (sinkhorn / sinkhorn_unbalanced, entropy relative to
        mu nu^T). The cost of each source row is shifted by its minimum c, so that the Gibbs kernel keeps an entry of 1
        per row (a row whose pairs all exceed ~745 reg would underflow to 0: Sinkhorn stopped at an early iterate, empty
        rows); the plan is unchanged, the source masses compensating exactly (unbalanced: mu exp(-c / reg_m[0]), since
        u = (mu / Kv)^f with f = reg_m[0] / (reg_m[0] + reg); the reference measure kept at mu nu^T). The rare remaining failures (numerical warnings, non-finite or empty rows,
        compensation out of range with a relaxed source marginal) are solved again in the log domain (_sinkhorn_log).
        blocks (_transition_blocks): Sinkhorn with the transition constraint (inference.transition_constraint, scaling
        form, log domain on failure); the same plan as POT's without it.
        """
        if blocks is not None and blocks[3] > 0:
            from ..inference.transition_constraint import sinkhorn_blocks, sinkhorn_blocks_log
            st, tt, split, f_T, _ = blocks
            P = sinkhorn_blocks(mu, nu, C, reg, reg_m, st, tt, split, f_T, tol=self.stopThr_init)
            if P is None:
                P = sinkhorn_blocks_log(mu, nu, C, reg, reg_m, st, tt, split, f_T, tol=self.stopThr_init)
            return P
        c_r = C.min(axis=1)
        Cc = C - c_r[:, None]
        numItermax = int(10000 / min(1, reg))
        P = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if reg_m is None:
                P = ot.bregman.sinkhorn(mu, nu, Cc, reg=reg, numItermax=numItermax, stopThr=self.stopThr_init)
            elif np.max(c_r) / reg_m[0] < 500:
                P = ot.unbalanced.sinkhorn_unbalanced(mu * np.exp(-c_r / reg_m[0]), nu, Cc, reg=reg, reg_m=reg_m,
                                                      c=mu[:, None] * nu[None, :], numItermax=numItermax,
                                                      stopThr=self.stopThr_init)
        numerical = any(k in str(w.message) for w in caught
                        for k in ('Numerical errors', 'divide by zero', 'overflow', 'invalid value'))
        if P is None or numerical or not np.all(np.isfinite(P)) or np.any(P.sum(axis=1) <= 0):
            P = _sinkhorn_log(mu, nu, C, reg, reg_m, tol=self.stopThr_init)
        return P

    def _growth_log_mass(self, C, src_real, delta_t, reg, log_G, t_from, t_to, sample=None, blocks=None):
        """
        Log mass gain of each source state over one interval (growth estimation of Waddington-OT,
        Schiebinger et al. 2019, Cell 176:928): the source marginal starts from the prior growth exp(R_prior·Δt)
        and is relaxed (growth_reg_source) while the target (observed cells) stays
        nearly hard; n_growth_iter times, source weights <- row marginals. The mean
        population growth is that of the prior (anchored on the proliferation_rates of the workbook, if given).
        Transition constraint (blocks): penalty transition_constraint_weight x log_G on the splits, not annealed, as the
        source relaxation growth_reg_source x log_G (their ratio sets how a composition of the targets off the model of
        the types is shared between the splits and the growth). sample is unused (kept for the call).
        """
        if blocks is not None and blocks[3] < 1.0:   # relaxed constraint (f_T = 1: exact split)
            lam = blocks[4]['penalty']
            blocks = blocks[:3] + (lam / (lam + reg),) + blocks[4:]
        N_src, N_tgt = C.shape
        r = getattr(self, '_prolif_net_rate', None)
        log_prior = r[src_real] * delta_t if r is not None else np.zeros(N_src)
        mu = np.exp(log_prior - log_prior.max())
        mu /= mu.sum()
        nu = np.ones(N_tgt) / N_tgt
        reg_m = np.array([self.growth_reg_source * log_G, 1e3 * log_G])  # target nearly hard, in the units of the cost
        for _ in range(max(1, self.n_growth_iter)):
            row = np.maximum(self._solve_ot(mu, nu, C, reg, reg_m, blocks=blocks).sum(axis=1), EPS)
            mu = row / row.sum()
        log_m = np.log(mu * N_src)  # relative gain: mean(exp(log_m)) = 1
        return log_m + np.log(np.mean(np.exp(log_prior)))

    def _traj_strata(self, data_rna, vect_t, vect_samples_id, times, samples_id):
        """
        Stratum label of each real cell, used to build balanced OT batches (source
        trajectories by their t0 cell, real target cells): cell types if provided, else
        k-means clusters of log1p(rna) per (sample, time) where cells are split into
        several batches. None = uniform batches.
        """
        _ct = getattr(self, '_strata_labels', None)
        if _ct is not None:
            return _ct
        if not self.n_strata_traj:
            return None
        ns = self.n_stimuli
        strata = np.zeros(len(vect_t), dtype=int)
        for s_idx, sample in enumerate(samples_id):
            for t_idx, t in enumerate(times):
                idx = np.flatnonzero((vect_t == t) & (vect_samples_id == sample))
                if len(idx) <= min(self.batch_size_traj, self.batch_size_traj_exp):
                    continue
                km = MiniBatchKMeans(n_clusters=min(self.n_strata_traj, len(idx)), n_init=3,
                                     random_state=task_seed(self.seed, 7, s_idx, t_idx))
                act = self.active_genes(s_idx)
                cols = np.arange(ns, data_rna.shape[1]) if act is None else np.flatnonzero(act[ns:]) + ns
                strata[idx] = km.fit_predict(np.log1p(data_rna[np.ix_(idx, cols)]))
        return strata

    def _effective_regulators(self, k):
        """Regulators a target fit must resolve among k candidates: the first fit (L1 at the QUT) selects ~s of them
        (s = max(network_bic_max_regulators, 2): the most regulators per target), which needs ~ s log k states,
        not k, and the refinement or the EBIC path refits its support only: min(k, max(s log k, largest first-fit
        support of a target so far, _support_max)); k without network_bic_max_regulators."""
        if k <= 1:
            return k
        if self.network_bic_max_regulators is None:
            return k
        s_max = max(self.network_bic_max_regulators, 2)
        return int(min(k, max(np.ceil(s_max * np.log(k)), getattr(self, '_support_max', 0))))

    def _note_support(self, fits):
        """Raise _support_max to the largest first-fit support (|theta| >= seuil_min_network_intensity) of a target in
        fits: the refinement then has that many edges, so the sub-samples never shrink below 10 states per edge."""
        ns = self.n_stimuli
        for f in fits:
            on = np.abs(np.nan_to_num(np.asarray(f[3], dtype=float)))[..., ns:] >= self.seuil_min_network_intensity
            if on.size:
                self._support_max = max(getattr(self, '_support_max', 0), int(on.sum(axis=-2).max()))

    def _n_params_per_target(self, active_cols, n_samples, apart=False):
        """Largest parameter count of one target-gene fit: effective regulators (_effective_regulators of the active
        ones) x network conditions + per-sample basals; apart (network conditions fitted apart): {condition: count}
        of the fits of each condition alone (its genes and samples)."""
        ns = self.n_stimuli
        if apart and self.sample_conditions is not None:
            cond = np.asarray(self.sample_conditions)
            out = {}
            for c in np.unique(cond):
                act = None if self.gene_mask is None else self.gene_mask[int(np.flatnonzero(cond == c)[0])]
                k_c = max((len(cols) if act is None else int(act[cols].sum())
                           for g, cols in enumerate(active_cols) if g >= ns and (act is None or act[g])), default=0)
                out[int(c)] = self._effective_regulators(k_c) + int(np.sum(cond == c))
            return out
        k_max = max((len(c) for c in active_cols[ns:]), default=0)
        n_cond = 1 if self.sample_conditions is None else int(np.max(self.sample_conditions)) + 1
        return self._effective_regulators(k_max) * n_cond + n_samples

    def _network_batch_size(self, n_params):
        """Network sub-sample size: network_batch_states_per_param states per parameter."""
        return max(1, int(np.ceil(self.network_batch_states_per_param * n_params)))

    def _fit_theta_averaged(self, fit_fn, times_vec, samples_vec, labels, n_params, valid=None):
        """
        Theta from fit_fn(sels) (one fit per sub-sample, run jointly) on sub-samples of
        _network_batch_size(n_params) trajectory states (at most half of them),
        stratified by (time, sample) and cell type (labels, if not None). Mean over
        disjoint sub-samples covering every state (at least network_min_batches, overlapping then); a single fit on
        every state with network_batches False.
        Returns (basal, inter, basal_tmp, inter_tmp).
        """
        sels = self._network_subsamples(times_vec, samples_vec, labels, n_params, valid=valid)
        fits = fit_fn(sels)
        self._last_fits = (len(samples_vec), sels, fits)  # sub-sample fits of this update (EBIC pruning)
        return self._mean_fit(fits)

    def _regulator_cap(self):
        """Hard cap of the regulators of each target after every network fit, before the EBIC pruning too
        (network_bic_max_regulators, ties of network_bic_tie): dict(max_regulators, tie), None when off or with
        hard_forcing_ref (structure imposed)."""
        if self.network_bic_max_regulators is None or self.hard_forcing_ref:
            return None
        return dict(max_regulators=int(self.network_bic_max_regulators), tie=self.network_bic_tie)

    def _cap_network(self, inter):
        """inter (G, G) or (n_samples, G, G) with each target restricted to its network_bic_max_regulators strongest
        regulators (cap_regulators: anchor and signed priors kept, not counted); per sample slice when the network
        conditions are fitted apart (network_condition_pen = 0, no mixed model), else on the largest |theta| over
        them."""
        from ..inference.network import cap_regulators
        cap = self._regulator_cap()
        if cap is None or inter is None or np.ndim(inter) not in (2, 3):
            return inter
        inter = np.array(inter, dtype=float, copy=True)
        G = inter.shape[-1]
        ref = None if self.ref_network is None else np.asarray(self.ref_network, dtype=float)
        apart = np.ndim(inter) == 3 and self.network_condition_pen == 0 and self._mixed_prior() is None
        for g in range(G):
            ref_g = None if ref is None else ref[:, g]
            cols = [inter[s, :, g] for s in range(inter.shape[0])] if apart else [inter[..., g]]
            capped = [cap_regulators(c, g, G, ref_g, self.seuil_min_network_intensity, cap['max_regulators'],
                                     cap['tie']) for c in cols]
            if apart:
                inter[:, :, g] = np.stack(capped)
            else:
                inter[..., g] = capped[0]
        return inter

    def _mean_fit(self, fits):
        """(basal, inter, basal_tmp, inter_tmp): mean of the fits on the sub-samples (NaN: condition absent from a
        sub-sample, see _network_subsamples); in inter (after the core fit and the refinement), the edges with |theta| <
        seuil_min_network_intensity set to 0 (absent edges for every use of the network; the next fit may bring them
        back), then each target capped at network_bic_max_regulators (_cap_network: the sub-sample fits may differ in
        their supports); inter_tmp (core fit, diagnostics) left as fitted. Their first-fit supports raise _support_max."""
        self._note_support(fits)
        out = [np.nanmean([f[i] for f in fits], axis=0) for i in range(4)]
        out[1] = np.where(np.abs(out[1]) < self.seuil_min_network_intensity, 0.0, out[1])  # NaN kept
        out[1] = self._cap_network(out[1])
        if len(fits[0]) > 5 and fits[0][5] is not None:  # mixed model
            self.mixed_z = np.mean([f[5][1] for f in fits], axis=0)
        return tuple(out)

    def _network_subsamples(self, times_vec, samples_vec, labels, n_params, valid=None):
        """Disjoint sub-samples (index arrays) of the network fits, see _fit_theta_averaged. n_params {condition:
        count} (conditions fitted apart): the sub-samples of each condition are drawn alone, as if it were inferred
        alone, and the k-th sub-sample holds the k-th one of every condition that has one. network_batches False: a
        single one, every state."""
        if isinstance(n_params, dict):
            cond_rows = np.asarray(self.sample_conditions)[np.asarray(samples_vec, dtype=int)]
            keep = np.ones(len(times_vec), bool) if valid is None else np.asarray(valid, dtype=bool)
            per_c, info = [], []
            for c, n_c in sorted(n_params.items()):
                if np.any(keep & (cond_rows == c)):
                    per_c.append(self._network_subsamples(times_vec, samples_vec, labels, n_c,
                                                          valid=keep & (cond_rows == c)))
                    info.append(self._net_batch_info)
            sels = [np.concatenate([s[k] for s in per_c if k < len(s)]) for k in range(max(len(s) for s in per_c))]
            self._net_batch_info = (int(np.mean([i[0] for i in info])), len(sels), int(sum(i[2] for i in info)))
            return sels
        # Virtual states (time not observed for their sample) are left out
        rows = np.arange(len(times_vec)) if valid is None else np.flatnonzero(valid)
        if not self.network_batches:  # one fit on every state
            self._net_batch_info = (len(rows), 1, len(rows))
            return [rows]
        times_vec, samples_vec = np.asarray(times_vec)[rows], np.asarray(samples_vec)[rows]
        labels = None if labels is None else np.asarray(labels)[rows]
        # At most half of the states per sub-sample (the quota of each (time, sample) group rounded up by
        # grouped_partition: one row per group taken off), at least network_min_batches sub-samples
        n_groups = len(np.unique(np.stack([times_vec, samples_vec], axis=1), axis=0))
        batch_size = min(self._network_batch_size(n_params), max(1, len(rows) // 2 - n_groups))
        # Disjoint sub-samples covering every state (at least network_min_batches, overlapping then)
        sels, _ = grouped_partition([times_vec, samples_vec], batch_size, None, labels,
                                    min_parts=max(int(self.network_min_batches), 1))
        sels = [rows[sel] for sel in sels]
        self._net_batch_info = (int(np.mean([len(sel) for sel in sels])), len(sels), len(times_vec))  # for the iteration log
        return sels

    def _model_learning_candidates(self):
        """Candidate families (phi, link, m) of the GRN sigma: model_learning_phi x model_learning_link, the Herbach type
        once per form of model_learning_herbach_form and Hill coefficient of model_learning_herbach_m (m = 0 for the
        other families)."""
        as_list = lambda v: [v] if isinstance(v, (str, int, float)) else list(v)
        links = [link_code(name) for name in as_list(self.model_learning_link)]
        if any(link != LINK_LOGISTIC for link in links):
            raise ValueError("model_learning_link: the network fit supports the logistic link only")
        out = []
        for link in links:
            for name in as_list(self.model_learning_phi):
                phi = phi_code(name)
                if not is_herbach(phi):
                    out.append((phi, link, 0.0))
                    continue
                for form in as_list(self.model_learning_herbach_form):  # forms of the Herbach type
                    out += [(herbach_code(form), link, float(m)) for m in as_list(self.model_learning_herbach_m)]
        return out

    def _herbach_thresholds(self, G_tot):
        """Threshold (G_tot,) of each gene as a regulator of Herbach targets, Pbar (lo + (1 - lo) x), lo = k_low / k_high
        and x the position of the threshold between the lowest and highest modes of its mixture kept, from
        herbach_threshold: None = the position of its central mode (with several, the one nearest to halfway), whose
        state then gives about half the effect of the regulator, so that an intermediate state is passed on to its
        targets, halfway (x = 0.5) with two modes (binary effect); a value = that position for every gene (0.5:
        halfway); [min, max] = the position of None clipped to [min, max]. Mean over the samples where the gene is
        active; Pbar / 2 for the stimuli."""
        a = np.asarray(self.a, dtype=float)
        a = a if a.ndim == 3 else a[None]
        x, bounds = self.herbach_threshold, None
        if x is not None and np.ndim(x) == 1:  # [min, max]: position from the modes, clipped
            if len(x) != 2 or float(x[0]) > float(x[1]):
                raise ValueError(f"herbach_threshold: None, a position or [min, max] with min <= max, not {x!r}")
            bounds, x = (float(x[0]), float(x[1])), None
        level = np.ones((a.shape[0], G_tot))  # (S, G): threshold / Pbar
        for s_idx in range(a.shape[0]):
            for g in range(G_tot):
                k = a[s_idx, :-1, g]
                lv = k[:1 + int(np.argmax(k))]  # modes kept (padding rows after the highest one)
                lo = lv[0] / max(lv[-1], EPS)
                if x is not None:
                    pos = float(x)
                elif len(lv) <= 2 or lv[-1] <= lv[0]:
                    pos = 0.5
                else:
                    mid = (lv[1:-1] - lv[0]) / (lv[-1] - lv[0])
                    pos = float(mid[np.argmin(np.abs(mid - 0.5))])
                if bounds is not None:
                    pos = min(max(pos, bounds[0]), bounds[1])
                level[s_idx, g] = lo + (1 - lo) * pos
        act = np.ones_like(level, dtype=bool) if self.gene_mask is None else \
            np.stack([self.active_genes(s_idx)[:G_tot] for s_idx in range(level.shape[0])])
        mean_level = np.array([level[act[:, g], g].mean() if act[:, g].any() else level[:, g].mean()
                               for g in range(G_tot)])
        th = self.scale_proteins * mean_level
        th[:self.n_stimuli] = self.scale_proteins / 2
        return th

    def _model_learning_window(self, min_n_loops):
        """(first, last + 1) iterations of the family selection of model_learning_grn: window of the base Herbach form
        [start, freeze) (freeze None: start + 3), then, with a second form in model_learning_herbach_form, the form
        window [freeze, 2 freeze - start) (_ml_window = (start, freeze, end))."""
        start = min_n_loops if self.model_learning_start is None else int(self.model_learning_start)
        freeze = start + 3 if self.model_learning_freeze is None else int(self.model_learning_freeze)
        end = 2 * freeze - start if len(self._herbach_forms()) > 1 else freeze
        self._ml_window = (start, freeze, end)
        return start, end

    def _herbach_forms(self):
        """phi codes of the forms of model_learning_herbach_form (base form first)."""
        forms = self.model_learning_herbach_form
        return [herbach_code(f) for f in ([forms] if isinstance(forms, str) else forms)]

    def _ml_windows_done(self, n_iter, freeze, last_ml):
        """True when the loop may stop: the selection windows are over (families fixed from freeze on) and the last
        selection was followed by model_learning_period iterations with the families it set."""
        period = max(int(self.model_learning_period or 1), 1)
        return n_iter >= freeze and (last_ml is None or n_iter - last_ml >= period)

    def _model_learning_due(self, n_iter, start, freeze):
        """True when the families are selected at iteration n_iter: every model_learning_period iterations from start,
        before freeze."""
        period = max(int(self.model_learning_period or 1), 1)
        return start <= n_iter < freeze and (n_iter - start) % period == 0

    def _reset_model_learning(self, G_tot):
        """Families of the targets at the start of fit_network: the single candidate if there is one (sigma forced for
        the whole pipeline, no selection), else identity if it is a candidate, else the Herbach candidate of m closest
        to START_M (lower m, then first form of model_learning_herbach_form on a tie), else the first candidate; kappa,
        Pbar and thresholds of the regulators; stimuli always identity."""
        from ..inference.sigma import set_family
        cands = self._model_learning_candidates()
        self.sigma_spec_grn = default_spec(G_tot, kappa=self.model_learning_kappa * self.scale_proteins,
                                           pbar=self.scale_proteins, thresh=self._herbach_thresholds(G_tot))
        herb = [c for c in cands if is_herbach(c[0])]
        ident = [c for c in cands if c[0] == PHI_IDENTITY]
        start = ident[0] if ident else min(herb, key=lambda c: (abs(c[2] - START_M), c[2])) if herb else cands[0]
        set_family(self.sigma_spec_grn, slice(None), start)
        self.sigma_spec_grn[:self.n_stimuli, SPEC_PHI] = PHI_IDENTITY
        self.sigma_spec_grn[:self.n_stimuli, SPEC_LINK] = LINK_LOGISTIC
        self._ml_theta, self._ml_thresh = {}, {}  # warm start of each fitted configuration: theta, edge thresholds
        self._ml_pending = {}  # candidate family and count of consecutive wins of each target
        self._ml_first = None  # family of each target at the end of the window of the base form
        self.model_learning_history = []

    def _sigma_bar(self, y_prot, ks, inter, basal, samples_id, samples_data, sigma_spec=None):
        """sigma (n, G_tot) at the states y_prot (position between the extreme modes of the sample of each row)."""
        kb = sigmoid_amplitudes(ks)
        kb = kb[np.searchsorted(np.asarray(samples_id), np.asarray(samples_data))] if np.ndim(ks) == 3 else kb[None]
        return sigmoid_target(self._kon_ref_per_sample(y_prot, ks, inter, basal, samples_id=samples_id,
                                                       samples_data=samples_data, sigma_spec=sigma_spec),
                              kb[..., 0], kb[..., 1])

    def _kon_read(self, y_prot, ks, inter, basal, samples_id, samples_data):
        """kon (n, G_tot) of the network at the states y_prot, between the bounds of the sigmoid of the sample of each
        row (stimuli columns: those of y_prot)."""
        ns = self.n_stimuli
        sig = self._sigma_bar(y_prot, ks, inter, basal, samples_id, samples_data)
        kb = sigmoid_amplitudes(ks)
        kb = kb[np.searchsorted(np.asarray(samples_id), np.asarray(samples_data))] if np.ndim(ks) == 3 else kb[None]
        kon = np.array(y_prot, dtype=float)
        kon[:, ns:] = (kb[..., 0] + (kb[..., 1] - kb[..., 0]) * sig)[:, ns:]
        return kon

    def _level_likelihoods(self, ks, vect_t, vect_samples_id, samples_id):
        """Log-likelihood (N, G_tot, M) of the counts of each cell at each level of its gene, up to a constant per cell
        and gene: log(pi / w), pi the posteriors of the mixture alone, w the level masses of its (sample, time) (mean
        posteriors); -inf beyond the levels of the gene. And the positions tau (N, G_tot, M) of the levels."""
        P = self.proba_init / np.maximum(self.proba_init.sum(axis=2, keepdims=True), EPS)
        N = len(P)
        cell_s = np.searchsorted(np.asarray(samples_id), vect_samples_id) if np.ndim(ks) == 3 else np.zeros(N, int)
        ks_c = np.asarray(ks, dtype=float)[cell_s] if np.ndim(ks) == 3 else np.asarray(ks, dtype=float)[None]
        M = min(P.shape[2], ks_c.shape[2])
        lev = self._n_levels(ks)
        lev = lev[cell_s] if np.ndim(ks) == 3 else lev[None]
        w = np.zeros((N, P.shape[1], M))
        for s in np.unique(cell_s):
            for t in np.unique(vect_t):
                rows = (cell_s == s) & (vect_t == t)
                if rows.any():
                    w[rows] = P[rows, :, :M].mean(axis=0)
        valid = np.arange(M)[None, None, :] < lev[..., None]
        loglik = np.where(valid, np.log(np.maximum(P[..., :M], 1e-300)) - np.log(np.maximum(w, 1e-6)), -np.inf)
        kb = sigmoid_amplitudes(ks_c)
        tau = np.broadcast_to(sigmoid_target(ks_c[..., :M], kb[..., :1], kb[..., 1:]), loglik.shape)
        return loglik, np.ascontiguousarray(tau)

    @staticmethod
    def _marginal_nll(sig, loglik, tau, kappa, code=0, mid=None, pairs=None, gates=None):
        """Negative log-likelihood (n, G_tot) of the counts under the network prior on the levels, -log sum_l
        exp(loglik_l) p(l | sigma), p(l | sigma) proportional to exp(-kappa KL(tau_l || sigma)) on the levels of the
        gene (Bernoulli of sigma with two levels, kappa = 1), or with the network cost of code (_prior_code, the prior
        of the basin updates; central modes mid (n, G_tot) for the ordinal cost); pairs (tau_a, tau_b, pi, mix) (n,
        G_tot, L): levels with one of two targets (_target_pairs_rows), at the soft-min of their costs (_two_target_terms).
        gates (n, G_tot, L) (multiome, gates of the levels): gate x the cost against the targets of sigma tau / gate."""
        from scipy.special import logsumexp
        sig_b = np.ascontiguousarray(np.broadcast_to(np.asarray(sig, dtype=float)[..., None], tau.shape)).ravel()
        mid_b = None if mid is None else np.broadcast_to(np.asarray(mid, dtype=float)[..., None], tau.shape).ravel()
        g_b = None if gates is None else np.ascontiguousarray(np.broadcast_to(gates, tau.shape), dtype=float).ravel()
        cost = lambda t: cost_any(sig_b, np.ascontiguousarray(t, dtype=float).ravel(), code, mid_b,
                                  gate=g_b).reshape(tau.shape)
        lam = np.asarray(kappa, dtype=float)[..., None]
        net = lam * cost(tau) if pairs is None else \
            NetworkModel._two_target_terms(lam, cost(pairs[0]), cost(pairs[1]), pairs[2], pairs[3])[0]
        logp = np.where(np.isfinite(loglik), -net, -np.inf)
        logp = logp - logsumexp(logp, axis=2, keepdims=True)
        return -logsumexp(loglik + logp, axis=2)

    def _family_score(self, fit, sels, spec, y_prot, y_samples, y_real, ks, sample_idx, learned=None):
        """Score (G_tot,) of each target on all the data: the mean fit (basal, inter) of a family, with the edge
        thresholds of spec, on every state of the sub-samples with a real cell, model_learning_score: 'marginal', negative log-likelihood of the counts of their real cells under the
        network prior on the levels (_marginal_nll); 'ce', data term of the network fit (fit_network_cost) against
        the expected levels under the
        current posteriors (the basin levels with one_hot_probas: Q function of the classification EM); mean per
        state. With model_learning_threshold_bic, + (k / 2) log N / N for the k learned edge thresholds of an exact
        Herbach target (N states): its kept edges whose thresholds the fits learned (learned (G_tot, G_tot)
        [target, regulator]: share of the sub-samples; the anchor of the refits keeps its threshold). The validation of
        the whole model is the test set."""
        rows = np.concatenate(sels)
        rows = rows[y_real[rows] >= 0]
        # States of the samples the fit has (a condition fitted apart may be absent from every sub-sample)
        rows = rows[np.isfinite(np.asarray(fit[0])[np.asarray(y_samples[rows], dtype=int)]).all(axis=1)]
        if not len(rows):
            return np.full(y_prot.shape[1], np.inf)
        sig = self._sigma_bar(y_prot[rows], ks, fit[1], fit[0], sample_idx, y_samples[rows], sigma_spec=spec)
        gates = self._gates_of(y_real[rows])  # multiome: targets of sigma, the gates weigh the costs
        if self.model_learning_score == 'marginal':
            marg, cells = self._ml_levels, y_real[rows]
            mid = self._central_modes(ks, self._n_central(ks))
            mid = mid[np.minimum(np.asarray(y_samples[rows], dtype=int), len(mid) - 1)]
            # Targets of the levels of each real cell (transitions with destination targets, chromatin)
            pairs = self._target_pairs_rows(cells, np.asarray(y_samples[rows], dtype=int), ks, marg[1][cells])
            nll = self._marginal_nll(sig, marg[0][cells], marg[1][cells], self._net_kappa[cells], self._prior_code(),
                                     mid, pairs, gates=self._level_gates_rows(cells, marg[1].shape[2], mixture=True))
        else:
            kb = self._ml_kb_cells
            soft = self.modes_soft if self.modes_soft_target is None else self.modes_soft_target
            tau = sigmoid_target(self._hard_targets() if self.modes_soft is None else soft, kb[..., 0], kb[..., 1])
            mid = self._central_modes(ks, self._n_central(ks))
            mid = mid[np.minimum(np.asarray(y_samples[rows], dtype=int), len(mid) - 1)]
            if self._prior_code() == 2 and not self.one_hot_probas and self.posteriors_soft is not None:
                # ordinal cost on the expected warped targets of the current posteriors (M-step)
                cells = y_real[rows]
                u1, u2 = self._warped_targets(self.modes[cells], cells, y_samples[rows], ks, lam=0.0)
                nll = ordinal_cost_w(*(np.ascontiguousarray(a, dtype=float).ravel() for a in (sig, u1, u2, mid))
                                     ).reshape(np.shape(sig))
                nll = nll if gates is None else nll * gates
            else:
                nll = cost_any(sig, tau[y_real[rows]], self._prior_code(), mid, gate=gates)
        score = nll.mean(axis=0)
        if self.model_learning_threshold_bic and self.herbach_threshold_sd and spec is not None:
            inter = np.asarray(fit[1], dtype=float)
            inter = np.nanmean(inter, axis=0) if inter.ndim == 3 else inter
            kept = np.abs(inter) >= self.seuil_min_network_intensity
            n_thr = kept.sum(axis=0) - np.diag(kept) if learned is None else np.sum(kept * learned.T, axis=0)
            exact = spec[:, SPEC_PHI] == PHI_HERBACH
            N = len(rows)
            score = score + np.where(exact, n_thr * 0.5 * np.log(N) / N, 0.0)
        return score

    def _select_sigma_families(self, fit_on_spec, sels, basal_start, inter_start, y_prot, y_samples, y_real,
                               ks, sample_idx, n_iter, verb=True):
        """
        Model learning of the GRN sigma at one network update, in two windows (_model_learning_window). Window of the
        base form [start, freeze): the candidates of the base Herbach form (first of model_learning_herbach_form, one
        per m) and the other phi families. Form window [freeze, end): each target compares its family at the end of
        the first window (base form, m*) with the other form at m* (and at the neighbours of m* in
        model_learning_herbach_m with model_learning_form_neighbours). The network is fitted with each configuration (same sub-samples, warm start from its
        last fit), each target is scored on all the data by its mean fit against the mixture alone (_family_score,
        with the BIC of the learned edge thresholds of the exact form), and changes family when an allowed one is
        better by model_learning_margin at two consecutive selections; the current family of each target sets sigma
        everywhere (trajectories, basins, simulations). Returns (basal, inter, basal_tmp, inter_tmp) assembled per
        target from the fit of its family; updates sigma_spec_grn.
        """
        from ..inference.sigma import set_family, family_index, family_name
        self._last_fits = (len(y_samples), sels, None)  # network assembled per target: pruned on each sub-sample
        ns = self.n_stimuli
        cands = self._model_learning_candidates()
        spec = self.sigma_spec_grn
        G, F = spec.shape[0], len(cands)
        cur = family_index(spec, cands)
        movable = np.zeros(G, dtype=bool)
        movable[ns:] = True
        start, freeze, end = getattr(self, '_ml_window', (0, n_iter + 1, n_iter + 1))
        forms = self._herbach_forms()
        second = n_iter >= freeze and len(forms) > 1
        if second and self._ml_first is None:  # start of the form window
            self._ml_first, self._ml_pending = cur.copy(), {}
        allowed = self._ml_allowed(cands, forms, second, G)
        # Configurations fitted: one family for every target, or (form window) the family of each target at the end of
        # the first window
        configs = [(f, np.full(G, f)) for f in range(F) if allowed[f, movable].any() and not (second and
                                                                                             int(cands[f][0]) == forms[0])]
        if second:
            if not self.model_learning_form_neighbours:  # each target at the second form of its own m*: two fits
                other = self._ml_first.copy()
                for g in range(G):
                    hit = np.flatnonzero(allowed[:, g] & (np.arange(F) != self._ml_first[g]))
                    other[g] = hit[0] if len(hit) else self._ml_first[g]
                configs = [('second', other)]
            configs.insert(0, ('first', self._ml_first.copy()))
        means, specs, scores, src = {}, {}, np.full((F, G), np.inf), {}
        for key, fam in configs:
            spec_c = self._candidate_spec(spec, movable & (cur != fam), self._ml_thresh.get(key))
            for g in np.flatnonzero(movable):
                set_family(spec_c, g, cands[fam[g]])
            b0, i0 = self._ml_theta.get(key, (basal_start, inter_start))
            fits = fit_on_spec(spec_c, b0, i0)(sels)  # learns the edge thresholds of the exact targets in spec_c
            means[key] = self._mean_fit(fits)
            self._ml_theta[key], self._ml_thresh[key], specs[key] = means[key][:2], edge_thresholds(spec_c).copy(), spec_c
            thr_fits = [np.isfinite(f[4]) for f in fits if f[4] is not None]  # thresholds learned per sub-sample
            sc = self._family_score(means[key], sels, spec_c, y_prot, y_samples, y_real, ks, sample_idx,
                                    learned=np.mean(thr_fits, axis=0) if thr_fits else None)
            for g in np.flatnonzero(movable):
                if allowed[fam[g], g]:
                    scores[fam[g], g], src[(fam[g], g)] = sc[g], key
        self._switch_families(cur, scores, movable, self._ml_pending)
        for g in np.flatnonzero(movable):
            set_family(spec, g, cands[cur[g]])
            edge_thresholds(spec)[g] = edge_thresholds(specs[src[(cur[g], g)]])[g]
        self.model_learning_history.append(dict(n_iter=n_iter, scores=scores.copy(), family=cur.copy(),
                                                window=int(second)))
        if verb:
            counts = ', '.join(f"{family_name(fam)}: {int(np.sum(cur[ns:] == f))}" for f, fam in enumerate(cands))
            print(f"[model_learning] iteration {n_iter} ({'form' if second else 'base form'} window): "
                  f"families of the targets {counts}")
            period = max(int(self.model_learning_period or 1), 1)
            if n_iter + period >= end:  # end of the last window: model of the rest of the inference
                print(f"[model_learning] selected at the end of the model learning (iteration {n_iter}): "
                      + ', '.join(f"gene {g} {family_name(cands[cur[g]])}" for g in np.flatnonzero(movable)))
        # Parameters of each target from the fit of its family
        out = [np.array(m, dtype=float, copy=True) for m in means[configs[0][0]]]
        for g in np.flatnonzero(movable):
            for i in range(4):
                out[i][..., g] = means[src[(cur[g], g)]][i][..., g]
        return tuple(out)

    def _ml_allowed(self, cands, forms, second, G):
        """Families allowed (F, G) for each target: window of the base form, every candidate but those of the other
        Herbach forms; form window, the family of the target at the end of the first window and the other forms at
        its m (and at the neighbours of its m in model_learning_herbach_m with model_learning_form_neighbours; none for
        a target of another phi)."""
        F = len(cands)
        allowed = np.zeros((F, G), dtype=bool)
        if not second:
            for f, (phi, _, _) in enumerate(cands):
                allowed[f] = not (is_herbach(phi) and int(phi) != forms[0])
            return allowed
        grid = sorted({float(m) for phi, _, m in cands if int(phi) == forms[0]})
        for g in range(G):
            f0 = self._ml_first[g]
            allowed[f0, g] = True
            phi0, _, m0 = cands[f0]
            if int(phi0) != forms[0] or not grid:
                continue
            i = int(np.argmin(np.abs(np.asarray(grid) - m0)))
            near = grid[max(0, i - 1):i + 2] if self.model_learning_form_neighbours else grid[i:i + 1]
            for f, (phi, _, m) in enumerate(cands):
                if int(phi) in forms[1:] and any(np.isclose(m, mm) for mm in near):
                    allowed[f, g] = True
        return allowed

    @staticmethod
    def _candidate_spec(spec, rows, thresh):
        """Copy of spec for a candidate family: the targets rows (not currently of that family) take the edge
        thresholds of its last fit (thresh, None: those of their regulators), the others keep theirs."""
        out = spec.copy()
        if thresh is None:
            reset_edge_thresholds(out, rows)
        else:
            edge_thresholds(out)[rows] = thresh[rows]
        return out

    def _switch_families(self, cur, scores, movable, pending):
        """Switches (in place) of the targets movable to their best family when it beats the current one by
        model_learning_margin at two consecutive selections (pending: candidate and count of each target)."""
        best = np.argmin(scores, axis=0)
        for g in np.flatnonzero(movable):
            gain = (scores[cur[g], g] - scores[best[g], g]) / max(abs(scores[cur[g], g]), EPS)  # 'marginal' may be < 0
            if best[g] != cur[g] and gain > self.model_learning_margin:
                prev = pending.get(g)
                pending[g] = (best[g], prev[1] + 1 if prev is not None and prev[0] == best[g] else 1)
                if pending[g][1] >= 2:
                    cur[g] = best[g]
                    del pending[g]
            else:
                pending.pop(g, None)

    def _init_em_targets(self, G_tot, vect_t, vect_samples_id, samples_id, times, ks, min_n_loops, compute_theta,
                         context, verb=True):
        """Soft targets and model learning of the GRN sigma at the start of the network inference. Returns
        (ramp_targets, model_learning, ml_start, ml_freeze)."""
        ns = self.n_stimuli
        # Soft targets (one_hot_probas = False): expected modes under the mixture posteriors, then updated by the network
        # (test set: those of the calibrated assignment, set by _assign_calibrated_basins)
        if context is None:
            self.modes_soft, self.posteriors_soft = None, None
            self.modes_target, self.modes_soft_target, self.level_targets = None, None, None
        self._traj_moves = None  # destination targets: moves of the trajectories of the real cells
        if self.transit_destination_targets and self.weight_network_distribution:
            raise ValueError("transit_destination_targets is not compatible with weight_network_distribution")
        if context is None and not self.one_hot_probas and self.proba_init is not None:
            self.posteriors_soft = self.proba_init / np.maximum(self.proba_init.sum(axis=2, keepdims=True), EPS)
            self.modes_soft = self.modes.copy()
            self.modes_soft[:, ns:] = self._posterior_modes(self.proba_init, ks, vect_samples_id, samples_id)[:, ns:]
        # Targets ramped from the EMD basins only when the network is fitted (training)
        ramp_targets = self.modes_soft is not None and compute_theta and context is None and len(times) > 1

        # Model learning of the GRN sigma (training): logistic until the selection window; a single candidate family is
        # forced from the first iteration, without selection
        model_learning = False
        ml_start, ml_freeze = 0, 0
        if self.model_learning_grn and compute_theta and context is None:
            self._reset_model_learning(G_tot)
            model_learning = len(self._model_learning_candidates()) > 1 and len(times) > 1
            if verb and not model_learning:  # a single candidate: forced for every target
                from ..inference.sigma import family_name
                print(f"[model_learning] family of every target: {family_name(self._model_learning_candidates()[0])}")
        if model_learning:
            ml_start, ml_freeze = self._model_learning_window(min_n_loops)
            if verb and ml_freeze > self.max_iter + 1:
                print(f"[model_learning] Warning: the selection windows end at iteration {ml_freeze}, after max_iter = "
                      f"{self.max_iter}: they are cut by max_iter")
            kb_cells = sigmoid_amplitudes(ks)
            kb_cells = kb_cells[np.searchsorted(np.asarray(samples_id), vect_samples_id)] if kb_cells.ndim == 3 \
                else kb_cells[None]
            # Scores 'ce' (current posteriors) and 'marginal' (likelihood of the counts at each level, kappa of the prior)
            if self.model_learning_score not in ('ce', 'marginal'):
                raise ValueError(f"model_learning_score: 'marginal' or 'ce', not {self.model_learning_score!r}")
            self._ml_kb_cells = kb_cells
            self._net_kappa = np.ones(self.proba_init.shape[:2])
            self._ml_levels = self._level_likelihoods(ks, vect_t, vect_samples_id, samples_id) \
                if self.model_learning_score == 'marginal' else None
        # Likelihoods and positions of the levels of the real cells for kappa_estimation = 'likelihood', and the precision
        # of the prior (updated by the basins)
        self._max_bound_now = None  # bound of the refinement corrections: refine_max_bound until the loop sets it
        self._support_max = 0  # largest first-fit support of a target (_effective_regulators), raised by every fit
        self._lev_cells = None
        self._cell_s = np.searchsorted(np.asarray(samples_id), vect_samples_id) if np.ndim(ks) == 3 else \
            np.zeros(len(vect_samples_id), int)  # sample of each real cell
        if self.kappa_estimation == 'likelihood':
            self._lev_cells = getattr(self, '_ml_levels', None) if model_learning and \
                getattr(self, '_ml_levels', None) is not None else \
                self._level_likelihoods(ks, vect_t, vect_samples_id, samples_id)
            if getattr(self, '_net_kappa', None) is None or len(self._net_kappa) != len(self.proba_init):
                self._net_kappa = np.ones(self.proba_init.shape[:2])
        return ramp_targets, model_learning, ml_start, ml_freeze

    def _update_basins(self, kon_vector_formodes, to_keep_for_update, vect_t, vect_samples_id, times, samples_id,
                       ks, n_iter, kov_cell_mask=None, weight_prob=None, it_shift=0, freeze_u=False, freeze_c=False):
        """E-step: basins, modes and (one_hot_probas = False) soft posteriors of the real cells given the kon
        kon_vector_formodes predicted by the network on their proteins; it_shift: shift of the iteration of the OT
        (loop_trajectories), for the schedule of the gene weights. freeze_u (GRN frozen): the basins of the genes
        without regions kept, those of the genes with regions at their current states of u (the chromatin states
        reassigned); freeze_c (chromatin network frozen): the chromatin states of the joint basins kept."""
        ns, G_tot = self.n_stimuli, kon_vector_formodes.shape[1]
        # --- Update modes ---
        n_cells = self.proba_init.shape[0]
        # The weight of the network increases slowly because it aims to get the right attribution given probabilities that are close
        weight_prob = self._weight_prob(n_iter) if weight_prob is None else weight_prob

        # Mode amplitudes and number of levels of each real cell's sample (per-sample mixtures: each sample has its
        # own levels and masses, its cells are assigned apart)
        cell_s = np.searchsorted(np.asarray(samples_id), vect_samples_id)
        ks_cells = ks[cell_s] if ks.ndim == 3 else None
        lev_cells = self._n_levels(ks)[cell_s] if ks.ndim == 3 else np.broadcast_to(self._n_levels(ks), (n_cells, G_tot))
        groups_s = [cell_s == s for s in range(len(samples_id))] if ks.ndim == 3 else [np.ones(n_cells, bool)]
        # Genes of each real cell's condition (select_genes_per_condition): the others keep their single mode
        act_cells = self.cell_gene_mask(cell_s)

        def assign_basins(mu, nu, dist, dist_soft, groups=None):
            # Target masses nu: EMD basins (forcing), and the posteriors updated by the network (one_hot_probas = False)
            return self._assign_from_costs(mu, nu, dist, dist_soft, groups=groups)

        # Network prior on the levels (fit_network_cost, coherent EM), central modes, and schedule of the gene weights of
        # the EMD basins
        code_b = self._prior_code()
        mids_b = self._central_modes(ks, max(len(groups_s), 1)) if code_b == 2 else None
        if self.kappa_estimation not in ('moments', 'likelihood'):
            raise ValueError(f"kappa_estimation must be 'moments' or 'likelihood', got {self.kappa_estimation!r}")
        lev_b = getattr(self, '_lev_cells', None)
        kappa_ml = self.kappa_estimation == 'likelihood' and lev_b is not None and len(lev_b[0]) == n_cells
        u_b = self._schedule_u(n_iter + it_shift)

        # Targets of the levels other than their positions: destination targets of the transitions
        tgt_on = self.transit_destination_targets
        # Multiome: joint states (u, c) of the genes with regions, gates of the network targets (precision kappa)
        joint, gates_b = self.joint_states or {}, self._gates_now()
        if joint and len(groups_s) > 1:
            raise ValueError("multiome: per-sample mixtures are not handled")

        def basin_costs(proba, keep, kappa, kl, wg, pairs=None):
            # EMD basins: network term ramped (weight_prob) and weighted per gene, as a label set by the network
            # would lock in; soft posteriors: network term at full weight (E-step), so that the cells whose counts
            # do not discriminate the modes follow the network instead of the mean of their time. pairs (C_a, C_b,
            # pi, mix): levels with one of two targets, at the soft-min of their costs, with the posterior weight of
            # the second target at each weight
            log_p = -np.log(proba)
            lam_e = (1 - weight_prob) * keep * kappa * wg
            net_e, b_e = (lam_e * kl, None) if pairs is None else self._two_target_terms(lam_e, *pairs)
            dist = np.clip(log_p + net_e, 0, 100)
            if self.one_hot_probas:
                return dist, None, b_e, None
            lam_s = keep * kappa
            net_s, b_s = (lam_s * kl, None) if pairs is None else self._two_target_terms(lam_s, *pairs)
            return dist, np.clip(log_p + net_s, 0, 100), b_e, b_s

        def joint_assign(g, J, indices, t_i, obj_i, kappa_i, mid_g, hold=None):
            # Joint states (u, c), state l M + m: EMD of the joint posteriors under pi_t(u) pi_t(c), network term of each
            # state weighted by the gate of its chromatin (gate x C(sigma, u), u = RNA position / gate); hold (n_i, M)
            # bool: chromatin states allowed (shared regions at the states of their first gene)
            post = np.asarray(J['post'][indices], dtype=float)
            n_i, L, M = post.shape
            l_s = obj_i.shape[1]
            vflat, gflat = J['view'].ravel(), np.tile(J['gate'], L)
            P = np.maximum(post.reshape(n_i, L * M), 1e-300)
            t_c = vect_t[indices]
            pi_t = self._joint_masses(J, t_i) if t_i is not None else np.sum(
                [self._joint_masses(J, t) * np.mean(t_c == t) for t in np.unique(t_c)], axis=0)
            nu = self._target_masses(P, pi_t)
            groups = self._joint_groups(J)
            if groups is not None:  # likelihoods of the states: the network distributes the cells within a transition
                P = P / np.maximum(np.stack([self._joint_masses(J, t) for t in t_c]), EPS)
            P = P / np.max(P, axis=1, keepdims=True)
            obj_j = obj_i[:, vflat]
            kon_i = kon_vector_formodes[indices, g]
            gates = np.broadcast_to(gflat, (n_i, L * M))
            kl, wg = self._mode_network_cost(kon_i, obj_j, code_b, mid_g, u_b, gates)
            pos = sigmoid_target(obj_j, obj_j[:, :1], obj_j.max(axis=1, keepdims=True))
            tp = self._joint_target_pairs(g, J, pos, np.flatnonzero(indices)) if tgt_on else None
            cost_to = lambda t: self._target_cost(kon_i, obj_j, t, code_b, mid_g, gates)
            pairs = None if tp is None else (cost_to(tp[0]), cost_to(tp[1])) + tp[2:4]
            dist, dist_soft, b_e, b_s = basin_costs(P, to_keep_for_update[indices, None], kappa_i[:, None], kl, wg,
                                                    pairs)
            anc = None if self._chrom_anc is None else self._chrom_anc[indices][:, J['regions']]
            if freeze_u or freeze_c:  # one coordinate of the joint states held at the current state of each cell
                cur = np.asarray(J['basin_u' if freeze_u else 'basin_c'], dtype=int)[indices]
                nu2 = nu.reshape(L, M) + 1e-12
                if freeze_u:  # masses of the chromatin states given u, on the cells of each state of u
                    nu = ((np.bincount(cur, minlength=L) / n_i)[:, None] * nu2 / nu2.sum(axis=1, keepdims=True)).ravel()
                    allowed = np.arange(L)[None, :, None] == cur[:, None, None]
                else:  # masses of the states of u given the chromatin, on the cells of each chromatin state
                    nu = (nu2 / nu2.sum(axis=0, keepdims=True) * (np.bincount(cur, minlength=M) / n_i)[None, :]).ravel()
                    allowed = np.arange(M)[None, None, :] == cur[:, None, None]
                held = np.where(np.broadcast_to(allowed, (n_i, L, M)).reshape(n_i, L * M), 0.0, 1e4)
            else:
                held = None
            if hold is not None:  # shared regions held: masses of the allowed states, their mean posterior
                ok_s = np.broadcast_to(hold[:, None, :], (n_i, L, M)).reshape(n_i, L * M)
                Pc = post.reshape(n_i, L * M) * ok_s
                Pc = Pc / np.maximum(Pc.sum(axis=1, keepdims=True), 1e-300)
                nu = Pc.mean(axis=0) + 1e-12
                nu = nu / nu.sum()
                h_cost = np.where(ok_s, 0.0, 1e4)
                held = h_cost if held is None else held + h_cost
            if anc is not None and np.isfinite(anc).any():  # chromatin of the ancestors: -log of its transition prior
                prior = np.ones((n_i, M))
                for k_r in range(anc.shape[1]):
                    a_r = anc[:, k_r:k_r + 1]
                    lvl = J['combos'][:, k_r][None, :]
                    prior *= np.where(np.isfinite(a_r), np.where(lvl == 1, a_r, 1.0 - a_r), 1.0)
                c_anc = np.tile(-np.log(np.maximum(prior, 1e-12)), (1, L)) * to_keep_for_update[indices, None] * \
                    float(getattr(self, '_chrom_ramp', 1.0))
                dist = np.clip(dist + (1 - weight_prob) * c_anc, 0, 100)
                if dist_soft is not None:
                    dist_soft = np.clip(dist_soft + c_anc, 0, 100)
            if held is not None:
                dist = dist + held
                dist_soft = None if dist_soft is None else dist_soft + held
            idx, probs = assign_basins(np.ones(n_i) / n_i, nu, dist, dist_soft, groups=groups)
            rows, vb = np.arange(n_i), vflat[idx]
            to_view = np.eye(l_s)[vflat]  # (L M, l_s)
            modes_i = obj_i[rows, vb]
            p_view = None if probs is None else probs @ to_view
            soft_i = modes_i if probs is None else (p_view * obj_i).sum(axis=1)
            gate_h = J['gate'][idx % M]
            gate_s = gate_h if probs is None else probs @ gflat
            # Gates of the levels of the RNA grid under the posteriors of the targets (soft targets of sigma)
            w_lv = probs if probs is not None else post.reshape(n_i, -1) / \
                np.maximum(post.reshape(n_i, -1).sum(axis=1, keepdims=True), EPS)
            gate_lv = self._joint_level_gates(J, w_lv)
            tgt = None
            if tgt_on:  # kon of the target of each joint state; per level of the RNA grid, its mean over the states
                def target_levels(b):
                    tau = pos if tp is None else np.where(tp[3], b * tp[1] + (1 - b) * tp[0], tp[0])
                    return obj_j[:, :1] + tau * (obj_j.max(axis=1, keepdims=True) - obj_j[:, :1])
                lev_e = target_levels(b_e)
                lev_t = lev_e if b_s is None else target_levels(b_s)
                t_h = lev_e[rows, idx]
                t_s = t_h if probs is None else (probs * lev_t).sum(axis=1)
                wts = probs if probs is not None else post.reshape(n_i, -1) / \
                    np.maximum(post.reshape(n_i, -1).sum(axis=1, keepdims=True), EPS)
                den = wts @ to_view
                lev_v = np.where(den > EPS, ((wts * lev_t) @ to_view) / np.maximum(den, EPS), obj_i)
                tgt = (t_h, t_s, lev_v)
            return vb, modes_i, soft_i, p_view, gate_h, gate_s, tgt, idx, gate_lv

        def run_main_loop_for_gene(g, temporal=self.temporal_basins, hold=None):
            J = joint.get(g)
            l_max = int(lev_cells[:, g].max())
            obj = np.zeros((n_cells, l_max), dtype=float)
            obj[:, :] = ks_cells[:, g, :l_max] if ks_cells is not None else ks[g, :l_max][None, :]
            # Distance network / mode on kon: weakly separated genes keep a weak network term against the posteriors
            tmp_basins = np.zeros(n_cells, dtype=np.int8)
            tmp_modes = np.zeros_like(self.modes[:, g])
            act = np.ones(n_cells, bool) if act_cells is None else act_cells[:, g]
            tmp_modes[~act] = obj[~act, 0]
            tmp_soft = tmp_modes.copy()  # expected mode under the updated posteriors (one_hot_probas = False)
            tmp_post = np.zeros((n_cells, l_max))  # updated posteriors (one_hot_probas = False)
            tmp_post[~act, 0] = 1.0
            kappa = np.ones(n_cells)
            # Destination targets: kon of the basin, under the posteriors, and of each level (the levels by default)
            tmp_tgt, tmp_tgt_soft, tmp_levt = (None, None, None) if not tgt_on else \
                (np.full(n_cells, np.nan), np.full(n_cells, np.nan), obj.copy())
            # multiome: gates (hard, soft) and states (chromatin, u) of the joint basins
            tmp_gate = None if J is None else (self.cell_gates[:, g].copy(), self.cell_gates_soft[:, g].copy(),
                                               np.array(J['basin_c'], dtype=int), np.array(J['basin_u'], dtype=int),
                                               self._level_gates[g].copy())
            for s, in_s in enumerate(groups_s):
                in_s = in_s & act
                if not in_s.any():
                    continue
                l_s = int(lev_cells[in_s, g][0])  # levels of the sample
                grp = self._transit_level_groups(g, s, l_s)  # transitions: masses of the modes and transitions only
                # Precision kappa of the network prior on the levels (more than two levels): exp(-kappa KL(tau_l ||
                # sigma)) has a width ~ sigma (1 - sigma) / kappa, flat for kappa = 1 (the Bernoulli prior of two
                # modes) while a cell predicted at sigma lies at the level sigma; kappa by moment matching on the
                # reached cells of the sample, mean sigma (1 - sigma) / mean E_q[(level - sigma)^2] (EM update of the
                # precision of the prior: second moment under the posteriors q, one_hot_probas = False; (basin
                # level - sigma)^2 otherwise, CEM). Euclidean prior exp(-2 kappa (level - sigma)^2), of variance
                # 1 / (4 kappa): kappa = 1 / (4 mean E_q[(level - sigma)^2]); in general exp(-kappa C) is locally
                # Gaussian of variance 1 / (kappa C''), C'' the curvature of the cost (cost_curvature): kappa = mean
                # (1 / C'') / mean E_q[(level - sigma)^2]; for every gene, two levels included (kappa_estimation)
                sel = in_s & (to_keep_for_update > 0)
                mid_g = -1.0 if mids_b is None else float(mids_b[min(s, len(mids_b) - 1), g])
                if l_s > 1 and sel.sum() > 1:  # every gene of two levels or more, Bernoulli ones included
                    o = obj[sel, :l_s]
                    lo, hi = o[:, 0], o.max(axis=1)
                    sig = sigmoid_target(kon_vector_formodes[sel, g], lo, hi)
                    # Multiome: targets of sigma (RNA position / gate) and deviations weighted by the gates (prior
                    # exp(-kappa g C(sigma, u)), local variance 1 / (kappa g C'')), on the open cells
                    gc = gates_b[sel, g] if (J is not None and gates_b is not None) else None

                    def lev_gates(src):
                        out_g = np.ones((int(sel.sum()), l_s))
                        A = src[g][sel]
                        out_g[:, :min(l_s, A.shape[1])] = A[:, :l_s]
                        return out_g
                    if self.posteriors_soft is None:
                        t_h = sigmoid_target(self._hard_targets()[sel, g], lo, hi)
                        dev2 = (t_h - sig) ** 2 if gc is None else gc * (gated_targets(t_h, gc) - sig) ** 2
                    else:
                        q = self.posteriors_soft[sel, g, :l_s]
                        o_t = o if self.level_targets is None else self.level_targets[sel, g, :l_s]
                        tau_l = sigmoid_target(o_t, lo[:, None], hi[:, None])
                        q_n = np.maximum(q.sum(axis=1), EPS)
                        if gc is not None:
                            gl_ = lev_gates(self._level_gates)
                            tau_l, q = gated_targets(tau_l, gl_), q * gl_
                        dev2 = (q * (tau_l - sig[:, None]) ** 2).sum(axis=1) / q_n
                    ok = np.ones(len(sig), bool) if gc is None else gc > GATE_MIN
                    if kappa_ml:  # maximum likelihood of the counts under the prior at the current sigma
                        tau_l = sigmoid_target(o, lo[:, None], hi[:, None])
                        C = cost_any(np.repeat(sig[:, None], l_s, axis=1), tau_l, code_b, np.full(tau_l.shape, mid_g),
                                     gate=None if gc is None else lev_gates(self._level_gates_mix))
                        kappa[in_s] = self._kappa_ml(self._lev_cells[0][sel, g, :l_s], C)
                    elif ok.any():
                        num = np.mean(1.0 / cost_curvature(sig[ok], code_b, np.full(int(ok.sum()), mid_g)))
                        kappa[in_s] = float(np.clip(num / max(np.mean(dev2[ok]), EPS), 1.0,
                                                    self.grid_network_precision_max))
                # One EMD per (sample, time) with temporal_basins, else per sample, on the levels and masses of the sample
                for t_i in (times if temporal else [None]):
                    indices = in_s & (vect_t == t_i) if temporal else in_s
                    n_i = int(indices.sum())
                    if not n_i:
                        continue
                    if J is not None:  # multiome: EMD on the joint states (u, c) of the gene
                        jr = joint_assign(g, J, indices, t_i if temporal else None, obj[indices, :l_s],
                                          kappa[indices], mid_g, hold=None if hold is None else hold[indices])
                        tmp_basins[indices], tmp_modes[indices], tmp_soft[indices] = jr[0], jr[1], jr[2]
                        if jr[3] is not None:
                            tmp_post[indices, :l_s] = jr[3]
                        tmp_gate[0][indices], tmp_gate[1][indices] = jr[4], jr[5]
                        M_c = len(J['gate'])
                        tmp_gate[2][indices], tmp_gate[3][indices] = jr[7] % M_c, jr[7] // M_c
                        tmp_gate[4][indices] = jr[8]
                        if tgt_on:
                            tmp_tgt[indices], tmp_tgt_soft[indices], tmp_levt[indices, :l_s] = jr[6]
                        continue
                    proba_i = self.proba_init[indices, g, :l_s].copy()
                    pi_t = self._pi_at(g, t_i, s) if temporal else np.sum(
                        [self._pi_at(g, t, s)[:l_s] * np.sum((vect_t == t) & in_s) / n_i for t in times], axis=0)
                    nu = self._target_masses(proba_i, pi_t)
                    if grp is not None:  # likelihood of the levels: the network distributes the cells within a transition
                        proba_i /= self._level_masses_cells(g, s, vect_t[indices], l_s)
                    proba_i /= np.max(proba_i, axis=1, keepdims=True)
                    obj_i = obj[indices, :l_s]
                    mu = np.ones(n_i) / n_i
                    kl, wg = self._mode_network_cost(kon_vector_formodes[indices, g], obj_i, code_b, mid_g, u_b)
                    tp = self._level_target_pairs(g, obj_i, grp, np.flatnonzero(indices)) if tgt_on else None
                    cost_to = lambda t: self._target_cost(kon_vector_formodes[indices, g], obj_i, t, code_b, mid_g)
                    pairs = None if tp is None else (cost_to(tp[0]), cost_to(tp[1])) + tp[2:4]
                    dist, dist_soft, b_e, b_s = basin_costs(proba_i, to_keep_for_update[indices, None],
                                                            kappa[indices, None], kl, wg, pairs)
                    idx, probs = assign_basins(mu, nu, dist, dist_soft, groups=grp)
                    tmp_basins[indices] = idx
                    tmp_modes[indices] = obj_i[np.arange(n_i), idx]
                    tmp_soft[indices] = tmp_modes[indices] if probs is None else (probs * obj_i).sum(axis=1)
                    if probs is not None:
                        tmp_post[indices, :l_s] = probs
                    if tgt_on:  # kon of the target of each level, of the basin and under the posteriors
                        def target_levels(b):
                            if tp is None:
                                return obj_i.copy()
                            tau = np.where(tp[3], b * tp[1] + (1 - b) * tp[0], tp[0])
                            return obj_i[:, :1] + tau * (obj_i.max(axis=1, keepdims=True) - obj_i[:, :1])
                        lev_e = target_levels(b_e)
                        lev_t = lev_e if b_s is None else target_levels(b_s)
                        tmp_tgt[indices] = lev_e[np.arange(n_i), idx]
                        tmp_tgt_soft[indices] = tmp_tgt[indices] if probs is None else (probs * lev_t).sum(axis=1)
                        tmp_levt[indices, :l_s] = lev_t
            if tgt_on:  # cells without update: their basin and expected mode
                tmp_tgt = np.where(np.isnan(tmp_tgt), tmp_modes, tmp_tgt)
                tmp_tgt_soft = np.where(np.isnan(tmp_tgt_soft), tmp_soft, tmp_tgt_soft)
            return tmp_basins, tmp_modes, tmp_soft, tmp_post, kappa, (tmp_tgt, tmp_tgt_soft, tmp_levt), tmp_gate
        # Genes updated: with the GRN frozen, only the chromatin states of the genes with regions
        upd = [g for g in range(ns, G_tot) if not (freeze_u and (joint.get(g) is None or freeze_c))]
        # Threads (deterministic assignments, read-only on the model): processes would serialise the whole model for
        # every gene; BLAS on one thread per call meanwhile
        # Shared regions (multiome): updated with their first gene, the other genes held at its new states
        follow = self._shared_followers()
        first = [g for g in upd if g not in follow]
        with threadpool_limits(limits=1, user_api='blas'):
            res = dict(zip(first, Parallel(n_jobs=-1, prefer='threads')(delayed(run_main_loop_for_gene)(g)
                                                                          for g in first)))
            for g in sorted(g for g in upd if g in follow):
                hold = np.ones((n_cells, len(joint[g]['gate'])), bool)
                for j, owner, j_o in follow[g]:
                    bc = res[owner][6][2] if owner in res else np.asarray(joint[owner]['basin_c'], dtype=int)
                    st = np.asarray(joint[owner]['combos'], dtype=int)[bc, j_o]
                    hold &= np.asarray(joint[g]['combos'], dtype=int)[None, :, j] == st[:, None]
                res[g] = run_main_loop_for_gene(g, hold=hold)
        results = [res[g] for g in upd]

        # Forcing modes: the EMD basins (right masses and ranks, deterministic); network targets (one_hot_probas =
        # False): the expected modes under the posteriors updated by the network
        kappa_net = getattr(self, '_net_kappa', None)
        if tgt_on and self.modes_target is None:  # targets of the levels: allocated at the first update
            self.modes_target = self.modes.copy()
            self.modes_soft_target = None if self.modes_soft is None else self.modes_soft.copy()
            L_t = self.posteriors_soft.shape[2] if self.posteriors_soft is not None else ks.shape[-1]
            self.level_targets = np.zeros((n_cells, G_tot, L_t))
        for idx, g in enumerate(upd):
            tmp_basins, tmp_modes, tmp_soft, tmp_post, kappa_g, tgt, gates_g = results[idx]
            if gates_g is not None:  # multiome: gates of the joint basins and expected under the updated posteriors
                self.cell_gates[:, g], self.cell_gates_soft[:, g] = gates_g[0], gates_g[1]
                self.joint_states[g]['basin_c'], self.joint_states[g]['basin_u'] = gates_g[2], gates_g[3]
                self._level_gates[g] = gates_g[4]
            if kappa_net is not None and kappa_net.shape[0] == n_cells:
                kappa_net[:, g] = kappa_g  # precision of the network prior (score 'marginal')
            self.basins[:, g] = tmp_basins
            self.modes[:, g] = tmp_modes
            if tgt_on:
                self.modes_target[:, g] = tgt[0]
                if self.modes_soft_target is not None:
                    self.modes_soft_target[:, g] = tgt[1]
                self.level_targets[:, g, :] = 0.0
                self.level_targets[:, g, :tgt[2].shape[1]] = tgt[2]
            if self.modes_soft is None:
                continue
            self.modes_soft[:, g] = tmp_soft
            self.posteriors_soft[:, g, :] = 0.0
            self.posteriors_soft[:, g, :tmp_post.shape[1]] = tmp_post

        # ── Force KO/OV cells to the correct mode after update ────────
        if kov_cell_mask is not None:
            self._force_kov_modes(kov_cell_mask, ks, ks_cells, lev_cells)

    def _protein_scale(self, P_raw, kbar, b, w, vect_t, vect_samples_id, times, samples_id):
        """
        Scale lambda (G,) of observed proteins P_raw (N, G), value of the deterministic high mode in their units, and R²
        of the fit of their means. Exact first moment of the protein PDMP whatever the network, d/dt E[P] = d1 E[g u] -
        E[(d1 + b) P] (u = kon / k_high, kbar: expected modes under the mixture posteriors, g = exp(rho beta b) the
        synthesis factor of the sample of each row, _growth): E[P_raw](t) = lambda m(t),
        dm/dt = d1 kbar(t) - (d1 + bbar(t)) m, kbar and bbar = E[b P] / E[P] linear between the times of each sample, means
        weighted by w (distribution without branching). Initial state of each sample fitted (non-negative least
        squares) with >= 3 timepoints, else stationary.
        """
        from scipy.optimize import nnls
        d1 = self._d1_traj()[self.n_stimuli:]
        G = P_raw.shape[1]
        # Synthesis at g kbar (mRNA content of growing cells), beta of the sample of each row
        kbar = kbar * self._growth(b, samples=np.searchsorted(np.asarray(samples_id), np.asarray(vect_samples_id)))
        mean = lambda x, c: (w[c, None] * x[c]).sum(axis=0) / w[c].sum()
        rows = []  # per sample: (cells per time, mean P_raw, forced path f, homogeneous path phi, stationary path, free)
        for sample in samples_id:
            cells = [c for c in ((vect_t == t) & (vect_samples_id == sample) for t in times) if c.any()]
            t_s = [float(vect_t[c][0]) for c in cells]
            Pm = np.array([mean(P_raw, c) for c in cells])
            km = np.array([mean(kbar, c) for c in cells])
            bm = np.array([mean(b[:, None] * P_raw, c) for c in cells]) / np.maximum(Pm, EPS)
            f, phi = np.zeros((len(t_s), G)), np.ones((len(t_s), G))
            for k in range(1, len(t_s)):
                dt = t_s[k] - t_s[k - 1]
                n_sub = int(np.ceil(dt * np.max(d1 + bm[k - 1:k + 1].max(axis=0)) / 0.1)) + 1
                fk, pk, h = f[k - 1].copy(), phi[k - 1].copy(), dt / n_sub
                for j in range(n_sub):  # exponential Euler at the midpoint of each substep
                    a = (j + 0.5) / n_sub
                    rate = d1 + (1 - a) * bm[k - 1] + a * bm[k]
                    e = np.exp(-rate * h)
                    fk = fk * e + d1 * ((1 - a) * km[k - 1] + a * km[k]) * (1 - e) / np.maximum(rate, EPS)
                    pk = pk * e
                f[k], phi[k] = fk, pk
            m_stat = f + phi * (d1 * km[0] / (d1 + bm[0]))[None]
            rows.append((np.array([c.sum() for c in cells], float), Pm, f, phi, m_stat, len(t_s) >= 3))
        n = np.concatenate([r[0] for r in rows])
        y = np.concatenate([r[1] for r in rows])
        stat = np.concatenate([r[4] for r in rows])
        lam = np.zeros(G)
        sw = np.sqrt(n)
        for g in range(G):
            cols = [np.concatenate([r[2][:, g] if r[5] else r[4][:, g] for r in rows])]
            for k, r in enumerate(rows):  # initial state of each sample with enough timepoints
                if r[5]:
                    cols.append(np.concatenate([r_[3][:, g] if k_ == k else np.zeros(len(r_[0]))
                                                for k_, r_ in enumerate(rows)]))
            coef = nnls(np.stack(cols, axis=1) * sw[:, None], y[:, g] * sw)[0]
            lam[g] = coef[0] if coef[0] > EPS else np.sum(n * y[:, g] * stat[:, g]) / max(np.sum(n * stat[:, g] ** 2), EPS)
        lam = np.maximum(lam, EPS)
        # R² of the means (stationary initial states)
        res = np.sum(n[:, None] * (y - lam * stat) ** 2, axis=0)
        tot = np.sum(n[:, None] * (y - np.average(y, axis=0, weights=n)) ** 2, axis=0)
        return lam, 1 - res / np.maximum(tot, EPS)

    def _unbranched_log_weights(self, P, vect_t, vect_samples_id, times, samples_id, chunk=2000):
        """
        Log weights (N,) taking the observed cells (branched population) to the distribution of the SDE without
        branching, mean weight 1 per sample and time; 0 without net proliferation rates. Inverse of the branching of
        the simulations: w = E[exp(-int R)] along the lineage, by recursion between consecutive observed times, ancestor
        i of cell j with probability ~ exp(R_i dt / 2 - |P_i - P_j|² / 2 h²) (proteins P (N, G) in units of
        scale_proteins, h²: median squared distance to the nearest earlier cell), w_j = sum_i p(i | j) w_i
        exp(-(R_i + R_j) dt / 2).
        """
        r = getattr(self, '_prolif_net_rate', None)
        log_w = np.zeros(len(vect_t))
        if r is None:
            return log_w
        r = np.nan_to_num(np.asarray(r, dtype=float))
        # Ancestors at the start of the interval (its stimulus), descendants at its end (their state)
        r_s = getattr(self, '_state_net_rate', None)
        r_s = r if r_s is None or len(r_s) != len(r) else np.nan_to_num(np.asarray(r_s, dtype=float))
        X = P / self.scale_proteins
        for sample in samples_id:
            idx = [i for i in (np.flatnonzero((vect_t == t) & (vect_samples_id == sample)) for t in times) if len(i)]
            for ia, ib in zip(idx[:-1], idx[1:]):
                dt = vect_t[ib[0]] - vect_t[ia[0]]
                blocks = [ib[j:j + chunk] for j in range(0, len(ib), chunk)]
                h2 = max(np.median(np.concatenate([cdist(X[ia], X[jb], 'sqeuclidean').min(axis=0) for jb in blocks])),
                         EPS)
                src = log_w[ia] - r[ia] * dt / 2
                for jb in blocks:
                    lk = -cdist(X[ia], X[jb], 'sqeuclidean') / (2 * h2) + (r[ia] * dt / 2)[:, None]
                    lk -= logsumexp(lk, axis=0, keepdims=True)
                    log_w[jb] = logsumexp(lk + src[:, None], axis=0) - r_s[jb] * dt / 2
                log_w[ib] -= logsumexp(log_w[ib]) - np.log(len(ib))
        return log_w

    def _scale_observed_proteins(self, P_raw, vect_t, vect_samples_id, times, samples_id, ks, verb=True):
        """
        Observed proteins P_raw (N, G) in the units of the model (deterministic high mode at scale_proteins: a pure
        change of unit per gene, _protein_scale), and the log weights of the cells towards the distribution without
        branching (_unbranched_log_weights): scale without the weights (with the dilution), weights, scale with them,
        weights on the rescaled proteins. Sets protein_scale (G,) (value of the high mode in the units of P_raw).
        """
        ns = self.n_stimuli
        kbar = self._posterior_modes(self.proba_init, ks, vect_samples_id, samples_id)[:, ns:]
        b = getattr(self, '_state_birth_rate', None)   # dilution of the observed proteins up to their time
        b = getattr(self, '_birth_rate', None) if b is None else b
        b = np.asarray(b, dtype=float) if self.protein_dilution and b is not None else np.zeros(len(vect_t))
        args = (vect_t, vect_samples_id, times, samples_id)
        lam, r2 = self._protein_scale(P_raw, kbar, b, np.ones(len(vect_t)), *args)
        log_w = self._unbranched_log_weights(self.scale_proteins * P_raw / lam, *args)
        if np.any(log_w):
            lam, r2 = self._protein_scale(P_raw, kbar, b, np.exp(log_w), *args)
            log_w = self._unbranched_log_weights(self.scale_proteins * P_raw / lam, *args)
        self.protein_scale = lam
        if verb:
            print(f"[fit_observed_proteins] Protein scales (high mode in the units of the data): median "
                  f"{np.median(lam):.3g}, range [{lam.min():.3g}, {lam.max():.3g}]; R² of the means: median "
                  f"{np.median(r2):.3f}, min {r2.min():.3f}"
                  + ("" if not np.any(log_w) else f"; weights without branching in "
                     f"[{np.exp(log_w).min():.3g}, {np.exp(log_w).max():.3g}]"))
        return self.scale_proteins * P_raw / lam, log_w

    def fit_observed_proteins(self, P_raw, data_rna, vect_t, vect_samples_id, times, samples_id, ks, N_full, G_tot,
                              min_n_loops, count_max, intensity_prior, basal_init=None, inter_init=None,
                              basal_ref=None, inter_ref=None, verb=True, kov_cell_mask=None, hard_forcing_ref=False,
                              ref_constraint_pct=0.1):
        """
        Network inference with observed proteins P_raw (N_cells, G_tot - ns), in place of loop_trajectories: EM on the
        real cells, network fitted on their proteins (M-step) and basins given the network (E-step, _update_basins),
        without trajectories nor alpha. Proteins rescaled to the units of the model and weights of the distribution
        without branching (_scale_observed_proteins); the states of the later steps (prot, kon_beta, rna, ...: T x N
        layout) are then drawn per sample and time with these weights (systematic resampling), without links between
        times (alpha 0, no couplings, R_prior = rate of the drawn cell).
        """
        ns = self.n_stimuli
        N = len(vect_t)
        sample_idx = np.arange(len(samples_id))
        y_samples = np.searchsorted(np.asarray(samples_id), vect_samples_id)
        y_real = np.arange(N)
        valid_cells = np.ones(N, dtype=bool)

        # --- Proteins of the cells (stimuli from the schedule), weights without branching ---
        stim = np.zeros((N, ns))
        for t in times:
            m = vect_t == t
            stim[m] = self._stim_schedule.per_cell(t, vect_samples_id[m])
        P = np.zeros((N, G_tot))
        P[:, :ns] = stim * self.scale_proteins
        P[:, ns:], log_w = self._scale_observed_proteins(P_raw, vect_t, vect_samples_id, times, samples_id, ks,
                                                         verb=verb)
        y_kon = self.modes.copy()
        y_kon[:, :ns] = stim >= 0.5

        # --- Initialize theta ---
        self.basal = np.zeros((len(samples_id), G_tot))
        self.inter = np.zeros((G_tot, G_tot))
        if basal_init is not None:
            self.basal[:, :] = basal_init[:len(samples_id)]
        if inter_init is not None:
            self.inter = np.array(inter_init, dtype=float)
        basal, inter = self.basal.copy(), self.inter.copy()
        basal_tmp, inter_tmp = self.basal.copy(), self.inter.copy()
        basal_ref = basal_ref if basal_ref is not None else np.zeros((len(samples_id), G_tot))
        inter_ref = inter_ref if inter_ref is not None else np.zeros((G_tot, G_tot))
        _, prev_cols = active_regulators(self.ref_network, inter_ref, hard_forcing_ref)

        self._traj_strata(data_rna, vect_t, vect_samples_id, times, samples_id)
        cell_types = getattr(self, '_strata_labels', None)
        ramp_targets, model_learning, ml_start, ml_freeze = self._init_em_targets(
            G_tot, vect_t, vect_samples_id, samples_id, times, ks, min_n_loops, True, None, verb=verb)
        last_ml = None
        pruned_in_loop = False  # EBIC pruning done in the loop: no end pass

        def fit_theta(basal_start, inter_start, select=None, frozen=False, prune=False):
            # M-step: network fit(s) on (time, sample, cell type)-stratified subsamples of the real cells; frozen: one fit
            # on all of them (variances of the mixed model); prune: EBIC path in place of the refinement
            def fit_on_spec(spec, b0, i0, prune=False):
                def fit_on(sels):
                    bic = self._bic_settings(sels, y_real, fit=True) if prune else None
                    fits = inference_network_multi(
                        sels, y_samples, self._network_targets(y_kon, y_real), P, None,
                        ks, n_stimuli=ns, samples_id=samples_id,
                        ref_network=self.ref_network, basal_init=b0, inter_init=i0,
                        basal_ref=basal_ref, inter_ref=inter_ref, weight_flow_matching=0.0,
                        final=0, constrain_basal_uniform=self.constrain_basal_uniform,
                        hard_forcing_ref=hard_forcing_ref, ref_constraint_pct=ref_constraint_pct,
                        seuil_min_network_intensity=self.seuil_min_network_intensity,
                        sample_conditions=self.sample_conditions, condition_pen=self.network_condition_pen,
                        gene_mask=self.gene_mask, sigma_spec_grn=spec,
                        dist_targets=self._distribution_targets(y_kon, y_real, y_samples, vect_t, ks, valid_cells),
                        mixed=self._mixed_prior(), bic_prune=bic,
                        debias=None if prune else self._debias_settings(),
                        **self._penalty_kw(ks, y_real, self._network_targets(y_kon, y_real), y_samples))
                    return fits if bic is None else self._bic_collect(fits, bic, verb=verb)
                return fit_on
            if frozen:
                return fit_on_spec(self._spec_grn(), basal_start, inter_start)([np.flatnonzero(valid_cells)])[0]
            # Sub-samples sized for ~s log K effective regulators (_effective_regulators), pruned or not
            n_params = self._n_params_per_target(prev_cols, len(samples_id), apart=self.network_condition_pen == 0
                                                 and self._mixed_prior() is None)
            if not select:
                return self._fit_theta_averaged(fit_on_spec(self._spec_grn(), basal_start, inter_start, prune), vect_t,
                                                y_samples, cell_types, n_params,
                                                valid=valid_cells)
            sels = self._network_subsamples(vect_t, y_samples, cell_types, n_params,
                                            valid=valid_cells)
            return self._select_sigma_families(fit_on_spec, sels, basal_start, inter_start, P, y_samples, y_real,
                                               ks, sample_idx, n_iter, verb=verb)

        # The network is good from the start (observed proteins): the loop starts at min_n_loops (stopping counter and
        # model learning at once), the first fit on the EMD basins of the mixture, the basins then updated with the
        # network at full weight
        n_iter, errors, count_end = min_n_loops, [1e12], 0
        self._gw_start = 1  # gene weights of the basins at their end from the start (n_iter > min_n_loops there)
        while True:
            self._target_mix = float(ramp_targets and n_iter == min_n_loops)
            cycle_done = not model_learning or self._ml_windows_done(n_iter, ml_freeze, last_ml)
            if (count_end >= count_max and cycle_done) or n_iter > max(self.max_iter, min_n_loops):
                break

            # --- M-step, with the error of the network before / after the fit ---
            # Stopping errors with the network cost and gene weights of the OT at the end of their schedule (no OT here,
            # the network good from the start)
            self._err_u = 1.0
            self._max_bound_now = self._refine_max_bound(n_iter)  # bound of the refinement corrections
            self._weights_cells = (np.asarray(vect_samples_id), np.asarray(samples_id))
            err_kw = dict(samples_id=sample_idx, samples_data=y_samples, real=y_real,
                          dist=self._distribution_targets(y_kon, y_real, y_samples, vect_t, ks, valid_cells))
            kon_err = self._network_targets(y_kon, y_real)
            error = self._count_errors_per_sample(P, kon_err, ks, inter, basal, **err_kw)
            select = model_learning and self._model_learning_due(n_iter, ml_start, ml_freeze)
            # EBIC sparsity of the network of this update (path from the first fit in place of the refinement)
            prune = self._bic_due(n_iter, min_n_loops, model_learning, ml_freeze, hard_forcing_ref, verb)
            pruned_in_loop = pruned_in_loop or prune
            basal, inter, basal_tmp, inter_tmp = fit_theta(basal, inter, select=select, prune=prune)
            if self._mixed_due(n_iter, min_n_loops):
                self._learn_mixed_variances(lambda: fit_theta(basal, inter, frozen=True), verb)
                count_end = 0
            if select:
                last_ml = n_iter
            error_2 = self._count_errors_per_sample(P, kon_err, ks, inter, basal, **err_kw)
            errors.append(error_2)
            self.loss_trajectory.append(error_2)
            self.theta_trajectory.append(inter_tmp)
            if verb:
                print(f"{n_iter}", f"{count_end} | Errors (before, after): {error:.5f}, {error_2:.5f}")

            if count_end >= 1 and (errors[-2] - errors[-1]) < 1e-3:
                count_end += 1
            # Unblock the counter once the errors compare the same targets (expected modes after the first iteration
            # with ramp_targets)
            n_ramp = min_n_loops + int(ramp_targets)
            if (count_end < 1) and (n_iter > n_ramp) and (errors[-1] - errors[-2]) > 0:
                count_end += 1
            n_iter += 1

            # --- E-step: basins of the real cells given the network on their proteins ---
            kon_cells = P.copy()
            kon_cells[:, ns:] = self._kon_ref_per_sample(P, ks, inter, basal, samples_id=samples_id,
                                                         samples_data=vect_samples_id)[:, ns:]
            self._update_basins(kon_cells, np.ones(N), vect_t, vect_samples_id, times, samples_id, ks, n_iter,
                                kov_cell_mask, weight_prob=0.0)
            y_kon[:, ns:] = self.modes[:, ns:]
        self._target_mix = 0.0
        if self._bic_end_due(pruned_in_loop, verb):
            basal, inter, inter_tmp = self._bic_prune_network(
                np.arange(N), y_samples, self._network_targets(y_kon, y_real), P, ks, basal, inter, inter_tmp,
                samples_id, y_real, basal_ref, inter_ref, hard_forcing_ref, ref_constraint_pct,
                dist_targets=self._distribution_targets(y_kon, y_real, y_samples, vect_t, ks, valid_cells),
                verb=verb)
        # Importance of the regulations of the final network (scores of the benchmarks and the reports)
        self.importance = self._network_importance(np.arange(N), y_samples, self._network_targets(y_kon, y_real), P,
                                                   ks, basal, inter, samples_id, y_real, basal_ref, inter_ref, verb=verb)

        # --- States of the later steps: cells drawn with the weights without branching ---
        T, N_tot = len(times), int(np.sum(N_full))
        observed = observed_times(vect_t, vect_samples_id, times, samples_id)
        valid = valid_rows(observed, N_full)
        real = np.full(T * N_tot, -1, dtype=int)
        rows_s = np.zeros(T * N_tot, dtype=int)
        offset = 0
        for s_idx, sample in enumerate(samples_id):
            n_s = N_full[s_idx]
            for t_idx, t in enumerate(times):
                rows = t_idx * N_tot + offset + np.arange(n_s)
                rows_s[rows] = s_idx
                cells = np.flatnonzero((vect_t == t) & (vect_samples_id == sample))
                if not len(cells):
                    continue
                cdf = np.cumsum(np.exp(log_w[cells]))
                pos = (np.random.uniform() + np.arange(n_s)) / n_s * cdf[-1]
                real[rows] = cells[np.minimum(np.searchsorted(cdf, pos), len(cells) - 1)]
            offset += n_s
        fill_virtual([real], valid, T)
        kon_theta = P.copy()
        kon_theta[:, ns:] = self._kon_ref_per_sample(P, ks, inter, basal, samples_id=samples_id,
                                                     samples_data=vect_samples_id)[:, ns:]
        prot, kon_b, rna, kon_t = P[real], y_kon[real], data_rna[real].astype(float), kon_theta[real]
        vect_t_sim = np.repeat(times, N_tot)
        for t_idx, t in enumerate(times):  # stimuli of the time of each state
            sl = slice(t_idx * N_tot, (t_idx + 1) * N_tot)
            val = self._stim_schedule.per_cell(t, samples_id[rows_s[sl]])
            prot[sl, :ns], kon_t[sl, :ns] = val * self.scale_proteins, val * self.scale_proteins
            rna[sl, :ns], kon_b[sl, :ns] = val * self.scale_mrnas, val >= 0.5

        # Prior net rate of each state: that of its real cell over the next interval (NaN from the last observed time
        # of its sample, 0 before its first one)
        r_prior = getattr(self, '_prolif_net_rate', None)
        self.R_prior = None
        if r_prior is not None and T > 1:
            Rp = np.asarray(r_prior, dtype=float)[real].reshape(T, N_tot)
            V = valid.reshape(T, N_tot)
            for n in range(N_tot):
                obs = np.flatnonzero(V[:, n])
                if len(obs):
                    Rp[obs[-1], n] = np.nan
                    Rp[:obs[0], n] = 0.0
                    Rp[obs[-1] + 1:, n] = np.nan   # no interval after the last observed time, as at the last time
            self.R_prior = Rp.ravel()
        self.R_opt = None
        self.R_states = self.R_prior
        self.couplings = None
        n_reg = n_iter - 1
        ip = intensity_prior * (1 - hard_forcing_ref)
        self.final_context = {'n_iter_reg': n_reg, 'weight_init': float(n_reg <= ip) * (1 / n_reg) ** (1 - 1 / n_reg),
                              'weight_prob': self._weight_prob(n_iter - 1), 'reg_factor': self._reg_factor(n_iter - 1, None)}

        self.basal, self.inter, self.basal_tmp, self.inter_tmp = basal, inter, basal_tmp, inter_tmp
        self.kon_theta = kon_t
        self.kon_beta = kon_b
        self.rna = rna
        self.prot = prot
        self.samples_data = rows_s
        self.times_data = vect_t_sim
        self.alpha = np.zeros((max(T - 1, 1), N_tot, G_tot - ns))
        self.alpha_c = self._init_alpha_c(self.alpha)
        self.traj_real_idx = real
        self.traj_cell_types = None if cell_types is None else np.where(real >= 0, cell_types[np.maximum(real, 0)], '')
        self.traj_valid = valid

    def loop_trajectories(
        self,
        data_rna,
        vect_t,
        vect_samples_id,
        times,
        samples_id,
        ks,
        s1,
        init_cells_full,
        N_full,
        N_samples,
        G_tot,
        min_n_loops,
        count_max,
        intensity_prior,
        basal_init=None,
        inter_init=None,
        basal_ref=None,
        inter_ref=None,
        verb=True,
        compute_theta=True,
        initialize_alpha=True,
        kov_cell_mask=None,
        hard_forcing_ref=False,
        ref_constraint_pct=0.1,
        context=None,
        alpha_pool=None,
    ):
        """
        Alternating optimization of trajectories and network (theta).

        context : dict or None
            Test set: context of the last training iteration, kept fixed ('n_iter_reg': counter of the
            Sinkhorn regularization, 'weight_init': weight of the mode-to-mode OT cost; 'weight_prob': final weight
            of the mixture probabilities in the basin updates, used by _assign_calibrated_basins). None: training.

        basal_init / inter_init : (n_samples, G_tot) / (G_tot, G_tot) or None
            Starting point for theta. Zeros if None.
        kov_cell_mask : (N_cells, G_tot) int8 array or None
            Per-cell KO/OV constraints. -1 → KO (force lowest mode),
            +1 → OV (force highest mode), 0 → no constraint.
            Applied after each basin update as a hard override.
        basal_ref / inter_ref : same shape or None
            Regularization target passed to inference_network. Zeros if None (no prior).
        """

        n_iter = 1
        errors = [1e12]
        count_end = 0
        N_tot = np.sum(N_full)
        # Iteration counter of the OT regularization (unused with a fixed context, test set)
        it_shift = 0 if context is not None else min_n_loops * min(1, 1 - compute_theta + hard_forcing_ref)

        n_samples_local = len(samples_id)
        if compute_theta:
            # --- Initialize theta parameters ---
            # basal: (n_samples, G_tot); inter: (G_tot, G_tot)
            self.basal = np.zeros((n_samples_local, G_tot))
            self.inter = np.zeros((G_tot, G_tot))
            if basal_init is not None:
                # basal_init already (n_samples, G) from _normalize_theta
                self.basal[:, :] = basal_init[:n_samples_local]
            if inter_init is not None:
                # (G, G), or per sample (n_samples, G, G) with network conditions
                self.inter = np.array(inter_init, dtype=float)

        # Ensure basal is always 2-D (n_samples, G_tot) — promote 1-D for compat
        if self.basal.ndim == 1:
            self.basal = self.basal[np.newaxis, :]
        basal = self.basal.copy()      # (n_samples, G_tot)
        inter = self.inter.copy()      # (G_tot, G_tot), or (n_samples, G_tot, G_tot) with network conditions
        basal_tmp = self.basal.copy()
        inter_tmp = self.inter.copy()
        # Regularization targets: provided prior, or zeros (no penalization)
        _basal_ref = basal_ref if basal_ref is not None else np.zeros((n_samples_local, G_tot))
        _inter_ref = inter_ref if inter_ref is not None else np.zeros((G_tot, G_tot))
        basal_ref, inter_ref = _basal_ref, _inter_ref

        # --- Initialize switching probabilities alpha ---
        if initialize_alpha:
            ns = self.n_stimuli
            self.alpha = np.random.uniform(.1, .9, size=(len(times) - 1, N_tot, G_tot - ns))
            if np.linalg.norm(self.ref_network[:ns, :]):
                self.alpha[0] = .01
        # Switch fractions of the regions (multiome): the mean alpha of their genes at the start
        if initialize_alpha or getattr(self, 'alpha_c', None) is None:
            self.alpha_c = self._init_alpha_c(self.alpha)

        # --- Time vector for full and reduced datasets ---
        vect_t_sim = np.repeat(times, N_tot)
        # Timepoints of each sample: states at the other timepoints are virtual (excluded from the fits),
        # and every interval of the trajectories joins consecutive observed timepoints of its sample
        observed = observed_times(vect_t, vect_samples_id, times, samples_id)
        valid = valid_rows(observed, N_full)
        pairs = trajectory_pairs(valid, len(times))
        first_t = [int(np.argmax(observed[s])) for s in range(len(samples_id))]

        # --- Initialize placeholders ---
        y_prot = np.zeros((len(times) * N_tot, G_tot))
        # Flow-matching nodes along the interval ending at each state (rows without previous interval: the state)
        y_prot_prev = None
        if compute_theta:
            _, prev_cols = active_regulators(self.ref_network, inter_ref, hard_forcing_ref)
            y_prot_prev = PathProt.zeros(len(times) * N_tot, self.flow_matching_nodes, G_tot)
        # Extra pairs of the plan in the network fits (ot_fit_pairs), drawn at each pass of the trajectories
        px = None
        pairs_on = int(self.ot_fit_pairs) > 1 and compute_theta and context is None and alpha_pool is None and \
            len(times) > 1
        y_kon = np.zeros_like(y_prot)
        y_rna = np.zeros_like(y_prot)
        y_alpha = self.alpha.copy()
        y_alpha_c = None if self.alpha_c is None else self.alpha_c.copy()
        y_samples = np.zeros(len(vect_t_sim), dtype=int)
        R_opt_traj = np.zeros(len(vect_t_sim))

        # Number of reconstruction batches per sample (ceil(N_full[s] / N_samples[s])) —
        # this also fixes the number of real-cell batches built below, so that batch b of
        # the reconstruction ensemble always targets batch b of the real cells.
        n_batches_per_sample = [
            int(np.ceil(N_full[s] / N_samples[s])) if N_samples[s] > 0 else 1
            for s in range(n_samples_local)
        ]
        # Trajectory states carry sample indices (y_samples), not dataset_id labels
        sample_idx = np.arange(len(samples_id))

        def fit_rows(px=None):
            # Per-row arrays of the network fits: the trajectory states, then the extra pairs of the plan px
            # (ot_fit_pairs), whose sources are trajectory states
            R = dict(prot=y_prot, kon=y_kon, rna=y_rna, real=y_real, samples=y_samples, t=vect_t_sim, path=y_prot_prev,
                     dist=valid, weights=None, groups=None)
            if px is None:
                return R
            n_x = len(px['parent'])
            for k in ('prot', 'kon', 'rna', 'real', 'samples', 't'):
                R[k] = np.concatenate([R[k], px[k]])
            R['dist'] = np.concatenate([valid, np.zeros(n_x, bool)])  # distribution term on the states only
            R['weights'] = px['weights']
            R['groups'] = np.concatenate([np.arange(len(y_prot)), px['parent']])  # blocks of the QUT: a state, its pairs
            if y_prot_prev is not None:
                q = px['path']
                gate = None if y_prot_prev.gate is None and q.gate is None else np.concatenate(
                    [np.ones(y_prot_prev.kon.shape) if y_prot_prev.gate is None else y_prot_prev.gate,
                     np.ones(q.kon.shape) if q.gate is None else q.gate])
                R['path'] = PathProt(np.concatenate([y_prot_prev.nodes, q.nodes]),
                                     np.concatenate([y_prot_prev.weights, q.weights]),
                                     np.concatenate([y_prot_prev.kon, q.kon]), gate)
            return R

        def build_pairs():
            # Extra pairs of the plan of this pass (ot_fit_pairs, collected by estimate_trajectories_given_model): rows
            # of the network fits only, each of the K pairs of a state (the followed one included) with weight 1 / K
            col = self._pair_collect
            if not col:
                return None
            cat = lambda k: np.concatenate([np.broadcast_to(c[k], len(c['parent'])) for c in col])
            px = dict(parent=cat('parent'), src=cat('src'), slot=cat('slot'), a=cat('a'), b=cat('b'), real=cat('real'))
            par, real = px['parent'], px['real']
            px['prot'] = np.array(y_prot[par], dtype=float)
            px['prot'][:, ns:] = np.concatenate([c['prot'] for c in col])
            px['kon'] = np.array(self.modes[real], dtype=float)  # as the followed pairs: modes of the target
            px['rna'] = np.array(y_rna[par], dtype=float)
            px['rna'][:, ns:] = data_rna[real, ns:]
            px['samples'], px['t'] = y_samples[par], vect_t_sim[par]
            n_par = np.bincount(par, minlength=len(y_prot)).astype(float)
            px['weights'] = 1.0 / (1.0 + np.concatenate([n_par, n_par[par]]))
            px['path'] = None if y_prot_prev is None else PathProt.zeros(len(par), self.flow_matching_nodes, G_tot)
            return px

        def fit_data(sels):
            # Sub-samples sels with the extra pairs of the plan (ot_fit_pairs) and the per-row arrays of the fits
            R = fit_rows(px)
            R['targets'] = self._network_targets(R['kon'], R['real'])
            return pair_sels(sels), R

        def pair_sels(sels):
            # Sub-samples of the states with the extra pairs of their intervals (ot_fit_pairs)
            if px is None:
                return sels
            n_main = len(y_prot)
            return [None if sel is None else np.concatenate(
                [np.asarray(sel), n_main + np.flatnonzero(np.isin(px['parent'], sel))]) for sel in sels]

        def bridge_args(px=None):
            # Arguments of the protein flow of each interval (consecutive observed times of each sample), per interval:
            # (rows of its end states, keywords of _fill_path_prot); px: of the extra pairs of the plan (ot_fit_pairs),
            # rows in px
            R = fit_rows(px)
            y_prot, y_kon, y_rna, y_real, y_samples = R['prot'], R['kon'], R['rna'], R['real'], R['samples']
            tgt = self._network_targets(y_kon, y_real)  # targets of the network fit at the nodes (one_hot_probas = False: soft)
            gates = self._gates_now()  # multiome: gates of the start and end cells of each interval
            s1r = s1_rows(s1, y_samples)
            d0_br, d1p_br = self._bridge_rates(samples=y_samples)  # per row with rates per sample
            if d0_br is not None:  # bridges: kon levels of the modes, mRNA in the same units
                modes = y_kon[:, ns:] * self.scale_proteins
                x_rna = y_rna[:, ns:] * s1r * self.scale_proteins
            else:  # modes only, in mRNA units
                modes = y_kon[:, ns:] * self.scale_proteins / s1r
                x_rna = y_rna[:, ns:] * self.scale_proteins
            if px is None:
                ivs = [(a, b, slots, N_tot * a + slots, N_tot * b + slots, N_tot * b + slots) for a, b, slots in pairs]
            else:  # extra pairs: sources = trajectory states, ends = the rows of px after the states
                n_main = len(y_prot) - len(px['parent'])
                ab = px['a'] * len(times) + px['b']
                ivs = [(int(px['a'][grp[0]]), int(px['b'][grp[0]]), px['slot'][grp], px['src'][grp], n_main + grp, grp)
                       for grp in (np.flatnonzero(ab == v) for v in np.unique(ab))]
            for a, b, slots, idx_prev, idx_next, out in ivs:
                rate_p, c_p, b_p = self._dilution(y_real[idx_prev])  # dilution of the source states before alpha
                rate_n, c_n, b_n = self._dilution(y_real[idx_next], state=True)  # and of the target states after
                d0_p = d0_n = noise = None
                gx_p = gx_n = 1.0
                if d0_br is not None:
                    # Bridges: mRNA and kon levels times the synthesis factor g (no compression)
                    c_p, c_n = gx_p, gx_n = self._growth(b_p, y_real[idx_prev]), self._growth(b_n, y_real[idx_next])
                    # mRNA of the bridges: rate of the source before alpha_b, of the target after (mrna_dilution)
                    d0_p = self._mrna_dil_rate(_rows(d0_br, idx_next), b_p)
                    d0_n = self._mrna_dil_rate(_rows(d0_br, idx_next), b_n)
                    # Poisson sampling of the observed mRNA and burst sizes of the modes (k0, k1, u0, u1)
                    nz_p = self.bridge_noise(y_real[idx_prev], y_kon[idx_prev], samples=y_samples[idx_prev])
                    nz_n = self.bridge_noise(y_real[idx_next], y_kon[idx_next], samples=y_samples[idx_next])
                    noise = (nz_p[0], nz_n[0], nz_p[1], nz_n[1])
                chrom = None
                if y_alpha_c is not None and self._chrom_interp_active():  # multiome: segments of the regions
                    s1_ab, br = _rows(s1r, idx_prev), d0_br is not None
                    chrom = self._chrom_rows(
                        y_real[idx_prev], y_real[idx_next], y_alpha_c[a][slots],
                        self._chrom_klow(ks, y_samples[idx_prev], len(slots), s1_ab, br), modes[idx_prev],
                        modes[idx_next], c_p, c_n, rate_p, None if b_p is None else rate_n, s1_ab, br,
                        d1b=None if b_p is None else rate_p - b_p[:, None], d1p=_rows(d1p_br, idx_next),
                        d00=d0_p, d01=d0_n, x0=x_rna[idx_prev] * gx_p, x1=x_rna[idx_next] * gx_n,
                        P1=y_prot[idx_next, ns:], k0=None if noise is None else noise[0],
                        k1=None if noise is None else noise[1])
                yield out, dict(
                    chrom=chrom, noise=noise,
                    alpha=y_alpha[a][slots], delta_t=times[b] - times[a],
                    d1=rate_p, P0=y_prot[idx_prev, ns:],
                    M0=x_rna[idx_prev] * gx_p, M1=x_rna[idx_next] * gx_n,
                    mode_init=modes[idx_prev] * c_p, mode_end=modes[idx_next] * c_n, s=_rows(s1r, idx_prev),
                    d1_end=None if b_p is None else rate_n,
                    alpha_b=None if b_p is None else birth_alpha(y_alpha[a][slots], y_kon[idx_prev, ns:],
                                                                 y_kon[idx_next, ns:], self.alpha_threshold),
                    d0=d0_p, d0_end=d0_n, d1_prod=_rows(d1p_br, idx_next), P1=y_prot[idx_next, ns:],
                    stim_end=y_prot[idx_next, :ns], kon_start=tgt[idx_prev], kon_stop=tgt[idx_next],
                    gate_start=None if gates is None else self._gates_of(y_real[idx_prev])[:, ns:],
                    gate_stop=None if gates is None else self._gates_of(y_real[idx_next])[:, ns:])

        def refresh_prev_prot():
            # Flow-matching nodes of each target along each interval (and of the extra pairs of the plan)
            for idx_next, kw in bridge_args():
                self._fill_path_prot(y_prot_prev, idx_next, **kw)
            if px is not None and px['path'] is not None:
                for idx, kw in bridge_args(px):
                    self._fill_path_prot(px['path'], idx, **kw)

        # Real cell behind each trajectory state, and its cell type (None if unavailable)
        y_real = np.full(len(vect_t_sim), -1, dtype=int)
        cell_types = getattr(self, '_strata_labels', None)

        def traj_cell_types():
            if cell_types is None:
                return None
            return np.where(y_real >= 0, cell_types[np.maximum(y_real, 0)], '')

        def fit_targets():
            # Network targets (_network_targets); the trajectories keep the forcing modes (EMD basins)
            return self._network_targets(y_kon, y_real)

        def fit_theta(weight_fm, basal_start, inter_start, select=None, frozen=False, prune=False):
            # Network fit(s) on (time, sample, cell type)-stratified subsamples of the trajectories; frozen: one fit on all
            # the states (variances of the mixed model); prune: EBIC path in place of the refinement
            def fit_on_spec(spec, b0, i0, prune=False):
                def fit_on(sels):
                    bic = self._bic_settings(sels, y_real, fit=True) if prune else None  # n: real cells of the states
                    R = fit_rows(px)  # with the extra pairs of the plan (ot_fit_pairs)
                    tg = self._network_targets(R['kon'], R['real'])
                    fits = inference_network_multi(
                        pair_sels(sels), R['samples'], tg, R['prot'], R['path'],
                        ks, n_stimuli=ns, samples_id=samples_id,
                        ref_network=self.ref_network, basal_init=b0, inter_init=i0,
                        basal_ref=basal_ref, inter_ref=inter_ref,
                        weight_flow_matching=weight_fm,
                        final=0, constrain_basal_uniform=self.constrain_basal_uniform,
                        hard_forcing_ref=hard_forcing_ref, ref_constraint_pct=ref_constraint_pct,
                        seuil_min_network_intensity=self.seuil_min_network_intensity,
                        sample_conditions=self.sample_conditions, condition_pen=self.network_condition_pen,
                        gene_mask=self.gene_mask, sigma_spec_grn=spec,
                        dist_targets=self._distribution_targets(R['kon'], R['real'], R['samples'], R['t'], ks,
                                                                R['dist']),
                        mixed=self._mixed_prior(), bic_prune=bic,
                        debias=None if prune else self._debias_settings(), row_weights=R['weights'],
                        row_groups=R['groups'],
                        **self._penalty_kw(ks, R['real'], tg, R['samples']))
                    return fits if bic is None else self._bic_collect(fits, bic, verb=verb)
                return fit_on
            if frozen:
                return fit_on_spec(self._spec_grn(), basal_start, inter_start)([np.flatnonzero(valid)])[0]
            # Conditions fitted apart (network_condition_pen = 0): sub-samples of each condition drawn alone
            # Sub-samples sized for ~s log K effective regulators (_effective_regulators), pruned or not
            n_params = self._n_params_per_target(prev_cols, n_samples_local, apart=self.network_condition_pen == 0
                                                 and self._mixed_prior() is None)
            if not select:
                return self._fit_theta_averaged(fit_on_spec(self._spec_grn(), basal_start, inter_start, prune),
                                                vect_t_sim, y_samples, traj_cell_types(), n_params, valid=valid)
            # Model learning: every candidate family on the same sub-samples, scored against the mixture alone
            sels = self._network_subsamples(vect_t_sim, y_samples, traj_cell_types(), n_params, valid=valid)
            return self._select_sigma_families(fit_on_spec, sels, basal_start, inter_start, y_prot, y_samples, y_real,
                                               ks, sample_idx, n_iter, verb=verb)

        # Stratum of each real cell, for balanced OT batches; real cells at t0 per sample
        strata = self._traj_strata(data_rna, vect_t, vect_samples_id, times, samples_id)
        t0_real = [np.flatnonzero((vect_t == times[first_t[s]]) & (vect_samples_id == sample))
                   for s, sample in enumerate(samples_id)]

        # Rates (and network) refined in the loop (training only), with a rappel towards the literature
        deg_fit = self.refine_in_loop and compute_theta and context is None and alpha_pool is None and len(times) > 1
        last_deg, self._n_refine_in_loop = None, 0
        if deg_fit and self.d_literature is None:
            self.d_literature = self.d.copy()

        ramp_targets, model_learning, ml_start, ml_freeze = self._init_em_targets(
            G_tot, vect_t, vect_samples_id, samples_id, times, ks, min_n_loops, compute_theta, context, verb=verb)
        last_ml = None  # iteration of the last family selection
        pruned_in_loop = False  # EBIC pruning done in the loop: no end pass
        # Ramp of the gene weights (OT, EMD basins, errors) from min_n_loops, or the last family selection of the GRN;
        # from the first iteration with it_shift (OT counter already past the ramp) or the test set (context)
        gw_base = max(min_n_loops, ml_freeze - 1) if model_learning else min_n_loops
        self._gw_start = gw_base if it_shift == 0 and context is None else 1
        if verb and self._gw_start > 1 and self._gw_start + min_n_loops > self.max_iter:
            print(f"[fit_network] Warning: the ramp of the gene weights ends at iteration {self._gw_start + min_n_loops},"
                  f" after max_iter = {self.max_iter}: it is cut by max_iter")
        # Multiome: chromatin network of the transport (persistence of the accessibility before any fit), refitted on
        # the trajectories before each E-step, and open probabilities of the real cells from their ancestors (E-step)
        if self.ot_cost_scaling not in SCALINGS:
            raise ValueError(f"ot_cost_scaling must be one of {sorted(SCALINGS)}, not {self.ot_cost_scaling!r}")
        if not 0.0 < float(self.ot_cost_clip) <= 1.0:
            raise ValueError(f"ot_cost_clip must be in (0, 1], not {self.ot_cost_clip!r}")
        if self.ot_fraction_final is not None and not 0.0 < float(self.ot_fraction_final) <= 1.0:
            raise ValueError(f"ot_fraction_final must be in (0, 1], not {self.ot_fraction_final!r}")
        # Sharpness of the plans of each (sample, interval) (ot_fraction_final): history (log reg / typical excess,
        # log fraction), fraction at the end of the annealed ramp, intervals held at the final fraction
        self._otf_hist, self._otf_ramp_end, self._otf_plateau, self._otf_reg = {}, {}, set(), {}
        if int(self.ot_fit_pairs) != self.ot_fit_pairs or self.ot_fit_pairs < 1:
            raise ValueError(f"ot_fit_pairs must be an integer >= 1, not {self.ot_fit_pairs!r}")
        if self.chrom_network_mode not in ('full', 'delayed', 'gates'):
            raise ValueError(f"chrom_network_mode must be 'full', 'delayed' or 'gates', not {self.chrom_network_mode!r}")
        if self.chrom_error_mode not in ('separate', 'joint'):
            raise ValueError(f"chrom_error_mode must be 'separate' or 'joint', not {self.chrom_error_mode!r}")
        chrom_on = compute_theta and context is None and bool(self.joint_states) and \
            self.chrom_regions is not None and len(times) > 1 and self.chrom_network_mode != 'gates'
        # First iteration with the chromatin network: 'full' from the first one; 'delayed' after min_n_loops and the end
        # of the family selection of the GRN (model_learning_grn), the gated network term only until then
        chrom_start = 1
        if self.chrom_network_mode == 'delayed':
            chrom_start = max(min_n_loops + 1, ml_freeze if model_learning else 0)
        self._chrom_anc, self._chrom_ramp, n_kbar_fits = None, 0.0, 0
        if chrom_on:  # smoothed ratios of the scales of the chromatin term (per interval), joint error scale
            self._chrom_ratio_ema, self._joint_factor_ref = {}, None
            self._chrom_kbar_prior = None  # speeds of the in-loop free-running fit: centres of the speed priors
            self._chrom_kbar_clock = None  # speeds of the mRNA clock: start values and centres of the speed priors
        if chrom_on:
            self.chrom_net = None
            self._chrom_fams = None  # families of the opening function of the regions (None: linear inputs)
        # Model learning of the chromatin opening function (model_learning_chrom): the candidates of the GRN linear in
        # theta, the start family of the GRN for every region, selected per region in a window of the length of the GRN
        # one, starting min_n_loops iterations after the introduction of the chromatin network
        chrom_ml = chrom_on and bool(self.model_learning_chrom)
        cands_c, c_ml_start, c_ml_freeze, c_pending, c_cur = [], 0, 0, {}, None
        if chrom_ml:
            R_c = len(self.chrom_regions['modules'])
            cands_c = [c for c in self._model_learning_candidates() if c[0] != PHI_HERBACH]
            if not cands_c:
                raise ValueError("model_learning_chrom: no candidate family linear in theta (approximate forms only)")
            herb = [c for c in cands_c if is_herbach(c[0])]
            ident = [c for c in cands_c if c[0] == PHI_IDENTITY]
            start_c = ident[0] if ident else min(herb, key=lambda c: (abs(c[2] - START_M), c[2])) if herb else cands_c[0]
            c_cur = np.full(R_c, cands_c.index(start_c))
            self._chrom_fams = np.tile(np.array(start_c, dtype=float), (R_c, 1))
            spec_g = self.sigma_spec_grn
            if spec_g is not None:  # regulators: kappa, Pbar and thresholds of the GRN
                self._chrom_regs = (spec_g[:, SPEC_KAPPA], spec_g[:, SPEC_PBAR], spec_g[:, SPEC_THRESH])
            else:
                self._chrom_regs = (np.full(G_tot, self.model_learning_kappa * self.scale_proteins),
                                    np.full(G_tot, float(self.scale_proteins)), self._herbach_thresholds(G_tot))
            g_start = min_n_loops if self.model_learning_start is None else int(self.model_learning_start)
            g_len = 3 if self.model_learning_freeze is None else int(self.model_learning_freeze) - g_start
            c_ml_start = chrom_start + min_n_loops
            c_ml_freeze = c_ml_start + max(g_len, 1)
        # EBIC pruning of the regions: after their family selection, else once their terms are ramped in
        c_prune_start = c_ml_freeze if chrom_ml else chrom_start + min_n_loops
        # Phases of the temperature of the OT (ot_fraction_final), in iterations of the transport: annealed until the
        # end of the family selection of the GRN (min_n_loops without), then geometric to the final sharpness until
        # the end of the ramps of the transport (gene weights of the OT, chromatin network and its family selection;
        # min_n_loops more iterations without), then held; past the ramp from the start (it_shift): held
        ends = ([self._gw_start + min_n_loops - 1] if self.ot_gene_weight_schedule else []) + \
            ([chrom_start - 1 + min_n_loops] if chrom_on else []) + ([c_ml_freeze] if chrom_ml else [])
        c_end = max([e for e in ends if e > gw_base], default=gw_base + min_n_loops)
        self._otf_phases = (gw_base, c_end) if it_shift == 0 else (it_shift, it_shift)
        # Stopping with the chromatin ('separate'): its own errors and counter, each network frozen at count_max
        separate = chrom_on and self.chrom_error_mode == 'separate'
        joint_err = chrom_on and self.chrom_error_mode == 'joint'
        errors_chrom, count_chrom = [], 0
        grn_frozen = chrom_frozen = False

        # === Main loop ===
        while True:
            _tm = {}  # durations of the steps of this iteration (log)

            weight_fm = self.weight_flow_matching * min(1, (n_iter-1)/min_n_loops) # Flow matching from second iteration and small at early ones
            chrom_act = chrom_on and n_iter >= chrom_start  # chromatin network in the loop at this iteration
            # Initial chromatin network from the first iteration (clock of the gates in the bridges, alpha_c), its speeds
            # from the mRNA clock of the mixture
            if chrom_on and self.chrom_net is None:
                if self.chrom_speed_clock:
                    self._chrom_kbar_clock = self._chrom_clock_speeds(verb=verb)
                self.chrom_net = self._chrom_initial(vect_t, G_tot)
            # Chromatin terms ramped in from its start, as flow matching
            self._chrom_ramp = min(1.0, (n_iter - chrom_start) / min_n_loops) if chrom_act else 0.0
            if alpha_pool is not None and self.chrom_net is not None and self.chrom_network_mode != 'gates':
                self._chrom_ramp = 1.0  # single test pass: chromatin terms at their final weight
            # Network targets (one_hot_probas = False) from the EMD basins at the first iteration to the expected modes
            # at min_n_loops: the EM started from the classification EM, not from the flat network of the mixture alone
            self._target_mix = max(0.0, 1.0 - (n_iter - 1) / max(min_n_loops - 1, 1)) if ramp_targets else 0.0

            # Stop only at the end of a cycle of the degradation updates and after the family selections (_ml_windows_done)
            cycle_done = last_deg is None or n_iter - last_deg >= self.refine_in_loop_period
            if model_learning:
                cycle_done = cycle_done and self._ml_windows_done(n_iter, ml_freeze, last_ml)
            grn_frozen =separate and count_end >= count_max and cycle_done  # GRN converged, kept in the transport
            c_ml_done = not chrom_ml or n_iter >= c_ml_freeze  # selection of the families of the regions over
            chrom_frozen = separate and count_chrom >= count_max and c_ml_done
            done = (count_end >= count_max and cycle_done) and (not separate or chrom_frozen) and \
                (not joint_err or c_ml_done)
            if done or n_iter > self.max_iter:
                break

            # --- Shuffle order of cells for each sample ---
            # Source batches are consecutive slot blocks: with strata, the order is a stratified
            # interleaving on the t0 cell of each trajectory, so every batch holds each stratum in proportion
            indices_shuffled = [
                np.random.permutation(N_full[s]) if strata is None
                else stratified_order(np.arange(N_full[s]), strata[t0_real[s][init_cells_full[s]]])
                for s in range(len(samples_id))
            ]
            init_cells_full = [
                init_cells_full[s][indices_shuffled[s]]
                for s in range(len(samples_id))
            ]
            if n_iter > 1:

                # Reorder alpha, y_prot, y_kon according to new cell order
                offset = 0
                for cnt, time in enumerate(times):
                    offset = 0
                    for s, N in enumerate(N_full):
                        if time != times[-1]:
                            y_alpha[cnt, offset:offset+N] = y_alpha[cnt, offset + indices_shuffled[s]]
                            if y_alpha_c is not None:
                                y_alpha_c[cnt, offset:offset+N] = y_alpha_c[cnt, offset + indices_shuffled[s]]
                        y_prot[cnt * N_tot + offset : cnt * N_tot + offset + N] = y_prot[cnt * N_tot + offset + indices_shuffled[s]]
                        y_kon[cnt * N_tot + offset : cnt * N_tot + offset + N] = y_kon[cnt * N_tot + offset + indices_shuffled[s]]
                        y_rna[cnt * N_tot + offset : cnt * N_tot + offset + N] = y_rna[cnt * N_tot + offset + indices_shuffled[s]]
                        offset += N

            # --- Redraw per-sample, per-time batches of real (experimental) cells ---
            # Redrawn every outer iteration (fresh randomness, same cadence as the
            # reconstruction-batch reshuffle above) to maximize mixing over the run.
            # For sample s at time times[t_idx + 1], with K_nom = batch_size_traj_exp the
            # target real-cell batch size (decoupled from N_samples[s], which only sizes
            # the reconstruction/departure batches) and B_s = n_batches_per_sample[s] the
            # number of batches to build, each batch gets size K = min(N_real, max(K_nom, ceil(N_real / B_s))):
            #   - N_real <= K_nom (few real cells): K == N_real, so every batch is simply
            #     the full real-cell set (no split at all);
            #   - N_real >= B_s * K_nom (as many/more real cells than B_s * batch_size_traj_exp):
            #     K == ceil(N_real / B_s), a plain partition with ~zero redundancy;
            #   - in between: batches are pinned to K_nom, which requires some random
            #     redundancy to still cover all real cells via their union — achieved by
            #     concatenating independent shuffles of the real cells and slicing
            #     consecutive chunks, which spreads the redundancy as evenly as possible
            #     while guaranteeing full coverage.
            # With strata, each shuffle is a stratified interleaving, so every batch holds
            # each cell type / cluster in proportion (rare states are not left out).
            def shuffle_real(idx):
                return np.random.permutation(idx) if strata is None else stratified_order(idx, strata[idx])

            real_cell_batches = [[None] * (len(times) - 1) for _ in range(n_samples_local)]
            for s_idx, sample in enumerate(samples_id):
                K_nom = max(self.batch_size_traj_exp, N_samples[s_idx])
                B_s = n_batches_per_sample[s_idx]
                for t_idx in range(len(times) - 1):
                    idx = np.flatnonzero((vect_t == times[t_idx + 1]) & (vect_samples_id == sample))
                    N_real = len(idx)
                    if N_real == 0:
                        real_cell_batches[s_idx][t_idx] = [idx for _ in range(B_s)]
                        continue
                    K = min(N_real, max(K_nom, int(np.ceil(N_real / B_s))))
                    L = B_s * K
                    reps = int(np.ceil(L / N_real))
                    tiled = np.concatenate([shuffle_real(idx) for _ in range(reps)])[:L]
                    real_cell_batches[s_idx][t_idx] = [tiled[b * K:(b + 1) * K] for b in range(B_s)]

            offset_init = [0] * len(samples_id)
            to_keep_for_update = np.zeros(len(vect_t), dtype=bool)
            for s_, sample in enumerate(samples_id):  # first observed cells of each sample
                to_keep_for_update[(vect_t == times[first_t[s_]]) & (vect_samples_id == sample)] = True
            y_prot_formodes = np.zeros_like(self.modes)
            self._chrom_diag = [] if chrom_act and verb else None
            self._ot_eff = [] if verb else None  # effective targets per source of the plans (log)
            self._ot_frac = [] if verb else None  # fractions reached and targeted (ot_fraction_final, log)
            self._pair_collect = [] if pairs_on else None  # extra pairs of the plans (ot_fit_pairs)
            if pairs_on:  # their own stream, seeded from the global one without drawing from it
                st = np.random.get_state()
                self._pair_rng = np.random.default_rng([int(st[2])] + [int(v) for v in st[1][:16]])
            self._chrom_collect = [] if chrom_act else None  # pairs of the plan of this pass (chromatin)
            self._chrom_factors = [] if chrom_act else None  # scales of the chromatin term of the transport
            self._chrom_ratio_raw = {}  # raw ratios of the scales of this pass, per interval
            _t = perf_counter()
            while not np.array_equal(offset_init, N_full):
                N_tmp = [min(N_samples[s], N_full[s] - offset_init[s]) for s in range(len(samples_id))]
                init_cells = [init_cells_full[s][offset_init[s]:offset_init[s] + N_tmp[s]] for s in range(len(samples_id))]
                batch_idx = [
                    min(offset_init[s] // N_samples[s], n_batches_per_sample[s] - 1) if N_samples[s] > 0 else 0
                    for s in range(len(samples_id))
                ]
                y_prot, y_prot_formodes, y_rna, y_kon, y_alpha, y_samples, R_opt_traj, to_keep_for_update = \
                    self.estimate_trajectories_given_model(
                        vect_t, times, vect_samples_id, samples_id,
                        data_rna, y_prot, y_prot_formodes, y_kon, y_rna, y_alpha, y_samples,
                        basal, inter, s1, ks, init_cells,
                        R_opt_traj, to_keep_for_update,
                        offset_init=offset_init,
                        N_full=N_full, N_samples=N_tmp,
                        n_iter=n_iter + it_shift,
                        intensity_prior=intensity_prior * compute_theta * (1 - hard_forcing_ref),
                        real_cell_batches=real_cell_batches, batch_idx=batch_idx,
                        sim_real_idx=y_real, observed=observed, context=context, alpha_pool=alpha_pool,
                        reg_factor=self._reg_factor(n_iter, context), alpha_c_old=y_alpha_c
                    )

                offset_init = [offset_init[s] + N_tmp[s] for s in range(len(samples_id))]
            _tm['OT'] = perf_counter() - _t
            px = build_pairs() if pairs_on else None
            self._pair_collect = None
            if self._chrom_diag:
                dg = np.array(self._chrom_diag)
                print(f"  [chromatin] OT spread over sources: network {np.median(dg[:, 0]):.3f}, chromatin "
                      f"{np.median(dg[:, 1]):.3f} (weight {np.median(dg[:, 2]):.2f}), typical excess cost "
                      f"{np.median(dg[:, 3]):.3f}, entropic reg {np.median(dg[:, 4]):.3f}"
                      + (f", targets per source {np.median(dg[:, 5]):.1f}" if dg.shape[1] > 5 else ""))
            self._chrom_diag = None
            ot_eff = float(np.median(self._ot_eff)) if self._ot_eff else None
            ot_frac = (float(np.median([a for a, _ in self._ot_frac])), float(np.mean([b for _, b in self._ot_frac]))) \
                if self._ot_frac else None
            self._ot_frac = None
            self._ot_eff = None
            beta_c = float(self.chrom_ratio_smoothing)
            frozen_c = self._chrom_ratio_frozen()
            for key, raw in self._chrom_ratio_raw.items():  # geometric moving average of the ratio per interval
                lr = float(np.mean(np.log(raw)))
                prev = self._chrom_ratio_ema.get(key)
                if prev is not None and frozen_c:  # ramp over: ratio of the interval kept
                    continue
                self._chrom_ratio_ema[key] = float(np.exp(lr if prev is None else
                                                          (1 - beta_c) * np.log(prev) + beta_c * lr))

            if alpha_pool is not None:
                # Single pass: trajectories and alphas are final, only kon_theta of the network remains
                kon_vector = y_kon.copy()
                kon_vector[:, ns:] = self._kon_ref_per_sample(y_prot, ks, inter, basal, samples_id=sample_idx, samples_data=y_samples)[:, ns:]
                n_iter += 1
                break

            # --- Evaluate error before and after inference (observed states) ---
            # Stopping error = network term of the OT: cross-entropy against the same targets (those of the network fit:
            # expected modes in soft, else the modes), weighted by gene_weights
            kon_err = fit_targets()[valid]
            # Flow-matching nodes of the iteration (same nodes for the errors before / after the fit and for the fit)
            fit_net = compute_theta and len(times) > 1
            if fit_net and weight_fm > 0:
                refresh_prev_prot()
            fm_err = (y_prot_prev.select_cells(valid), weight_fm) if fit_net and weight_fm > 0 else None
            # Error minimised by the network fit: (1 - weight_fm) end-state term + weight_fm flow-matching term
            dist_err = self._distribution_targets(y_kon, y_real, y_samples, vect_t_sim, ks, valid)
            dist_err = None if dist_err is None else (dist_err[0][valid], dist_err[1][valid], dist_err[2][valid],
                                                      dist_err[3])
            self._err_u = self._schedule_u(n_iter + it_shift, context)  # gene weights of the OT of this iteration
            self._max_bound_now = self._refine_max_bound(n_iter)  # bound of the refinement corrections
            err_kw = dict(samples_id=sample_idx, samples_data=y_samples[valid], fm=fm_err, dist=dist_err,
                          real=None if y_real is None else np.asarray(y_real)[valid])
            error = self._count_errors_per_sample(y_prot[valid], kon_err, ks, inter, basal, **err_kw)
            if fit_net and not grn_frozen:  # the GRN frozen once converged ('separate'), kept in the transport
                # Mean of fits on independent stratified subsamples covering the trajectory states
                select = model_learning and self._model_learning_due(n_iter, ml_start, ml_freeze)
                # EBIC sparsity of the network of this update (path from the first fit in place of the refinement)
                prune = context is None and alpha_pool is None and \
                    self._bic_due(n_iter, min_n_loops, model_learning, ml_freeze, hard_forcing_ref, verb)
                pruned_in_loop = pruned_in_loop or prune
                _t = perf_counter()
                basal, inter, basal_tmp, inter_tmp = fit_theta(weight_fm, basal, inter, select=select, prune=prune)
                _tm['network'] = perf_counter() - _t
                if self._mixed_due(n_iter, min_n_loops):
                    self._learn_mixed_variances(lambda: fit_theta(weight_fm, basal, inter, frozen=True), verb)
                    count_end = 0
                if select:
                    last_ml = n_iter

            error_2 = self._count_errors_per_sample(y_prot[valid], kon_err, ks, inter, basal, **err_kw)
            grn_err, c_part = (error, error_2), None
            # Iteration from which the errors compare: end of the ramp of the gene weights (u = 1 at n_ramp + 1), after
            # the network targets the expected modes (_target_mix 0) and the model learning of the GRN; then of the
            # regions, the chromatin terms ramped in
            n_ramp = max(gw_base, self._gw_start + min_n_loops - 1)
            if chrom_on:
                n_ramp = max(n_ramp, chrom_start - 1 + min_n_loops, c_ml_freeze if chrom_ml else 0)
            if joint_err and chrom_act and self._chrom_factors:  # 'joint': + the chromatin term at its transport scale
                iv_e = self._chrom_pairs()
                if iv_e is not None:
                    # Scale of the transport of the iteration, frozen from n_ramp (errors of the iterations comparable)
                    f_c = float(np.mean(self._chrom_factors))
                    if n_iter >= n_ramp:
                        if self._joint_factor_ref is None:
                            self._joint_factor_ref = f_c
                        f_c = self._joint_factor_ref
                    c_part = f_c * self._chrom_error(iv_e)
                    error, error_2 = error + c_part, error_2 + c_part
            errors.append(error_2)
            self.loss_trajectory.append(error_2)
            self.theta_trajectory.append(inter_tmp)

            # Log of the iteration, printed once the chromatin errors are known (end of the iteration)
            log_it = None
            if verb:
                one = len(N_samples) == 1
                traj_bs, traj_tot = (N_samples[0], N_full[0]) if one else (list(N_samples), list(N_full))
                net_log = ""
                if compute_theta and len(times) > 1:
                    net_bs, n_net, net_tot = self._net_batch_info
                    net_log = f"; net = {net_bs}" + (f" x{n_net} fits" if n_net > 1 else "") + f" (tot = {net_tot})"
                log_it = (f"{n_iter} {count_end} | GRN errors (before, after): {grn_err[0]:.5f}, {grn_err[1]:.5f}"
                          + (" (frozen)" if grn_frozen else ""),
                          ("" if c_part is None else f" | joint errors (before, after): {error:.5f}, {error_2:.5f}")
                          + f" | alpha mean: {np.mean(y_alpha[0]):.4f}"
                          + ("" if ot_eff is None else f" | OT targets per source: {ot_eff:.1f}")                          + ("" if ot_frac is None else f" (fraction {ot_frac[0]:.3f}, held at "
                                                        f"{float(self.ot_fraction_final):.3f}: {ot_frac[1]:.0%})"),
                          f"  n_cells per batch: traj = {traj_bs} (tot = {traj_tot}){net_log}")
            chrom_log = ""

            if deg_fit and not grn_frozen and n_iter >= self.refine_in_loop_start and \
                    (n_iter - self.refine_in_loop_start) % self.refine_in_loop_period == 0:
                # Rates (and network) adjusted to the dynamics they generate, before alpha and the modes
                basal, inter = self._refine_in_loop(y_prot, y_rna, y_kon, y_samples, y_real, valid, times, N_tot,
                                                    basal, inter, ks, sample_idx, verb=verb)
                if getattr(self, '_last_fits', None) is not None:  # network changed after the sub-sample fits
                    self._last_fits = self._last_fits[:2] + (None,)
                last_deg = n_iter

            # --- Update counts for stopping condition if n_iter is high enough ---
            if count_end >= 1 and not grn_frozen:
                if (errors[-2] - errors[-1]) < 1e-3:
                    count_end += 1
            # Unblock the counter once the terms are ramped in (n_ramp)
            if (count_end < 1) and (n_iter > n_ramp) and (errors[-1] - errors[-2]) > 0:
                count_end += 1
            n_iter += 1

            # --- Update kon_theta for alpha ---
            kon_vector = y_kon.copy()
            kon_vector[:, ns:] = self._kon_ref_per_sample(y_prot, ks, inter, basal, samples_id=sample_idx, samples_data=y_samples)[:, ns:]

            # --- Update alphas ---
            s1r = s1_rows(s1, y_samples)
            d0_br, d1p_br = self._bridge_rates(samples=y_samples)  # per row with rates per sample
            if d0_br is not None:  # bridges: kon levels of the modes (no compression, production d1)
                modes = y_kon[:, ns:] * self.scale_proteins
            else:  # modes only, in mRNA units
                modes = y_kon[:, ns:] * self.scale_proteins / s1r
            chrom_sw = len(times) > 1 and self._chrom_interp_active() and y_alpha_c is not None
            if chrom_sw:  # switch fractions of the regions first: inference_alpha then follows the new ones
                for a, b, slots in pairs:
                    r0, r1 = N_tot * a + slots, N_tot * b + slots
                    P_src = np.array(y_prot[r0], dtype=float)
                    P_src[:, :ns] = y_prot[r1, :ns]  # stimuli in force over the interval
                    y_alpha_c[a][slots] = self.inference_alpha_chrom(
                        y_alpha_c[a][slots], y_alpha[a][slots], y_real[r0], y_real[r1], P_src, y_prot[r1],
                        times[b] - times[a])
            if len(times) > 1:
                # Intervals are independent: one parallel task per (pair of observed times, slots)
                alpha_fn = inference_alpha_1thread if len(pairs) > 1 else inference_alpha
                def alpha_task(a, b, slots):
                    r0, r1 = N_tot * a + slots, N_tot * b + slots
                    rate_a, c_a, b_a = self._dilution(y_real[r0])  # dilution of the source states before alpha
                    rate_b, c_b, b_b = self._dilution(y_real[r1], state=True)  # and of the target states after
                    d0_a = d0_e = noise = None
                    gx_a = gx_b = 1.0
                    if d0_br is not None:
                        # Bridges: mRNA and kon levels times the synthesis factor g (no compression)
                        c_a, c_b = gx_a, gx_b = self._growth(b_a, y_real[r0]), self._growth(b_b, y_real[r1])
                        # mRNA of the bridges: rate of the source before alpha_b, of the target after (mrna_dilution)
                        d0_a = self._mrna_dil_rate(_rows(d0_br, r0), b_a)
                        d0_e = self._mrna_dil_rate(_rows(d0_br, r0), b_b)
                        # Poisson sampling of the observed mRNA and burst sizes of the modes (k0, k1, u0, u1)
                        nz_a = self.bridge_noise(y_real[r0], y_kon[r0], samples=y_samples[r0])
                        nz_b = self.bridge_noise(y_real[r1], y_kon[r1], samples=y_samples[r1])
                        noise = (nz_a[0], nz_b[0], nz_a[1], nz_b[1])
                    n_pas_ab = self.n_pas if self.force_n_pas else max(self.n_pas, int(times[b] - times[a]))
                    # multiome: the gate moves at the switch fractions alpha_c of the regions, the basin at alpha
                    chrom_ab = kon_ch = None
                    if chrom_sw:
                        ac_ab = y_alpha_c[a][slots]
                        # weights of the update: change of the ungated basin levels (not of the gate)
                        kon_ch = self._basin_level_pair(ks, y_samples[r0], y_real[r0], y_real[r1], y_kon[r0, ns:],
                                                        y_kon[r1, ns:])
                        s1_ab, br = _rows(s1r, r0), d0_br is not None
                        chrom_ab = self._chrom_rows(
                            y_real[r0], y_real[r1], ac_ab, self._chrom_klow(ks, y_samples[r0], len(slots), s1_ab, br),
                            modes[r0], modes[r1], c_a, c_b, rate_a, None if b_a is None else rate_b, s1_ab, br,
                            d1b=None if b_a is None else rate_a - b_a[:, None], d1p=_rows(d1p_br, r0),
                            d00=d0_a, d01=d0_e, x0=y_rna[r0, ns:] * gx_a * s1_ab * self.scale_proteins,
                            x1=y_rna[r1, ns:] * gx_b * s1_ab * self.scale_proteins, P1=y_prot[r1, ns:],
                            k0=None if noise is None else noise[0], k1=None if noise is None else noise[1])
                    return delayed(alpha_fn)(
                            rate_a, s1,
                            y_alpha[a][slots],
                            y_kon[r0], kon_vector[r0], y_prot[r0], y_rna[r0] * gx_a,
                            y_kon[r1], kon_vector[r1], y_prot[r1], y_rna[r1] * gx_b,
                            modes[r0] * c_a, modes[r1] * c_b,
                            basal, inter, ks, times[b] - times[a],
                            tol=self.alpha_threshold,
                            n_pas=n_pas_ab,
                            samples_data=y_samples[r0],
                            stim_vals=self._stim_schedule.per_cell(times[b], y_samples[r0]),
                            scale_proteins=self.scale_proteins, d1_end=None if b_a is None else rate_b,
                            d0=d0_a, d1_prod=_rows(d1p_br, r0),
                            rna_to_x=self.scale_proteins, spec=self._spec_grn(),
                            d0_end=d0_e, chrom=chrom_ab, kon_change=kon_ch, noise=noise
                        )
                # Same pool size as every other Parallel call: a different n_jobs makes loky respawn workers
                _t = perf_counter()
                alphas = Parallel(n_jobs=-1)(alpha_task(a, b, slots) for a, b, slots in pairs)
                _tm['alpha'] = perf_counter() - _t
                for (a, b, slots), alpha_ab in zip(pairs, alphas):
                    y_alpha[a][slots] = alpha_ab
            
            # --- Update kon_theta values for modes ---
            # y_prot_formodes is indexed like the original data (shape = N_original_cells),
            # so we must use vect_samples_id (original) — not y_samples which has N_traj_cells rows.
            kon_vector_formodes = y_prot_formodes.copy()
            kon_vector_formodes[:, ns:] = self._kon_ref_per_sample(y_prot_formodes, ks, inter, basal, 
                                    samples_id=samples_id, samples_data=vect_samples_id)[:, ns:]
            print("number of non reached cells", np.sum(to_keep_for_update == 0))

            if chrom_act:  # chromatin network on the pairs of the plan, ancestors of the real cells (E-step)
                iv = self._chrom_pairs()
                if iv is not None:
                    it_c = n_iter - 1  # this iteration (n_iter already advanced)
                    # Refitted every chrom_fit_period iterations while the GRN is fitted, every one once it is frozen
                    refit = not chrom_frozen and (grn_frozen or
                                                  (it_c - chrom_start) % max(int(self.chrom_fit_period), 1) == 0)
                    err_c = err_c2 = self._chrom_error(iv) if refit else None  # before its fit
                    if refit:
                        # Speeds fixed at the mRNA clock; with chrom_kbar_fit, held while the chromatin terms are
                        # ramped in, then fitted every chrom_kbar_period fits under a constant prior
                        ramped = it_c >= chrom_start + min_n_loops
                        free_k = bool(self.chrom_kbar_fit) and ramped and \
                            n_kbar_fits % max(int(self.chrom_kbar_period), 1) == 0
                        fit_kw = dict(verb=False, prior_weight=float(self.chrom_kbar_prior_weight),
                                      kbar_fixed=None if free_k else self.chrom_net['kbar'],
                                      prune=self.network_bic_in_loop and it_c >= c_prune_start)
                        period = max(int(self.model_learning_period or 1), 1)
                        if chrom_ml and c_ml_start <= it_c < c_ml_freeze and (it_c - c_ml_start) % period == 0:
                            self.chrom_net = self._select_chrom_families(iv, vect_t, cands_c, c_cur, c_pending,
                                                                         fit_kw, it_c, verb)
                        else:
                            self.chrom_net = self._fit_chromatin(iv, vect_t, **fit_kw)
                        n_kbar_fits += int(ramped)
                    self._chrom_anc = self._chrom_ancestors(iv, len(vect_t))
                    if refit:
                        err_c2 = self._chrom_error(iv)
                    if separate and refit:  # its counter, as that of the GRN, unblocked once its terms are ramped in
                        errors_chrom.append(err_c2)
                        if count_chrom >= 1 and errors_chrom[-2] - errors_chrom[-1] < 1e-3:
                            count_chrom += 1
                        if count_chrom < 1 and it_c > max(n_ramp, chrom_start - 1 + min_n_loops) and \
                                len(errors_chrom) > 1 and errors_chrom[-1] - errors_chrom[-2] > 0:
                            count_chrom += 1
                    if refit:
                        chrom_log = f" | CHROM errors (before, after): {err_c:.5f}, {err_c2:.5f}" + \
                            (f" (counter {count_chrom})" if separate else "")
                    elif chrom_frozen:
                        chrom_log = " | CHROM frozen"
                    if verb:
                        net = self.chrom_net
                        print("  [chromatin] kbar " + np.array2string(net['kbar'][net['fitted']], precision=3) +
                              ", regulators " + '; '.join(
                                  ','.join(f"{j}:{net['inter_c'][j, r]:.1f}" for j in np.flatnonzero(net['inter_c'][:, r]))
                                  or '-' for r in np.flatnonzero(net['fitted'])))
            if log_it is not None:
                print(log_it[0] + chrom_log + log_it[1])
                print(log_it[2])
            if self.transit_destination_targets:  # direction of each real cell along its trajectories, ramped in
                self._traj_moves = self._trajectory_moves(y_kon, y_real, pairs, N_tot, len(vect_t)) + \
                    (self._schedule_u(n_iter + it_shift, start=1),)  # own ramp, from the first iteration
            _t = perf_counter()
            self._update_basins(kon_vector_formodes, to_keep_for_update, vect_t, vect_samples_id, times, samples_id,
                                ks, n_iter, kov_cell_mask, it_shift=it_shift, freeze_u=grn_frozen, freeze_c=chrom_frozen)
            _tm['basins'] = perf_counter() - _t
            if log_it is not None:
                print("  durations (s): " + ", ".join(f"{k} {v:.1f}" for k, v in _tm.items()))


        # --- Sparsity by EBIC along the path of the regulators (network_bic_pruning_end) ---
        if compute_theta and context is None and alpha_pool is None and len(times) > 1 and \
                self._bic_end_due(pruned_in_loop, verb):
            if weight_fm > 0:  # flow-matching nodes of the current trajectories, as in the network fits
                refresh_prev_prot()
            basal, inter, inter_tmp = self._bic_prune_network(
                np.flatnonzero(valid), y_samples, fit_targets(), y_prot, ks, basal, inter, inter_tmp, samples_id,
                y_real, basal_ref, inter_ref, hard_forcing_ref, ref_constraint_pct,
                y_prot_mod=y_prot_prev, weight_fm=weight_fm,
                dist_targets=self._distribution_targets(y_kon, y_real, y_samples, vect_t_sim, ks, valid),
                verb=verb, pairs=None if px is None else fit_data)
            kon_vector = y_kon.copy()
            kon_vector[:, ns:] = self._kon_ref_per_sample(y_prot, ks, inter, basal, samples_id=sample_idx,
                                                          samples_data=y_samples)[:, ns:]
        # Importance of the regulations of the final network (scores of the benchmarks and the reports), and their
        # local identifiability (Fisher information of the network fit: uncertain regulators, substitutes)
        if compute_theta and context is None and alpha_pool is None and len(times) > 1:
            self.importance = self._network_importance(
                np.flatnonzero(valid), y_samples, fit_targets(), y_prot, ks, basal, inter, samples_id, y_real,
                basal_ref, inter_ref, verb=verb, pairs=None if px is None else fit_data)
            self.edge_identifiability = self._edge_identifiability(
                np.flatnonzero(valid), y_samples, fit_targets(), y_prot, ks, basal, inter, samples_id, y_real,
                basal_ref, inter_ref, pairs=None if px is None else fit_data)

        # --- Growth pass: net growth of the final trajectories given the final network ---
        # Done once, out of the loop: the growth correction is not fed back into the inference
        R_opt_traj = np.full(len(vect_t_sim), np.nan)
        self.couplings = [] if len(times) > 1 else None  # final soft couplings, filled by the growth pass
        if len(times) > 1:
            offset_init = [0] * len(samples_id)
            while not np.array_equal(offset_init, N_full):
                N_tmp = [min(N_samples[s], N_full[s] - offset_init[s]) for s in range(len(samples_id))]
                init_cells = [init_cells_full[s][offset_init[s]:offset_init[s] + N_tmp[s]] for s in range(len(samples_id))]
                batch_idx = [
                    min(offset_init[s] // N_samples[s], n_batches_per_sample[s] - 1) if N_samples[s] > 0 else 0
                    for s in range(len(samples_id))
                ]
                R_opt_traj = self.estimate_trajectories_given_model(
                    vect_t, times, vect_samples_id, samples_id,
                    data_rna, y_prot, y_prot_formodes, y_kon, y_rna, y_alpha, y_samples,
                    basal, inter, s1, ks, init_cells,
                    R_opt_traj, to_keep_for_update,
                    offset_init=offset_init,
                    N_full=N_full, N_samples=N_tmp,
                    n_iter=n_iter - 1 + it_shift,
                    intensity_prior=intensity_prior * compute_theta * (1 - hard_forcing_ref),
                    real_cell_batches=real_cell_batches, batch_idx=batch_idx,
                    sim_real_idx=y_real, growth_only=True, observed=observed, context=context, alpha_pool=alpha_pool,
                    reg_factor=self._reg_factor(n_iter - 1, context), alpha_c_old=y_alpha_c
                )[6]
                offset_init = [offset_init[s] + N_tmp[s] for s in range(len(samples_id))]
            # Virtual states: rate of the interval of observed times that contains them (0 before the first observed
            # time of their sample; NaN from its last one, as at the last time: no interval)
            R2 = R_opt_traj.reshape(len(times), N_tot)
            V = valid.reshape(len(times), N_tot)
            for a, b, slots in pairs:
                R2[a + 1:b][:, slots] = R2[a, slots][None, :]
            R2[(np.cumsum(V, axis=0) == 0) & np.isnan(R2)] = 0.0
            if verb:
                print(f"[fit_network] Growth pass: net rate per state in "
                      f"[{np.nanmin(R_opt_traj):.3g}, {np.nanmax(R_opt_traj):.3g}], mean {np.nanmean(R_opt_traj):.3g}")
        self.R_opt = R_opt_traj
        # Transitions consistent with the splits realised by the final plans (constrained samples)
        self.transitions_corrected = None
        if self.transition_flows:
            from ..inference.transition_constraint import correct_transitions
            self.transitions_corrected = correct_transitions(self.transition_flows, self._transition_type_labels,
                                                             self._sample_names)
            if verb:
                for name, c in self.transitions_corrected.items():
                    fmt = lambda x: 'free' if x is None else f'{x:.5f}'   # None: empty rate, split left free
                    print(f"[fit_network] Transitions of {name} (h^-1), prescribed -> consistent with the plans: " + ', '.join(
                        f"{a}->{b_} {fmt(c['prescribed'][a][b_])} -> {fmt(v)}" for a, row in c['corrected'].items()
                        for b_, v in row.items()))
        # Prior net rate of each state (rate of its real cell), same layout as R_opt (use_recomputed_proliferation)
        r_prior = getattr(self, '_prolif_net_rate', None)
        self.R_prior = None
        if r_prior is not None and len(times) > 1:
            Rp = np.where(y_real >= 0, np.asarray(r_prior, dtype=float)[np.maximum(y_real, 0)], np.nan)
            Rp2 = Rp.reshape(len(times), N_tot)
            for a, b, slots in pairs:
                Rp2[a + 1:b][:, slots] = Rp2[a, slots][None, :]
            Rp2[np.cumsum(valid.reshape(len(times), N_tot), axis=0) == 0] = 0.0  # before the first observed time
            Rp[np.isnan(R_opt_traj)] = np.nan
            Rp[np.isfinite(R_opt_traj) & np.isnan(Rp)] = 0.0
            self.R_prior = Rp
        self.R_states = self.R_opt if self.use_recomputed_proliferation and self.R_opt is not None else self.R_prior
        # Multiome: the chromatin network is that of the last fit of the loop (the one of the final trajectories), with
        # the families of its regions (simulations)
        if chrom_on and self.chrom_net is not None:
            self.sigma_spec_chrom = self.chrom_net.get('spec_c')
            if chrom_ml and verb:
                from ..inference.sigma import family_name
                from ..multiome.mixture import region_genes
                genes = [list(self.n_stimuli + g) for g in region_genes(self.chrom_regions)]
                print("[model_learning] chromatin, selected: " + ', '.join(
                    f"region {r} (genes {genes[r]}) {family_name(cands_c[c_cur[r]])}"
                    for r in np.flatnonzero(self.chrom_net['fitted'])))
        self._chrom_collect = self._chrom_factors = None
        self._target_mix = 0.0  # later steps (final refit, free-running fit) use the expected modes
        # Context of the last iteration, kept fixed by the test-set inference
        if context is None:
            n_reg = n_iter - 1 + it_shift
            ip = intensity_prior * compute_theta * (1 - hard_forcing_ref)
            context = {'n_iter_reg': n_reg,
                       'weight_init': float(n_reg <= ip) * (1 / n_reg)**(1 - 1 / n_reg),
                       'weight_prob': self._weight_prob(n_iter - 1),
                       'reg_factor': self._reg_factor(n_iter - 1, None)}
        self.final_context = context

        # --- Updating the networks ---
        if compute_theta:
            self.basal = basal
            self.inter = inter
            self.basal_tmp = basal_tmp
            self.inter_tmp = inter_tmp

        # --- Store results ---
        self.kon_theta = kon_vector
        self.kon_beta = y_kon
        self.rna = y_rna
        self.prot = y_prot
        self.samples_data = y_samples
        self.times_data = vect_t_sim
        self.alpha = y_alpha
        self.alpha_c = y_alpha_c
        # Real cell behind each trajectory state and its cell type (stratify later batches)
        self.traj_real_idx = y_real
        self.traj_cell_types = traj_cell_types()
        self.traj_valid = valid


    def _distribution_targets(self, y_kon, y_real, y_samples, vect_t_sim, ks, valid=None):
        """Targets of the distribution term (weight_network_distribution, one_hot_probas = False) of the trajectory
        states: (posteriors (N, G, L), sigmoid targets of the levels (N, G, L) of their real cell, group (N,) =
        sample x time of each state, -1 without real cell or for a virtual state, weight); None if inactive. Genes with
        regions (multiome) have no distribution term (one level)."""
        if not self.weight_network_distribution or self.one_hot_probas or y_real is None:
            return None
        out = self._posterior_levels(y_kon, y_real, y_samples, ks)
        if out is None:
            return None
        P, lev = out
        kb = sigmoid_amplitudes(ks)
        kb = kb[np.asarray(y_samples, dtype=int)] if np.ndim(ks) == 3 else kb[None]
        tau = sigmoid_target(lev, kb[..., :1], kb[..., 1:])
        for g in (self.joint_states or {}):  # multiome: gated levels are no distribution of sigma, left out
            tau[:, g, :] = 0.0
        _, ti = np.unique(vect_t_sim, return_inverse=True)
        keep = np.asarray(y_real) >= 0
        if valid is not None:
            keep &= np.asarray(valid, dtype=bool)
        grp = np.where(keep, np.asarray(y_samples, dtype=int) * (ti.max() + 1) + ti, -1)
        return P, tau, grp, float(self.weight_network_distribution)

    def _distribution_error(self, y_prot, ks, inter, basal, samples_id, samples_data, dist):
        """Distribution term of the stopping error: per cell, sum over the genes of more than two levels (gene
        weights of the cross-entropy, normalised per cell) of the term of the network fit (dist_term)."""
        ns = self.n_stimuli
        sd = self.samples_data if samples_data is None else samples_data
        sid = np.sort(np.unique(sd)) if samples_id is None else np.asarray(samples_id)
        sig = self._sigma_bar(y_prot, ks, inter, basal, sid, sd)
        gw = self._error_gene_weights(ks, sid)[np.searchsorted(sid, sd)]
        wn = gw[:, ns:] / np.maximum(gw[:, ns:].sum(axis=1, keepdims=True), EPS)
        post, tau, grp, lam = dist
        err = 0.0
        for j, g in enumerate(range(ns, sig.shape[1])):
            d = dist_term(grp, post[:, g], tau[:, g], lam)
            if d is not None:
                err += _dist_loss_grad(sig[:, g], d)[0] * np.mean(wn[:, j])
        return err / max(len(sig), 1)

    def _network_targets(self, y_kon, y_real):
        """Targets of the network fit and of the free-running fit: kon of the modes of the states, or (one_hot_probas =
        False) their expectation under the posteriors updated by the network, of the real cell y_real of each state
        (k_low + (k_high - k_low) E[sigma]); y_kon where unavailable; with transit_destination_targets, those of the
        modes the cells are going to (_hard_targets)."""
        if y_real is None or len(y_real) != len(y_kon):
            return y_kon
        hard = self.one_hot_probas or self.modes_soft is None
        if hard and self.modes_target is None:
            return y_kon
        ns = self.n_stimuli
        y_real = np.asarray(y_real, dtype=int)
        yk = np.array(y_kon, copy=True)
        r = y_real >= 0
        yk[r, ns:] = (self.modes_target[y_real[r]] if hard else self._soft_target_modes(y_real[r]))[:, ns:]
        return yk

    def _soft_target_modes(self, rows):
        """Network targets (kon) of the real cells rows with one_hot_probas = False: expected modes under the
        posteriors updated by the network, started from the EMD basins (classification EM), _target_mix x basin +
        (1 - _target_mix) x expected mode."""
        lam = self._target_mix
        soft = self.modes_soft if self.modes_soft_target is None else self.modes_soft_target
        if lam <= 0:
            return soft[rows]
        return lam * self._hard_targets()[rows] + (1 - lam) * soft[rows]

    def _soft_targets_missing(self, y_real, where):
        """True (with a warning) when one_hot_probas = False but the posteriors updated by the network are not
        available for the states y_real (e.g. a model reloaded without soft_modes.npz)."""
        ok = self.one_hot_probas or (self.posteriors_soft is not None and y_real is not None)
        if not ok:
            warnings.warn(f"{where}: one_hot_probas = False but no posteriors updated by the network "
                          "(soft_modes.npz): targets = forcing modes kon_beta")
        return not ok

    def _posterior_levels(self, y_kon, y_real, rows_samples, ks):
        """Posteriors (N, G, L) and levels (N, G, L) (normalised kon; with transit_destination_targets, the targets of
        the levels of each real cell, level_targets) of the real cell of each state (one_hot_probas = False); states
        without real cell, and the stimuli, at their y_kon.
        rows_samples: sample index of each state. None without posteriors."""
        if self.one_hot_probas or self.posteriors_soft is None or y_real is None or len(y_real) != len(y_kon):
            return None
        ns = self.n_stimuli
        y_real = np.asarray(y_real, dtype=int)
        ks = np.asarray(ks, dtype=float)
        L = min(self.posteriors_soft.shape[2], ks.shape[-1])
        N, G = np.shape(y_kon)
        P = np.zeros((N, G, L))
        P[..., 0] = 1.0
        lev = np.repeat(np.asarray(y_kon, dtype=float)[..., None], L, axis=2)
        r = y_real >= 0
        Pr = self.posteriors_soft[y_real[r], ns:, :L]
        P[r, ns:] = Pr / np.maximum(Pr.sum(axis=2, keepdims=True), EPS)
        if self.level_targets is not None:  # destination targets of the levels of each real cell
            lev[r, ns:] = self.level_targets[y_real[r], ns:, :L]
        else:
            lev[r, ns:] = (ks[np.asarray(rows_samples, dtype=int)[r]] if ks.ndim == 3 else ks[None])[:, ns:, :L]
        return P, lev

    def _refine_in_loop(self, y_prot, y_rna, y_kon, y_samples, y_real, valid, times, N_tot, basal, inter, ks,
                        sample_idx, verb=True):
        """
        refine_in_loop: refine_in_loop_epochs optimizer steps of the free-running fit (_fit_free_running) on the
        windows of sde_max_horizon only (whole time course when it fits), on the modes of
        the current trajectories (their proteins start the windows, their mRNA with explicit mRNA): explicit mRNA when
        the trajectories are built with the mRNA (inference_mrnas_direct) or with
        simulation_mrnas_direct, else the model of the simulations (protein-only PDMP with simulation_stochastic,
        else ODE). Constant rates of that model from the current self.d (protein-only models: d1_eff and
        eps = 1 / (1 + r)), rappel towards the literature (d_literature) in the same units, decreasing along the
        updates (sde_lambda_rates x refine_in_loop_decay^k), no scale; the network
        too with refine_theta_with_sde (relative L2 anchor sde_lambda_theta to the current fit). The learned rates are converted back to
        the full (d0, d1) of self.d (ODE: d0 / d1 kept); returns (basal, inter).
        """
        ns = self.n_stimuli
        mode = 'sde2' if (self.inference_mrnas_direct
                          or (self.simulation_mrnas_direct and self.simulation_stochastic)) else \
            ('sde1' if self.simulation_stochastic else 'ode')
        _, _, k1 = self._mixture_terms()
        r = np.maximum(self.d[0] / self.d[1], self.min_ratio)
        d1_s, eps_s = (self.d[1].copy(), 1.0 / r) if mode == 'sde2' else (self.d[1] * r / (1 + r), 1.0 / (1 + r))
        d1_ref, eps_ref = self._literature_rates(mode)
        b_states = self._dilution(y_real)[2]
        b_states_end = self._dilution(y_real, state=True)[2]  # at their own time: ends of the intervals
        # Net growth of the states for the branching (no growth pass yet): prior rates of their real cells
        r_pr = getattr(self, '_prolif_net_rate', None)
        r_states = None if r_pr is None else \
            np.where(y_real >= 0, np.asarray(r_pr, dtype=float)[np.maximum(y_real, 0)], np.nan)
        basal_n, inter_n, d1_c, eps_c, _, _ = self._fit_free_running(
            y_prot, basal, inter, mode, d1_s, eps_s, valid, times, N_tot, ks, k1, sample_idx, b_states, verb=verb,
            b_states_end=b_states_end,
            samples_rows=y_samples, kon_targets=y_kon, real_idx=y_real, rna=y_rna, r_states=r_states, prolif=None,
            temporal=False, learn_scale=False,
            learn_theta=self.refine_theta_with_sde, epochs=self.refine_in_loop_epochs, per_condition=True,
            d1_ref=d1_ref, eps_ref=eps_ref, only_max_horizon=True,
            lam_rates=self.sde_lambda_rates * self.refine_in_loop_decay ** self._n_refine_in_loop, tag='fit_network')
        self._n_refine_in_loop += 1

        def full_rates(c):
            # Full (d0, d1) of kinetics c from the fitted rates of the model
            d = self.d.copy()
            d1n, epsn = d1_c[c, 0, ns:], eps_c[c, 0, ns:]
            d0n = d1n / epsn
            if mode == 'sde2':
                d[1, ns:], d[0, ns:] = d1n, d0n
            elif mode == 'sde1':  # d1_eff and d0: d1 = d0 d1_eff / (d0 - d1_eff)
                d[0, ns:] = d0n
                d[1, ns:] = d0n * d1n / np.maximum(d0n - d1n, 1e-12)
            else:  # ODE: d1_eff only, the ratio d0 / d1 kept
                d[1, ns:] = d1n * (1 + r[ns:]) / r[ns:]
                d[0, ns:] = r[ns:] * d[1, ns:]
            return d

        if d1_c.shape[0] > 1:  # one fit per condition (degradation_rates_per_condition): rates of each sample
            cond = np.asarray(self.sample_conditions, dtype=int)
            self.d_samples = np.stack([full_rates(c) for c in cond])
            self.d = self.d_samples.mean(axis=0)
        else:
            self.d = full_rates(0)
        if verb:
            lit = self.d_literature
            print(f"[fit_network] refine_in_loop ({mode}): d1 x{np.exp(np.mean(np.log(self.d[1, ns:] / lit[1, ns:]))):.3f}, "
                  f"d0 / d1 median {np.median(self.d[0, ns:] / self.d[1, ns:]):.3g} "
                  f"(literature {np.median(lit[0, ns:] / lit[1, ns:]):.3g})")
        return basal_n, inter_n

    @staticmethod
    def _normalize_theta(arr, G_tot, n_samples=1, is_inter=False):
        """Normalize basal/inter init or ref arrays (former trailing network axis of size 1 dropped).

        For inter (is_inter=True): (G, G) common, or (n_samples, G, G) per sample → as-is.
        For basal (is_inter=False): (G,) → (1, G) broadcast to 1 sample; (n_samples, G) → as-is.

        Returns None if arr is None.
        """
        if arr is None:
            return None
        arr = drop_network_axis(np.asarray(arr, dtype=float))
        if not is_inter and arr.ndim == 1:
            return arr[np.newaxis, :]
        return arr

    def fit_network(
        self,
        data,
        vect_samples_id=None,
        basal_init=None,
        inter_init=None,
        basal_ref=None,
        inter_ref=None,
        verb=True,
        stimulus_schedule=None,
        transition_rates=None,
        transition_effects=None,
        time_key='time',
        hard_forcing_ref=None,
        ref_constraint_pct=None,
        vect_conditions=None,
    ):
        """
        Fit the gene regulatory network to the RNA expression data.

        Parameters
        ----------
        data : ndarray or AnnData
            RNA expression matrix (cells × genes).
        vect_samples_id : ndarray or None
            Array of sample labels (same size as data), or None if only one sample.
        basal_init : ndarray or None
            Initial basal rates: shape (G,) broadcast to all samples, or (n_samples, G).
        inter_init : ndarray or None
            Initial interaction matrix: shape (G, G), or (n_samples, G, G) with network conditions.
        basal_ref : ndarray or None
            Regularization target for basal rates, same shape rules as basal_init.
            Defaults to zeros (no penalization towards a prior).
        inter_ref : ndarray or None
            Regularization target for interactions, same shape rules as inter_init.
            Defaults to zeros.
        verb : bool
            Whether to print progress.
        vect_conditions : ndarray or None
            Network condition of each cell (obs['network_condition'] of an AnnData if None); with
            >= 2 conditions each has its own network, see network_condition_pen. Every sample
            (dataset_id) must belong to one condition.
        """
        self._floor_mrna_degradation(verb=verb)
        seed_everything(self.seed)

        # --- Initialization ---
        data_rna = self._parse_input(data, time_key, scale_depth=True)  # counts at the reference depth
        if stimulus_schedule is not None or self._stim_schedule is None:
            self._stim_schedule = self._build_stimulus_schedule(
                np.sort(np.unique(data_rna[:, 0])), stimulus_schedule)
        G_tot = data_rna.shape[1]
        vect_t = data_rna[:, 0]
        ns = self.n_stimuli
        self._real_t, self._real_rna = vect_t, data_rna  # real cells: targets of the free-running fit (refine_in_loop)
        self._real_depth = self._depth_factors(data)  # depth of the real cells: Poisson sampling in the bridges

        # --- Adapt ref_network ---
        self.ref_network = signed_floor(self.ref_network, self.prior_network_pen)  # keeps signed priors
        self.ref_network[:ns, :] = self.stimulus
        self._apply_stimulus_targets()
        self.ref_network = self.information_prior(self.ref_network, data=data, time_key=time_key, verb=verb)
        print(self._stim_schedule)
        for g in range(ns, G_tot):
            l_max = len(np.unique(self.modes[:, g]))
            if l_max < 2:
                self.ref_network[g, :], self.ref_network[:, g] = 0, 0

        # Auto-extract vect_samples_id from AnnData if not provided
        try:
            import anndata
            if isinstance(data, anndata.AnnData) and vect_samples_id is None and 'dataset_id' in data.obs:
                vect_samples_id = data.obs['dataset_id'].values
            if isinstance(data, anndata.AnnData) and vect_conditions is None and 'network_condition' in data.obs:
                vect_conditions = data.obs['network_condition'].values
        except ImportError:
            pass

        self._load_ot_constraints(data, transition_rates, transition_effects)

        # If no sample ID provided, assume one global sample
        if vect_samples_id is None:
            vect_samples_id = np.zeros_like(vect_t)

        # Unique time points and sample IDs
        times = np.sort(np.unique(vect_t))
        samples_id = np.sort(np.unique(vect_samples_id))
        self.set_sample_names(samples_id)  # per-sample stimulus schedules
        self._set_interval_rates(vect_t, vect_samples_id)  # source rates of the intervals, stimulus included
        self.set_network_conditions(vect_samples_id, samples_id, vect_conditions, verb=verb)
        # Genes of each sample's condition (select_genes_per_condition)
        self.gene_mask = None
        if hasattr(data, 'uns'):
            self.set_gene_mask(data, [str(s) for s in samples_id], verb=verb)
        self.d_samples = None
        self._real_sample_idx = np.searchsorted(samples_id, vect_samples_id)  # sample index of each real cell

        # --- Compute number of real cells per time/sample ---
        nb_cells = np.zeros((len(samples_id), len(times)), dtype=int)
        for s, sample in enumerate(samples_id):
            for t_idx, t in enumerate(times):
                nb_cells[s, t_idx] = np.sum((vect_t == t) & (vect_samples_id == sample))

        if verb:
            print("[fit_network] Cell counts per sample/timepoint and genes:\n", nb_cells, G_tot)

        # Timepoints of each sample (samples may miss some of the timepoints)
        observed = nb_cells > 0
        first_t = [int(np.argmax(observed[s])) for s in range(len(samples_id))]
        if not observed.all() and verb:
            print("[fit_network] Samples with their own timepoints: "
                  + '; '.join(f"{sample}: {times[observed[s]].tolist()}" for s, sample in enumerate(samples_id)))
        if any(f > 0 for f in first_t):
            print("[fit_network] Warning: samples starting after the first timepoint; their simulations start at "
                  "the first timepoint from their first observed states")

        # --- Define number of cells used for inference ---
        N_samples = []
        for s in range(len(samples_id)):
            n = int(np.quantile(nb_cells[s][observed[s]], self.quant_samples))
            q, r = divmod(n, self.batch_size_traj) 
            if q == 0: N_samples.append(n)
            else: N_samples.append(min(self.batch_size_traj + 1+int(r/q), n))

        N_full = [int(np.quantile(nb_cells[s][observed[s]], self.quant_samples)) for s in range(len(samples_id))]

        if verb:
            print("[fit_network] Number of simulated cells per sample:", N_samples)
            print("[fit_network] Number of total cells per sample:", N_full)

        # --- Choose initial cells per sample ---
        init_cells_full = [
            minimal_repetition_choice(nb_cells[s, first_t[s]], N_full[s],
                                      labels=self._t0_cell_types(vect_t, vect_samples_id, sample, times[first_t[s]]))
            for s, sample in enumerate(samples_id)
        ]

        # --- Extract kinetic parameters ---
        ks, s1, _ = self._mixture_terms()

        # --- Normalize init/ref arrays to (n_samples, G_tot) / (G_tot, G_tot) ---
        n_samples = len(samples_id)
        basal_init = self._normalize_theta(basal_init, G_tot, n_samples, is_inter=False)
        inter_init = self._normalize_theta(inter_init, G_tot, n_samples, is_inter=True)
        basal_ref  = self._normalize_theta(basal_ref,  G_tot, n_samples, is_inter=False)
        inter_ref  = self._normalize_theta(inter_ref,  G_tot, n_samples, is_inter=True)

        # --- Build per-cell KO/OV mask from basal_ref (±100 entries) ─────────
        # kov_cell_mask[cell, g] = -1 (KO) / +1 (OV) / 0 (unconstrained)
        kov_cell_mask = None
        if basal_ref is not None:
            br = np.asarray(basal_ref, dtype=float)
            if br.ndim == 2 and np.any(np.abs(br) > 50):
                cm = np.zeros((len(vect_t), G_tot), dtype=np.int8)
                for s_idx, s in enumerate(samples_id):
                    cell_idx = np.where(vect_samples_id == s)[0]
                    ko_genes = np.where(br[s_idx] < -50)[0]
                    ov_genes = np.where(br[s_idx] >  50)[0]
                    if len(cell_idx) and len(ko_genes):
                        cm[np.ix_(cell_idx, ko_genes)] = -1
                    if len(cell_idx) and len(ov_genes):
                        cm[np.ix_(cell_idx, ov_genes)] =  1
                if np.any(cm != 0):
                    kov_cell_mask = cm

        self._check_mixed(hard_forcing_ref if hard_forcing_ref is not None else self.hard_forcing_ref)
        # --- Observed proteins: EM on the real cells, without trajectories ---
        if self.observed_prot is not None:
            self.fit_observed_proteins(
                self.observed_prot[:, ns:], data_rna, vect_t, vect_samples_id, times, samples_id, ks, N_full, G_tot,
                self.min_n_loops, self.count_max, self.intensity_prior, basal_init=basal_init, inter_init=inter_init,
                basal_ref=basal_ref, inter_ref=inter_ref, verb=verb, kov_cell_mask=kov_cell_mask,
                hard_forcing_ref=hard_forcing_ref if hard_forcing_ref is not None else self.hard_forcing_ref,
                ref_constraint_pct=ref_constraint_pct if ref_constraint_pct is not None else self.ref_constraint_pct)
        else:
            # --- Infer theta (basal/interactions) on reduced simulations with mixing ---
            self.loop_trajectories(
                data_rna=data_rna,
                vect_t=vect_t,
                vect_samples_id=vect_samples_id,
                times=times,
                samples_id=samples_id,
                ks=ks,
                s1=s1,
                init_cells_full=init_cells_full,
                N_full=N_full,
                N_samples=N_samples,
                G_tot=G_tot,
                min_n_loops=self.min_n_loops,
                count_max=self.count_max,
                intensity_prior=self.intensity_prior,
                basal_init=basal_init,
                inter_init=inter_init,
                basal_ref=basal_ref,
                inter_ref=inter_ref,
                verb=verb,
                compute_theta=True,
                initialize_alpha=True,
                kov_cell_mask=kov_cell_mask,
                hard_forcing_ref=hard_forcing_ref if hard_forcing_ref is not None else self.hard_forcing_ref,
                ref_constraint_pct=ref_constraint_pct if ref_constraint_pct is not None else self.ref_constraint_pct,
            )
        # --- Print results (optional) ---
        if verb:
            for title, inter, basal in (("Final", self.inter, self.basal),
                                        ("Intermediate", self.inter_tmp, self.basal_tmp)):
                print(f"\n[fit_network] {title} network:")
                for c, inter_c in self.condition_networks(inter).items():
                    print(f"  {'' if c is None else f'Condition {c} | '}Interactions:\n", inter_c.T)
                print("  Basal:\n", basal.mean(axis=0))
                if title == "Final" and self.chrom_net is not None and self.chrom_regions is not None:
                    net = self.chrom_net
                    from ..multiome.mixture import region_genes
                    genes = [list(self.n_stimuli + g) for g in region_genes(self.chrom_regions)]
                    print(f"\n[fit_network] Chromatin network (rows: the regions, of the genes {genes}; columns: "
                          "the regulators):")
                    print("  Interactions:\n", np.round(np.asarray(net['inter_c'], dtype=float).T, 3))
                    print("  Basal:\n", np.round(np.asarray(net['basal_c'], dtype=float), 3))
                    print("  Speeds kbar:\n", np.round(np.asarray(net['kbar'], dtype=float), 4))
                    if net.get('spec_c') is not None:
                        from ..inference.sigma import family_name
                        print("  Families:\n", [family_name(tuple(f)) for f in np.asarray(net['spec_c'])[:len(genes)]])
            

    def _fm_fractions(self, alpha, kon_start, kon_stop, Q):
        """
        Flow-matching nodes (n, Q) of the intervals (time fractions, fm_fraction): around the mean switch a (n,) of the
        state (flow_matching_nodes_position 'mean'), a = mean of the switching fractions alpha (n, G_genes) of the
        genes weighted by the size of their change of mode (as birth_alpha; 1/2 if none changes), or equally spaced
        (None).
        """
        ns, tol = self.n_stimuli, self.alpha_threshold
        alpha = np.asarray(alpha, dtype=float)
        w = np.minimum((np.abs(np.asarray(kon_stop)[:, ns:] - np.asarray(kon_start)[:, ns:]) / max(tol, EPS))
                       ** (1 / tol), 1.0)
        a = np.where(w.sum(axis=1) > 0, (w * alpha).sum(axis=1) / np.maximum(w.sum(axis=1), EPS), 0.5)
        centred = self._fm_centred()
        return np.stack([fm_fraction(a, q, Q, centred) for q in range(Q)], axis=1)

    def _fm_centred(self):
        """flow_matching_nodes_position: True for 'mean', False for None (equally spaced nodes)."""
        pos = self.flow_matching_nodes_position
        if pos in (None, 'None', 'none', ''):
            return False
        if pos == 'mean':
            return True
        raise ValueError(f"flow_matching_nodes_position must be 'mean' or None, not {pos!r}")

    def _chrom_binary(self):
        """Binary regions of the mixture (indices): those of the chromatin network."""
        return np.flatnonzero(np.sum(np.isfinite(self.chrom_regions['levels']), axis=1) == 2)

    def _chrom_members(self):
        """Members of the modules of chrom_regions (multiome.modules.Members)."""
        from ..multiome.modules import members_of
        return members_of(self.chrom_regions)

    def _fragment_likelihoods(self):
        """Likelihoods (L0, L1) (N, R) of the member fragments of the real cells closed / open (fragments alone),
        cached (the data are fixed)."""
        cr = self.chrom_regions
        cache = getattr(self, '_fragment_lik_cache', None)
        if cache is not None and cache[0] is cr['Ym']:
            return cache[1]
        out = self._chrom_members().likelihoods(cr['Ym'], cr['capture'])
        self._fragment_lik_cache = (cr['Ym'], out)
        return out

    def _chrom_initial(self, vect_t, G_tot):
        """Chromatin network before any fit (multiome.chromatin_fit.initial_chromatin)."""
        from ..multiome.chromatin_fit import initial_chromatin
        return initial_chromatin(self.chrom_regions['post_c'][:, :, 1], vect_t, self._chrom_binary(), G_tot,
                                 seed=0 if self.seed is None else self.seed, spec_c=self._chrom_spec_now(),
                                 kbar0=getattr(self, '_chrom_kbar_clock', None),
                                 rates=self._chrom_growth_rates(vect_t))

    def _chrom_spec_now(self):
        """Families of the opening function of the regions in the loop (sigma.chrom_spec; None: logistic of a linear
        input, without model_learning_chrom)."""
        fams = getattr(self, '_chrom_fams', None)
        return None if fams is None else chrom_spec(fams, *self._chrom_regs)

    @staticmethod
    def _chrom_soft_pairs(coupling, src_cells, tgt_cells, P_src, P_end, stim_end, dt, mass=0.99, k_max=20):
        """Pairs of an OT plan coupling (n1, n2) for the chromatin (soft plan): for each source its targets of largest
        weight up to mass of its row (at most k_max), weights summing to the number of targets of the batch; nodes (n, 2,
        G_tot) = source proteins P_src and end proteins P_end (n1, n2, genes), both with the stimuli stim_end in force
        over the interval from its start (t_j+), as the two-node chromatin bridge of the transport cost."""
        C = np.maximum(np.asarray(coupling, dtype=float), 0.0)
        if C.sum() <= 0:
            return None
        rows, cols = [], []
        for i in range(C.shape[0]):
            order = np.argsort(-C[i])
            cum = np.cumsum(C[i, order])
            if cum[-1] <= 0:
                continue
            k = min(int(np.searchsorted(cum, mass * cum[-1])) + 1, k_max)
            rows.append(np.full(k, i))
            cols.append(order[:k])
        if not rows:
            return None
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        w = C[rows, cols]
        w = w / w.sum() * len(tgt_cells)
        stim = np.broadcast_to(np.asarray(stim_end, dtype=float), (len(rows), len(stim_end)))
        start = np.array(np.asarray(P_src, dtype=float)[rows])
        start[:, :len(stim_end)] = stim  # stimuli in force over the interval from its start, as the bridges of the GRN
        end = np.concatenate([stim, P_end[rows, cols]], axis=1)
        return dict(nodes=np.stack([start, end], axis=1), dt=np.full(len(rows), dt),
                    src=np.asarray(src_cells)[rows], tgt=np.asarray(tgt_cells)[cols], w=w)

    def _chrom_pairs(self):
        """Pairs of the plans of the last transport pass (_chrom_soft_pairs of every batch), None without any."""
        parts = getattr(self, '_chrom_collect', None)
        if not parts:
            return None
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _select_chrom_families(self, iv, vect_t, cands, cur, pending, fit_kw, it, verb=True):
        """Model learning of the chromatin opening function at iteration it: the chromatin network fitted on the pairs
        iv with every candidate family cands for every region, scored per region by the chromatin term of the
        transport on these pairs (_chrom_error: the data of the fit); a region changes family as a GRN target
        (_switch_families: model_learning_margin at two consecutive selections; cur, pending updated in place).
        Returns the network of the current families, each region from the fit of its family."""
        from ..inference.sigma import family_name
        R = len(cur)
        nets, scores = [], np.full((len(cands), R), np.inf)
        for f, fam in enumerate(cands):
            net_f = self._fit_chromatin(iv, vect_t, spec_c=chrom_spec(np.tile(np.array(fam, dtype=float), (R, 1)),
                                                                      *self._chrom_regs), **fit_kw)
            nets.append(net_f)
            sc = self._chrom_error(iv, net=net_f, per_region=True)
            scores[f] = np.where(np.isfinite(sc), sc, np.inf)
        self._switch_families(cur, scores, np.isfinite(scores).all(axis=0), pending)
        self._chrom_fams = np.array([cands[c] for c in cur], dtype=float)
        net = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in nets[0].items()}
        for r in range(R):
            src = nets[cur[r]]
            for k in ('basal_c', 'kbar', 'kbar_min', 'lam', 'loglik', 'fitted', 'first_fit', 'flat'):
                if k in net:
                    net[k][r] = src[k][r]
            net['inter_c'][:, r] = src['inter_c'][:, r]
        net['spec_c'] = self._chrom_spec_now()
        if verb:
            counts = ', '.join(f"{family_name(c)}: {int(np.sum(cur == f))}" for f, c in enumerate(cands))
            print(f"[model_learning] chromatin, iteration {it}: families of the regions {counts}")
        return net

    def _chrom_ratio_frozen(self):
        """True once the chromatin terms are ramped in (_chrom_ramp 1, and the test pass): the ratio of the scales of
        the network and chromatin terms of the transport is then kept per interval (_chrom_ratio_ema), so that the weight
        of the chromatin term no longer drifts (a median of a sharp chromatin term relative to its best source falls
        towards 0)."""
        return float(getattr(self, '_chrom_ramp', 0.0)) >= 1.0

    def _chrom_error(self, iv, net=None, per_region=False):
        """Chromatin error of the stopping criterion: the chromatin term of the transport on the pairs iv of the plans
        (_chrom_pairs) under the chromatin network net (None: the current one) (multiome.chromatin_fit.chromatin_nll);
        per_region: the term of each region."""
        from ..multiome.chromatin_fit import chromatin_nll
        cr = self.chrom_regions
        return chromatin_nll(self.chrom_net if net is None else net, iv['nodes'], iv['dt'], iv['src'], iv['tgt'],
                             iv.get('w', np.ones(len(iv['src']))), cr['post_c'][:, :, 1], cr['Ym'], cr['capture'],
                             self._chrom_members(), per_region=per_region, readout=self._chrom_readout())

    def _fit_chromatin(self, iv, vect_t, verb=True, prior_weight=1.0, kbar_fixed=None, prune=False, spec_c=None):
        """Chromatin network of the binary regions (multiome.chromatin_fit) on the pairs iv of the plans (_chrom_pairs),
        each weighted by the cells at its end time over the intervals ending there (or the weights of the pairs of the
        plans); refinement (prune False) or EBIC path (prune True) with the settings of the network fits (each region
        capped at network_bic_max_regulators in both); spec_c:
        families of the regions (None: the current ones, _chrom_spec_now)."""
        from ..multiome.chromatin_fit import fit_chromatin_network
        nodes, dt, src, tgt = iv['nodes'], iv['dt'], iv['src'], iv['tgt']
        vect_t = np.asarray(vect_t, dtype=float)
        if 'w' in iv:  # pairs of the plans: their weights
            w = np.asarray(iv['w'], dtype=float)
        else:
            t_end = vect_t[tgt]
            ends, n_int = np.unique(t_end, return_counts=True)
            per = {t: np.sum(vect_t == t) / n for t, n in zip(ends, n_int)}
            w = np.array([per[t] for t in t_end])
        cr = self.chrom_regions
        tilt = None
        if self.chrom_stationary_start:
            nodes, dt, src, tgt, w = self._chrom_stationary_rows(nodes, dt, src, tgt, w, vect_t)
            tilt = self._chrom_growth_tilt(vect_t)
        binary = self._chrom_binary()
        if verb and len(binary) < len(cr['levels']):
            print(f"[chromatin] Warning: {len(cr['levels']) - len(binary)} region(s) with intermediate levels not fitted "
                  "(binary regions only for now)")
        return fit_chromatin_network(nodes, dt, src, tgt, w, cr['post_c'][:, :, 1], cr['Ym'], cr['capture'],
                                     self._chrom_members(), vect_t, binary, own=self._region_own(),
                                     qut_level=self.chrom_qut_level, ebic_gamma=self.network_bic_gamma,
                                     seed=0 if self.seed is None else self.seed, verb=verb,
                                     prior_weight=prior_weight, kbar_fixed=kbar_fixed,
                                     network_ridge=self.chrom_network_ridge, prune=prune, relaxed=bool(self.network_relaxed),
                                     max_bound=float(self.max_bound), refine_max_bound=float(self.refine_max_bound),
                                     tie=self.network_bic_tie, min_intensity=float(self.seuil_min_network_intensity),
                                     self_reg=bool(self.chrom_self_regulation),
                                     debias=bool(self.network_bic_debias_bound),
                                     debias_steps=int(self.network_bic_debias_steps),
                                     debias_joint=bool(self.network_bic_debias_joint),
                                     ordered=bool(self.network_bic_ordered),
                                     spec_c=self._chrom_spec_now() if spec_c is None else spec_c,
                                     no_regulators=self._chrom_constant(), mu_r=self._chrom_speed_centres(),
                                     readout=self._chrom_readout(), prior=self._chrom_prior(),
                                     max_regulators=self.network_bic_max_regulators,
                                     rates=self._chrom_growth_rates(vect_t), tilt=tilt)

    def _chrom_prior(self):
        """Prior weights (G_tot, R) of the chromatin network (ref_network_chrom) as the GRN uses ref_network: the rows of
        the stimuli at self.stimulus, the self-regulation of each region allowed (weight 1 at least), raised to
        prior_network_pen (signed_floor); None without ref_network_chrom."""
        ref = getattr(self, 'ref_network_chrom', None)
        cr = self.chrom_regions
        if ref is None or cr is None:
            return None
        P = np.array(ref, dtype=float)
        ns = self.n_stimuli
        P[:ns, :] = self.stimulus
        for r, own in enumerate(self._region_own()):  # the genes of each region allowed at full weight
            P[own, r] = np.where(np.abs(P[own, r]) < 1.0, 1.0, P[own, r])
        return signed_floor(P, self.prior_network_pen)

    def _chrom_readout(self, force=False):
        """Likelihoods (L0, L1 (N, R)) closed / open of the data of the real cells on their regions read by the joint
        mixture (multiome.chromatin_fit.readout_likelihoods, groups sample x time) and the samplers (R,) of their null
        draws (JointReadoutSampler; None for the regions without joint states), cached (the posteriors of the mixture
        are fixed); None with chrom_rna_readout False (force: computed anyway)."""
        cr = self.chrom_regions
        if (not self.chrom_rna_readout and not force) or cr is None:
            return None
        cache = getattr(self, '_readout_cache', None)
        if cache is not None and cache[0] is cr['post_c']:
            return cache[1]
        from ..multiome.chromatin_fit import readout_likelihoods, JointReadoutSampler
        post = np.asarray(cr['post_c'][:, :, 1], dtype=float)
        t = np.asarray(self._real_t, dtype=float)
        s = getattr(self, '_real_sample_idx', None)
        s = np.zeros(len(t), dtype=int) if s is None or len(s) != len(t) else np.asarray(s, dtype=int)
        groups = np.unique(np.stack([s, t], axis=1), axis=0, return_inverse=True)[1].ravel()
        L0, L1, pi = readout_likelihoods(post, groups)
        samplers = [None] * post.shape[1]
        js_all, ns = self.joint_states or {}, self.n_stimuli
        mem = self._chrom_members()
        for r, own in enumerate(self._region_own()):  # a shared region: drawn under its first gene
            if not len(own):
                continue
            g = int(own[0]) - ns
            js = js_all.get(ns + int(g))
            if js is None or js.get('rna') is None or r not in set(np.asarray(js['regions'], dtype=int)):
                continue
            regs = np.asarray(js['regions'], dtype=int)
            lv = [np.asarray(row)[np.isfinite(row)] for row in np.asarray(cr['levels'], dtype=float)[regs]]
            Wu = np.stack([np.asarray(js['wu'][float(x)], dtype=float) for x in t])
            Wc = np.stack([np.asarray(js['wc'][float(x)], dtype=float) for x in t])
            parts = []
            for rr in regs:  # members of each module of the gene: one peak at a = 1 read alone
                _, a_r, e_r = mem.subset(int(rr))
                parts.append((None, float(e_r[0])) if len(a_r) == 1 and a_r[0] == 1.0 else (a_r, e_r))
            samplers[r] = JointReadoutSampler(Wu, Wc, js['rna'], float(self.a[-1, ns + int(g)]), lv, parts,
                                              js['combos'], int(np.flatnonzero(regs == r)[0]), cr['capture'],
                                              mem.copies, pi[:, r])
        out = (L0, L1, samplers)
        self._readout_cache = (cr['post_c'], out)
        return out

    def _chrom_stationary_rows(self, nodes, dt, src, tgt, w, vect_t):
        """Intervals plus the stationary-start rows of the cells at the first time of their sample
        (multiome.chromatin_fit.stationary_start; vect_t: times of the real cells)."""
        from ..multiome.chromatin_fit import stationary_start
        vect_t = np.asarray(vect_t, dtype=float)
        s = getattr(self, '_real_sample_idx', None)
        s = np.zeros(len(vect_t), dtype=int) if s is None or len(s) != len(vect_t) else np.asarray(s, dtype=int)
        first = np.zeros(len(vect_t), dtype=bool)
        for k in np.unique(s):
            first |= (s == k) & (vect_t == vect_t[s == k].min())
        return stationary_start(nodes, dt, src, tgt, w, first)

    def _chrom_growth_rates(self, vect_t):
        """Net proliferation rates (r_src, r_tgt) of the real cells (times vect_t) over the interval that starts at
        their time and at their own time (the marginals of the transport), for the lower bound of the speeds
        (multiome.chromatin_fit.speed_lower_bound); None without rates."""
        r_src, r_tgt = getattr(self, '_prolif_net_rate', None), getattr(self, '_state_net_rate', None)
        n = len(vect_t)
        if r_src is None or len(r_src) != n:
            return None
        r_tgt = r_src if r_tgt is None or len(r_tgt) != n else r_tgt
        return np.asarray(r_src, dtype=float), np.asarray(r_tgt, dtype=float)

    def _chrom_growth_tilt(self, vect_t):
        """Growth tilt (N, R) of the stationary start (multiome.chromatin_fit.stationary_open): for the cells at the
        first time of their sample, the net proliferation rate of the open cells of each region minus that of its closed
        ones at that time and in that sample (state rates, accessibility on the fragments alone, growth_contrast), 0
        elsewhere; None without rates. Cached (rates and fragments are fixed)."""
        from ..multiome.chromatin_fit import growth_contrast
        r = getattr(self, '_state_net_rate', None)
        vect_t = np.asarray(vect_t, dtype=float)
        if r is None or len(r) != len(vect_t):
            return None
        s = getattr(self, '_real_sample_idx', None)
        s = np.zeros(len(vect_t), dtype=int) if s is None or len(s) != len(vect_t) else np.asarray(s, dtype=int)
        key = (id(self.chrom_regions['Ym']), np.asarray(r, float).tobytes(), vect_t.tobytes(), s.tobytes())
        cache = getattr(self, '_growth_tilt_cache', None)
        if cache is not None and cache[0] == key:
            return cache[1]
        first = np.zeros(len(vect_t), dtype=bool)
        for k in np.unique(s):
            first |= (s == k) & (vect_t == vect_t[s == k].min())
        groups = np.where(first, s, -1)  # one group per sample at its first time
        L0, L1 = self._fragment_likelihoods()
        tilt = growth_contrast(L0[first], L1[first], np.asarray(r, dtype=float)[first], groups[first])
        out = np.zeros(L0.shape)
        out[first] = tilt
        self._growth_tilt_cache = (key, out)
        return out

    def _chrom_speed_centres(self):
        """Logs (R,) of the centres of the speed priors of the loop fits: the speeds of the in-loop free-running fit,
        else those of the mRNA clock (NaN: the default centre); None without any."""
        out = None
        for k in (getattr(self, '_chrom_kbar_clock', None), getattr(self, '_chrom_kbar_prior', None)):
            if k is not None:
                k = np.asarray(k, dtype=float)
                out = np.where(np.isfinite(k) & (k > 0), np.log(np.where(k > 0, k, 1.0)), np.nan if out is None
                               else out)
        return out

    def _chrom_kbar_ref(self, R):
        """Speeds (R,) of reference of the in-loop free-running fit (its rappel): those of the mRNA clock, else the
        prior centre of the sampling times."""
        from ..multiome.chromatin_fit import speed_prior_centre
        ref = np.full(R, np.exp(speed_prior_centre(self._real_t)))
        clock = getattr(self, '_chrom_kbar_clock', None)
        if clock is not None:
            ok = np.isfinite(clock) & (np.asarray(clock) > 0)
            ref[ok] = np.asarray(clock)[ok]
        return ref

    def _chrom_clock_speeds(self, verb=True):
        """Speeds (R,) of the binary regions from the mRNA clock of infer_mixture (chrom_regions['clock_kbar']); NaN
        elsewhere."""
        cr = self.chrom_regions
        R = len(cr['levels'])
        out = np.full(R, np.nan)
        binary = np.asarray(self._chrom_binary(), dtype=int)
        out[binary] = np.asarray(cr.get('clock_kbar', np.full(R, np.nan)), dtype=float)[binary]
        if verb:
            print("[chromatin] speeds of the regions from the mRNA clock of infer_mixture: " + ', '.join(
                f"region {r} {out[r]:.3g}" for r in binary))
        return out

    def _chrom_constant(self):
        """Regions without variability (R,) bool: their minority level (posterior > 0.5) below chrom_min_level_fraction
        of the cells; fitted without regulators."""
        p_open = self.chrom_regions['post_c'][:, :, 1]
        frac = np.minimum(np.mean(p_open > 0.5, axis=0), np.mean(p_open < 0.5, axis=0))
        return frac < float(self.chrom_min_level_fraction)

    def _chrom_ancestors(self, iv, n_cells):
        """Open probability (n_cells, R) of each real cell and region from its ancestors: the open posterior of the
        source of each interval ending at the cell propagated along its bridge by the chromatin network, mean over
        these intervals (NaN without ancestor or for the regions not fitted)."""
        from ..multiome.chromatin_fit import open_after
        p = open_after(self.chrom_net, iv['nodes'], iv['dt'], self.chrom_regions['post_c'][iv['src'], :, 1])
        ok = np.isfinite(p)
        w = np.asarray(iv.get('w', np.ones(len(p))), dtype=float)[:, None]  # weights of the pairs of the plans
        tot, cnt = np.zeros((n_cells, p.shape[1])), np.zeros((n_cells, p.shape[1]))
        np.add.at(tot, iv['tgt'], np.where(ok, p * w, 0.0))
        np.add.at(cnt, iv['tgt'], ok * w)
        return np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1.0), np.nan)

    def _chrom_ot_kwargs(self, src_cells, tgt_cells, P_src, dt, stim=None):
        """Multiome arguments of my_otdistance: gates of the sources (direct term with the mRNA), and with a chromatin
        network the two-node chromatin bridge of each pair (source part chrom_a, end weight chrom_w1, likelihoods of
        the fragments of the targets closed / open, network) for the sources src_cells (proteins P_src (n1, G_tot),
        stimuli included, replaced by stim, those in force over the interval) and the targets tgt_cells over an
        interval of length dt; {} without regions."""
        from ..multiome.chromatin_fit import bridge_terms
        ns, gates = self.n_stimuli, self._gates_now()
        if gates is None:
            return {}
        out = dict(gate_init=np.ascontiguousarray(gates[src_cells, ns:], dtype=np.float64))
        net, cr = self.chrom_net, self.chrom_regions
        ramp = float(getattr(self, '_chrom_ramp', 1.0))
        if net is None or cr is None or not np.any(net['fitted']) or not self.weight_chromatin_cost or ramp <= 0:
            return out
        fit = np.asarray(net['fitted'], dtype=bool)
        D, w0, w1 = bridge_terms(net, dt)
        theta = np.where(fit[None, :], net['inter_c'], 0.0)
        basal = np.where(fit, net['basal_c'], 0.0)
        P_src = np.array(P_src, dtype=float)
        if stim is not None:
            P_src[:, :len(stim)] = stim
        spec_c = net.get('spec_c')
        z_src = basal[None, :] + (P_src @ theta if spec_c is None else np.stack(
            [chrom_features(P_src, r, spec_c) @ theta[:, r] for r in range(len(basal))], axis=1))
        sig_src = 1.0 / (1.0 + np.exp(-np.clip(z_src, -50, 50)))
        a = np.where(fit[None, :], cr['post_c'][src_cells, :, 1] * D[None, :] + w0[None, :] * sig_src, 0.5)
        rd = self._chrom_readout()
        if rd is not None:  # data of the targets read by the joint mixture (fragments and mRNA)
            L0, L1 = rd[0][tgt_cells], rd[1][tgt_cells]
        else:
            L0, L1 = (x[tgt_cells] for x in self._fragment_likelihoods())
        f = lambda x: np.ascontiguousarray(x, dtype=np.float64)
        out.update(chrom_a=f(a), chrom_w1=f(np.where(fit, w1, 0.0)), chrom_L0=f(np.where(fit[None, :], L0, 1.0)),
                   chrom_L1=f(np.where(fit[None, :], L1, 1.0)), chrom_theta=f(theta), chrom_basal=f(basal),
                   chrom_spec=f(np.zeros((0, 3)) if spec_c is None else spec_c),
                   chrom_scale=ramp * float(self.weight_chromatin_cost))
        return out

    def _fill_path_prot(self, path, idx_next, alpha, delta_t, d1, P0, M0, M1, mode_init, mode_end, s, d1_end=None,
                        alpha_b=None, d0=None, P1=None, d1_prod=None, stim_end=None, kon_start=None, kon_stop=None,
                        d0_end=None, gate_start=None, gate_stop=None, chrom=None, noise=None):
        """
        Flow matching: path.nodes.shape[1] nodes in each interval ending at rows idx_next (_fm_fractions) and fill the
        protein states of every gene there (each gene switching at its own alpha, stimuli at their end value
        stim_end), the kon of each target in force at each node (kon_start, mode of the start state, before its
        switch; kon_stop, that of the end state, after it), with gate_start / gate_stop (N, G_genes) (multiome) the gate
        of each target in force there, consistent with its kon (start cell before its switch, end cell after it: the
        effective switch moves the gate and the basin together), and equal weights 1 / Q on the nodes (0 on the end
        state). Arrays P0..mode_end and alpha are (N, G_genes); d1 / d1_end: relaxation rates before / after the
        switch of the birth rate at alpha_b (birth_alpha), d1_end=None: no dilution. d0 given: mRNA bridges
        (prot_bridge, production d1_prod) conditioned on the end proteins P1, M0 / M1 being the mRNA in kon units
        and mode_init / mode_end the kon levels, the mRNA relaxing at d0 before alpha_b and d0_end after (mrna_dilution;
        None = d0); else the flow of find_next_prot (prot_along). chrom (multiome, _chrom_rows): the genes with a
        changing region on their chromatin segments, their gate moving at the switch fractions of their regions. noise:
        (k0, k1, u0, u1) of the bridges (bridge_noise), None: exact mRNA and shared rate.
        """
        ns = self.n_stimuli
        Qn = path.nodes.shape[1]
        if d0 is not None and noise is None:
            z_ = np.zeros(np.shape(M0))
            noise = (z_, z_, z_ + 1.0, z_ + 1.0)
        rows = np.asarray(idx_next)
        f = self._fm_fractions(alpha, kon_start, kon_stop, Qn)
        for q in range(Qn):
            tau = delta_t * f[:, q:q + 1]
            if d0 is not None:
                P = prot_bridge(self.d[1, ns:] if d1_prod is None else d1_prod, d0, d0 if d0_end is None else d0_end, d1,
                                d1 if d1_end is None else d1_end, P0, M0, M1, mode_init, mode_end, alpha,
                                alpha if alpha_b is None else alpha_b, delta_t, *noise, tau, P1)
            else:
                P = prot_along(d1, P0, mode_init, mode_end, alpha, s, delta_t, tau, d1_end=d1_end, alpha_b=alpha_b)
            P = prot_chrom_override(P, chrom, alpha, alpha if alpha_b is None else alpha_b, P0, delta_t, tau)
            path.nodes[rows, q, :ns] = stim_end
            path.nodes[rows, q, ns:] = P
        after = f[:, :, None] >= np.asarray(alpha, dtype=float)[:, None, :]  # kon switched
        path.kon[rows, :, ns:] = np.where(after, np.asarray(kon_stop)[:, None, ns:], np.asarray(kon_start)[:, None, ns:])
        if gate_start is not None:  # gate in force, switched with the kon
            if path.gate is None:
                path.gate = np.ones(path.kon.shape)
            if chrom is None:
                path.gate[rows, :, ns:] = np.where(after, np.asarray(gate_stop)[:, None, :],
                                                   np.asarray(gate_start)[:, None, :])
            else:  # at the switches of the regions of the gene (at alpha without changing region)
                g_out = np.empty((len(rows), Qn, np.shape(alpha)[1]))
                chrom_gates_rows(np.ascontiguousarray(f, dtype=np.float64), np.ascontiguousarray(alpha, dtype=np.float64),
                                 chrom['ac'], chrom['c0'], chrom['c1'], chrom['reg'], chrom['dims'], chrom['gtab'],
                                 np.ascontiguousarray(gate_start, dtype=np.float64),
                                 np.ascontiguousarray(gate_stop, dtype=np.float64), g_out)
                path.gate[rows, :, ns:] = g_out
                # Effective kon targets at the nodes: basin level of the side of alpha gated at the node (the targets
                # are gated levels); transition states of u keep the target and gate of their side
                ks0, ks1 = np.asarray(kon_start, dtype=float)[:, None, ns:], np.asarray(kon_stop, dtype=float)[:, None, ns:]
                gs0, gs1 = np.asarray(gate_start, dtype=float)[:, None, :], np.asarray(gate_stop, dtype=float)[:, None, :]
                kl = np.broadcast_to(np.asarray(chrom['klow_kon'], dtype=float), ks0[:, 0].shape)[:, None, :]
                k_side, g_side = np.where(after, ks1, ks0), np.where(after, gs1, gs0)
                k_oth, g_oth = np.where(after, ks0, ks1), np.where(after, gs0, gs1)
                u = np.where(g_side > 1e-6, kl + (k_side - kl) / np.maximum(g_side, 1e-6),
                             np.where(g_oth > 1e-6, kl + (k_oth - kl) / np.maximum(g_oth, 1e-6), np.nan))
                tr = np.where(after, np.asarray(chrom['tr1'])[:, None, :], np.asarray(chrom['tr0'])[:, None, :]) > 0
                moved = (np.abs(g_out - g_side) > 1e-12) & np.isfinite(u) & ~tr
                path.kon[rows, :, ns:] = np.where(moved, kl + (np.nan_to_num(u) - kl) * g_out, k_side)
                path.gate[rows, :, ns:] = np.where(tr, g_side, g_out)
        path.weights[rows, 0] = 0.0
        path.weights[rows, 1:] = 1.0 / Qn

    def _chrom_switch_fraction(self, r, P_src, P_end, dt, opening, K=50):
        """Mean time fraction (n,) of the switch of the binary region r over intervals of lengths dt (n,) (proteins at
        their start and end P_src, P_end (n, G_tot)), given that it is closed at the start and open at the end (opening)
        or the reverse, under the chromatin network: rates kbar sigma (opening) and kbar (1 - sigma) (closing), sigma
        linear between its values at the two nodes (the two-node bridge of the chromatin fit), a single switch."""
        from scipy.special import expit as _expit
        net = self.chrom_net
        th, b, kb = net['inter_c'][:, r], net['basal_c'][r], net['kbar'][r]
        spec_c = net.get('spec_c')
        s0, s1 = _expit(b + chrom_features(P_src, r, spec_c) @ th), _expit(b + chrom_features(P_end, r, spec_c) @ th)
        f = (np.arange(K) + 0.5) / K
        sig = s0[:, None] * (1 - f)[None, :] + s1[:, None] * f[None, :]  # (n, K)
        out_rate = sig if opening else 1.0 - sig  # leaving the start state
        stay_end = 1.0 - sig if opening else sig  # leaving the end state
        kT = (kb * np.asarray(dt, dtype=float))[:, None] / K
        before = np.cumsum(out_rate, axis=1) - 0.5 * out_rate
        after = np.cumsum(stay_end[:, ::-1], axis=1)[:, ::-1] - 0.5 * stay_end
        logw = -kT * before + np.log(np.maximum(out_rate, 1e-300)) - kT * after
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        return (w * f[None, :]).sum(axis=1) / w.sum(axis=1)

    def _chrom_interp_active(self):
        """Chromatin switches inside the intervals (alpha_c): joint states and a chromatin network, the initial one
        included (theta = 0: switch times under constant rates, no regulator)."""
        net = getattr(self, 'chrom_net', None)
        return bool(self.joint_states) and getattr(self, 'alpha_c', None) is not None and net is not None

    def _n_chrom_regions(self):
        """Number of regions (global indices of the joint states and of the chromatin network)."""
        cr = getattr(self, 'chrom_regions', None)
        if cr is not None and cr.get('levels') is not None:
            return int(np.shape(cr['levels'])[0])
        return 1 + max((int(np.max(J['regions'])) for J in self.joint_states.values() if len(J['regions'])), default=-1)

    def _chrom_layout(self):
        """Region slots of the genes (G_genes rows): reg (G, Rmax) region of each slot (-1: none), dims (G, Rmax) its
        number of states, gtab (G, Mmax) hard gate of each raveled chromatin state (combos of the joint states)."""
        key = id(self.joint_states)
        cache = getattr(self, '_chrom_layout_cache', None)
        if cache is not None and cache[0] == key:
            return cache[1]
        ns, G = self.n_stimuli, self.d.shape[1] - self.n_stimuli
        Rm = max(1, max(len(J['regions']) for J in self.joint_states.values()))
        dims_all = {g: np.asarray(J['combos'], dtype=int).max(axis=0) + 1 for g, J in self.joint_states.items()}
        Mm = max(1, max(int(np.prod(d)) for d in dims_all.values()))
        reg, dims, gtab = np.full((G, Rm), -1, dtype=np.int64), np.ones((G, Rm), dtype=np.int64), np.ones((G, Mm))
        for g, J in self.joint_states.items():
            k = len(J['regions'])
            reg[g - ns, :k], dims[g - ns, :k] = np.asarray(J['regions'], dtype=int), dims_all[g]
            combos = np.asarray(J['combos'], dtype=int)
            gtab[g - ns, np.ravel_multi_index(combos.T, dims[g - ns, :k])] = np.asarray(J['gate'], dtype=float)  # padded slots: dims 1
        lay = dict(reg=reg, dims=dims, gtab=gtab)
        self._chrom_layout_cache = (key, lay)
        return lay

    def _chrom_slots(self, real):
        """States (n, G_genes, Rmax) of the region slots of the genes for the real cells real (n,) (combos of their
        joint basins); -1 for the rows without real cell and the empty slots."""
        ns, lay = self.n_stimuli, self._chrom_layout()
        real = np.asarray(real, dtype=int)
        out = np.full((len(real),) + lay['reg'].shape, -1, dtype=np.int64)
        ok = real >= 0
        for g, J in self.joint_states.items():
            k = len(J['regions'])
            bc = np.asarray(J['basin_c'], dtype=int)
            out[ok, g - ns, :k] = np.asarray(J['combos'], dtype=int)[bc[real[ok]]]
        return out

    def _chrom_transit(self, real):
        """(n, G_genes) int: 1 where the joint basin of the real cell (real (n,), -1: none) is a transition state of u,
        whose RNA does not follow the gate."""
        ns = self.n_stimuli
        real = np.asarray(real, dtype=int)
        out = np.zeros((len(real), self.d.shape[1] - ns), dtype=np.int64)
        ok = real >= 0
        for g, J in self.joint_states.items():
            if J.get('basin_u') is None or not np.any(J['transit']):
                continue
            out[ok, g - ns] = np.asarray(J['transit'], dtype=bool)[np.asarray(J['basin_u'], dtype=int)[real[ok]]]
        return out

    def _region_levels(self, real):
        """Accessibility level (n, R) of each region for the real cells real (n,) (state of the joint basin of the
        first gene of the region, its level in chrom_regions['levels'], else state / (number of states - 1)); NaN for
        the rows without real cell and the regions of no gene."""
        from ..multiome.fragments import region_levels
        cr = getattr(self, 'chrom_regions', None)
        return region_levels(self.joint_states, None if cr is None else cr.get('levels'), self._n_chrom_regions(), real)

    def _shared_followers(self):
        """Genes holding shared regions (multiome): {gene: [(slot of the region in the gene, first gene of the region,
        its slot there)]}, the first gene (lowest column) of each region updating its state; {} without shared region."""
        owner, out = {}, {}
        for g in sorted(self.joint_states or {}):
            for j, r in enumerate(np.asarray(self.joint_states[g]['regions'], dtype=int)):
                if int(r) not in owner:
                    owner[int(r)] = (g, j)
                else:
                    out.setdefault(g, []).append((j,) + owner[int(r)])
        return out

    def _region_own(self):
        """Columns (stimuli first) of the genes of each region of chrom_regions (list of R arrays; a shared region:
        several): their proteins are the self-regulations of the region."""
        from ..multiome.mixture import region_genes
        return [self.n_stimuli + g for g in region_genes(self.chrom_regions)]

    def _region_gene_alpha(self, alpha):
        """Mean switching fraction (..., R) of the genes of each region from alpha (..., G_genes) (1/2 for the regions
        of no gene)."""
        reg = self._chrom_layout()['reg']
        R = self._n_chrom_regions()
        num, cnt = np.zeros(alpha.shape[:-1] + (R,)), np.zeros(R)
        for gi, k in zip(*np.nonzero(reg >= 0)):
            num[..., reg[gi, k]] += alpha[..., gi]
            cnt[reg[gi, k]] += 1
        return np.where(cnt > 0, num / np.maximum(cnt, 1), 0.5)

    def _init_alpha_c(self, alpha):
        """Switch fractions of the regions (T - 1, N, R) at the start: the mean alpha of their genes; None without
        joint states."""
        if not self.joint_states:
            return None
        return self._region_gene_alpha(np.asarray(alpha, dtype=float))

    def inference_alpha_chrom(self, alpha_c, alpha, src, tgt, P_src, P_end, dt):
        """
        Switch fractions alpha_c (n, R) of the regions over the intervals from the real cells src to tgt (n,): left as
        they are where the level of the region does not change, else w x the new fraction + (1 - w) x the old one, w =
        min((|change of level| / tol)^(1 / tol), 1) as for alpha (1 for a binary region: replaced). New fraction: mean
        switch time under the chromatin network (_chrom_switch_fraction, proteins P_src / P_end (n, G_tot), interval
        lengths dt (n,)) for its fitted binary regions, else the mean alpha (n, G_genes) of the genes of the region.
        """
        lv0, lv1 = self._region_levels(src), self._region_levels(tgt)
        d = np.abs(lv1 - lv0)
        ch = np.isfinite(d) & (d > 1e-12)
        tol = max(float(self.alpha_threshold), EPS)
        w = np.where(ch, np.minimum((np.where(ch, d, 0.0) / tol) ** (1 / tol), 1.0), 0.0)
        out = np.array(alpha_c, dtype=float)
        net = self.chrom_net
        fitted = np.zeros(out.shape[1], dtype=bool)
        if net is not None and self.chrom_regions is not None:
            fitted[:len(net['fitted'])] = np.asarray(net['fitted'], dtype=bool)
            fitted &= np.isin(np.arange(out.shape[1]), self._chrom_binary())
        mean_a = self._region_gene_alpha(np.asarray(alpha, dtype=float))
        dt = np.broadcast_to(np.asarray(dt, dtype=float), (len(out),))
        for r in np.flatnonzero(ch.any(axis=0)):
            rows = np.flatnonzero(ch[:, r])
            new = mean_a[rows, r].copy()
            if fitted[r]:
                up = lv1[rows, r] > lv0[rows, r]
                for opening in (True, False):
                    sel = up == opening
                    if sel.any():
                        new[sel] = self._chrom_switch_fraction(r, P_src[rows[sel]], P_end[rows[sel]], dt[rows[sel]],
                                                               opening)
            out[rows, r] = (1.0 - w[rows, r]) * out[rows, r] + w[rows, r] * new
        return out

    def _chrom_klow(self, ks, samples, n, s1r, bridge):
        """Lowest level (n, G_genes) of the genes in the units of the modes of the flows (kon x scale_proteins with the
        bridges, kon / s1 on the modes without them), sample positions samples (n,) for per-sample levels."""
        ns = self.n_stimuli
        kb = sigmoid_amplitudes(ks)
        k_low = kb[:, 0][None, ns:] if kb.ndim == 2 else kb[np.minimum(np.asarray(samples, dtype=int),
                                                                       kb.shape[0] - 1), ns:, 0]
        k_low = np.broadcast_to(k_low, (n, kb.shape[-2] - ns))
        return k_low * self.scale_proteins if bridge else k_low / s1r

    def _chrom_klow_kon(self, klow, s1r, bridge):
        """Lowest levels in kon units from those in the units of the modes of the flows (_chrom_klow)."""
        return klow / self.scale_proteins if bridge else klow * s1r

    def _chrom_rows(self, src, tgt, ac, klow, mode0, mode1, c0, c1, rate0, rate1, s, bridge, d1b=None, d1p=None,
                    d00=None, d01=None, x0=None, x1=None, P1=None, k0=None, k1=None):
        """Rows of prot_chrom_override for the intervals from the real cells src to tgt (n,), switch fractions ac (n, R)
        of the regions, the flows being those of the trajectories: modes mode0 / mode1 times c0 / c1 (growth g with the
        bridges, compression c otherwise), protein rates rate0 / rate1 (rate1 None: no dilution, rate0 throughout),
        d1b the rates without birth (dilution), d1p / d00 / d01 / x0 / x1 / P1 / k0 / k1 (bridge_noise) of the bridges;
        None when the chromatin switches are off."""
        if not self._chrom_interp_active():
            return None
        lay = self._chrom_layout()
        p0, p1, gf0, gf1 = mode0 * c0, mode1 * c1, c0, c1
        if rate1 is None:
            rate1 = rate0
            if not bridge:
                d1p = rate0
        elif not bridge:  # dilution: uncompressed levels, synthesis factors g = c rate / d1
            gf0, gf1 = c0 * rate0 / d1b, c1 * rate1 / d1b
            p0, p1, d1p = mode0 * gf0, mode1 * gf1, d1b
        n = len(np.asarray(src))
        out = dict(bridge=bool(bridge), ac=np.ascontiguousarray(ac, dtype=np.float64), c0=self._chrom_slots(src),
                   c1=self._chrom_slots(tgt), reg=lay['reg'], dims=lay['dims'], gtab=lay['gtab'], p0=p0, p1=p1,
                   klow=klow, klow_kon=self._chrom_klow_kon(klow, s, bridge),
                   tr0=self._chrom_transit(src), tr1=self._chrom_transit(tgt), gf0=np.broadcast_to(gf0, p0.shape) if np.ndim(gf0) else np.full((n, 1), float(gf0)),
                   gf1=np.broadcast_to(gf1, p1.shape) if np.ndim(gf1) else np.full((n, 1), float(gf1)),
                   r0=rate0, r1=rate1, d1p=d1p, s=s)
        if bridge:
            out.update(d00=d00, d01=d00 if d01 is None else d01, x0=x0, x1=x1, P1=P1,
                       k0=0.0 if k0 is None else k0, k1=0.0 if k1 is None else k1)
        return out

    def _basin_level_pair(self, ks, samples, src, tgt, kon0, kon1):
        """Ungated basin levels (start, end) (n, G_genes) of intervals from the real cells src to tgt with effective
        levels kon0 / kon1 (kon units): k_low + (kon - k_low) / gate (hard gates of the joint basins; a transition state
        of u does not follow the gate: its level as it is); a side whose gate is closed takes the level of the other (its
        basin unseen), both closed: the effective levels."""
        ns = self.n_stimuli
        k_low = self._chrom_klow(ks, samples, len(src), 1.0, False)
        out = []
        for real, kon in ((src, kon0), (tgt, kon1)):
            real = np.asarray(real, dtype=int)
            g = np.where((real >= 0)[:, None], self.cell_gates[np.maximum(real, 0), ns:], 1.0)
            g = np.where(self._chrom_transit(real) > 0, 1.0, g)
            out.append(np.where(g > 1e-6, k_low + (kon - k_low) / np.maximum(g, 1e-6), np.nan))
        u0, u1 = out
        u0, u1 = np.where(np.isnan(u0), u1, u0), np.where(np.isnan(u1), u0, u1)
        return np.where(np.isnan(u0), kon0, u0), np.where(np.isnan(u1), kon1, u1)

    def estimate_trajectories(self, y_prot, times, d1, N=100, kon_beta=None, s=None, birth=None):
        """
        Estimate protein trajectories when d1, theta, and alpha are known.

        Parameters
        ----------
        kon_beta : array of shape (T*N, G_tot), optional
            Pre-computed burst frequencies. If None, uses ``self.kon_beta``.
        s : float or array of shape (G_genes,), optional
            Per-gene protein scale. Defaults to ``self.scale_proteins``.
            Must match the s used in my_otdistance when building y_prot; pass
            ``s`` to reproduce protein trajectories exactly.
        birth : array of shape (T*N,), optional
            Birth rate of each state over the interval that starts at it (dilution: rate d1 + b, mode targets times
            d1 / (d1 + b)), at their own time for the end states (_birth_at_own_time); None: no dilution.
        d1 : (G_genes,), or (T-1, G_genes) per interval (mean over the intervals of each pair of observed times),
            or (T-1, S, G_genes) per sample (kinetics per network condition, routed by samples_data).
        """
        if kon_beta is None:
            kon_beta = self.kon_beta
        if s is None:
            s = self.scale_proteins
        ns = self.n_stimuli
        prot_modified = y_prot.copy()
        birth_end = self._birth_at_own_time(birth)   # end states: birth at their own time
        sd = getattr(self, 'samples_data', None)

        # Intervals between consecutive observed times of each trajectory (in time order)
        valid = self._valid() if len(self._valid()) == len(y_prot) else np.ones(len(y_prot), dtype=bool)
        d1_all = np.asarray(d1, dtype=np.float64)
        for a, b, slots in trajectory_pairs(valid, len(times)):
            delta_t = times[b] - times[a]
            d1 = d1_all if d1_all.ndim == 1 else d1_all[a:b].mean(axis=0)
            rows_prev, rows_next = N * a + slots, N * b + slots
            if d1.ndim == 2:  # per sample: rate of each trajectory (rows)
                pos = np.minimum(np.asarray(self.samples_data)[rows_prev].astype(int), d1.shape[0] - 1)
                d1 = d1[pos]
            kb_prev = np.ascontiguousarray(kon_beta[rows_prev, ns:], dtype=np.float64)
            kb_next = np.ascontiguousarray(kon_beta[rows_next, ns:], dtype=np.float64)

            P0 = np.ascontiguousarray(prot_modified[rows_prev, ns:], dtype=np.float64)
            alpha_ab = np.ascontiguousarray(self.alpha[a][slots], dtype=np.float64)
            # Dilution at the birth rate of the start state before alpha, of the end state after:
            # rate d1 + b, mode targets compressed by c = g d1 / (d1 + b) (g: synthesis factor, _growth)
            rate, c = np.asarray(d1, dtype=np.float64), 1.0
            rate_n, c_n, alpha_b = None, c, None  # no dilution: find_next_prot
            if birth is not None:
                b_all = np.asarray(birth, dtype=np.float64)
                b_n = np.asarray(birth_end, dtype=np.float64)[rows_next]
                d1r = np.asarray(d1, dtype=np.float64)
                d1r = d1r if d1r.ndim == 2 else d1r[None, :]
                rate_n = d1r + b_n[:, None]
                rate = d1r + b_all[rows_prev][:, None]
                s_rows = None if sd is None or len(sd) != len(y_prot) else np.asarray(sd, dtype=int)
                c = self._growth(b_all[rows_prev], samples=None if s_rows is None else s_rows[rows_prev]) * d1r / rate
                c_n = self._growth(b_n, samples=None if s_rows is None else s_rows[rows_next]) * d1r / rate_n
                # Birth rate switched at birth_alpha in the equation of each gene (alpha itself unchanged)
                alpha_b = birth_alpha(alpha_ab, kb_prev, kb_next, self.alpha_threshold)
                prot_modified[rows_next, ns:] = find_next_prot_dilution(
                    rate, rate_n, P0, kb_prev * c, kb_next * c_n, alpha_ab, alpha_b, s, float(delta_t))
            else:
                prot_modified[rows_next, ns:] = find_next_prot(
                    rate, P0, kb_prev, kb_next, kb_prev, kb_next, alpha_ab, s, float(delta_t))
            for k in range(a + 1, b):  # timepoints missed inside the interval: along the same flow
                prot_modified[N * k + slots, ns:] = prot_along(
                    rate, P0, kb_prev * c, kb_next * c_n, alpha_ab, s, delta_t, times[k] - times[a], d1_end=rate_n,
                    alpha_b=alpha_b)

        if not valid.all():
            fill_virtual([prot_modified], valid, len(times), inside=False)

        return prot_modified
    

    def _kon_ref_per_sample(self, y_prot, ks, inter, basal, samples_id=None, samples_data=None, sigma_spec=None):
        """
        Compute kon_ref_vector respecting per-sample basal when basal is 2-D.

        When basal is 1-D (G,), falls back to a single kon_ref call.
        When basal is 2-D (n_samples, G), loops over samples and
        assembles the result using samples_data (or self.samples_data) as the
        routing key so that each cell uses its own sample's basal. sigma_spec: families of sigma (None: those of the
        model, _spec_grn).
        """
        spec = self._spec_grn() if sigma_spec is None else sigma_spec
        if basal.ndim < 2 and ks.ndim < 3 and inter.ndim < 3:
            return kon_ref_vector(y_prot, ks, inter, basal, spec)
        sd = samples_data if samples_data is not None else self.samples_data
        if samples_id is None:
            samples_id = np.sort(np.unique(sd))
        out = np.zeros((y_prot.shape[0], y_prot.shape[1]))
        for s_idx, s in enumerate(samples_id):
            mask = (sd == s)
            if not np.any(mask):
                continue
            basal_s = basal[min(s_idx, basal.shape[0] - 1)] if basal.ndim == 2 else basal
            out[mask] = kon_ref_vector(y_prot[mask], ks_of(ks, s_idx), inter_of(inter, s_idx), basal_s, spec)
        return out

    def _mrna_d0(self, samples, birth=None):
        """mRNA degradation rate d0 (n, G_tot) of each row (sample indices samples; rates of each sample if any), at
        least min_ratio x d1 of the same rates (as the bridges, the refine and the simulations); birth (n,) given:
        plus the birth rate of each row on the genes with mrna_dilution."""
        rows = np.asarray(samples).astype(int)
        if self.d_samples is not None:
            d = np.stack([np.asarray(d_s, dtype=float) for d_s in self.d_samples])[np.minimum(rows, len(self.d_samples) - 1)]
            out = np.maximum(d[:, 0], self.min_ratio * d[:, 1])
        else:
            d = np.asarray(self.d, dtype=float)
            out = np.broadcast_to(np.maximum(d[0], self.min_ratio * d[1]), (len(rows), d.shape[-1]))
        if self.mrna_dilution_on() and birth is not None:
            out = np.array(out, dtype=float)
            out[:, self.n_stimuli:] += np.broadcast_to(np.asarray(birth, dtype=float), (len(rows),))[:, None]
        return out

    def _fm_error(self, path, y_prot, kon_beta, ks, inter, basal, samples_id=None, samples_data=None, real=None):
        """Flow-matching error of the rows, as the flow-matching term of the network fit: sum over the end state
        (weight path.weights[:, 0]) and the nodes (weights path.weights[:, q + 1]) of the network cost of the OT between
        sigma at their states and the sigmoid target of the kon in force there (multiome: the target of sigma, the cost
        weighted by the gate in force there), gene weights of the OT, mean over the rows; ordinal cost on soft targets,
        the expected warped targets at the end state."""
        ns = self.n_stimuli
        sd = self.samples_data if samples_data is None else samples_data
        sid = np.sort(np.unique(sd)) if samples_id is None else np.asarray(samples_id)
        kb, pos = sigmoid_amplitudes(ks), np.searchsorted(sid, sd)
        kb, gw = kb[pos] if np.ndim(ks) == 3 else kb[None], self._error_gene_weights(ks, sid)[pos]
        mid = self._central_modes(ks, len(sid))
        w_g = np.broadcast_to(gw[..., ns:], (len(y_prot), gw.shape[-1] - ns))
        w_g = w_g / np.maximum(w_g.sum(axis=1, keepdims=True), EPS)
        terms = [(path.weights[:, 0], y_prot, kon_beta, None)] + [
            (path.weights[:, q + 1], path.nodes[:, q], path.kon[:, q], None if path.gate is None else path.gate[:, q])
            for q in range(path.nodes.shape[1])]
        gates = self._gates_of(real)  # end state: gate of the cell; nodes: gates in force there
        total = np.zeros(len(y_prot))
        code = cost_code(self._ot_metric())
        for q, (w, Y, kon, gate_q) in enumerate(terms):
            rows = np.flatnonzero(np.max(w, axis=1) > 0) if w.ndim == 2 else np.flatnonzero(w > 0)
            if not len(rows):
                continue
            sig = sigmoid_target(self._kon_ref_per_sample(Y[rows], ks, inter, basal, samples_id=sid,
                                                          samples_data=sd[rows]), kb[rows if len(kb) > 1 else [0], ..., 0],
                                 kb[rows if len(kb) > 1 else [0], ..., 1])
            # multiome: gate in force at the node, or of the cell at the end state (weight, targets of sigma)
            gr = gate_q[rows] if gate_q is not None else (None if gates is None else gates[rows])
            tau = sigmoid_target(np.asarray(kon)[rows], kb[rows if len(kb) > 1 else [0], ..., 0],
                                 kb[rows if len(kb) > 1 else [0], ..., 1])
            r_q = np.full(len(rows), -1) if q or real is None else np.asarray(real, dtype=int)[rows]
            if q == 0 and real is not None and self._ordinal_soft():
                u1, u2 = self._warped_targets(np.asarray(kon)[rows], r_q, pos[rows], ks)
                ce = ordinal_cost_w(np.ascontiguousarray(sig[:, ns:]).ravel(), np.ascontiguousarray(u1[:, ns:]).ravel(),
                                    np.ascontiguousarray(u2[:, ns:]).ravel(),
                                    np.ascontiguousarray(mid[pos[rows], ns:]).ravel()).reshape(len(rows), -1)
                ce = ce if gr is None else ce * gr[:, ns:]
            else:
                ce = cost_any(sig[:, ns:], tau[:, ns:], code, mid[pos[rows], ns:],
                              gate=None if gr is None else gr[:, ns:])
            ww = w[rows] if w.ndim == 1 else w[rows][:, ns:]
            ww = ww[:, None] if ww.ndim == 1 else ww
            total[rows] += np.sum(ww * ce * w_g[rows], axis=1)
        return float(total.mean())

    def _count_errors_per_sample(self, y_prot, kon_beta, ks, inter, basal,
                                  samples_id=None, samples_data=None, fm=None, dist=None, real=None):
        """
        Weighted-average count_errors respecting per-sample basal.
        When basal is 1-D, delegates to count_errors directly.

        samples_data : per-cell sample assignment; defaults to self.samples_data.
        fm : (PathProt of the rows, weight_fm) (flow matching): (1 - weight_fm) times the end-state error + weight_fm
            times the flow-matching error (_fm_error), as the objective of the network fit.
        dist : distribution targets of the rows (_distribution_targets) or None: the distribution term of the network
            fit is added to the end-state error, per cell, with the gene weights of the cross-entropy.
        real : real cell of each row (-1: none); with the ordinal cost on soft targets (_ordinal_soft), the end-state
            error is _state_error.
        """
        if fm is not None and fm[1] > 0:
            end = self._count_errors_per_sample(y_prot, kon_beta, ks, inter, basal, samples_id, samples_data,
                                                dist=dist, real=real)
            return (1 - fm[1]) * end + fm[1] * self._fm_error(fm[0], y_prot, kon_beta, ks, inter, basal, samples_id,
                                                                samples_data, real=real)
        if dist is not None:
            end = self._count_errors_per_sample(y_prot, kon_beta, ks, inter, basal, samples_id, samples_data,
                                                real=real)
            return end + self._distribution_error(y_prot, ks, inter, basal, samples_id, samples_data, dist)
        if real is not None and self._ordinal_soft():
            return self._state_error(y_prot, kon_beta, ks, inter, basal, samples_id, samples_data, real)
        gates = self._gates_of(real)  # multiome: weights of the targets of sigma
        if basal.ndim < 2 and ks.ndim < 3 and inter.ndim < 3:
            return count_errors(y_prot, kon_beta, ks, basal, inter, n_stimuli=self.n_stimuli, spec=self._spec_grn(),
                                mode=cost_code(self._ot_metric()), mid=self._central_modes(ks, 1)[0, self.n_stimuli:],
                                w=self._error_gene_weights(ks, [0])[0, self.n_stimuli:], gates=gates)
        if samples_data is None:
            samples_data = self.samples_data
        if samples_id is None:
            samples_id = np.sort(np.unique(samples_data))
        total_err, total_cells = 0.0, 0
        gw = self._error_gene_weights(ks, samples_id)[:, self.n_stimuli:]
        mid = self._central_modes(ks, len(samples_id))[:, self.n_stimuli:]
        for s_idx, s in enumerate(samples_id):
            mask = (samples_data == s)
            n_s = int(mask.sum())
            if n_s == 0:
                continue
            basal_s = basal[min(s_idx, basal.shape[0] - 1)] if basal.ndim == 2 else basal
            err_s = count_errors(y_prot[mask], kon_beta[mask],
                                 ks_of(ks, s_idx), basal_s, inter_of(inter, s_idx),
                                 n_stimuli=self.n_stimuli, spec=self._spec_grn(),
                                 mode=cost_code(self._ot_metric()), mid=mid[s_idx], w=gw[s_idx],
                                 gates=None if gates is None else gates[mask])
            total_err += err_s * n_s
            total_cells += n_s
        return total_err / total_cells if total_cells > 0 else 0.0

    def _unitary_reference(self, mode):
        """True when the reference proteins of the refine SDE of mode are the unitary ones (modes, literature d1_eff):
        without observed proteins, the ODE, and the protein-only PDMP on proteins built on the mRNA bridges
        (inference_mrnas_direct)."""
        observed = self.proteins_observed or self.observed_prot is not None
        return not observed and (mode == 'ode' or (mode == 'sde1' and bool(self.inference_mrnas_direct)))

    def refine_network_degradations(self, verb=True, stimulus_schedule=None, test=False):
        """
        Refine network parameters and infer degradation rates for simulation.

        The simulation model (ODE without simulation_stochastic, protein-only bursty PDMP, explicit-mRNA PDMP with
        simulation_mrnas_direct) is fitted free-running (no teacher forcing, fit_free_running) from the trajectory
        states on the kon of the observed modes (and the observed mRNA with explicit mRNA): d1, eps = d1 / d0 and
        the scale of theta per target gene (per interval with use_temporal_degradations), from the literature
        (d1_eff = d0 d1 / (d0 + d1) and d0 / d1_eff = 1 + r for the ODE and the protein-only PDMP, d1 and r = d0 / d1
        with explicit mRNA) of the rates of fit_network (start and rappel), with the birth rates of the states (protein
        dilution) and the branching. The trajectories and kon_theta of fit_network are kept (never replaced).
        Reference proteins (starts of the windows, and term sde_protein_weight under the kon plan at every reached observed time):
        without observed proteins, the unitary proteins (modes, literature d1_eff; _unitary_reference) for the ODE, and
        for the protein-only PDMP with proteins built on the mRNA bridges (inference_mrnas_direct); else the proteins of
        fit_network (or the observed proteins rescaled in fit_network, proteins_observed). The unitary proteins are also
        those of the simulations and of the proliferation MLP (prot_ref).
        Starting network: that of fit_network, refitted (final = 1) on the reference proteins (with the chromatin
        network, multiome) on its support only (the zeros of fit_network kept, no pruning): always on the unitary
        proteins of the mRNA bridges, else with sde_refit_network or refine_theta_with_sde = False.
        - refine_theta_with_sde = True: that network refined in the free-running fit (support and signs kept, relative
          L2 anchor sde_lambda_theta).
        - refine_theta_with_sde = False: that network fixed.
        With network conditions and degradation_rates_per_condition, one fit per condition (stored per sample).
        d1_eff kept in d1_eff_t.

        When ``test=True``, only rebuilds the test trajectories as the training reference proteins (the unitary ones
        when the refine used them) and recomputes ``kon_theta`` with the current (pre-loaded simul) network. No
        inference or parameter update is performed.
        """
        seed_everything(self.seed)

        times = np.sort(np.unique(self.times_data))
        N_tot = np.sum(self.times_data == times[0])

        if stimulus_schedule is not None or self._stim_schedule is None:
            self._stim_schedule = self._build_stimulus_schedule(times, stimulus_schedule)
        # Birth / death of the states consistent with their net growth R_states (growth pass of fit_network, or of
        # infer_test along its couplings, or the prior rates): dilution of the trajectories, network, d1 / d0, MLP heads
        self.fit_birth_death_to_growth(verb=verb)

        ns = self.n_stimuli
        # --- Adapt ref_network ---
        for g in range(ns, self.ref_network.shape[0]):
            l_max = len(np.unique(self.modes[:, g]))
            if l_max < 2: # If only one mode
                self.ref_network[g, :], self.ref_network[:, g] = 0, 0

        ks, _, k1 = self._mixture_terms()
        # basal: (n_samples, G_tot); inter: (G_tot, G_tot), or (n_samples, G_tot, G_tot) with network conditions
        basal, inter = self.basal.copy(), self.inter.copy()

        mrna_sim = bool(self.simulation_mrnas_direct)
        stoch = bool(self.simulation_stochastic) or mrna_sim
        d0_lit, d1_lit = self.d[0].copy(), self.d[1].copy()
        r_lit = np.maximum(d0_lit / d1_lit, self.min_ratio)
        # Rate of the protein-only model on the modes: d1_eff (mean delay 1/d0 + 1/d1 of the mRNA-protein chain)
        d1_unit = d1_lit * r_lit / (1 + r_lit)

        # Simulation model: ODE, protein-only PDMP, explicit mRNA
        mode = 'sde2' if mrna_sim else ('sde1' if stoch else 'ode')
        unitary = self._unitary_reference(mode)
        if test:
            # Test trajectories along the couplings of infer_test, as the training reference proteins: the unitary ones
            # (modes, literature d1_eff) when the refine used them; kon_theta of the simulation network. No inference
            if unitary:
                self.prot = self.estimate_trajectories(
                    self.prot, times, d1_unit[ns:], N=N_tot, kon_beta=self.kon_beta, s=self.scale_proteins,
                    birth=self._state_birth())
            # kon of the simulation network at the trajectory states
            kon_vector = self.kon_beta.copy()
            kon_vector[:, ns:] = self._kon_read(self.prot, ks, inter, basal, np.sort(np.unique(self.samples_data)),
                                                self.samples_data)[:, ns:]
            self.kon_theta = kon_vector
            return

        samples_id = np.sort(np.unique(self.samples_data))
        self.prot_ref = None     # unitary reference proteins (set below)
        # Observed states (virtual ones: timepoints a sample misses) for the fits and errors
        valid = self._valid()
        # Birth rate of each state for the dilution, as in the simulations (MLP birth head or the same rates)
        b_states = self._state_birth(verb=verb)

        # Network conditions without separate fits (degradation_rates_per_condition = False): one shared fit from the
        # mean network of the conditions (kept per sample)
        if self.sample_conditions is not None and not self.per_condition_fits()[0] and np.ndim(inter) == 3:
            nets = np.stack(list(self.condition_networks(inter).values()))
            inter = np.repeat(nets.mean(axis=0)[None], inter.shape[0], axis=0)
            if verb:
                print("[refine_network_degradations] One shared refinement from the mean network of the conditions")
        # Literature rates of the simulation model: ODE and protein-only PDMP at d1_eff (eps = d1_eff / d0 =
        # 1 / (1 + r)), explicit mRNA at d1 (eps = d1 / d0 = 1 / r)
        d1_start = d1_lit if mode == 'sde2' else d1_unit
        eps_start = 1.0 / r_lit if mode == 'sde2' else 1.0 / (1 + r_lit)
        # Start and rappel: the rates of fit_network (learned with refine_in_loop, else the literature)
        if verb:
            print(f"[refine_network_degradations] reference proteins of the {mode} fit: "
                  + ('unitary (modes)' if unitary else 'those of fit_network'
                     + (' (observed, rescaled)' if self.proteins_observed or self.observed_prot is not None else '')))
        # Network refitted (final = 1) on these proteins: always on the unitary proteins of the mRNA bridges (the
        # network of fit_network read other proteins), else with sde_refit_network or when it stays fixed in the fit
        refit = bool(self.sde_refit_network or not self.refine_theta_with_sde
                     or (unitary and self.inference_mrnas_direct))
        if unitary and refit:
            y_prot, basal, inter = self._refine_trajectories_network(
                self.kon_beta, d1_unit[ns:], times, N_tot, ks, valid, samples_id, verb=verb)
        elif unitary:  # network of fit_network
            y_prot = self.estimate_trajectories(self.prot, times, d1_unit[ns:], N=N_tot, kon_beta=self.kon_beta,
                                                s=self.scale_proteins, birth=self._state_birth())
        else:
            y_prot = self.prot  # proteins and network of fit_network
        # Unitary proteins: those of the simulations (starts, nearest states) and of the proliferation MLP, as the fit
        if unitary:
            self.prot_ref = np.array(y_prot, dtype=float)
        # Multiome: chromatin network in the units of these proteins, refitted on them with the GRN (refit)
        self._refit_chromatin(y_prot, valid, times, N_tot, refit, verb=verb)
        # self.prot and self.kon_theta stay those of fit_network
        # Proliferation MLP first (on the reference proteins of the fit, _sim_prot): dilution and branching of the fit
        self._train_proliferation_mlp(verb=verb)
        basal, inter, d1_c, eps_c, scale_c, cond = self._fit_free_running(
            y_prot, basal, inter, mode, d1_start, eps_start, valid, times, N_tot, ks, k1, samples_id, b_states,
            verb=verb, r_states=self.R_states, b_states_end=self._birth_at_own_time(b_states), export_states=True)
        T1 = len(times) - 1
        if d1_c.shape[0] > 1:
            # Kinetics per network condition, stored per sample (as inter): d_t (T-1, 2, S, G), ratios (T-1, S, G)
            per_s = lambda v: np.swapaxes(v[cond], 0, 1)
            d1_t, eps_t, scale_t = per_s(d1_c), per_s(eps_c), per_s(scale_c)
            self.d_t = np.tile(self.d[None, :, None, :], (T1, 1, len(cond), 1))
            basal_t = basal[None] * scale_t                          # (T-1, S, G)
            inter_t = inter[None] * scale_t[:, :, None, :]           # (T-1, S, G, G)
        else:
            d1_t, eps_t, scale_t = d1_c[0], eps_c[0], scale_c[0]
            self.d_t = np.tile(self.d, (T1, 1, 1))
            # Scale of each target gene: last axis of basal (G) and of inter (regulator, target)
            basal_t = basal[None] * scale_t[:, None, :]
            inter_t = inter[None] * (scale_t[:, None, :] if inter.ndim == 2 else scale_t[:, None, None, :])
        self.d_t[:, 1] = d1_t
        self.ratios = 1.0 / eps_t if stoch else np.broadcast_to(r_lit, d1_t.shape).copy()  # unused by the ODE
        self.d1_eff_t = d1_t / (1 + eps_t) if mode == 'sde2' else d1_t
        if verb:
            print(f"[refine_network_degradations] free-running {mode} fit ({d1_c.shape[0]} kinetics): d1 median "
                  f"{np.median(d1_t[..., ns:]):.4g}, d0 / d1 median {np.median(self.ratios[..., ns:]):.3g} "
                  f"(fit_network {np.median(1.0 / eps_start[ns:]):.3g}), scale median {np.median(scale_t[..., ns:]):.3g}")

        self.basal, self.inter = basal, inter
        self.basal_t, self.inter_t = basal_t, inter_t
        # Importance of the regulations of the simulation network, on the trajectories of the free-running fit
        self.importance_simul = self._simulation_importance(ks, samples_id, verb=verb)

        if verb:
            basal_mean = basal.mean(axis=0) if basal.ndim == 2 else basal
            print('[refine_network_degradations]  Static simulation network',
                  np.swapaxes(self.inter, -2, -1), basal_mean)

        # Stimulus dimensions; d0 kept distinct from d1 (temporal rates with or without a sample axis)
        self.d[0, :ns], self.d_t[:, 0, ..., :ns] = 1.0, 1.0
        self.d[1, :ns], self.d_t[:, 1, ..., :ns] = 0.2, 0.2
        eq = self.d[0] == self.d[1]
        self.d[0, eq] = self.d[1, eq] + 1e-6
        d0_t, d1_t = self.d_t[:, 0], self.d_t[:, 1]
        eq = d0_t == d1_t
        d0_t[eq] = d1_t[eq] + 1e-6

    def _sde_chrom(self, in_loop=False, mode=None):
        """Multiome inputs of the free-running fit (fit_free_running chrom): the chromatin network (regions of the
        network: fitted binary ones; weight sde_chrom_weight, in the loop that of the chromatin term of the OT,
        _chrom_ramp x weight_chromatin_cost; theta and basal learned with refine_theta_with_sde, not in the loop), and
        per real cell its open probabilities (N, R) and the likelihoods (N, R, 2) of its data closed / open (1 for the
        regions out of the network): its fragments with explicit mRNA (mode 'sde2': the simulated mRNA is compared
        with the data), the joint readout of the mixture otherwise (chrom_rna_readout; the protein-only models compare
        gated modes, without any lag of the mRNA). None without a chromatin network; in_loop (refine_in_loop): before the chromatin
        network (or with its initial one), the chromatin of the starts held along the windows (no region in the network:
        gates only, no chromatin term), None without regions."""
        net, cr = getattr(self, 'chrom_net', None), self.chrom_regions
        if cr is None or not self.joint_states:
            return None
        if net is None or not np.any(net.get('fitted', False)) or net.get('initial'):
            if not in_loop:
                return None
            R0 = len(cr['levels'])
            net = dict(inter_c=np.zeros((self.d.shape[1], R0)), basal_c=np.zeros(R0), kbar=np.ones(R0),
                       fitted=np.zeros(R0, bool))
        ns, G = self.n_stimuli, self.d.shape[1]
        R = len(cr['levels'])
        fit = np.zeros(R, bool)
        fit[self._chrom_binary()] = True
        fit &= np.asarray(net['fitted'], dtype=bool)
        from ..multiome.mixture import gate_matrix
        W, g0 = gate_matrix(cr, G, ns)
        rd = None if mode == 'sde2' else self._chrom_readout()
        if rd is not None:  # protein-only models: the data of the regions read by the joint mixture
            L0, L1 = rd[0], rd[1]
        else:
            L0, L1 = self._fragment_likelihoods()
        L = np.stack([np.where(fit[None, :], L0, 1.0), np.where(fit[None, :], L1, 1.0)], axis=-1)
        chrom = dict(w=W, g0=g0, theta=np.nan_to_num(np.asarray(net['inter_c'], dtype=float)),
                     basal=np.nan_to_num(np.asarray(net['basal_c'], dtype=float)),
                     kbar=np.asarray(net['kbar'], dtype=float), spec=net.get('spec_c'), fit=fit,
                     own=self._region_own(),  # genes of each region: self-regulations held (anchor)
                     flat=np.asarray(net.get('flat', np.zeros(R, bool)), dtype=bool), learn_theta=not in_loop,
                     # in the loop: speeds rappelled to the fixed centre of the speed prior (no drift from update to
                     # update through the prior centres), weight of the chromatin term of the OT and errors
                     kbar_ref=None if not in_loop else self._chrom_kbar_ref(R),
                     weight=float(getattr(self, '_chrom_ramp', 1.0)) * float(self.weight_chromatin_cost) if in_loop
                     else float(self.sde_chrom_weight))
        return chrom, (np.asarray(cr['post_c'][:, :, 1], dtype=float), L)

    def _store_sde_chrom(self, res, verb=True, tag='refine_network_degradations'):
        """Chromatin network of the free-running fit: regulators and basals in chrom_net, speeds per interval
        chrom_kbar_t (T - 1, R) (chrom_net kbar: their geometric mean), scales of Z_c chrom_scale_t (T - 1, R)."""
        net = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in self.chrom_net.items()}
        fit = np.isfinite(res['kbar'][0])
        net['inter_c'] = np.where(fit[None, :], res['theta'], net['inter_c'])
        net['basal_c'] = np.where(fit, res['basal'], net['basal_c'])
        net['kbar'] = np.where(fit, np.exp(np.nanmean(np.log(res['kbar']), axis=0)), net['kbar'])
        self.chrom_net = net
        self.chrom_kbar_t = np.where(fit[None, :], res['kbar'], np.asarray(net['kbar'], dtype=float)[None, :])
        self.chrom_scale_t = res['scale']
        if verb:
            print(f"[{tag}] chromatin network of the free-running fit (factor of its term {res['factor']:.3g}): kbar "
                  + np.array2string(self.chrom_kbar_t[:, fit], precision=3).replace('\n', '') + ", regulators "
                  + '; '.join(','.join(f"{j}:{net['inter_c'][j, r]:.1f}" for j in np.flatnonzero(net['inter_c'][:, r]))
                              or '-' for r in np.flatnonzero(fit)))

    def _trajectory_chrom_pairs(self, y_prot, valid, times, N_tot, Q=4):
        """Intervals of the trajectories for the chromatin fits (as the pairs of the plans, _chrom_pairs): each slot from
        its real cell at t to its real cell at the next time, both observed, proteins y_prot at Q + 1 nodes linear
        between its two states (stimuli of the interval at every node), each pair weighted by 1 / the number of
        trajectories reaching its target cell. None without such pairs."""
        ri = getattr(self, 'traj_real_idx', None)
        if ri is None or len(ri) != len(y_prot):
            return None
        ns, T = self.n_stimuli, len(times)
        ri = np.asarray(ri, dtype=int).reshape(T, N_tot)
        V = np.asarray(valid, dtype=bool).reshape(T, N_tot)
        P = np.asarray(y_prot, dtype=float).reshape(T, N_tot, -1)
        a = np.linspace(0.0, 1.0, Q + 1)[None, :, None]
        nodes, dt, src, tgt = [], [], [], []
        for t in range(T - 1):
            ok = (ri[t] >= 0) & (ri[t + 1] >= 0) & V[t] & V[t + 1]
            if not ok.any():
                continue
            P0, P1 = P[t, ok].copy(), P[t + 1, ok]
            P0[:, :ns] = P1[:, :ns]  # stimuli in force over the interval
            nodes.append((1 - a) * P0[:, None, :] + a * P1[:, None, :])
            dt.append(np.full(int(ok.sum()), times[t + 1] - times[t]))
            src.append(ri[t, ok]), tgt.append(ri[t + 1, ok])
        if not nodes:
            return None
        tgt = np.concatenate(tgt)
        _, inv, cnt = np.unique(tgt, return_inverse=True, return_counts=True)
        return dict(nodes=np.concatenate(nodes), dt=np.concatenate(dt), src=np.concatenate(src), tgt=tgt,
                    w=1.0 / cnt[inv])

    def _refit_chromatin(self, y_prot, valid, times, N_tot, refit, verb=True):
        """Multiome: chromatin network of the refinement, with refit refitted on the intervals of the trajectories of its
        reference proteins y_prot
        (_trajectory_chrom_pairs; multiome.chromatin_fit.refit_chromatin_network: support kept, ridge
        chrom_network_ridge, speeds under a prior centred on those of the loop)."""
        net, cr = getattr(self, 'chrom_net', None), self.chrom_regions
        if net is None or cr is None or not np.any(net.get('fitted', False)):
            return
        net = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in net.items()}
        if refit:
            iv = self._trajectory_chrom_pairs(y_prot, valid, times, N_tot)
            if iv is not None:
                from ..multiome.chromatin_fit import refit_chromatin_network
                if self.chrom_stationary_start:
                    iv = dict(zip(('nodes', 'dt', 'src', 'tgt', 'w'), self._chrom_stationary_rows(
                        iv['nodes'], iv['dt'], iv['src'], iv['tgt'], iv['w'], self._real_t)))
                net = refit_chromatin_network(net, iv['nodes'], iv['dt'], iv['src'], iv['tgt'], iv['w'],
                                              cr['post_c'][:, :, 1], cr['Ym'], cr['capture'], self._chrom_members(),
                                              network_ridge=self.chrom_network_ridge,
                                              refine_max_bound=float(self.refine_max_bound), verb=verb,
                                              readout=self._chrom_readout(), fix_speed=not self.chrom_kbar_fit,
                                              own=self._region_own(),
                                              tilt=self._chrom_growth_tilt(self._real_t)
                                              if self.chrom_stationary_start else None)
        self.chrom_net = net

    def _literature_rates(self, mode):
        """Literature (d1, eps = d1 / d0) of the model of mode, rappel targets of refine_in_loop: d1_eff and
        1 / (1 + r) for the ODE and the protein-only PDMP, d1 and 1 / r with explicit mRNA (r = d0 / d1)."""
        d = self.d if self.d_literature is None else np.asarray(self.d_literature, dtype=float)
        r = np.maximum(d[0] / d[1], self.min_ratio)
        if mode == 'sde2':
            return d[1].copy(), 1.0 / r
        return d[1] * r / (1 + r), 1.0 / (1 + r)

    def _train_proliferation_mlp(self, verb=True):
        """Proliferation MLP along the trajectories in the units of the simulations (_sim_prot: the reference proteins
        of the refine SDE) (branching and birth rate of the dilution)."""
        ns = self.n_stimuli
        # Proliferation MLP for the simulations: branching (simulate_with_proliferation) and birth rate of the dilution
        if not self.proliferation_mlp:
            self.prolif_network = None
            if verb and (self.simulate_with_proliferation or self.protein_dilution):
                print("[refine_network_degradations] proliferation_mlp = False: rates of the nearest trajectory states "
                      "(refine SDE and simulations)")
            return
        R = getattr(self, 'R_states', None)
        if (self.simulate_with_proliferation or self.protein_dilution) and R is not None:
            if verb:
                print(f"[refine_network_degradations] Training ProliferationMLP on {self._growth_name()}...")
            # Rates with the effects of the inference stimuli (RATEk), learned from the stimulus inputs (the simulations
            # then only feed the MLP their schedule); stimuli constant over the trajectories of a model: natural rates
            # (effects of the stimuli removed, positive ones from the birth, negative ones from the death), the effects
            # being added by the refine SDE and the simulations through the nearest trajectory states. Two heads (birth,
            # death) on the split of the states consistent with R_states (fit_birth_death_to_growth)
            b_all, d_all = self._state_rates(any_dilution=True)
            valid_mlp = (self.traj_valid if self.traj_valid is not None and len(self.traj_valid) == len(self.prot)
                         else None)  # stimulus of the interval of each state: next observed time of its sample

            def fit(rows, cols, label=''):
                """MLP on the trajectory states rows (None: all; whole trajectories, time blocks) and proteins cols."""
                take = lambda v: None if v is None else (np.asarray(v) if rows is None else np.asarray(v)[rows])
                natural = self._natural_proliferation(rows)
                R_t, b_p, d_p = np.asarray(take(R), dtype=float), take(b_all), take(d_all)
                if natural:
                    eb, ed = self._state_stim_effects()
                    u = self._state_stimuli()[1]
                    sb, sd = take((u * eb).sum(axis=1)), take((u * ed).sum(axis=1))
                    R_t = R_t - (sb - sd)
                    if b_p is not None:
                        b_p, d_p = np.maximum(b_p - sb, 0.0), np.maximum(d_p - sd, 0.0)
                    if verb:
                        print(f"[refine_network_degradations] Inference stimuli constant{label}: the ProliferationMLP "
                              "learns the natural rates (stimulus effects added by the nearest trajectory states)")
                net = train_proliferation_mlp(
                    np.asarray(take(self._sim_prot()))[:, cols], R_t, take(self.times_data), ns=ns,
                    n_nodes=self.n_growth_nodes, with_stim=self.prolif_uses_stimulus and not natural, seed=self.seed,
                    verb=verb, birth_prior=b_p, death_prior=d_p, valid=take(valid_mlp))
                net.natural.fill_(int(natural))
                return net

            if self.sample_conditions is not None and self.per_condition_fits()[1]:
                # One MLP per condition, on its trajectories and the proteins of its genes
                from ..inference.proliferations import ConditionProliferation
                T = len(np.unique(self.times_data))
                N_tot = len(self.times_data) // T
                cond = np.asarray(self.sample_conditions, dtype=int)
                slot_cond = cond[np.minimum(np.asarray(self.samples_data[:N_tot]).astype(int), len(cond) - 1)]
                nets, cols = [], []
                for c in range(int(cond.max()) + 1):
                    first = int(np.flatnonzero(cond == c)[0])
                    g_idx = (np.arange(self.prot.shape[1] - ns) if self.gene_mask is None
                             else np.flatnonzero(self.gene_mask[first, ns:]))
                    if self.growth_cols is not None:  # genes of the proliferation rates only
                        g_idx = np.intersect1d(g_idx, self.growth_cols)
                    slots = np.flatnonzero(slot_cond == c)
                    cols.append(g_idx)
                    if not len(slots):
                        nets.append(None)
                        continue
                    if verb:
                        print(f"[refine_network_degradations] ProliferationMLP of condition {self.condition_names[c]} "
                              f"({len(slots)} trajectories, {len(g_idx)} genes)")
                    rows = (np.arange(T)[:, None] * N_tot + slots[None, :]).ravel()
                    nets.append(fit(rows, np.concatenate([np.arange(ns), ns + g_idx]),
                                    f" in condition {self.condition_names[c]}"))
                self.prolif_network = ConditionProliferation(nets, cols, cond, list(self.condition_names))
            elif self.growth_cols is not None:
                # Proteins of the genes of the proliferation rates only (growth_cols): one condition reading them
                from ..inference.proliferations import ConditionProliferation
                gc = np.asarray(self.growth_cols)
                if verb:
                    print(f"[refine_network_degradations] ProliferationMLP on the {len(gc)} genes of the proliferation rates")
                net = fit(None, np.concatenate([np.arange(ns), ns + gc]))
                self.prolif_network = ConditionProliferation([net], [gc], np.zeros(1, dtype=int))
            else:
                self.prolif_network = fit(None, np.arange(self.prot.shape[1]))
            if verb:
                print("[refine_network_degradations] ProliferationMLP training done.")

    def _birth_bounds(self):
        """(min, max) birth rate of the trajectory states (those consistent with R_states, else the MLP on the
        trajectories): bounds of the birth head of the MLP on simulated states (no extrapolation run-away), before
        the stimulus effects added to it (states of an MLP of the natural rates: their natural birth)."""
        from ..inference.proliferations import natural_rows
        ns = self.n_stimuli
        b = self._state_rates()[0]
        if b is not None and self.prolif_network is not None:
            nat = natural_rows(self.prolif_network, np.asarray(self.samples_data, dtype=int))
            eb = self._state_stim_effects()[0]
            if nat.any() and eb is not None and len(nat) == len(b):
                u = self._state_stimuli()[1]
                b = np.maximum(np.asarray(b, dtype=float) - nat * (u[:, :eb.shape[1]] * eb).sum(axis=1), 0.0)
        if b is None and self.prolif_network is not None and getattr(self, 'prot', None) is not None:
            P = self._sim_prot()
            b = self.prolif_network.predict_birth(P[:, ns:], P[:, :ns], samples=self.samples_data)
        b = None if b is None else np.asarray(b, dtype=float)
        return None if b is None or not np.isfinite(b).any() else (float(np.nanmin(b)), float(np.nanmax(b)))

    def _simulation_seed(self):
        """Seed of every simulation (WT, KO/OV, test) and of its count draws: the model seed, 0 when it is None, so
        that the WT and each perturbation share their random numbers (common random numbers)."""
        return 0 if self.seed is None else int(self.seed)

    def _nearest_states(self, X, K, V):
        """
        Nearest trajectory state of simulated states (rates without the MLP, stimulus effects): among the observed
        states of the sample at a given time (X, K (T, n, G_tot) proteins and forcing modes kon_beta of the trajectories,
        V (T, n) observed; at the nearest observed time of the sample if none is, the earlier one on a tie; every state
        of that time if the sample has none), the nearest by match_distance (kon of the simulated state, at the stimulus
        of its time, against the forcing modes, weight match_kon_weight), on the genes of the proliferation rates only
        (growth_cols). Returns f(P, kon, t) -> slot of the nearest state of each row of P, kon (rows, G_tot) at time
        index t; rows by blocks of 2000 (memory), the scales of the distance being those of the first block.
        """
        ns, w = self.n_stimuli, self.match_kon_weight
        V = np.asarray(V, dtype=bool)
        t_obs = np.flatnonzero(V.any(axis=1))
        block = 2000
        # Genes of the proliferation rates only (growth_cols), every gene without the list
        gc = slice(None) if getattr(self, 'growth_cols', None) is None else np.asarray(self.growth_cols)

        def find(P, kon, t):
            if V[t].any() or not len(t_obs):
                t_ref = t
            else:
                t_ref = int(t_obs[np.argmin(np.abs(t_obs - t) + 1e-3 * (t_obs > t))])
            ok = np.flatnonzero(V[t_ref]) if V[t_ref].any() else np.arange(X.shape[1])
            P, kon = np.asarray(P)[:, ns:][:, gc], np.asarray(kon)[:, ns:][:, gc]
            Xr, Kr = X[t_ref, ok, ns:][:, gc], K[t_ref, ok, ns:][:, gc]
            out, scales = np.zeros(len(P), dtype=int), None
            for i in range(0, len(P), block):  # match_distance, scales of the first block
                sl = slice(i, i + block)
                dp, dk = cdist(P[sl], Xr, 'cityblock'), cdist(kon[sl], Kr, 'cityblock')
                if scales is None:
                    scales = (max(np.median(dp), 1e-12), max(np.median(dk), 1e-12))
                out[sl] = ok[np.argmin((1 - w) * dp / scales[0] + w * dk / scales[1], axis=1)]
            return out
        return find

    def _fit_free_running(self, y_prot, basal, inter, mode, d1_start, eps_start, valid, times, N_tot, ks, k1,
                          samples_id, b_states, verb=True, samples_rows=None, kon_targets=None, real_idx=None,
                          rna=None, r_states=None, b_states_end=None,
                          prolif='model', temporal=None, learn_scale=None, learn_theta=None, epochs=None,
                          per_condition=True, d1_ref=None, eps_ref=None, only_max_horizon=False, lam_rates=None,
                          tag='refine_network_degradations', export_states=False):
        """
        d1, eps = d1 / d0 and the scale of theta per target gene (per interval with use_temporal_degradations) by
        the free-running fit of the simulation model (fit_free_running: 'ode', 'sde1' protein-only PDMP, 'sde2'
        explicit mRNA) from the trajectory states, on the kon of the observed modes (one_hot_probas = False: their mean
        under the posteriors updated by the network; never drawn); the network (support and
        signs kept) refined with refine_theta_with_sde, else fixed. Dilution and branching as in the simulations.
        Without the MLP (prolif None), the rates of the nearest trajectory state at the start of each interval
        (_nearest_states, against the forcing modes kon_targets, kon of the simulated state at the stimulus of its time):
        birth (dilution, mean of its two ends: b_states over its interval at the start, b_states_end at its own time at
        the end, default b_states) and net growth r_states over its interval (branching, simulate_with_proliferation;
        R_opt layout), plus the effects of the stimulus of the simulated interval minus that of the interval of the
        state (samples not observed at the end of the simulated interval), as in simulate_trajectories; with an MLP of
        the natural rates, the effects of the whole stimulus of the simulated interval. The keyword arguments override the attributes for the fit inside fit_network
        (refine_in_loop): trajectory arrays (samples_rows, kon_targets, real_idx, rna), prolif (None: no MLP), temporal / learn_scale / learn_theta /
        epochs, per_condition, rappel targets d1_ref / eps_ref (default the starting values) and strength lam_rates
        (default sde_lambda_rates), only_max_horizon.
        export_states: trajectories of the fitted model at each observed time with their transported targets
        (fit_free_running), in self._sde_states (one dict per comparison, with the sample position 'sample').
        Returns (basal, inter, d1, eps, scale (C, T-1, G), condition of each sample position (S,)); the edges of inter
        below seuil_min_network_intensity set to 0.
        """
        import torch
        from ..inference.sde import fit_free_running
        ns = self.n_stimuli
        T, G = len(times), y_prot.shape[1]
        kb = sigmoid_amplitudes(ks)  # (G, 2) or (S, G, 2): lowest / highest normalised mode
        c_nb = self.a[..., -1, :]
        samples_rows = np.asarray(self.samples_data if samples_rows is None else samples_rows)
        kon_targets = self.kon_beta if kon_targets is None else kon_targets
        real_idx = getattr(self, 'traj_real_idx', None) if real_idx is None else real_idx
        # Observed modes of the real cells of the data (all of them, not the trajectory states: the simulated windows
        # branch as the simulations, compared with the data): the basins (one_hot_probas), else the expected modes under
        # the posteriors updated by the network, never drawn; their mRNA with explicit mRNA
        r_t, r_s, r_rna = (getattr(self, a, None) for a in ('_real_t', '_real_sample_idx', '_real_rna'))
        if r_t is None or r_s is None or self.modes is None or len(self.modes) != len(r_t):
            raise ValueError(f"[{tag}] free-running fit: real cells of the data unavailable (set_real_cells)")
        cells = np.arange(len(r_t))
        kon_real = np.asarray(self._hard_targets(), dtype=float)
        post = None if self._soft_targets_missing(cells, 'free-running fit') else \
            self._posterior_levels(kon_real, cells, r_s, ks)
        obs_kon = kon_real if post is None else (post[0] * post[1]).sum(axis=-1)
        # Ordinal cost on these soft targets: their expected warped targets (as the network fit and the OT)
        warp = None if post is None or (self.sde_mode_cost or self.fit_ot_cost) != 'ordinal' else \
            np.stack(self._warped_targets(kon_real, cells, r_s, ks, lam=0.0), axis=1)
        # Multiome: targets of sigma (RNA level / gate, under the same posteriors as the targets) and gates as weights
        gates_obs = gates_hard = None
        if self.cell_gates is not None:
            gates_hard = self.cell_gates
            gates_obs = gates_hard if post is None or self.cell_gates_soft is None else self.cell_gates_soft
            jg = np.array(sorted(self.joint_states), dtype=int)  # genes with regions only
            kb_c = (kb[np.minimum(r_s, kb.shape[0] - 1)] if kb.ndim == 3 else kb[None])[:, jg]

            def to_sigma(k, gt):
                out = np.array(k, dtype=float)
                pos_ = gated_targets(sigmoid_target(out[:, jg], kb_c[..., 0], kb_c[..., 1]), gt[:, jg])
                out[:, jg] = kb_c[..., 0] + pos_ * (kb_c[..., 1] - kb_c[..., 0])
                return out
            obs_kon, kon_hard = to_sigma(obs_kon, gates_obs), to_sigma(kon_real, gates_hard)
        else:
            kon_hard = kon_real
        X = y_prot.reshape(T, N_tot, G)
        ri_all = np.asarray(real_idx, dtype=int).reshape(T, N_tot)
        R = None if mode != 'sde2' else np.asarray(self.rna if rna is None else rna, dtype=float).reshape(T, N_tot, G)
        if mode == 'sde2' and (r_rna is None or len(r_rna) != len(r_t)):
            raise ValueError(f"[{tag}] free-running fit: mRNA of the real cells unavailable (set_real_cells)")
        prolif = self.prolif_network if prolif == 'model' else prolif
        # Birth part of the effects per unit of the inference stimuli on the real cell of each state (T, N, k), and
        # whether the MLP of each sample learned the natural rates (their effects then added by the nearest states)
        from ..inference.proliferations import natural_rows
        nat_s = np.zeros(len(samples_id), dtype=bool) if prolif is None else \
            natural_rows(prolif, np.arange(len(samples_id)))
        Eb_all = Ed_all = None
        sb_cells, sd_cells = getattr(self, '_stim_birth', None), getattr(self, '_stim_death', None)
        if sb_cells is not None and sd_cells is not None and real_idx is not None and len(real_idx) == T * N_tot:
            ri = np.asarray(real_idx, dtype=int)
            Eb_all, Ed_all = (np.where((ri >= 0)[:, None], np.asarray(e, dtype=float)[np.maximum(ri, 0)],
                                       0.0).reshape(T, N_tot, -1) for e in (sb_cells, sd_cells))
        bt_all = None if b_states is None else np.asarray(b_states, dtype=float).reshape(T, N_tot)
        be_all = bt_all if b_states_end is None else np.asarray(b_states_end, dtype=float).reshape(T, N_tot)
        rt_all = None if (r_states is None or len(r_states) != T * N_tot) else \
            np.asarray(r_states, dtype=float).reshape(T, N_tot)
        b_bounds = None if prolif is None else self._birth_bounds()
        Vt = np.asarray(valid, dtype=bool).reshape(T, N_tot)
        # Kinetics per network condition (index of each sample position): one separate fit per condition (its samples,
        # its genes, its network as rappel), else one shared fit
        separate = (per_condition and self.per_condition_fits()[0] and self.sample_conditions is not None
                    and np.ndim(inter) == 3)
        if separate:
            cond = np.asarray(self.sample_conditions, dtype=int)
        else:
            cond = np.zeros(len(samples_id), dtype=int)
        # Multiome: chromatin network learned with the GRN (not inside fit_network); separate per-condition fits: held
        # (one network shared by the conditions), its gates, dynamics and fragment term kept as in the simulations
        chrom, chrom_cells = None, None
        setup = self._sde_chrom(in_loop=tag == 'fit_network', mode=mode)
        if setup is not None:
            chrom, chrom_cells = setup
            if separate:
                chrom['hold'] = True
                if tag != 'fit_network':  # simulations at the speeds and scales of chrom_net, as these fits
                    self.chrom_kbar_t = self.chrom_scale_t = None
                if verb:
                    print(f"[{tag}] separate per-condition fits: chromatin network held (shared by the conditions)")
        groups = []
        for s_idx, s in enumerate(samples_id):
            slots = np.flatnonzero(samples_rows[:N_tot] == s)
            if not len(slots):
                continue
            kb_s = kb[min(s_idx, kb.shape[0] - 1)] if kb.ndim == 3 else kb
            k1_s = np.asarray(s1_of(k1, s_idx), dtype=float)
            stim = np.array([self._stim_schedule.per_cell(times[t + 1], np.array([s]))[0]
                             for t in range(T - 1)], dtype=float) * self.scale_proteins
            t_first = int(np.argmax([np.any(valid[N_tot * t + slots]) for t in range(T)]))  # first observed time
            stim0 = np.asarray(self._stim_schedule.per_cell(times[t_first], np.array([s]))[0],
                               dtype=float) * self.scale_proteins
            # Stimulus at the time of each state (its observed modes): kon of the window starts matched with them
            stim_own = np.array([self._stim_schedule.per_cell(times[t], np.array([s]))[0]
                                 for t in range(T)], dtype=float) * self.scale_proteins
            start_ok = np.array([np.any(valid[N_tot * t + slots]) for t in range(T)])
            # Real cells of the sample at each observed time (targets), and log weights of the window starts: each
            # trajectory state 1 / multiplicity of its real cell, so that the starts are the observed population
            obs_cells = [np.flatnonzero((r_s == s_idx) & (r_t == times[t])) if start_ok[t] else None for t in range(T)]
            w0 = np.zeros((T, len(slots)))
            for t in np.flatnonzero(start_ok):
                r_ = ri_all[t, slots]
                u_, inv, cnt = np.unique(r_, return_inverse=True, return_counts=True)
                w0[t] = np.where(r_ >= 0, -np.log(cnt[inv]), -50.0)
            valid0 = np.asarray(valid[N_tot * t_first + slots], dtype=bool)
            # Initial states paired with their own cells: row of the real cell of each valid initial slot
            init_idx = np.searchsorted(obs_cells[t_first], np.maximum(ri_all[t_first, slots[valid0]], 0))
            init_idx = np.minimum(init_idx, len(obs_cells[t_first]) - 1)
            # Reference proteins of the observed cells (protein term under the kon plan): mean over the valid trajectory
            # states of each cell at that time, nan for the cells reached by no state (unconstrained)
            prot_tg = [None] * T
            for t in np.flatnonzero(start_ok):
                oc, r_ = obs_cells[t], ri_all[t, slots]
                acc, cnt = np.zeros((len(oc), G)), np.zeros(len(oc))
                if len(oc):
                    k_ = np.minimum(np.searchsorted(oc, r_), len(oc) - 1)
                    hit = (r_ >= 0) & (oc[k_] == r_) & Vt[t, slots]
                    np.add.at(acc, k_[hit], X[t, slots[hit]])
                    np.add.at(cnt, k_[hit], 1.0)
                prot_tg[t] = np.where(cnt[:, None] > 0, acc / np.maximum(cnt, 1.0)[:, None], np.nan)
            g = dict(sample=s_idx, X=X[:, slots].astype(float), k_lo=kb_s[:, 0], k_hi=kb_s[:, 1], k1=k1_s, stim=stim,
                     stim0=stim0, delta=self.burst_delta(),  # dispersion per mode: burst sizes of the modes
                     stim_own=stim_own, w0=w0, init_idx=init_idx,
                     mid=self._central_modes_of(ks_of(ks, s_idx), s_idx),  # central modes (ordinal cost)
                     valid0=valid0,
                     cond=int(cond[min(s_idx, len(cond) - 1)]),
                     idx=min(s_idx, basal.shape[0] - 1) if inter.ndim < 3 else min(s_idx, inter.shape[0] - 1),
                     targets=[None if c_ is None else obs_kon[c_] for c_ in obs_cells], prot_targets=prot_tg,
                     # hard modes (basins) of the same cells: gene weights of ot_gene_weight_schedule, as the OT
                     hard=[None if c_ is None else kon_hard[c_] for c_ in obs_cells],
                     wtargets=None if warp is None else [None if c_ is None else warp[c_] for c_ in obs_cells],
                     start_ok=start_ok)
            if mode == 'sde2':  # normalised mRNA m = M c s / k1 (mean kon s, as the bridges)
                fac_m = (self.scale_proteins * np.asarray(s1_of(c_nb, s_idx)) / np.maximum(k1_s, 1e-12))
                M = R[:, slots] * fac_m[None, None, :]
                M[..., :ns] = 0.0
                g['M'] = M
                g['M_targets'] = [None if c_ is None else np.asarray(r_rna[c_], dtype=float) * fac_m[None, :]
                                  for c_ in obs_cells]
                for m_ in g['M_targets']:
                    if m_ is not None:
                        m_[:, :ns] = 0.0
            # Birth rate of the dilution and net rate of the branching on the simulated states: MLP at every
            # integration step (plus, natural rates, the effects of the stimulus of the interval on the real cell of the
            # nearest state), else at the start of each interval those of the nearest trajectory state of the sample at
            # the same time (kon against the forcing modes and proteins), as in simulate_trajectories
            g['prolif'], g['nearest'] = None, None
            g['kappa'] = float(self.growth_kappas([int(s)])[0])  # protein synthesis g = exp(kappa b) of the sample
            find = self._nearest_states(X[:, slots], kon_targets.reshape(T, N_tot, G)[:, slots], Vt[:, slots])
            dil, br = bool(self.protein_dilution), bool(self.simulate_with_proliferation)
            # Stimulus effects added to the rates of the nearest state over each simulated interval: stimulus of the
            # interval minus that of the interval of the state (next observed time of the sample), all of it with an
            # MLP of the natural rates; positive effects on the birth, negative ones on the death
            obs_t = np.flatnonzero(Vt[:, slots].any(axis=1))
            u_state = np.array([self._stim_schedule.per_cell(times[next((o for o in obs_t if o > t), t)],
                                                             np.array([s]))[0] for t in range(T - 1)], dtype=float)
            Eb, Ed = (None, None) if Eb_all is None else (Eb_all[:, slots], Ed_all[:, slots])
            k_e = 0 if Eb is None else Eb.shape[2]
            du = (stim / self.scale_proteins - (0.0 if nat_s[s_idx] else u_state))[:, :k_e]

            def effects(t, nn, Eb=Eb, Ed=Ed, du=du):
                return (0.0, 0.0) if Eb is None else (Eb[t, nn] @ du[t], Ed[t, nn] @ du[t])
            if prolif is not None:
                # MLP of the sample's condition (torch, differentiable in its parameters): birth and death at the
                # states P (W, n, G) under the stimuli of the intervals tw
                net_s, cols_s = prolif.net_of(s_idx) if hasattr(prolif, 'net_of') else (prolif, None)
                if net_s is not None and (dil or br):
                    lo, hi = b_bounds if b_bounds is not None else (-np.inf, np.inf)
                    cols_t = torch.as_tensor(ns + (np.arange(G - ns) if cols_s is None else np.asarray(cols_s)))

                    def fn(P, tw, net=net_s, cols_t=cols_t, st_t=torch.tensor(stim, dtype=torch.float32)):
                        b_, d_ = net.rates_of(P[..., cols_t].float(), st_t[tw][:, None, :])
                        return b_.double(), d_.double()
                    g['prolif'] = dict(fn=fn, net=net_s, dil=dil, br=br, lo=float(lo), hi=float(hi))
                if Eb is not None and nat_s[s_idx] and (dil or br):
                    def nearest(P, kon, t, sl, find=find, effects=effects):
                        db, dd = effects(t, find(P, kon, t))
                        return (db if dil else None), ((db - dd) if br else None)
                    g['nearest'] = nearest
            else:
                Bs = bt_all[:, slots] if (dil and bt_all is not None) else None
                Be = be_all[:, slots] if Bs is not None else None
                Rs = rt_all[:, slots] if (br and rt_all is not None) else None
                if Bs is not None or Rs is not None:
                    def nearest(P, kon, t, sl, find=find, Bs=Bs, Be=Be, Rs=Rs, effects=effects):
                        nn = find(P, kon, t)
                        db, dd = effects(t, nn)
                        return (None if Bs is None else 0.5 * (Bs[t, nn] + Be[t + 1, nn]) + db,
                                None if Rs is None else np.nan_to_num(Rs[t, nn]) + db - dd)
                    g['nearest'] = nearest
            act = self.active_genes(s_idx)
            g['gmask'] = None if act is None else act.astype(float)  # genes of the sample's condition
            if gates_obs is not None:  # multiome: gates of the observed cells (weights of their targets of sigma)
                g['gate_Y'] = [None if c_ is None else gates_obs[c_] for c_ in obs_cells]
                g['hard_gate'] = [None if c_ is None else gates_hard[c_] for c_ in obs_cells]
            if chrom is not None:  # multiome: chromatin of the starts, fragments of the targets
                ri_s = ri_all[:, slots]
                p_open, L_cells = chrom_cells
                g['C0'] = np.where((ri_s >= 0)[..., None], p_open[np.maximum(ri_s, 0)], p_open.mean(axis=0))
                g['chrom_L'] = [None if c_ is None else L_cells[c_] for c_ in obs_cells]

            groups.append(g)
        basal_rows = np.asarray(basal, dtype=float)
        T1 = T - 1
        n_threads_prev = torch.get_num_threads()
        torch.set_num_threads(os.cpu_count() or 1)
        pick = lambda v, default: default if v is None else v
        tile = lambda v: None if v is None else np.tile(v, (T1, 1))
        # From scratch (sde_free_theta, refine only): null network and basal, windows from the first observed time
        free = bool(self.sde_free_theta and tag != 'fit_network' and pick(learn_theta, self.refine_theta_with_sde))
        # Refine only: last stage over the whole time course from the first observed time ('final'), or only that ('only')
        from_start = None if free or tag == 'fit_network' or self.sde_from_start in (None, False, 'none') \
            else str(self.sde_from_start)
        if from_start not in (None, 'final', 'only'):
            raise ValueError(f"sde_from_start: 'final', 'only' or None, not {self.sde_from_start!r}")
        only_t0 = free or from_start == 'only'

        # Proliferation MLPs of the groups learned in the fit (sde_learn_proliferation), anchored on the trajectory
        # states (their pretraining loss: net growth R_states, prior birth and death), weight sde_proliferation_anchor
        def prolif_kw(gs):
            if prolif is None or not self.sde_learn_proliferation:
                return {}
            nets = list({id(g['prolif']['net']): g['prolif']['net'] for g in gs if g.get('prolif') is not None}.values())
            nets = [n for n in nets if getattr(n, 'anchor', None) is not None]
            if not nets:
                return {}
            batch = int(self.sde_batch_size)
            return dict(prolif_params=[q for n in nets for q in n.parameters()],
                        prolif_anchor=lambda: sum(n.anchor.loss(n, 'all', batch, log_units=True) for n in nets) / len(nets),
                        prolif_weight=float(self.sde_proliferation_anchor))

        def run(gs, theta0, basal0, n_cond, key):
            if free:
                theta0, basal0 = np.zeros_like(np.asarray(theta0, dtype=float)), np.zeros_like(basal0)
            return fit_free_running(
                gs, times, ns, np.asarray(theta0, dtype=float), basal0,
                np.tile(d1_start, (T1, 1)), np.tile(eps_start, (T1, 1)), np.ones((T1, G)), mode=mode,
                learn_theta=bool(pick(learn_theta, self.refine_theta_with_sde)), learn_d=True,
                learn_eps=mode != 'ode', learn_scale=bool(pick(learn_scale, self.fit_scale_theta)),
                temporal=bool(pick(temporal, self.use_temporal_degradations)),
                lam_theta=0.0 if free else float(self.sde_lambda_theta),
                lam_rates=pick(lam_rates, self.sde_lambda_rates),
                eps_bounds=(1.0 / self.max_ratio, 1.0 / self.min_ratio), epochs=pick(epochs, self.sde_epochs),
                lr=self.sde_lr, lr_rates=self.sde_lr_rates, lr_decay=self.sde_lr_decay,
                lr_min_frac=self.sde_lr_min_frac, n_sub=self.sde_n_sub, batch_size=self.sde_batch_size,
                scale_p=float(self.scale_proteins), horizon_growth=float(self.sde_horizon_growth),
                max_horizon=None if only_t0 else self.sde_max_horizon, n_windows=self.sde_windows,
                first_start_only=only_t0, final_from_start=from_start == 'final',
                free_theta=free, adaptive=free and bool(self.sde_adaptive_lasso),
                qut_reps_adaptive=int(self.sde_qut_reps_adaptive),
                qut_cells=self.sde_qut_cells, null_dev_weights=bool(self.ot_gene_weight_schedule),
                n_cond=n_cond, d1_ref=tile(d1_ref), eps_ref=tile(eps_ref),
                only_max_horizon=only_max_horizon,
                seed=task_seed(self.seed, *key), verb=verb > 1 if tag == 'fit_network' else verb,
                spec=self._spec_grn(), support_tol=self.seuil_min_network_intensity,
                prot_weight=0.0 if mode == 'ode' and (self.proteins_observed or self.observed_prot is not None)
                else float(self.sde_protein_weight or 0.0),  # ODE on observed proteins: no proximity term
                mrna_dilution=self.mrna_dilution_on(),
                qut_level=self.qut_level if free else None, mode_cost=self.sde_mode_cost or self.fit_ot_cost,
                kon_weight=float(self.sde_kon_weight), mrna_weight=float(self.sde_mrna_weight),
                bptt=int(self.sde_max_horizon) if only_t0 or from_start == 'final' else None,
                export_states=export_states, chrom=chrom, **prolif_kw(gs))

        self._sde_states = [] if export_states else None
        try:
            if not separate:
                theta, basal_new, d1_t, eps_t, scale_t, hist = run(groups, inter, basal_rows, 1, (3,))
                hists = [hist]
                if hist.get('chrom') is not None and tag == 'fit_network':
                    # In the loop: only the speeds persist, centres of the speed priors of the next chromatin fits
                    k_ = np.asarray(hist['chrom']['kbar'][0], dtype=float)
                    self._chrom_kbar_prior = k_ if np.isfinite(k_).any() else None
                elif hist.get('chrom') is not None:
                    self._store_sde_chrom(hist['chrom'], verb=verb, tag=tag)
                if export_states:
                    self._sde_states += [dict(e, sample=groups[e['gi']]['sample']) for e in hist.get('states', [])]
            else:
                # One fit per condition on its samples (rows of inter / basal remapped), stacked per condition
                theta, basal_new = np.array(inter, dtype=float), basal_rows.copy()
                rates, hists = [], []
                for c in range(int(cond.max()) + 1):
                    rows = np.flatnonzero(cond == c)
                    gs = [dict(g, idx=int(np.flatnonzero(rows == g['idx'])[0]), cond=0)
                          for g in groups if g['cond'] == c]
                    if not gs:
                        rates.append(None)
                        continue
                    th_c, ba_c, d1_c, eps_c, sc_c, hist = run(gs, theta[rows], basal_rows[rows], 1, (3, c))
                    theta[rows], basal_new[rows] = th_c, ba_c
                    if export_states:
                        self._sde_states += [dict(e, sample=gs[e['gi']]['sample']) for e in hist.get('states', [])]
                    rates.append((d1_c[0], eps_c[0], sc_c[0]))
                    hists.append(hist)
                # Conditions without trajectories: the starting rates
                start = (np.tile(d1_start, (T1, 1)), np.tile(eps_start, (T1, 1)), np.ones((T1, G)))
                d1_t, eps_t, scale_t = (np.stack([(r if r is not None else start)[k] for r in rates]) for k in range(3))
        finally:
            torch.set_num_threads(n_threads_prev)
        if verb:
            print(f"[{tag}] free-running {mode} loss " + '; '.join(f"{h['before']:.4f} -> {h['after']:.4f}" for h in hists)
                  + (" (one fit per condition)" if separate else ""))
        if prolif is not None and self.sde_learn_proliferation:  # fit of the learned MLPs on their anchor
            for net in (prolif.nets if hasattr(prolif, 'nets') else [prolif]):
                if net is None or getattr(net, 'anchor', None) is None:
                    continue
                pre = net.diagnostics
                net.diagnostics = dict(net.anchor.diagnostics(net), best_epoch=pre.get('best_epoch', 0),
                                       stage='refine SDE', r2_train_pretraining=pre.get('r2_train'),
                                       r2_val_pretraining=pre.get('r2_val'))
                if verb:
                    d_ = net.diagnostics
                    print(f"[{tag}] ProliferationMLP learned in the free-running fit: R² of the path mean rates on "
                          f"its anchor {d_['r2_train_pretraining']:.3f} -> {d_['r2_train']:.3f} (held-out "
                          f"{d_['r2_val_pretraining']:.3f} -> {d_['r2_val']:.3f}); mean birth {d_['birth_mlp']:.4f}, "
                          f"death {d_['death_mlp']:.4f} h^-1")
        theta = np.where(np.abs(theta) < self.seuil_min_network_intensity, 0.0, theta)  # absent edges, as after every fit
        return basal_new, theta, d1_t, eps_t, scale_t, cond

    def _refine_trajectories_network(self, kon_targets, d1, times, N_tot, ks, valid, samples_id, verb=True):
        """Proteins along the couplings of fit_network towards kon_targets (relaxation d1) and network refitted on
        them (inference_network_multi, final fit, without flow-matching term; inter_simul_ref as reference if given).
        Only on the support of the network of fit_network (its zeros stay zeros; per condition
        with separate fits), without pruning; bounds x c_e as in the loops (_debias_settings). Returns
        (y_prot, basal, inter)."""
        ns = self.n_stimuli
        basal_ref = self.basal.copy()
        inter_ref = self.inter.copy()
        if self.inter_simul_ref is not None:
            inter_ref = self._normalize_theta(self.inter_simul_ref, self.inter.shape[-1], is_inter=True)
        # Network conditions refitted together (degradation_rates_per_condition = False): mean network as reference
        common = self.sample_conditions is not None and not self.per_condition_fits()[0]
        n_rows = np.shape(self.inter)[0] if np.ndim(self.inter) == 3 else None
        if common and np.ndim(inter_ref) == 3:
            inter_ref = np.stack(list(self.condition_networks(inter_ref).values())).mean(axis=0)
        # Support of the network of fit_network: its zeros stay zeros in the refit (per sample with network conditions)
        support = np.asarray(self.inter, dtype=float) != 0
        sup_all = support.any(axis=0) if support.ndim == 3 else support
        if common and support.ndim == 3:
            support = sup_all
        # Same active regulators as in the inference_network call below
        _, prev_cols = active_regulators(self.ref_network, inter_ref, self.hard_forcing_ref)
        prev_cols = [c[sup_all[c, g]] for g, c in enumerate(prev_cols)]
        self._max_bound_now = None  # refit: refinement corrections within refine_max_bound
        y_prot = self.estimate_trajectories(self.prot, times, d1, N=N_tot, kon_beta=kon_targets,
                                            s=self.scale_proteins, birth=self._state_birth())
        # Network targets as in fit_network (expected modes); the trajectories keep the forcing modes
        real_idx = getattr(self, 'traj_real_idx', None)
        targets = self.kon_beta if self._soft_targets_missing(real_idx, 'network refit') else \
            self._network_targets(self.kon_beta, real_idx)
        real_v = None if real_idx is None else np.asarray(real_idx)[valid]  # multiome: gates of the targets
        error = self._count_errors_per_sample(y_prot[valid], targets[valid], ks, self.inter,
                                              self.basal, samples_id=samples_id,
                                              samples_data=self.samples_data[valid], real=real_v)


        def fit_on(sels):
            return inference_network_multi(
                sels, self.samples_data, targets,
                y_prot, None, ks, n_stimuli=ns,  # final fit: no flow-matching term
                ref_network=self.ref_network, basal_init=basal_ref, inter_init=inter_ref,
                basal_ref=basal_ref, inter_ref=inter_ref,
                final=1,
                samples_id=samples_id,
                constrain_basal_uniform=self.constrain_basal_uniform,
                hard_forcing_ref=self.hard_forcing_ref, ref_constraint_pct=self.ref_constraint_pct,
                seuil_min_network_intensity=self.seuil_min_network_intensity,
                # Separate per condition (no fused term) with degradation_rates_per_condition, else a common network
                sample_conditions=self.sample_conditions if self.per_condition_fits()[0] else None,
                condition_pen=0.0, gene_mask=self.gene_mask,
                sigma_spec_grn=self._spec_grn(), **self._penalty_kw(ks, real_idx, targets, self.samples_data),
                dist_targets=None if targets is self.kon_beta else self._distribution_targets(
                    self.kon_beta, real_idx, self.samples_data, self.times_data, ks, valid),
                edge_support=support, debias=self._debias_settings(),
            )

        # Mean theta over fits on (time, sample, cell type)-stratified subsamples (single fit if one holds all)
        basal, inter, _, _ = self._fit_theta_averaged(
            fit_on, self.times_data, self.samples_data, self.traj_cell_types,
            self._n_params_per_target(prev_cols, len(samples_id), apart=self.per_condition_fits()[0]), valid=valid)
        if common and n_rows is not None and np.ndim(inter) == 2:  # kept per sample (one network for every condition)
            inter = np.repeat(np.asarray(inter)[None], n_rows, axis=0)

        error_corrected = self._count_errors_per_sample(y_prot[valid], targets[valid], ks, inter, basal,
                                                        samples_id=samples_id, samples_data=self.samples_data[valid],
                                                        real=real_v)
        if verb:
            print("[refine_network_degradations] ratio errors", error, error_corrected)
        return y_prot, basal, inter

    def _transfer_weights(self, times_train, times_sim):
        """
        (n_sim_intervals, n_train_intervals) weights giving the rates of the simulated intervals from the
        piecewise-constant inference rates: each simulated interval takes the rates of the inference
        intervals it overlaps, weighted by the overlap duration (a subdivision keeps the rates of its
        inference interval); constant extrapolation outside the inference times. Rows sum to 1.
        """
        tt = np.asarray(times_train, dtype=float)
        ts = np.asarray(times_sim, dtype=float)
        J = len(tt) - 1
        lo, hi = tt[:-1].copy(), tt[1:].copy()
        lo[0], hi[-1] = -np.inf, np.inf  # constant extrapolation
        W = np.zeros((len(ts) - 1, J))
        for k in range(len(ts) - 1):
            a, b = ts[k], ts[k + 1]
            if b > a:
                W[k] = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None)
            else:  # zero-length interval: rates in force at a
                W[k, min(int(np.searchsorted(tt, a, side='right')) - 1, J - 1) if a >= tt[0] else 0] = 1.0
            W[k] /= W[k].sum()
        return W

    def simulate_trajectories(self, times, times_train, ks, N=100, verb=True, samples_data=None):
        """
        Simulate the trajectories of N cells from the first-timepoint states. Only the extreme modes of ks (bounds
        of the sigmoid) are used: intermediate modes only serve the inference.

        Proteins: ODE (simulation_stochastic = 0) or bursty PDMP; with simulation_mrnas_direct, the PDMP carries
        explicit mRNA (mRNA bursts, proteins translated from them) and returns mRNA counts (Poisson of the mRNA level;
        NB of the modes on the ODE intervals). With self.chromatin, each cell carries the levels of the chromatin
        regions (Markov chain regulated by the proteins, gating kon).

        Returns (proteins, mRNA counts or None, kon, chromatin accessibility or None, times), rows = N cells per time.
        """
        ns = self.n_stimuli
        sim_seed = self._simulation_seed()
        ks = sigmoid_amplitudes(ks)
        G_tot = self.prot.shape[1]
        P_traj = self._sim_prot()  # trajectory proteins in the units of the network of the simulations
        mrna_mode = bool(self.simulation_mrnas_direct)
        chrom0 = self._chromatin_model(G_tot)
        spec = self._spec_grn()

        start_time = 0
        # We want to capture automatically if we simulate from after last timepoint
        if times_train[-1] < times[1]: # times[0] = 0 by construction
            times = [0, times_train[-1]] + list(times[1:])
            start_time = 1
        prot_modified = np.ones((N * len(times), G_tot))
        kon_vector = np.ones((N * len(times), G_tot))
        # Starting states: first timepoint, and the last one when simulating beyond the data
        # Network in force at the first timepoint: that of the first interval (scale of theta included)
        starts = [(0, 0, self.inter_t[0], self.basal_t[0])]
        if start_time:
            l = len(times_train)
            starts.append((N, N * (l - 1), self.inter_t[-1], self.basal_t[-1]))
        for dst, src, inter_0, basal_0 in starts:
            prot_modified[dst:dst + N, :] = P_traj[src:src + N, :]
            kon_vector[dst:dst + N, :] = self.kon_beta[src:src + N, :]
            kon_vector[dst:dst + N, ns:] = self._kon_ref_per_sample(
                P_traj[src:src + N, :], ks, inter_0, basal_0, samples_data=samples_data)[:, ns:]
        # mRNA levels (continuous, count units) and counts; chromatin levels (allele, region) of each row
        m_state = m_counts = chrom_lvl = None
        if mrna_mode:
            m_state = np.zeros((N * len(times), G_tot))
            for dst, src, _, _ in starts:
                m_state[dst:dst + N, :] = self.rna[src:src + N, :]
            m_counts = m_state.copy()
        if chrom0 is not None:
            chrom_lvl = np.repeat(chrom0.lvl[None], N * len(times), axis=0)
            if self.chromatin is None:  # inferred chromatin: levels of the real cells of the start states
                chrom_lvl = self._initial_chrom_levels(chrom_lvl, starts, N, sim_seed)

        ### Actualize times_simulation
        times.sort()
        times_simulation = np.zeros(len(times)*N)
        for t in range(0, len(times)):
            times_simulation[t*N:(t+1)*N] = times[t]

        d_t_train = self.d_t.copy()
        ratios_train = self.ratios.copy()
        basal_t_train = self.basal_t.copy()
        inter_t_train = self.inter_t.copy()
        simulation_stochastic_orig = self.simulation_stochastic
        # Rates of the simulated intervals ([S,] axis kept: kinetics per network condition)
        self.d_t = np.zeros((len(times)-1,) + d_t_train.shape[1:], dtype=float)
        self.ratios = np.zeros((len(times)-1,) + ratios_train.shape[1:], dtype=float)
        # Per-sample basal_t (T-1, n_samples, G) keeps its structure
        basal_t = np.zeros((len(times)-1,) + basal_t_train.shape[1:], dtype=float)
        inter_t = np.zeros((len(times)-1,) + inter_t_train.shape[1:], dtype=float)  # [n_samples,] G, G
        # Rates of each simulated interval from those of the inference intervals (overlap-weighted)
        # Intervals of the rates: the training ones (train_times in infer_test, whose times_data are the test ones)
        W = self._transfer_weights(times_train if self.train_times is None else np.sort(self.train_times), times)
        self.d_t[:] = np.tensordot(W, d_t_train, axes=1)
        self.ratios[:] = np.tensordot(W, ratios_train, axes=1)
        basal_t[:] = np.tensordot(W, basal_t_train, axes=1)
        inter_t[:] = np.tensordot(W, inter_t_train, axes=1)
        self._add_perturbation_stimulus(basal_t, inter_t, times)

        ### Rescale kz (per sample with per-sample mixtures: rescale (S, G), kz (S, G, 2))
        _, _, k1 = self._mixture_terms()
        rescale = np.ones_like(k1)
        rescale[..., ns:] = k1[..., ns:]
        kz = ks * rescale[..., None]
        c_nb = self.a[..., -1, :]  # (G,) or (S, G): inverse mRNA burst size

        # Determine per-cell basal strategy once before the loop.
        # If basal_t is 3-D (per-sample) but no samples_data was provided, that means
        # the caller forgot to set model.samples_data → route everything to sample 0
        # and emit a warning rather than crashing with a cryptic shape error.
        if basal_t.ndim == 3 and samples_data is None:
            print("[simulate_trajectories] WARNING: basal_t is 3-D (per-sample) "
                  "but samples_data is None. "
                  "Did you forget to load data_samples.npy into model.samples_data? "
                  "Falling back to sample index 0 for all cells.")
            samples_data = np.zeros(N, dtype=int)
        _basal_is_per_sample = (samples_data is not None and basal_t.ndim == 3)
        if (ks.ndim == 3 or inter_t.ndim == 4) and samples_data is None:
            raise ValueError("Per-sample mixtures / networks need samples_data (data_samples.npy) to simulate")
        # Sample index of each simulated cell (as for the per-sample basal)
        s_cells = np.asarray(samples_data)[:N].astype(int) if samples_data is not None else np.zeros(N, dtype=int)
        # Per-cell mixture terms (shared or per sample)
        k1_cells = np.array([s1_of(rescale, s) for s in s_cells])     # (N, G)
        c_cells = np.array([s1_of(c_nb, s) for s in s_cells])         # (N, G)
        low_cells = np.array([ks_of(ks, s)[:, 0] for s in s_cells])   # (N, G) lowest normalised mode

        def gate_rows(rows):
            """kon of the rows gated by their chromatin: k_low + cbar (kon - k_low)."""
            if chrom0 is None:
                return
            cbar = np.array([chrom_gate(chrom_values(chrom_lvl[r], chrom0.c_levels), chrom0.w, chrom0.has_region, chrom0.g0)
                             for r in rows])
            kon_vector[rows, ns:] = low_cells[:, ns:] + cbar[:, ns:] * (kon_vector[rows, ns:] - low_cells[:, ns:])

        for dst, _, _, _ in starts:
            gate_rows(np.arange(dst, dst + N))

        # Proliferation: R(P) of the MLP integrated along each simulated path (states recorded at the quadrature
        # nodes); without the MLP, the net growth over its interval of the nearest trajectory state at the start of the
        # simulated interval (as in the refine SDE): R_opt layout (T, N) of the trajectory states (R_opt, or the prior)
        _prolif_fn = None
        if self.simulate_with_proliferation and self.prolif_network is not None:
            # (N, ..., n_proteins), stimuli of the interval -> (N, ...); rows routed by sample (per-condition MLPs)
            _prolif_fn = lambda path, st: self.prolif_network.predict(path, st, samples=s_cells)
        T_tr = len(times_train)
        R_traj = None
        R_st = getattr(self, 'R_states', None)
        if self.simulate_with_proliferation and _prolif_fn is None and R_st is not None and len(R_st) == len(self.prot):
            R_traj = np.asarray(R_st, dtype=float).reshape(T_tr, -1)
        elif self.simulate_with_proliferation and _prolif_fn is None and verb:
            print("[simulate] Warning: simulate_with_proliferation without the MLP nor the net growth of the trajectory "
                  "states (data_R_opt.npy / data_R_prior.npy): no branching")
        # RATE effects of perturbation stimuli (added to R; their birth part also to the dilution); without any net rate,
        # R = 0 + effects. Branching only with simulate_with_proliferation
        _rates = list(getattr(self, 'rate_perturbation', None) or [])
        if _rates and self.simulate_with_proliferation and _prolif_fn is None and R_traj is None and verb:
            print("[simulate] Warning: RATE effects without the proliferation MLP nor state growth: base net rate 0")
        elif _rates and not self.simulate_with_proliferation and verb:
            print("[simulate] RATE effects without simulate_with_proliferation: no branching (birth part in the "
                  "dilution only, with protein_dilution)")
        _branching = bool(self.simulate_with_proliferation) and (_prolif_fn is not None or R_traj is not None
                                                                  or bool(_rates))
        self.log_population = np.zeros(len(times)) if _branching else None
        # Dilution of the proteins at the birth rate of each simulated cell, as in the trajectories and the refit of
        # d1: its regression on the simulated state (birth head of the MLP, numpy copy re-evaluated by each worker at
        # every quadrature node, bounded by the birth rates of the trajectory states), else at the start of each
        # interval the birth (consistent with R_opt, saved by infer_network_simul) of the nearest trajectory state
        from ..inference.proliferations import birth_heads, head_rates
        _mlp_birth = (self.protein_dilution and self.prolif_network is not None
                      and hasattr(self.prolif_network, 'predict_birth'))
        heads = head_of_cell = b_bounds = None
        if _mlp_birth:
            heads, hcond = birth_heads(self.prolif_network)
            head_of_cell = np.zeros(N, dtype=int) if hcond is None else \
                hcond[np.minimum(np.asarray(s_cells, dtype=int), len(hcond) - 1)]
            b_bounds = self._birth_bounds()
        b_traj = d_traj = be_traj = None
        # Those of infer_network_simul (load_state_rates), else the prior; also without dilution (birth - death of the
        # states without interval in the branching)
        bp, dp = self._state_rates(any_dilution=True)
        if bp is not None and len(bp) == len(self.prot) and len(bp) % T_tr == 0:
            b_traj = bp.reshape(T_tr, -1)
            be_traj = self._birth_at_own_time(bp).reshape(T_tr, -1)  # at their own time: ends of the intervals
            d_traj = (dp if dp is not None else np.zeros_like(bp)).reshape(T_tr, -1)
        # Effects per unit of each inference stimulus on the real cells of the trajectory states (birth part: positive
        # effects, death part: negative ones), and whether the MLP of each cell learned the natural rates (stimuli
        # constant in its condition)
        from ..inference.proliferations import natural_rows
        eb, ed = self._state_stim_effects()
        E_b = E_d = None
        if eb is not None and len(eb) == len(self.prot):
            E_b, E_d = eb.reshape(T_tr, -1, eb.shape[1]), ed.reshape(T_tr, -1, ed.shape[1])
        nat_cells = np.zeros(N, dtype=bool) if self.prolif_network is None else \
            natural_rows(self.prolif_network, np.asarray(s_cells, dtype=int))
        natural = bool(nat_cells.any())
        nn_birth = self.protein_dilution and not _mlp_birth and b_traj is not None
        nn_rate = R_traj is not None
        nearest_of = {}
        if nn_birth or nn_rate or (natural and E_b is not None):
            # Trajectory states whose rates (and stimulus effects) the simulated cells take: nearest at the start of
            # each interval among the observed states of their sample at the nearest inference time (proteins and
            # forcing modes kon_beta), as in the refine SDE
            N_tr = len(self.prot) // T_tr
            X_r, K_r = P_traj.reshape(T_tr, N_tr, -1), self.kon_beta.reshape(T_tr, N_tr, -1)
            tv = getattr(self, 'traj_valid', None)
            V_r = (np.asarray(tv, dtype=bool) if tv is not None and len(tv) == len(self.prot)
                   else np.ones(len(self.prot), dtype=bool)).reshape(T_tr, N_tr)
            # Stimulus of the interval of each state (that of its rates), in schedule units
            U_r = self._state_stimuli()[1].reshape(T_tr, N_tr, ns)
            ref_s = np.asarray(self.samples_data).reshape(T_tr, N_tr)[0]  # sample of each trajectory slot
            for s_ in np.unique(s_cells):
                sl = np.flatnonzero(ref_s == s_)
                sl = sl if len(sl) else np.arange(N_tr)
                nearest_of[s_] = (sl, self._nearest_states(X_r[:, sl], K_r[:, sl], V_r[:, sl]))
        if _branching or _mlp_birth:
            u_growth, w_growth = quadrature(self.n_growth_nodes)
        if _branching:
            # Resampling groups: cells of a sample only replace cells of the same sample
            groups = ([np.flatnonzero(np.asarray(samples_data)[:N] == s) for s in np.unique(np.asarray(samples_data)[:N])]
                      if samples_data is not None else [np.arange(N)])

        for cnt, time in enumerate(times[start_time:-1], start=start_time):
            delta_t = times[cnt + 1] - time
            # Recording times within the interval (end state last): quadrature nodes with the branching or the
            # birth rates re-evaluated along the path
            t_rec = delta_t * u_growth[1:] if (_branching or _mlp_birth) else delta_t

            degradations = self.d_t[cnt].copy()
            chrom_cnt = self._chrom_interval(chrom0, cnt)  # speeds and scales of the chromatin of the interval
            if self.simulation_stochastic:
                degradations[0, :] = degradations[1, :] * self.ratios[cnt] # * (1 + np.sqrt(cnt))
                degradations[0, :] = np.clip(degradations[0, :], degradations[1, :] * self.min_ratio, degradations[1, :] * self.max_ratio)

            start_index = N * cnt
            end_index = N * (cnt+1)

            if _basal_is_per_sample:
                # 3-D basal_t: per-sample basal directly available
                n_samp = basal_t.shape[1]
                basal_cells = np.array([
                    basal_t[cnt, min(int(samples_data[n]), n_samp - 1)]
                    for n in range(N)
                ])
            else:
                basal_cells = None

            # Stimulus values of each simulated cell over the interval (its sample's schedule)
            stim_cells = self._stim_schedule.per_cell(times[cnt + 1], s_cells) * self.scale_proteins

            def rate_effects(path, positive=False):
                """(N, Q) part of the net rate from the RATE effects of the perturbation stimuli at the states path
                (N, Q, G) (positive: only the positive ones, the birth part; negative effects are pure death)."""
                out = np.zeros(path.shape[:2])
                for eff in _rates:
                    if positive and not eff['delta'] > 0:
                        continue
                    # delta x score along the path, scaled by the stimulus value over the interval
                    u = _sample_values(eff, times[cnt + 1], s_cells)  # (N,) value of each cell's sample
                    if not u.any():
                        continue
                    if eff['weights'] is None:
                        score = np.ones(path.shape[:2])
                    else:
                        score = np.clip(path * eff['scale'], 0, 1) @ eff['weights']
                    out = out + (u * eff['delta'])[:, None] * score
                return out

            # Rates of each cell, as in the refine SDE: with the MLP, birth re-evaluated by the workers along the path
            # and net rate along the path, plus (natural rates) the effects of the simulated stimulus on the real cell of
            # the nearest state; without it, the rates over the inference interval that contains the simulated time of
            # the trajectory of its sample nearest at the end of that interval nearest in time, corrected by the effects
            # of the difference between the simulated stimulus and that of the interval. States without interval (last
            # observed time of their sample, and after): their birth - death, as at the last time.
            # Stimulus and RATE effects: positive ones on the birth (dilution), negative ones on the death only
            b_cells = R_cells = None
            b_off, R_off = np.zeros(N), np.zeros(N)  # offsets of the MLP birth (workers) and net rate
            P_start = prot_modified[start_index:start_index + N, ns:]
            b_pert = rate_effects(P_start[:, None, :], positive=True)[:, 0]  # birth part of the perturbation effects
            if nearest_of:
                t_tr = np.asarray(times_train, dtype=float)
                t_nn = int(np.clip(np.searchsorted(t_tr, time + 1e-9, side='right') - 1, 0, T_tr - 1))  # interval
                last = t_nn == T_tr - 1
                t_match = t_nn if last or time - t_tr[t_nn] <= t_tr[t_nn + 1] - time else t_nn + 1
                n_nn = np.zeros(N, dtype=int)
                for s_, (sl, find) in nearest_of.items():
                    rows = np.flatnonzero(s_cells == s_)
                    if len(rows):
                        n_nn[rows] = sl[find(prot_modified[start_index + rows], kon_vector[start_index + rows], t_match)]
                db = dd = np.zeros(N)
                if E_b is not None:
                    k_s = E_b.shape[2]
                    u_sim = stim_cells[:, :k_s] / self.scale_proteins
                    du = u_sim - np.where(nat_cells[:, None], 0.0, U_r[t_nn, n_nn][:, :k_s])
                    db, dd = (du * E_b[t_nn, n_nn]).sum(axis=1), (du * E_d[t_nn, n_nn]).sum(axis=1)
                if natural:  # MLP of the natural rates: effects of the simulated stimulus added
                    b_off, R_off = b_off + db * nat_cells, R_off + (db - dd) * nat_cells
                if nn_birth:  # birth: mean of the rates of the two ends of the nearest state (its own at the last time)
                    b0 = b_traj[t_nn, n_nn] if last else 0.5 * (b_traj[t_nn, n_nn] + be_traj[t_nn + 1, n_nn])
                    b_cells = b0 + db
                if nn_rate:  # net growth over the interval of the nearest state (birth - death without interval)
                    R0 = R_traj[t_nn, n_nn] if not last else np.full(N, np.nan)
                    no_iv = ~np.isfinite(R0)
                    if no_iv.any() and b_traj is not None:
                        R0[no_iv] = b_traj[t_nn, n_nn[no_iv]] - d_traj[t_nn, n_nn[no_iv]]
                    elif no_iv.any() and last:
                        R0 = np.nan_to_num(R_traj[max(T_tr - 2, 0), n_nn])
                    R_cells = np.nan_to_num(R0) + db - dd
            if b_cells is not None:
                b_cells = np.maximum(b_cells + b_pert, 0.0)
            b_off = b_off + b_pert

            mrna_pdmp = mrna_mode and bool(self.simulation_stochastic)
            stoch, scale_p = bool(self.simulation_stochastic), self.scale_proteins
            t_rec_base = np.atleast_1d(t_rec).astype(float)
            t_rec_cells, i_orig = [t_rec] * N, [np.arange(len(t_rec_base))] * N

            # The worker gets only its cell's rows (no self, no full arrays): joblib pickles the closure with every
            # batch of tasks, so capturing the model or the state arrays made the simulation several times slower
            def run_main_loop_for_cell(n, P0, M0, lvl0, _basal_cells=basal_cells, _basal_t_cnt=basal_t[cnt],
                                       _stim_cells=stim_cells, _b_cells=b_cells, _inter_cnt=inter_t[cnt],
                                       _heads=heads, _head_of_cell=head_of_cell, _b_off=b_off,
                                       _b_bounds=b_bounds, _t_rec=t_rec, _mrna_dil=self.mrna_dilution_on(),
                                       _kappas=self.growth_kappas(s_cells), _delta=self.burst_delta()):
                _stim_vals = _stim_cells[n]
                basal_n = _basal_cells[n] if _basal_cells is not None else _basal_t_cnt
                s_n = s_cells[n]
                # Rates of the cell's kinetics (per network condition: rows of its sample)
                deg = degradations if degradations.ndim == 2 else degradations[:, min(s_n, degradations.shape[1] - 1)]
                # Dilution: protein decay d1 + b of the cell (PDMP: flow only, bursts unchanged; ODE: target x c),
                # protein synthesis x g = exp(kappa b), kappa of the sample (PDMP: protein bursts or translation; ODE:
                # target)
                b_vec = np.zeros(deg.shape[1])
                if _b_cells is not None:
                    b_vec[ns:] = _b_cells[n]
                ch = None
                if chrom0 is not None:  # chromatin of the cell (levels updated in place by the simulation)
                    ch = copy.copy(chrom_cnt)
                    ch.lvl = lvl0.copy()
                def run(P_, M_, b_, t_):
                    g_ = np.exp(_kappas[n] * b_)
                    if mrna_pdmp:
                        return simulate_next_mrna_pdmp(
                            deg[0, :], deg[1, :],
                            ks_of(kz, s_n) * deg[0][:, None], c_cells[n],
                            basal_n, inter_of(_inter_cnt, s_n), t_, scale_p,
                            P0=P_, M0=M_, ns=ns, stim_vals=_stim_vals, chrom=ch, dilution=b_, spec=spec,
                            mrna_dilution=_mrna_dil, growth=g_, delta=_delta)
                    if stoch:
                        return simulate_next_prot_pdmp(
                            deg[1, :] + b_,
                            ks_of(kz, s_n) * deg[0][:, None],
                            s1_of(rescale, s_n) * (deg[0, :] / deg[1, :]) / g_,
                            basal_n, inter_of(_inter_cnt, s_n), t_,
                            scale_p, P0=P_, ns=ns, stim_vals=_stim_vals, chrom=ch, spec=spec, delta=_delta)
                    return simulate_next_prot_ode(
                        deg[1, :] + b_, ks_of(ks, s_n),
                        basal_n, inter_of(_inter_cnt, s_n), t_,
                        scale_p, P0=P_, ns=ns, stim_vals=_stim_vals, chrom=ch, spec=spec,
                        cfac=g_ * deg[1, :] / np.maximum(deg[1, :] + b_, 1e-300))

                if _heads is None:
                    sim = run(P0, M0, b_vec, _t_rec)
                else:
                    # Birth rate re-evaluated on the cell's state at every node (exact restart: memoryless bursts)
                    head = _heads[_head_of_cell[n]]
                    P_, M_ = np.array(P0, dtype=float), None if M0 is None else np.array(M0, dtype=float)
                    ps, ms, t_prev = [], [], 0.0
                    for t_q in np.atleast_1d(_t_rec):
                        b_vec = np.zeros(deg.shape[1])
                        if head is not None:
                            b0_, d0_ = head_rates(head, P_[ns:], _stim_vals)
                            if _b_bounds is not None:
                                b0_ = float(np.clip(b0_, *_b_bounds))
                            b_vec[ns:] = max(b0_ + _b_off[n], 0.0)  # + positive stimulus / RATE effects
                        seg = run(P_, M_, b_vec, np.array([t_q - t_prev]))
                        ps.append(seg.p[-1])
                        P_ = P_.copy()
                        P_[1:] = seg.p[-1]
                        if mrna_pdmp:
                            ms.append(seg.m[-1])
                            M_ = M_.copy()
                            M_[1:] = seg.m[-1]
                        t_prev = t_q
                    sim = Simulation(np.atleast_1d(_t_rec), np.array(ps), m=np.array(ms) if mrna_pdmp else None)
                return sim, (None if ch is None else ch.lvl)

            outputs = Parallel(n_jobs=-1)(
                delayed(seeded_call)(task_seed(sim_seed, 4, cnt, n), run_main_loop_for_cell, n,
                                     prot_modified[start_index + n, :],
                                     None if m_state is None else m_state[start_index + n, :],
                                     None if chrom_lvl is None else chrom_lvl[start_index + n],
                                     _t_rec=t_rec_cells[n])
                for n in range(0, N))
            results = [o[0] for o in outputs]

            for idx, n in enumerate(range(0, N)):
                # result.p[-1] has shape (G_tot-1,): indices 1..G_tot-1 of the state
                # (index 0 = stim1 is excluded by the simulation).
                # For ns>1, indices 1..ns-1 are stim2..stimN — skip them.
                prot_modified[end_index + n, ns:] = results[idx].p[-1][ns - 1:]
                if mrna_pdmp:
                    m_state[end_index + n, ns:] = results[idx].m[-1][ns - 1:]
                if chrom0 is not None:
                    chrom_lvl[end_index + n] = outputs[idx][1]
            if self.gene_mask is not None:
                # Genes outside each cell's condition (select_genes_per_condition): frozen
                off = ~self.cell_gene_mask(s_cells)
                off[:, :ns] = False
                prot_modified[end_index:end_index + N][off] = prot_modified[start_index:start_index + N][off]
                if mrna_pdmp:
                    m_state[end_index:end_index + N][off] = m_state[start_index:start_index + N][off]

            # --- Branching process resampling ---
            # log_weight_n = ∫ R(P_n(s)) ds over the simulated path (trapezoidal rule on the
            # recorded states), the same quadrature as in the MLP training. Multinomial
            # resampling within each sample keeps N cells (no Poisson extinction at R ≈ 0).
            if _branching:
                path = np.stack([prot_modified[start_index:start_index + N, ns:]]
                                + [np.array([results[n].p[i_orig[n][q]][ns - 1:] for n in range(N)])
                                   for q in range(len(t_rec_base))], axis=1)  # (N, Q, G)
                if _prolif_fn is not None:  # MLP along the path (+ stimulus effects with natural rates)
                    R_path = _prolif_fn(path, stim_cells[:, None, :]) + R_off[:, None]
                elif R_cells is not None:  # rate of the nearest trajectory state, constant over the interval
                    R_path = np.repeat(R_cells[:, None], path.shape[1], axis=1)
                else:
                    R_path = np.zeros(path.shape[:2])
                R_path = R_path + rate_effects(path)
                log_weights = (R_path * w_growth).sum(axis=1) * delta_t
                # Population size: mean growth factor of the cells over the interval
                self.log_population[cnt + 1] = self.log_population[cnt] + float(
                    np.log(np.mean(np.exp(log_weights - log_weights.max()))) + log_weights.max())
                P_end = prot_modified[end_index:end_index + N, ns:].copy()
                M_end = None if not mrna_pdmp else m_state[end_index:end_index + N, ns:].copy()
                L_end = None if chrom0 is None else chrom_lvl[end_index:end_index + N].copy()
                # Own stream per interval: the same uniforms in every simulation (common random numbers)
                rng_b = np.random.default_rng(task_seed(sim_seed, 12, cnt))
                for grp in groups:
                    weights = np.exp(log_weights[grp] - log_weights[grp].max())
                    src = grp[rng_b.choice(len(grp), len(grp), replace=True, p=weights / weights.sum())]
                    prot_modified[end_index + grp, ns:] = P_end[src]
                    if M_end is not None:
                        m_state[end_index + grp, ns:] = M_end[src]
                    if L_end is not None:
                        chrom_lvl[end_index + grp] = L_end[src]

            # Set stim values at step boundary from schedule (authoritative source).
            prot_modified[end_index:end_index + N, :ns] = stim_cells

            # Each cell with its own sample's basal and mixture (index-based, as basal_cells)
            n_samp = basal_t.shape[1] if basal_t.ndim == 3 else (ks.shape[0] if ks.ndim == 3 else 1)
            prot_read = prot_modified[end_index:end_index + N, :]
            kon_vector[end_index:end_index+N, ns:] = self._kon_read(
                prot_read, ks, inter_t[cnt], basal_t[cnt], np.arange(n_samp), s_cells)[:, ns:]
            gate_rows(np.arange(end_index, end_index + N))

            if mrna_mode:
                rows = slice(end_index, end_index + N)
                u_cnt = common_uniforms(sim_seed, m_state[rows, ns:].shape, 13, cnt)
                if mrna_pdmp:
                    m_counts[rows, ns:] = common_poisson(m_state[rows, ns:], u_cnt)
                else:
                    # ODE interval: mRNA at its mean given the proteins, counts from the NB of the modes
                    mean_kon = k1_cells[:, ns:] * kon_vector[rows, ns:]
                    m_state[rows, ns:] = mean_kon / c_cells[:, ns:]
                    m_counts[rows, ns:] = common_nb(np.maximum(mean_kon, 1e-8),
                                                    c_cells[:, ns:] / (c_cells[:, ns:] + 1.0), u_cnt)
                m_counts[rows, :ns] = stim_cells / self.scale_proteins * self.scale_mrnas

            if verb:
                print(f'timepoints {cnt} done', delta_t, time)

        self.simulation_stochastic = simulation_stochastic_orig
        chrom_values_rows = None
        if chrom0 is not None:  # level of each allele (rows, A, R): fragments are drawn per allele
            chrom_values_rows = chrom0.c_levels[np.arange(chrom0.R)[None, None, :], chrom_lvl]
        return prot_modified, m_counts, kon_vector, chrom_values_rows, times_simulation


    def simulate_network(self, times, verb=True, stimulus_schedule=None, schedule_times=None):
        """
        Simulate the protein trajectories using the final inferred network.

        schedule_times : times of the rows of stimulus_schedule (step function, a value holding from its
            time on); None = the inference times (rows of the inference schedule).
        """
        seed_everything(self._simulation_seed())

        times.sort()
        times_train = np.sort(np.unique(self.times_data))
        if stimulus_schedule is not None or self._stim_schedule is None:
            # Pass times_ref=times_train so the schedule is step-function interpolated
            # when simulation times differ from training times (e.g. times_simulation.txt).
            self._stim_schedule = self._build_stimulus_schedule(
                np.sort(np.unique(times)), stimulus_schedule,
                times_ref=times_train if schedule_times is None else schedule_times)
        N = np.sum(self.times_data == times_train[0])
        ks, _, _ = self._mixture_terms()

        samples_data_sim = (self.samples_data[:N]
                            if (self.samples_data is not None
                                and ((self.basal is not None and self.basal.ndim == 2) or self.a.ndim == 3))
                            else None)

        y_prot, y_mrna, kon_vector, y_chrom, times_simul = self.simulate_trajectories(
            times, times_train, ks, N=N, verb=verb, samples_data=samples_data_sim)
        self.mrna_simul = y_mrna    # explicit mRNA counts (simulation_mrnas_direct), else None
        self.chrom_simul = y_chrom  # chromatin accessibility per allele (N * T, A, R) with chromatin, else None

        self.prot = y_prot
        self.kon_theta = kon_vector
        self.times_simul = times_simul



    def _posteriors_and_masses(self, x, vect_t, ks, c, depth=None, transit=0, wkw=None):
        """
        Posteriors (N, L) and masses per time {t: (L,)} of cells under the fixed levels (ks, c) of the continuous model:
        the MAP weights per time of the grid (transit: transition levels per interval of the training, only the masses of
        the modes and transitions re-estimated); a single mode holds every cell. vect_t: labels of the weights (times,
        or (time, cell type) groups with the shrinkage keywords wkw).
        """
        set_depth_model(self.depth_model)
        if len(ks) >= 2:
            return grid_weights_fixed(x, vect_t, ks, c, s=depth, transit=int(transit or 0), **(wkw or {}))
        return np.ones((len(x), 1)), {t: np.ones(1) for t in np.sort(np.unique(vect_t))}

    def fit_mixture_test(self, data_rna, ks, c, verb=False, depth=None, transit=None, types=None):
        """Classify test cells into mixture modes using fixed kinetic parameters (ks, c and the transition levels
        transit (G_tot,) of the training).

        Sets self.modes, self.basins, self.proba_init, and self.pi_init (mode masses per time, computed on the test
        cells as on the training ones, never the training masses). With mixture_weights_by_cell_type and the cell types
        types (N,) of the test cells, the masses are estimated per (time, cell type) for the posteriors, pulled towards
        those of the type as in the training, pi_init per time (mean over the cells).
        """
        ns = self.n_stimuli
        N_cells, G_tot = data_rna.shape
        vect_t = data_rna[:, 0]
        vect_w = self._type_groups(vect_t, types) if self.mixture_weights_by_cell_type else None
        wkw = self._type_weight_kw(vect_w, types)

        frequency_modes_smooth = np.ones_like(data_rna, dtype=float)
        M = self.a.shape[-2] - 1  # number of mixture modes
        frequency_basins = np.zeros((N_cells, G_tot), dtype=np.int8)
        frequency_proba_init = np.zeros((N_cells, G_tot, M), dtype=float)
        pi_init_test = []

        for g in range(ns, G_tot):
            ng = np.argmax(ks[1:, g]) + 2

            # Posteriors and mode masses as in the training mixture, from the test cells only
            tr_g = 0 if transit is None else int(transit[g])
            c_g = c[g] if self.c_levels is None or np.ndim(self.a) != 2 else self.c_levels[:ng, g]  # per mode
            proba, pi_g = self._posteriors_and_masses(data_rna[:, g], vect_t if vect_w is None else vect_w, ks[:ng, g],
                                                      c_g, depth=depth, transit=tr_g, wkw=wkw)
            if vect_w is not None:  # masses per (time, cell type) -> per time
                pi_g = self._time_masses(pi_g, vect_w, vect_t)
            # Initial basins: EMD under the test masses (or a draw), as for the training set
            basins_g = self._basins_from_posteriors(proba, vect_t, pi_g, groups=self._level_groups(ng, tr_g))
            frequency_basins[:, g] = basins_g
            frequency_proba_init[:, g, :ng] = proba
            frequency_proba_init[:, g, ng:] = 0
            frequency_modes_smooth[:, g] = ks[:ng, g][basins_g]
            if verb:
                print('[infer_test]', f'Gene {g} calibrated...', ks[:ng, g], c[g])

            pi_init_test.append(pi_g)

        scale_max = np.max(self.a[:-1, :], axis=0)
        frequency_modes_smooth /= np.maximum(scale_max, EPS)  # all-zero modes would give 0/0
        self.modes = frequency_modes_smooth
        self.basins = frequency_basins
        self.proba_init = frequency_proba_init
        self.pi_init = pi_init_test



    def _fit_mixture_test_per_sample(self, data_rna, vect_samples_id, samples_id, depth=None, types=None):
        """fit_mixture_test with per-sample mixtures (a 3-D): each sample's cells with its own parameters (types: cell
        types of the cells, mixture_weights_by_cell_type)."""
        a3, tr3 = self.a, self.transit_nodes
        N, G_tot = data_rna.shape
        M = a3.shape[1] - 1
        modes, basins, proba_init = np.zeros((N, G_tot)), np.zeros((N, G_tot), dtype=np.int8), np.zeros((N, G_tot, M))
        vect_t = data_rna[:, 0]
        times = np.sort(np.unique(vect_t))
        pi_s = None  # mode masses per gene and time, one row per sample (single mode where it has no active cell)
        for s_idx, sid in enumerate(samples_id):
            m = vect_samples_id == sid
            self.a = a3[min(s_idx, len(a3) - 1)]
            self.fit_mixture_test(data_rna[m], self.a[:-1], self.a[-1], depth=None if depth is None else depth[m],
                                  transit=None if tr3 is None else tr3[min(s_idx, len(tr3) - 1)],
                                  types=None if types is None else np.asarray(types)[m])
            modes[m], basins[m], proba_init[m] = self.modes, self.basins, self.proba_init
            act = None if self.gene_mask is None else self.active_genes(s_idx)
            if act is not None:  # genes outside the sample's condition: single mode
                modes[np.ix_(m, ~act)], basins[np.ix_(m, ~act)] = 1.0, 0
                proba_init[np.ix_(m, ~act)] = np.eye(M)[0]
            if pi_s is None:
                pi_s = [{t: np.tile(np.eye(M)[0], (len(samples_id), 1)) for t in times} for _ in self.pi_init]
            for g, pi_g in enumerate(self.pi_init):
                if act is not None and not act[self.n_stimuli + g]:
                    continue  # gene outside the sample's condition
                for t in times:
                    p = np.asarray(pi_g.get(t, []), dtype=float)[:M]
                    if p.sum() > 0:
                        pi_s[g][t][s_idx] = np.pad(p, (0, M - len(p))) / p.sum()
        self.a = a3
        self.modes, self.basins, self.proba_init = modes, basins, proba_init
        self.pi_init = pi_s

    def _assign_calibrated_basins(self, train, vect_t, times, ks, ks_cells, cell_s, sample_names, G_tot, weight_prob,
                                  act_cells=None):
        """
        Basins of the test cells, as the last basin update of the training with the network term replaced: one EMD
        per gene and sample (per time with temporal_basins), modes imposed, cost -(log p + (1 - weight_prob) log q)
        with p the mixture probabilities (/ max) and q (/ max) the mode predicted by a multinomial logistic regression
        of the final training basins on the training mixture probabilities of the same sample (per time with
        temporal_basins), i.e. how the network settled undecided cells in the training. Target masses as in the
        training (force_basins), from the test cells of the sample. train: proba_init (cells, G_tot, modes),
        basins_final (cells, G_tot), cell_times, cell_samples (dataset_id or None). cell_s: sample index of each test
        cell in sample_names (per-sample mixtures, ks_cells not None).
        The EMD basins force the trajectories, as in the training; with one_hot_probas = False, the entropic coupling
        of the same costs gives the calibrated posteriors (posteriors_soft) and their expected modes (modes_soft).
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        ns, n_cells = self.n_stimuli, len(vect_t)
        t_tr = np.asarray(train['cell_times'])

        def posterior(p):
            return p / np.maximum(np.sum(p, axis=1, keepdims=True), EPS)

        def fit_lr(X, y):
            # None when the training assignment cannot be learned (too few cells or a single basin)
            if len(y) < 30 or len(np.unique(y)) < 2 or np.bincount(y).max() > len(y) - 3:
                return None
            # Standardised log-posteriors: the multinomial fit converges with many modes (levels of the continuous model)
            return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(
                np.log(np.clip(X, 1e-4, 1)), y)

        def predicted(lr, Xnew):
            # Modes predicted by the regression (/ max, floor 1e-3 as the network term); 1: no constraint
            if lr is None:
                return np.ones_like(Xnew)
            P = np.zeros_like(Xnew)
            P[:, lr.classes_] = lr.predict_proba(np.log(np.clip(Xnew, 1e-4, 1)))
            P = np.maximum(P / np.max(P, axis=1, keepdims=True), 1e-3)
            return P / np.max(P, axis=1, keepdims=True)

        # Levels of each test cell's sample, and the training cells of each test sample (all of them without samples)
        per_sample = ks_cells is not None
        lev_cells = self._n_levels(ks)[cell_s] if per_sample else np.broadcast_to(self._n_levels(ks), (n_cells, G_tot))
        groups_s = [cell_s == s for s in range(len(sample_names))] if per_sample else [np.ones(n_cells, bool)]
        s_tr = train.get('cell_samples')
        rows_tr = [np.ones(len(t_tr), bool) if not per_sample or s_tr is None or str(sid) not in set(s_tr)
                   else np.asarray(s_tr) == str(sid) for sid in (sample_names if per_sample else [None])]

        def run_gene(g):
            l_max = int(lev_cells[:, g].max())
            obj = (ks_cells[:, g, :l_max] if ks_cells is not None
                   else np.repeat(ks[g, :l_max][None, :], n_cells, axis=0))
            tmp_basins = np.zeros(n_cells, dtype=np.int8)
            tmp_modes = np.zeros(n_cells)
            tmp_post = np.zeros((n_cells, l_max))
            # Cells whose condition selected g (select_genes_per_condition); the others keep their single mode
            act = np.ones(n_cells, bool) if act_cells is None else act_cells[:, g]
            tmp_modes[~act] = obj[~act, 0]
            tmp_post[~act, 0] = 1.0
            for s, in_s in enumerate(groups_s):
                in_s = in_s & act
                if not in_s.any():
                    continue
                l_s = int(lev_cells[in_s, g][0])  # levels of the sample
                grp = self._transit_level_groups(g, s, l_s)  # transitions: masses of the modes and transitions only
                tr = rows_tr[s]
                Xtr = posterior(train['proba_init'][tr, g, :l_s])
                ytr = np.minimum(np.asarray(train['basins_final'][tr, g], dtype=int), l_s - 1)
                t_tr_s = t_tr[tr]
                t_tr_su = np.unique(t_tr_s)
                lr_all = fit_lr(Xtr, ytr)
                for t_i in (times if self.temporal_basins else [None]):
                    idx = np.flatnonzero(in_s & (np.ones(n_cells, bool) if t_i is None else vect_t == t_i))
                    if not len(idx):
                        continue
                    proba = self.proba_init[idx, g, :l_s].copy()
                    post = posterior(proba)
                    if grp is not None:  # likelihood of the levels, as in the training E-step
                        proba /= self._level_masses_cells(g, s, vect_t[idx], l_s)
                    proba /= np.max(proba, axis=1, keepdims=True)
                    lr = lr_all
                    if t_i is not None:
                        nu = self._target_masses(post, self._pi_at(g, t_i, s))
                        # Regression at the nearest training time, unless it misses basins of the pooled one
                        m = t_tr_s == t_tr_su[np.argmin(np.abs(t_tr_su - t_i))]
                        lr_t = fit_lr(Xtr[m], ytr[m])
                        if lr_t is not None and (lr_all is None or len(lr_t.classes_) == len(lr_all.classes_)):
                            lr = lr_t
                    else:
                        nu = self._target_masses(post, np.sum([self._pi_at(g, t, s)[:l_s] * np.sum((vect_t == t) & in_s)
                                                               / in_s.sum() for t in times], axis=0))
                    dist = np.clip(-(np.log(proba) + (1 - weight_prob) * np.log(predicted(lr, post))), 0, 100)
                    mu = np.ones(len(idx)) / len(idx)
                    k, probs = self._assign_from_costs(mu, nu, dist, groups=grp)
                    tmp_basins[idx] = k
                    tmp_modes[idx] = obj[idx, k]
                    tmp_post[idx, :l_s] = np.eye(l_s)[k] if probs is None else probs
            return tmp_basins, tmp_modes, tmp_post, (tmp_post * obj).sum(axis=1)

        results = Parallel(n_jobs=-1)(delayed(seeded_call)(task_seed(self.seed, 9, g), run_gene, g)
                                      for g in range(ns, G_tot))
        soft = not self.one_hot_probas
        self.modes_soft = self.modes.copy() if soft else None
        self.posteriors_soft = np.zeros(self.proba_init.shape) if soft else None
        for g, (tmp_basins, tmp_modes, tmp_post, tmp_soft) in zip(range(ns, G_tot), results):
            self.basins[:, g] = tmp_basins
            self.modes[:, g] = tmp_modes
            if soft:
                self.modes_soft[:, g] = tmp_soft
                self.posteriors_soft[:, g, :tmp_post.shape[1]] = tmp_post

    def _set_test_joint_states(self, joint, data_rna, depth, vect_t, verb=False):
        """
        Multiome, test cells (infer_test, argument joint): joint posteriors of each gene with regions under the joint
        mixture of the training (multiome.mixture.test_joint_posteriors, masses of the test cells per time), joint
        basins by EMD under these masses (_joint_basins), the posteriors of the RNA grid seen alone (proba_init) and
        the gates of the cells (set_joint_states); regions with the level posteriors, fragments and captures of the
        test cells (chrom_regions), the chromatin network of infer_network_structure and its scales of the last
        iteration (_chrom_ratio_ema).
        """
        from ..multiome.mixture import test_joint_posteriors, region_posteriors, combine_shared
        from ..multiome.modules import members_of
        N, G_tot = data_rna.shape
        reg, a = joint['regions'], (self.a if self.a.ndim == 2 else self.a[0])
        Ym, q, states = np.asarray(joint['Ym']), np.asarray(joint['q'], dtype=float), {}
        mem = members_of(reg)
        ll_mod = mem.loglik(Ym, q, reg['levels'])  # member fragments of the test cells at each level of each module
        self._joint_test_view = {}
        for g, J in joint['states'].items():
            post, wu, wc = test_joint_posteriors(J, ll_mod, data_rna[:, g], depth, vect_t, float(a[-1, g]),
                                                 self.depth_model)
            Jt = dict(J, post=post.astype(np.float32), wu=wu, wc=wc)
            view, Jt['basin_c'], Jt['basin_u'] = self._joint_basins(Jt, vect_t)
            states[g] = Jt
            # Posteriors of the levels of the RNA grid seen alone: the joint ones summed by level
            L_v = self.proba_init.shape[2]
            onehot = np.eye(L_v)[np.minimum(np.asarray(J['view'], dtype=int).ravel(), L_v - 1)]
            self.proba_init[:, g, :] = post.reshape(N, -1) @ onehot
            self._joint_test_view[g] = np.asarray(view, dtype=int)
        # Shared regions: one posterior from all their genes, joint basins of the genes consistent on them
        post_c, shared = combine_shared(states, region_posteriors(states, N, reg['levels']), Ym, q, mem, vect_t)
        for g in self._shared_basins(states, post_c, shared, vect_t, verb=False):
            self._joint_test_view[g] = np.asarray(states[g]['view'])[states[g]['basin_u'], states[g]['basin_c']]
        self.set_joint_states(states, N, G_tot)
        self.chrom_regions = dict(reg, post_c=post_c, capture=q, Ym=Ym)
        self._readout_cache = self._fragment_lik_cache = None
        self.chrom_net = joint.get('net')
        self._chrom_ratio_ema = dict(joint.get('ratio') or {})
        if verb:
            share = {g: np.round(np.bincount(J['basin_c'], minlength=len(J['gate'])) / N, 2) for g, J in states.items()}
            print(f"[infer_test] Joint states (u, c) of the {N} test cells, share of the chromatin states per gene: "
                  + '; '.join(f'{g}: {v.tolist()}' for g, v in share.items())
                  + (f"; chromatin network of {int(np.sum(self.chrom_net['fitted']))} regions"
                     if self.chrom_net is not None else '; no chromatin network'))

    def _joint_test_basins(self, ks, ks_cells):
        """Genes with regions (multiome test cells): basins and modes at the RNA level of their joint basins (the
        calibrated EMD of the RNA alone replaced), soft posteriors and expected modes from their joint posteriors."""
        for g, view in self._joint_test_view.items():
            obj = ks_cells[:, g, :] if ks_cells is not None else np.broadcast_to(ks[g][None, :], (len(view), ks.shape[1]))
            self.basins[:, g] = view
            self.modes[:, g] = obj[np.arange(len(view)), view]
            if getattr(self, 'posteriors_soft', None) is not None:
                pv = self.proba_init[:, g, :obj.shape[1]]
                pv = pv / np.maximum(pv.sum(axis=1, keepdims=True), EPS)
                self.posteriors_soft[:, g, :] = 0.0
                self.posteriors_soft[:, g, :obj.shape[1]] = pv
                self.modes_soft[:, g] = (pv * obj).sum(axis=1)

    def infer_test(self, data, vect_samples_id=None, verb=True, stimulus_schedule=None,
                   basal_ref=None, transition_rates=None, transition_effects=None, time_key='time', context=None,
                   train=None, joint=None):
        """
        Test-set inference with the network fixed, in a single pass. train: dict of the training arrays (see
        _alpha_pool and _assign_calibrated_basins). The basins come from one EMD of the mixture probabilities,
        calibrated on how the training assigned them (network included); the trajectories are computed once with
        the final regularization of the training (context), the alphas being copied from the nearest training
        states.

        basal_ref : (n_samples, G_tot) array or None
            Per-sample KO/OV prior (±100 entries) used to build kov_cell_mask.
        transition_rates : dict or DataFrame or None
            Cell-type transition rates (inputs.load_transition_rates): constraint of the OT splits between types.
        transition_effects : dict or None
            Effects of the inference stimuli on the transition rates (inputs.load_transition_effects).
        joint : dict or None
            Multiome (_set_test_joint_states): joint states of the training {g: joint_state} ('states'), regions of the
            mixture ('regions'), fragments 'Y' (N, R) and captures 'q' (N,) of the test cells, chromatin network of
            infer_network_structure ('net') and its scales of the last iteration ('ratio'). The joint states (u, c) of
            the test cells then come from their joint posteriors (EMD under the masses of the test cells), and the
            single pass has the chromatin terms at their final weight.
        """
        if train is None:
            raise ValueError("infer_test needs the training arrays (rerun infer_network_structure to save basins_final)")
        self._floor_mrna_degradation(verb=verb)
        seed_everything(self.seed)
        data_rna = self._parse_input(data, time_key)
        if stimulus_schedule is not None or self._stim_schedule is None:
            self._stim_schedule = self._build_stimulus_schedule(
                np.sort(np.unique(data_rna[:, 0])), stimulus_schedule)
        N_cells, G_tot = data_rna.shape
        ns = self.n_stimuli
        vect_t = data_rna[:, 0]
        try:
            import anndata
            if isinstance(data, anndata.AnnData) and vect_samples_id is None and 'dataset_id' in data.obs:
                vect_samples_id = data.obs['dataset_id'].values
        except ImportError:
            pass
        if vect_samples_id is None:
            vect_samples_id = np.zeros_like(vect_t)

        self._load_ot_constraints(data, transition_rates, transition_effects)
        self._set_interval_rates(vect_t, vect_samples_id)  # source rates of the intervals, stimulus included

        times = np.sort(np.unique(vect_t))
        samples_id = np.sort(np.unique(vect_samples_id))
        # Real cells: the test cells (time and sample of the chromatin readout of the joint states)
        self._real_t, self._real_sample_idx = vect_t, np.searchsorted(samples_id, vect_samples_id)
        self._real_depth = self._depth_factors(data)  # depth of the test cells: Poisson sampling in the bridges
        self.gene_mask = None
        if hasattr(data, 'uns'):  # genes of each test sample's condition (select_genes_per_condition)
            self.set_gene_mask(data, [str(s) for s in samples_id], verb=verb)

        if self.a.ndim == 3:
            self._fit_mixture_test_per_sample(data_rna, vect_samples_id, samples_id, depth=self._depth_factors(data),
                                              types=self._cell_type_labels(data))
        else:
            self.fit_mixture_test(data_rna, self.a[:-1], self.a[-1], depth=self._depth_factors(data),
                                  transit=self.transit_nodes, types=self._cell_type_labels(data))
        if joint is not None:  # multiome: joint states (u, c) of the test cells, on the raw counts and depths
            self._set_test_joint_states(joint, data_rna, self._depth_factors(data), vect_t, verb=verb)
        # Trajectories on counts at the reference depth (the basins above used the raw counts and s)
        if self._depth_factors(data) is not None:
            data_rna = self._parse_input(data, time_key, scale_depth=True)

        print('[infer_test] Mean proba = ', np.mean(np.max(self.proba_init[:, ns:, :], axis=-1)))

        ks, s1, _ = self._mixture_terms()
        # Mode amplitudes and levels of each test cell's sample (per-sample mixtures)
        cell_s = np.searchsorted(samples_id, vect_samples_id)
        ks_cells = ks[cell_s] if ks.ndim == 3 else None
        lev_cells = self._n_levels(ks)[cell_s] if ks.ndim == 3 else np.broadcast_to(self._n_levels(ks), (N_cells, G_tot))

        # --- Build per-cell KO/OV mask and apply initial mode forcing ---
        kov_cell_mask = None
        if basal_ref is not None:
            br = np.asarray(basal_ref, dtype=float)
            if br.ndim == 2 and np.any(np.abs(br) > 50):
                cm = np.zeros((len(vect_t), G_tot), dtype=np.int8)
                for s_idx, s in enumerate(samples_id):
                    cell_idx = np.where(vect_samples_id == s)[0]
                    ko_genes = np.where(br[s_idx] < -50)[0]
                    ov_genes = np.where(br[s_idx] >  50)[0]
                    if len(cell_idx) and len(ko_genes):
                        cm[np.ix_(cell_idx, ko_genes)] = -1
                    if len(cell_idx) and len(ov_genes):
                        cm[np.ix_(cell_idx, ov_genes)] =  1
                if np.any(cm != 0):
                    kov_cell_mask = cm

        if context is None:
            context = {'n_iter_reg': self.min_n_loops, 'weight_init': 0.0,
                       'weight_prob': self._weight_prob(self.min_n_loops), 'reg_factor': 1.0}
        self._assign_calibrated_basins(train, vect_t, times, ks, ks_cells, cell_s, samples_id, G_tot,
                                       context['weight_prob'], act_cells=self.cell_gene_mask(cell_s))
        if joint is not None:  # genes with regions: the RNA level of their joint basins
            self._joint_test_basins(ks, ks_cells)
        if kov_cell_mask is not None:  # KO cells at the lowest mode, OV cells at the highest one
            self._force_kov_modes(kov_cell_mask, ks, ks_cells, lev_cells)

        nb_cells = np.zeros((len(samples_id), len(times)), dtype=int)
        for s, sid in enumerate(samples_id):
            for t, time in enumerate(times):
                nb_cells[s, t] = np.sum((vect_t[vect_samples_id == sid] == time))

        if verb:
            print("[infer_test] Cell counts per sample/timepoint and genes:\n", nb_cells, G_tot)

        # Timepoints of each sample (samples may miss some of the timepoints)
        first_t = [int(np.argmax(nb_cells[s] > 0)) for s in range(len(samples_id))]

        # --- Define number of cells used for inference ---
        N_samples = []
        for s in range(len(samples_id)):
            n = int(np.max(nb_cells[s]))
            q, r = divmod(n, self.batch_size_traj)
            if q == 0: N_samples.append(n)
            else: N_samples.append(min(self.batch_size_traj + 1+int(r/q), n))

        N_full = [int(np.max(nb_cells[s])) for s in range(len(samples_id))]

        if verb:
            print("[infer_test] Number of simulated cells per sample:", N_samples)
            print("[infer_test] Number of total cells per sample:", N_full)

        # --- Choose initial cells per sample ---
        init_cells_full = [
            minimal_repetition_choice(nb_cells[s, first_t[s]], N_full[s],
                                      labels=self._t0_cell_types(vect_t, vect_samples_id, sample, times[first_t[s]]))
            for s, sample in enumerate(samples_id)
        ]

        # --- Infer trajectories on full simulations given theta ---
        self.loop_trajectories(
            data_rna=data_rna,
            vect_t=vect_t,
            vect_samples_id=vect_samples_id,
            times=times,
            samples_id=samples_id,
            ks=ks,
            s1=s1,
            init_cells_full=init_cells_full,
            N_full=N_full,
            N_samples=N_samples,
            G_tot=G_tot,
            min_n_loops=self.min_n_loops,
            count_max=self.count_max,
            intensity_prior=0,
            basal_init=None,
            inter_init=None,
            verb=verb,
            compute_theta=False,
            initialize_alpha=True,
            kov_cell_mask=kov_cell_mask,
            context=context,
            alpha_pool=self._alpha_pool(train, samples_id, train['sample_ids']),
        )


    def fit(self, data_rna, verb=True):

        self.fit_mixture(data_rna)
        self.fit_network(data_rna, verb=verb)
        # self.refine_network_degradations()

    def fit_multi(self, data_rna, atac, gene_names, verb=True):
        """
        fit with the chromatin (multiome, CardamomOT/multiome): joint RNA + ATAC mixture, then the network fit with
        the chromatin network (self.chrom_net, its regions self.chrom_regions), as infer_mixture and
        infer_network_structure with multiome = True. data_rna as in fit; atac: AnnData of the fragments of the same
        cells (rows of data_rna), var the peaks, obs['atac_capture'] the capture of each cell, uns['peak_gene_links']
        the table (peak, gene, w); gene_names: the genes of the columns of data_rna after the time.
        """
        from ..multiome import atac_data, chromatin_regions
        self.multiome = True
        from ..multiome.mixture import with_fragments
        self.atac = atac_data(atac, gene_names, self.n_stimuli, copies=self.atac_copies,
                              eps_prior=self.atac_eps_prior, groups=np.asarray(data_rna)[:, 0], verb=verb)
        self.fit_mixture(data_rna)  # sets the joint states of the genes with modules
        # Modules of the chromatin network fit (infer_network_structure loads them from chromatin_mixture.npz)
        if self.joint_states:
            self.chrom_regions = with_fragments(chromatin_regions(self, gene_names), self.atac)
        self.fit_network(data_rna, verb=verb)