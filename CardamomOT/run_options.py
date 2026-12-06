"""
Command-line options of the pipeline steps.

A step takes only the project path (-i) and, among the hard-to-calibrate parameters (in this
order: --stimulus, --prior, --force-basins, --temporal-basins), those it uses
(STEP_OPTIONS). Everything else (split, gene selection, literature prior, test, perturbations,
proliferation, species...) is a NetworkModel parameter (CardamomOT/model/base.py), fixed per project
in the model_parameters sheet of Data/CardamomOT_inputs.xlsx.

Precedence: default of base.py < workbook < command-line option; an absent or negative option
keeps the workbook value (or the default).
"""
import getopt
import os
import sys
from dataclasses import dataclass, field

# Option -> NetworkModel attribute, in the order of the pipeline calls
HARD_OPTIONS = {
    'stimulus': 'stimulus',
    'prior': 'prior_network_pen',
    'force-basins': 'force_basins',
    'temporal-basins': 'temporal_basins',
}

# Hard-to-calibrate options used by each step (the others are not accepted)
STEP_OPTIONS = {
    'estimate_cell_depth': (),
    'estimate_atac_capture': (),
    'get_proliferation_rates': (),
    'split_dataset': (),
    'select_genes': ('prior',),
    'select_regions': (),
    'run_classical_OT': (),
    'build_reference_network': (),
    'get_degradation_rates': (),
    'infer_mixture': ('force-basins', 'temporal-basins'),  # basins of the mixture: masses, per time
    'check_mixture_to_data': (),
    'infer_network_structure': ('stimulus', 'prior', 'force-basins', 'temporal-basins'),
    'infer_network_simul': ('stimulus', 'prior'),
    'simulate_network': (),
    'check_sim_to_data': ('stimulus', 'prior'),
    'infer_test': ('stimulus', 'prior', 'force-basins', 'temporal-basins'),
    'check_test_to_train': ('stimulus', 'prior'),
    'simulate_network_KOV': (),
    'check_KOV_to_sim': ('stimulus', 'prior'),
    'report_results': ('stimulus', 'prior'),
}

# Former options, now parameters of the model_parameters sheet (error message only)
REMOVED_OPTIONS = {
    '-s': 'split', '--split': 'split', '-r': 'train_rate', '--rate': 'train_rate', '-c': 'select_genes',
    '--change': 'select_genes', '--ref': 'build_prior_network', '--simulate-proliferation': 'simulate_with_proliferation',
    '--species': 'species', '--allow': 'allow_depth_correction', '--method': 'depth_method',
    '-d': 'literature_depth', '--depth': 'literature_depth', '--resources': 'literature_resources',
    '--overwrite': 'overwrite_degradation_rates', '--no-senescence-gating': 'senescence_gating',
    '--integrate-samples': 'integrate_samples', '--no-integrate-samples': 'integrate_samples',
    '--ref-sample': 'ref_sample_integration',
    '--norm': 'report_normalize',
    '--no-log': 'report_log1p', '--n-umap': 'report_n_umap',
}

# Former options without a parameter any more (error message only)
DELETED_OPTIONS = {'--mean-forcing': 'the hard EM of the NB mixture was removed (the grids fit the modes from the '
                                     'initialization)'}


@dataclass
class StepOptions:
    p: str                                        # project path, with a trailing separator
    values: dict = field(default_factory=dict)    # NetworkModel attribute -> value given on the command line
    output: str = None                            # -o (report_results only)
    step: str = None                              # step being run (parse_step_options)


def grn_prior_by_selection(cfg):
    """True when select_genes builds the literature prior of the GRN itself (select_genes, literature_selection and a
    hard prior, prior_network_pen = 0); otherwise build_reference_network builds it (with build_prior_network)."""
    return bool(cfg.select_genes and cfg.literature_selection and cfg.prior_network_pen == 0)


def parse_step_options(argv, step, doc=None, output=False):
    """-i <project> and the hard options of `step` (STEP_OPTIONS); exits with a message otherwise."""
    hard = STEP_OPTIONS[step]
    longs = ['input='] + [h + '=' for h in hard] + (['output='] if output else [])
    tag = f'[{step}]'
    try:
        opts, rest = getopt.getopt(argv, 'hi:' + ('o:' if output else ''), longs)
    except getopt.GetoptError as e:
        bad = next((a.split('=')[0] for a in argv if a.split('=')[0] in REMOVED_OPTIONS), None)
        gone = next((a.split('=')[0] for a in argv if a.split('=')[0] in DELETED_OPTIONS), None)
        if gone:
            print(f"{tag} Error: option {gone} was removed: {DELETED_OPTIONS[gone]}")
        elif bad:
            print(f"{tag} Error: option {bad} was removed: set the parameter '{REMOVED_OPTIONS[bad]}' in the "
                  f"model_parameters sheet of Data/CardamomOT_inputs.xlsx (or its default in CardamomOT/model/base.py)")
        else:
            print(f"{tag} Error: {e}. Usage: python {step}.py -i <project>"
                  + ''.join(f' [--{h} <value>]' for h in hard) + (' [-o <out.pdf>]' if output else ''))
        sys.exit(2)
    if rest:
        print(f"{tag} Error: unexpected arguments {rest} (positional arguments are not accepted)")
        sys.exit(2)
    inputfile, values, out = '', {}, None
    for opt, arg in opts:
        if opt == '-h':
            print(doc or __doc__)
            sys.exit(0)
        elif opt in ('-i', '--input'):
            inputfile = arg
        elif opt in ('-o', '--output'):
            out = arg
        else:
            v = float(arg)
            if v >= 0:  # negative = default of the model
                values[HARD_OPTIONS[opt[2:]]] = v
    if not inputfile:
        print(f"{tag} Error: missing required argument -i <project>")
        sys.exit(1)
    return StepOptions(p=os.path.join(inputfile, ''), values=values, output=out, step=step)


def configure(model, opts, verb=True, load_spec=True):
    """Workbook values, then the command-line options (which dominate), on a NetworkModel; returns it. load_spec: the
    families of the GRN sigma of the run (False: parameters only, see settings)."""
    model.apply_project_parameters(opts.p, verb=verb)
    # Families of the GRN sigma of the run (inference/sigma.py), for the steps after infer_network_structure (which
    # learns them); unknown step: loaded
    steps = list(STEP_OPTIONS)
    after = opts.step not in steps or steps.index(opts.step) > steps.index('infer_network_structure')
    if load_spec and after and getattr(model, 'model_learning_grn', False):
        from .inference.sigma import load_sigma_spec_grn
        model.sigma_spec_grn = load_sigma_spec_grn(os.path.join(opts.p, 'cardamomOT'))
    # Per-sample schedules of the inference stimuli (stimulus_inference_schedule, sample_id rows)
    from .schedules import load_overrides
    model._stim_overrides = load_overrides(opts.p, 'inference', model.n_stimuli)
    for attr, v in opts.values.items():
        cur = getattr(model, attr)
        setattr(model, attr, type(cur)(v) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else v)
        model._project_overrides = getattr(model, '_project_overrides', set()) | {attr}
    if opts.values and verb:
        print(f"[CardamomOT] Command-line options (override the workbook): {opts.values}")
    # Steps after infer_mixture: depth settings of the fitted mixture (its parameters depend on them)
    steps = list(STEP_OPTIONS)
    if opts.step in steps and steps.index(opts.step) > steps.index('infer_mixture'):
        from .inputs import apply_fitted_depth
        apply_fitted_depth(model, opts.p, verb=verb)
    if hasattr(model, '_enforce_soft_basins'):  # model learning relies on soft posteriors
        model._enforce_soft_basins(verb=verb)
    return model


def configure_simulation(model, opts, adata):
    """
    Per-sample schedules of a simulation (stimulus_simulation_schedule, else inference overrides) on the
    samples of `adata` (absent samples ignored with a warning). Returns the perturbation-stimulus overrides
    {sample index: (times or None, values)}.
    """
    from .schedules import keep_present, sample_names, simulation_overrides
    names = sample_names(adata)
    inf, pert = simulation_overrides(opts.p, model.n_stimuli)
    model._stim_overrides = inf
    model.set_sample_names(names)
    pert = keep_present(pert, names, 'perturbation stimulus schedule')
    return {names.index(s): v for s, v in pert.items()}


def settings(opts):
    """NetworkModel(1) configured as the run (to read the pipeline parameters before the model of a step)."""
    from .model.base import NetworkModel
    return configure(NetworkModel(1), opts, verb=False, load_spec=False)


def step_arguments(step, p, values):
    """Command line of `step` for the pipeline runners: -i and the hard options it uses (given ones only)."""
    args = ['-i', p]
    for h in STEP_OPTIONS[step]:
        v = values.get(h)
        if v is not None and str(v) != '' and float(v) >= 0:
            args += [f'--{h}', str(v)]
    return args
