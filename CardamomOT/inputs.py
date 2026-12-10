"""
Optional run inputs of a project: one Excel workbook, Data/CardamomOT_inputs.xlsx, filled by the user
(template: CardamomOT_inputs.xlsx at the root of the repository, with the defaults of base.py; without
workbook, every default applies). Each sheet holds one kind of information (gene lists, stimulus schedules and targets,
perturbations, timepoints, proliferation and transition rates...); empty cells mean "not given".
The first call of input_dir(project) in a process exports the workbook to cardamomOT/inputs/ as the
files the pipeline reads (never written by hand). Large numeric arrays (reference_network.csv,
basal_init / basal_ref, inter_init / inter_ref, inter_simul_ref) stay files in Data/.
"""
import os
import re
import shutil

import numpy as np
import pandas as pd

WORKBOOK = 'CardamomOT_inputs.xlsx'
CACHE = os.path.join('cardamomOT', 'inputs')

# Parameters listed in the model_parameters sheet, grouped by use (empty value = default of base.py;
# other attributes of NetworkModel can be added as rows)
# Left empty in the template: filled, they would fix the tag of report_results instead of the latest run
TEMPLATE_EMPTY = ('stimulus', 'prior_network_pen')
PARAMETER_GROUPS = [
    ('Pipeline: steps and data', [
        'CardamomOT_method', 'estimate_proliferation_rates', 'simulate_with_proliferation', 'select_genes', 'build_prior_network',
        'simulate_perturbations', 'run_test', 'run_classical_OT', 'split', 'train_rate', 'species',
        'senescence_gating', 'overwrite_degradation_rates', 'classical_ot_max_cells']),
    ('Gene selection', [
        'num_max_genes', 'n_query_genes', 'n_entropy_genes', 'network_method', 'select_genes_per_condition',
        'sample_network_combination',
        'k_in_steiner', 'closure_min',
        'min_entropy_change', 'min_nb_separation']),
    ('Literature prior network', [
        'prior_network_pen', 'max_free_params', 'literature_selection', 'literature_depth', 'literature_resources',
        'signed_priors_from_link_signs', 'signed_priors_link_score_quantile']),
    ('Stimulus', ['stimulus']),
    ('Per-cell sequencing depth', [
        'use_depth_factor', 'compute_depth_factor', 'allow_depth_correction', 'depth_method', 'depth_by_cell_type',
        'depth_model']),
    ('NB mixture and samples', [
        'batch_size_mixture', 'min_mixture_components', 'mixture_min_percentage', 'max_grid_levels',
        'mixture_transit_nodes', 'mixture_central_position', 'dispersion_max', 'mixture_dispersion_per_mode',
        'dispersion_bic_margin', 'dispersion_max_share', 'mixture_weights_by_cell_type', 'mixture_type_min_cells', 'mixture_selection_criterion', 'integrate_samples', 'ref_sample_integration']),
    ('Multiome (RNA + ATAC)', [
        'multiome', 'max_chrom_levels', 'max_regions_per_gene', 'max_modules_per_gene', 'estimate_gate_offset', 'max_chrom_states', 'compute_atac_capture',
        'atac_capture_reference_peaks', 'atac_copies', 'atac_eps_max', 'atac_eps_prior', 'atac_eps_prior_count',
        'weight_chromatin_cost', 'chrom_network_mode', 'chrom_fit_period', 'chrom_error_mode', 'chrom_ratio_smoothing',
        'chrom_qut_level', 'chrom_network_ridge', 'chrom_min_level_fraction', 'chrom_speed_clock', 'chrom_kbar_fit', 'chrom_kbar_period',
        'chrom_kbar_prior_weight', 'chrom_stationary_start', 'chrom_rna_readout',
        'chrom_self_regulation']),
    ('Network inference', [
        'force_basins', 'temporal_basins', 'min_n_loops', 'ot_gene_weight_schedule', 'fit_ot_cost', 'ot_cost_scaling', 'ot_cost_clip', 'ot_fit_pairs', 'ot_fraction_final', 'fit_network_cost', 'kappa_estimation', 'transition_constraint_weight', 'max_iter', 'batch_size_traj', 
        'constrain_basal_uniform', 'network_condition_pen', 'mixed_effect_model_conditions',
        'weight_flow_matching',
        'flow_matching_nodes', 'flow_matching_nodes_position', 'flow_matching_in_ot',
        'qut_level', 'network_ridge', 'regulator_information_penalty', 'regulator_information_ref', 'one_hot_probas', 'transit_destination_targets', 'weight_network_distribution', 'match_kon_weight']),
    ('mRNA memory and trajectories', [
        'inference_mrnas_direct', 'min_ratio']),
    ('Refine: kinetic rates by the free-running fit', [
        'refine_theta_with_sde', 'sde_refit_network', 'sde_free_theta', 'sde_adaptive_lasso', 'sde_qut_reps_adaptive', 'sde_qut_cells', 'fit_scale_theta', 'degradation_rates_per_condition', 'use_temporal_degradations',
        'sde_epochs', 'sde_lr', 'sde_lambda_theta', 'sde_lr_rates', 'sde_lr_decay', 'sde_lr_min_frac', 'sde_mode_cost',
        'sde_kon_weight', 'sde_mrna_weight', 'sde_chrom_weight', 'sde_protein_weight', 'sde_max_horizon', 'sde_from_start',
        'sde_horizon_growth', 'sde_windows', 'refine_in_loop']),
    ('Model learning of the regulation function', [
        'model_learning_grn', 'model_learning_chrom', 'model_learning_phi', 'model_learning_herbach_form', 'herbach_threshold', 'herbach_threshold_sd', 'model_learning_threshold_bic', 'model_learning_form_neighbours', 'model_learning_herbach_m', 'model_learning_link', 'model_learning_kappa',
        'model_learning_start', 'model_learning_freeze', 'model_learning_period', 'model_learning_margin',
        'model_learning_score', 'network_relaxed']),
    ('Proliferation and simulation', [
        'growth_reg_source', 'proliferation_mlp', 'sde_learn_proliferation', 'sde_proliferation_anchor', 'prolif_uses_stimulus', 'n_proliferation_markers', 'n_death_markers', 'ProliferationMLP_per_condition',
        'simulation_stochastic',
        'simulation_mrnas_direct',
        'protein_dilution', 'mrna_dilution', 'depth_growth_share']),
    ('Report', ['classifier_method', 'classifier_balance', 'embedding_method_visualization', 'cell_depth_for_representation',
                'capture_depth_for_representation', 'report_normalize', 'report_log1p', 'report_n_umap']),
    ('Reproducibility', ['seed']),
]

# Sheet -> (columns with their description, purpose)
SHEETS = {
    'model_parameters': (
        [('parameter', 'Attribute of NetworkModel (CardamomOT/model/base.py); rows can be added for other attributes'),
         ('value', 'Value for this project (empty = default of base.py); the command-line options of the pipeline '
                   '(--stimulus, --prior, --force-basins, --temporal-basins) override it'),
         ('description', 'What the parameter does (comment of base.py)')],
        'Parameters of the model for this project, grouped by use: empty value = default of CardamomOT/model/base.py; '
        'a filled value overrides it, and the command-line options override the workbook.'),
    'gene_lists': (
        [('genes_queries', 'Genes of interest for the gene selection (select_genes with select_genes = True), one per row'),
         ('proliferation_signatures', 'Proliferation marker genes (get_proliferation_rates), replace the built-in list'),
         ('death_signatures', 'Death marker genes (get_proliferation_rates), replace the built-in list'),
         ('senescence_signatures', 'Senescence / arrest marker genes (get_proliferation_rates), replace the built-in list'),
         ('proliferation_markers', 'Marker genes of the proliferation states (e.g. of cell_type_proliferation): always '
                                   'selected, and read by the proliferation rates (MLP, nearest trajectory states)')],
        'Gene lists, one gene per row in each column. Any other column is a named gene list, usable as the '
        'targets (STIMk) or a RATE target of perturbation_inference and perturbation_simulation '
        '(exported as gene_list_<name>.txt).'),
    'stimulus_inference_schedule': (
        [('sample_id', 'Optional: dataset_id whose schedule these rows replace (empty or "all": default schedule '
                       'of every sample)'),
         ('time', 'Timepoint (optional: without times, rows follow the sorted timepoints of the data)'),
         ('stimulus_1', 'Value of stimulus 1 at this timepoint (default: 0 at the first timepoint, 1 after)')],
        'Schedule of the stimuli of the measured data (inference); one row per timepoint, one column per stimulus '
        '(add stimulus_2, stimulus_3... for several stimuli; without this sheet: one stimulus). Rows with a '
        'sample_id give the schedule of that sample only (e.g. an untreated control at 0).'),
    'stimulus_test_schedule': (
        [('sample_id', 'Optional: dataset_id whose schedule these rows replace (empty or "all": default)'),
         ('time', 'Timepoint (optional: without times, rows follow the sorted timepoints)'),
         ('stimulus_1', 'Value of inference stimulus 1 for the held-out cells (default: the inference schedule)')],
        'Schedule of the inference stimuli for the held-out cells (infer_test): test split and samples removed '
        'from the inference (perturbation_inference, remove_from_inference). Empty: the inference schedule.'),
    'stimulus_simulation_schedule': (
        [('scenario', 'Optional: name of an alternative schedule of the simulations (empty: default schedule); '
                      'perturbation_simulation chooses the scenarios of each condition (column schedules)'),
         ('sample_id', 'Optional: dataset_id whose schedule these rows replace (empty or "all": default; '
                       'default schedule only)'),
         ('time', 'Simulated timepoint; the value holds from this time on and applies to the simulated '
                  'intervals ending after it (optional: without times, rows follow the sorted simulated timepoints)'),
         ('stimulus_1', 'Inference stimulus 1 during the simulations (default: its inference schedule)'),
         ('STIM1', 'Perturbation stimulus STIM1 of perturbation_simulation (default: 0 at the first time, 1 after)'),
         ('comment', 'Free comment (ignored)')],
        'Schedules of the simulations: inference stimuli (stimulus_k, acting on the genes and, through the RATEk '
        'of perturbation_inference, on proliferation and death), then perturbation stimuli (STIMk, as in '
        'perturbation_simulation). Rows with a scenario name give alternative schedules (e.g. alternating '
        'inference and perturbation stimuli), simulated for the conditions that ask for them; a value applies '
        'to the simulated intervals ending at or after its time, so switching times should be simulated times.'),
    'perturbation_inference': (
        [('sample_id', 'dataset_id of a measured sample carrying genetic perturbations (KO / OV), or "all" '
                       '(or empty) for the row describing the inference stimuli (STIMk / RATEk)'),
         ('KO', 'Genes knocked-out in this sample, comma-separated'),
         ('OV', 'Genes over-expressed in this sample, comma-separated'),
         ('remove_from_inference', 'True / 1: every cell of this sample is held out (data_test, not split), '
                                   'excluded from the gene selection and the inference; infer_test validates the '
                                   'model on it with its stimulus_test_schedule'),
         ('reference_sample', 'Removed sample without the first timepoint: dataset_id whose first-timepoint '
                              'training cells start its validation simulation'),
         ('STIM1', 'Row "all": possible direct targets of inference stimulus 1: a gene list of gene_lists or '
                   'comma-separated genes (empty: every gene)'),
         ('RATE1', 'Row "all": effect of inference stimulus 1 on the net proliferation rate (per hour), '
                   'TARGET:delta comma-separated, scaled by its schedule: TARGET = a cell type of '
                   'cell_type_proliferation (delta added to its rate of proliferation_rates, which is then the '
                   'rate without stimulus), or a gene list of gene_lists / GENE1+GENE2 / a gene (delta x mRNA '
                   'signature score in [0, 1]); the row of a sample: that sample only (replaces the row "all" for '
                   'this stimulus)'),
         ('TRANS1', 'Effect of inference stimulus 1 on the transition rates (per hour), FROM>TO:delta comma-separated '
                    '(cell types of the transition grouping), scaled by its schedule and added to the transition_rates '
                    'of the sample (then the rates without stimulus; 0 without them): row "all" for every sample, the '
                    'row of a sample for that sample only'),
         ('comment', 'Free comment (ignored)')],
        'Perturbations of the measured data, used by the inference: genetic perturbations of samples (KO / OV), '
        'samples held out for validation (remove_from_inference, reference_sample), '
        'and the inference stimuli (row sample_id = all: targets STIMk, effects on proliferation RATEk and on the '
        'transitions TRANSk, k = column of stimulus_inference_schedule; RATEk and TRANSk may also be given in the '
        'row of a sample). Empty: one stimulus, every gene a possible target, no effect on the rates.'),
    'perturbation_simulation': (
        [('KO', 'Knocked-out genes, comma-separated; GENE-X for a partial KO of X%'),
         ('OV', 'Over-expressed genes, comma-separated; GENE-X for a partial OV of X%'),
         ('STIM1', "Perturbation stimulus 1: targets followed by + (activated) or - (inhibited), e.g. CHGA+STMN2-"),
         ('RATE1', "Effect of stimulus 1 (its schedule, STIM1 may be empty) on the net proliferation rate: "
                   "TARGET:delta, comma-separated; TARGET = a gene list of gene_lists, GENE1+GENE2..., a gene or "
                   "'all'; delta (per time unit) added to R of a cell at the maximal score, e.g. "
                   "ferroptosis_sensitive:-0.01 (needs the proliferation MLP)"),
         ('schedules', "Schedules simulated for this condition, comma-separated: 'default' and/or scenario "
                       "names of stimulus_simulation_schedule, 'all' = default + every scenario (empty: default)"),
         ('comment', 'Free comment (ignored)')],
        'In-silico perturbations simulated by simulate_network_KOV, one condition per row '
        '(add STIM2, STIM3... for several perturbation stimuli; their effects add up).'),
    'times': (
        [('times_inference', 'Inference restricted to the timepoints <= the largest value of this column'),
         ('times_simulation', 'Timepoints of the simulations (0 added if absent)'),
         ('times_test', 'Timepoints of the test cells (split = train; 0 added if absent): times beyond the inference '
                        'ones are held out for the test only; empty = the inference timepoints')],
        'Timepoints, one per row.'),
    'peak_gene_links': (
        [('peak', "Region 'chr:start-end' (':', '-' or '_' as separators), matched to the peaks of Data/atac.h5ad by name, "
                  "else by overlap (at least half of the shorter one)"),
         ('gene', 'Gene the region regulates (e.g. SCENIC+ region-to-gene)'),
         ('score', 'Strength of the link (any scale; empty = 1); over the largest score of its method, weight of the '
                   'region in the gate of the gene'),
         ('method', 'Free label of the source (e.g. scenicplus, user); empty = user'),
         ('force', 'Unused for these links (kept for the same syntax)')],
        'Multiome: links region -> gene, added to those of the .h5mu (uns) and of the files of link_files; '
        'select_regions chooses the regions of each selected gene among them.'),
    'tf_peak_links': (
        [('tf', 'Transcription factor (gene name)'),
         ('peak', "Region it binds, 'chr:start-end' (matched as in peak_gene_links)"),
         ('score', 'Strength of the binding (any scale, compared within its method; empty = 1)'),
         ('sign', '+ / - (or +1 / -1): effect of the TF on the accessibility, empty = unknown'),
         ('method', 'Free label: scenicplus, footprint...; empty = user'),
         ('force', 'True: signed prior (existence and sign constrained) whatever signed_priors_from_link_signs')],
        'Multiome: TF binding to regions (SCENIC+ cistromes, Dictys footprints), for the prior of the chromatin '
        'network (ref_network_chrom, build_reference_network).'),
    'link_files': (
        [('path', 'File of links (csv, tsv, txt, gz, parquet; h5ad for SCENIC+ cistromes), absolute or relative to '
                  'Data/'),
         ('format', "'table' (columns of one of the sheets peak_gene_links, tf_peak_links), 'scenicplus' "
                    "(region-to-gene table: region / target / importance / rho; cistromes: TF / region table or the "
                    "cistromes AnnData, e.g. cistromes_direct.h5ad; or eRegulon table), 'dictys' (TF binding in "
                    "footprints: TF / loc / score)"),
         ('method', 'Label of these links (default: the format; footprint for the TF-region links of dictys)')],
        'Multiome: outputs of regulatory tools too large for the workbook, read and added to the links of the other '
        'sheets and of the .h5mu.'),
    'proliferation_rates': (
        [('cell_type', 'Cell type (as in obs cell_type_proliferation, else cell_type_transition, else cell_type)'),
         ('net_rate_per_hour', 'Reference net proliferation rate (birth - death), in h^-1; without the inference '
                               'stimulus if perturbation_inference gives its effect on this cell type (RATEk). '
                               'May be left empty if birth and death are both given'),
         ('sample_id', 'Optional: dataset_id these anchors are for (empty or "all": default of the samples that '
                       'have none of their own)'),
         ('birth_rate_per_hour', 'Optional reference birth (division) rate, in h^-1: anchors the birth rate of the '
                                 'cells of this type (dilution of the proteins); with the net rate, gives the death rate'),
         ('death_rate_per_hour', 'Optional reference death rate, in h^-1: anchors the death rate of the cells of this '
                                 'type; with the net rate, gives the birth rate')],
        'Anchors of the proliferation rates per cell type (get_proliferation_rates), used as given: their consistency '
        'with the evolution of the proportions of the types (population data, transitions) is established upstream '
        'of CardamomOT. Every cell type needs a net rate, given directly or as birth - death. Birth and death, when '
        'given, anchor the two rates separately; otherwise the change of the net rate is shared between them. Rows '
        'with a sample_id anchor that sample only (a sample with rows of its own ignores the default ones); a sample '
        'with neither keeps its literature estimate.'),
    'transition_rates': (
        [('from \\ to', 'Source cell type (rows) and target cell types (header): transition rates in h^-1 '
                        '(off-diagonal, 0 = no direct transition, empty = unknown: the split of the source type is '
                        'left free; diagonal ignored)')],
        'Cell-type transition rate matrix (Markov generator) constraining optimal transport through the '
        'probabilities expm(Q dt): first column = source cell types, header = target cell types '
        '(as in obs cell_type_transition, else cell_type). To give a matrix per sample, add a column sample_id '
        'right of the matrix (one value per row of the block, or one block per sample); rows without sample_id '
        'are the default of the samples without block of their own. These are the rates without the inference '
        'stimuli, whose effects are the TRANSk of perturbation_inference.'),
}

def _is_empty(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip())


def _clean(v):
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _sample_label(v):
    """dataset_id label of a sample_id cell ('' if empty), integral numbers without decimals (1.0 -> '1')."""
    return '' if _is_empty(v) else str(_clean(v))


# ---------------------------------------------------------------------------
# Workbook creation and access
# ---------------------------------------------------------------------------

def _style_header(ws, columns):
    from openpyxl.comments import Comment
    from openpyxl.styles import Font, PatternFill, Alignment
    for j, (name, desc) in enumerate(columns, start=1):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(bold=True, color='FFFFFF')
        c.fill = PatternFill('solid', fgColor='1F3864')
        c.alignment = Alignment(horizontal='center')
        if desc:
            c.comment = Comment(desc, 'CardamomOT', width=320, height=90)
        ws.column_dimensions[c.column_letter].width = max(16, len(name) + 4)
    ws.freeze_panes = 'A2'


def _fill_readme(ws):
    """Content of the readme sheet: purpose of the workbook and of each sheet."""
    from openpyxl.styles import Font, Alignment
    lines = [
        ('CardamomOT — optional inputs of the run', 'title'),
        ('Fill only what you need: empty cells mean "not given" and the defaults of CardamomOT apply. '
         'Each sheet holds one kind of information; the header cells carry a comment (hover them) '
         'explaining their content.', ''),
        ('Large numeric arrays stay files in Data/: reference_network.csv (structural prior), '
         'basal_init / basal_ref, inter_init / inter_ref (.npy or .csv), inter_simul_ref (.npy or .csv).', ''),
        ('', ''),
        ('Sheet', 'header'),
    ]
    for i, (text, kind) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        if kind == 'title':
            c.font = Font(bold=True, size=14)
        elif kind == 'header':
            for j, h in enumerate(['Sheet', 'Content'], start=1):
                ws.cell(row=i, column=j, value=h).font = Font(bold=True)
        else:
            c.alignment = Alignment(wrap_text=True, vertical='top')
            ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=2)
            ws.row_dimensions[i].height = 45
    r = len(lines) + 1
    for name, (columns, purpose) in SHEETS.items():
        ws.cell(row=r, column=1, value=name).font = Font(bold=True)
        ws.cell(row=r, column=2, value=purpose).alignment = Alignment(wrap_text=True, vertical='top')
        ws.row_dimensions[r].height = 48
        r += 1
    ws.column_dimensions['A'].width = 28
    ws.column_dimensions['B'].width = 110


def create_workbook(path):
    """Workbook with the documented structure (readme sheet + one sheet per input) and the defaults of base.py in
    model_parameters: the template of the repository root, to regenerate when these defaults change
    (python -c "from CardamomOT.inputs import create_workbook; create_workbook('CardamomOT_inputs.xlsx')")."""
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = 'readme'
    _fill_readme(ws)
    for name, (columns, purpose) in SHEETS.items():
        _style_header(wb.create_sheet(name), columns)
    defaults = {name: repr(d) if isinstance(d, (list, tuple, dict)) else d for name, (d, _) in parameter_docs().items()
                if d is not None and name not in TEMPLATE_EMPTY}
    _fill_parameter_rows(wb['model_parameters'], defaults)
    wb.save(path)


def upgrade_workbook(path, out=None):
    """
    Brings an existing workbook to the current layout without touching the values of the kept sheets: the headers
    sample_id, birth_rate_per_hour / death_rate_per_hour of proliferation_rates, TRANS1 of perturbation_inference,
    proliferation_markers of gene_lists, times_test of times (former times_to_inference / times_to_simulate renamed), and the removal of the former sheets
    doubling_times and population_sizes. Saved in place (out=None) or as `out`.
    Returns what was changed.
    """
    from openpyxl import load_workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = load_workbook(path)
    added = []
    # Former headers of the times sheet, renamed (values kept)
    if 'times' in wb.sheetnames:
        for cell in wb['times'][1]:
            new = {'times_to_inference': 'times_inference', 'times_to_simulate': 'times_simulation'}.get(cell.value)
            if new is not None:
                added.append(f'column {cell.value} of times renamed {new}')
                cell.value = new
                cell.comment = Comment(dict(SHEETS['times'][0])[new], 'CardamomOT', width=320, height=90)
    for sheet, column, pos in (('proliferation_rates', 'sample_id', 3), ('perturbation_inference', 'TRANS1', 8),
                               ('proliferation_rates', 'birth_rate_per_hour', 4),
                               ('proliferation_rates', 'death_rate_per_hour', 5), ('times', 'times_test', 3),
                               ('gene_lists', 'proliferation_markers', 5)):
        ws = wb[sheet] if sheet in wb.sheetnames else None
        if ws is not None and column not in [c.value for c in ws[1]]:
            doc = dict(SHEETS[sheet][0])[column]
            c = ws.cell(row=1, column=max(pos, ws.max_column + 1), value=column)
            c.font, c.fill, c.alignment = Font(bold=True, color='FFFFFF'), PatternFill('solid', fgColor='1F3864'), Alignment(horizontal='center')
            c.comment = Comment(doc, 'CardamomOT', width=320, height=90)
            ws.column_dimensions[c.column_letter].width = max(16, len(column) + 4)
            added.append(f'column {column} of {sheet}')
    for old in ('doubling_times', 'population_sizes'):
        if old in wb.sheetnames:
            del wb[old]
            added.append(f'sheet {old} removed (population constraints: proliferation_rates, transition_rates, made '
                         'consistent with the data upstream)')
    # Descriptions of the sheets in the readme sheet; rows of the removed sheets deleted
    if 'readme' in wb.sheetnames:
        ws = wb['readme']
        for row in ws.iter_rows(min_col=1, max_col=2):
            name, cell = row[0].value, row[1]
            if name in SHEETS and cell.value != SHEETS[name][1]:
                cell.value = SHEETS[name][1]
                added.append(f'readme description of {name}')
        for r in range(ws.max_row, 0, -1):
            name = ws.cell(row=r, column=1).value
            if name in ('doubling_times', 'population_sizes'):
                ws.delete_rows(r)
                added.append(f'readme row of {name} removed')
    if added:
        wb.save(out or path)
    return added


def _truthy(v):
    return not _is_empty(v) and str(_clean(v)).strip().lower() in ('1', 'true', 'yes', 'oui', 'x', 'vrai')


def parameter_docs():
    """{attribute: (default, comment)} of NetworkModel, comments read from base.py."""
    from .model.base import NetworkModel
    import inspect
    model = NetworkModel(1)
    src = inspect.getsource(NetworkModel.__init__)
    docs = {}
    for name, comment in re.findall(r'self\.(\w+)\s*=\s*[^#\n]*#\s*(.*)', src):
        docs.setdefault(name, comment.strip())
    return {name: (getattr(model, name, None), docs.get(name, '')) for name in vars(model)}


def _fill_parameter_rows(ws, values=None, extra=()):
    """Group title rows, then parameter / value / description of each listed parameter (+ extra rows)."""
    from openpyxl.styles import Alignment, Font, PatternFill
    docs, values = parameter_docs(), values or {}
    groups = PARAMETER_GROUPS + ([('Other parameters', list(extra))] if extra else [])
    r = 2
    for title, names in groups:
        for j in (1, 2, 3):
            ws.cell(row=r, column=j).fill = PatternFill('solid', fgColor='D9E1F2')
        ws.cell(row=r, column=1, value=title).font = Font(bold=True)
        r += 1
        for name in names:
            ws.cell(row=r, column=1, value=name)
            if name in values:
                ws.cell(row=r, column=2, value=values[name])
            ws.cell(row=r, column=3, value=docs.get(name, (None, ''))[1]).alignment = Alignment(wrap_text=True,
                                                                                               vertical='top')
            r += 1
    ws.column_dimensions['A'].width = 30
    ws.column_dimensions['B'].width = 26
    ws.column_dimensions['C'].width = 120


def read_sheet(wb, name):
    """DataFrame of a sheet (header row 1), empty cells as NaN, empty rows dropped."""
    if name not in wb.sheetnames:
        return pd.DataFrame()
    rows = list(wb[name].iter_rows(values_only=True))
    if not rows:
        return pd.DataFrame()
    header = [str(h).strip() if h is not None else f'_col{j}' for j, h in enumerate(rows[0])]
    df = pd.DataFrame([list(r) + [None] * (len(header) - len(r)) for r in rows[1:]], columns=header)
    df = df.loc[:, [not h.startswith('_col') or df[h].notna().any() for h in header]]
    return df.dropna(how='all').reset_index(drop=True)


def write_sheet(wb, name, df):
    """Replace the content of a sheet by df (header kept and styled for the known columns)."""
    ws = wb[name] if name in wb.sheetnames else wb.create_sheet(name)
    ws.delete_rows(1, ws.max_row)
    known = dict(SHEETS.get(name, ([], ''))[0])
    _style_header(ws, [(str(c), known.get(str(c), '')) for c in df.columns])
    for i, row in enumerate(df.itertuples(index=False), start=2):
        for j, v in enumerate(row, start=1):
            if not _is_empty(v):
                ws.cell(row=i, column=j, value=_clean(v))


# ---------------------------------------------------------------------------
# Workbook -> text files read by the pipeline
# ---------------------------------------------------------------------------

def _values(df, col):
    return [_clean(v) for v in df[col] if not _is_empty(v)] if col in df else []


def _schedule(df, cols):
    """Matrix of the schedule columns, rows sorted by time when every row has one."""
    df = df.dropna(subset=cols, how='all')
    if 'time' in df and df['time'].notna().all() and len(df):
        df = df.sort_values('time')
    return df[cols].astype(float).to_numpy()


def _schedule_times(df, cols, path):
    """Times of the rows of a schedule (sorted, as _schedule) written to path when every row has one: the rows are then
    matched to the timepoints of each step by their time, not by their position."""
    df = df.dropna(subset=cols, how='all')
    if 'time' in df and len(df) and df['time'].notna().all():
        np.savetxt(path, np.sort(df['time'].astype(float).to_numpy()), fmt='%g')


def _split_samples(df):
    """(default rows, {sample_id: rows}) of a schedule sheet (sample_id empty or "all" = default)."""
    if 'sample_id' not in df or not len(df):
        return df, {}
    sid = df['sample_id'].map(_sample_label)
    default = sid.str.lower().isin(['', 'all', 'nan', 'none'])
    return df[default], {s: df[~default & (sid == s)] for s in sorted(set(sid[~default]))}


def _add_overrides(overrides, kind, groups, cols):
    """Per-sample schedules of a sheet into overrides[kind] (missing values: 1)."""
    for sid, rows in groups.items():
        rows = rows.dropna(subset=cols, how='all') if cols else rows.iloc[:0]
        if not len(rows):
            continue
        timed = 'time' in rows and rows['time'].notna().all()
        if timed:
            rows = rows.sort_values('time')
        overrides.setdefault(kind, {})[sid] = {
            'time': [float(t) for t in rows['time']] if timed else None,
            'values': rows[cols].astype(float).fillna(1.0).to_numpy().tolist()}


_RATE_COLUMNS = {'net': 'net_rate_per_hour', 'birth': 'birth_rate_per_hour', 'death': 'death_rate_per_hour'}


def resolve_proliferation_row(net=None, birth=None, death=None, what=''):
    """
    {'net', 'birth', 'death'} of a row of proliferation_rates (h^-1, None = not given): birth and death give the net
    rate (which they override, with a warning, if inconsistent), the net rate and one of them give the other. None if
    no net rate can be obtained; birth and death are dropped (warning) if they would be negative.
    """
    num = lambda v: None if v is None or not np.isfinite(float(v)) else float(v)
    net, birth, death = num(net), num(birth), num(death)
    tag = f"[CardamomOT] proliferation_rates{' ' + what if what else ''}"
    if birth is not None and death is not None:
        if net is not None and abs(net - (birth - death)) > 1e-9:
            print(f"{tag}: net {net:g} != birth - death {birth - death:g}: birth and death are kept")
        net = birth - death
    elif net is not None and birth is not None:
        death = birth - net
    elif net is not None and death is not None:
        birth = net + death
    elif net is None:
        print(f"{tag}: no net rate (net_rate_per_hour, or birth and death): ignored")
        return None
    if birth is not None and (birth < 0 or death < 0):
        print(f"{tag}: negative birth or death ({birth:g}, {death:g}): only the net rate {net:g} is kept")
        birth = death = None
    return dict(net=net, birth=birth, death=death)


def _proliferation_entry(row):
    """(cell type, resolved rates or None) of a row of the sheet proliferation_rates."""
    cell = str(_clean(row['cell_type']))
    vals = {k: (None if c not in row or _is_empty(row[c]) else float(row[c])) for k, c in _RATE_COLUMNS.items()}
    return cell, resolve_proliferation_row(**vals, what=f"'{cell}'")


def read_proliferation_rates(src):
    """
    {cell type: {'net', 'birth', 'death'}} (h^-1, birth / death None if not given) of a proliferation table: path of
    proliferation_rates.txt (type, net, birth, death; older files: type, net) or such a dict (returned as it is;
    plain {type: net} values are converted).
    """
    if isinstance(src, dict):
        return {str(k).strip(): (dict(v) if isinstance(v, dict) else dict(net=float(v), birth=None, death=None))
                for k, v in src.items()}
    df = pd.read_csv(src, sep='\t', header=None, index_col=0, dtype={0: str}, keep_default_na=True)
    num = lambda v: None if pd.isna(v) else float(v)
    return {str(k).strip(): dict(net=num(r.iloc[0]), birth=num(r.iloc[1]) if len(r) > 1 else None,
                                 death=num(r.iloc[2]) if len(r) > 2 else None) for k, r in df.iterrows()}


def export(wb, out_dir):
    """Write the content of the workbook as the text files read by the pipeline."""
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    write = lambda name, text: open(os.path.join(out_dir, name), 'w').write(text)

    gl = read_sheet(wb, 'gene_lists')
    for col, name in [('genes_queries', 'genes_queries.txt'), ('proliferation_signatures', 'proliferation_signatures.txt'),
                      ('death_signatures', 'death_signatures.txt'), ('senescence_signatures', 'senescence_signatures.txt'),
                      ('proliferation_markers', 'proliferation_markers.txt')]:
        genes = _values(gl, col)
        if genes:
            write(name, '\n'.join(map(str, genes)) + '\n')
    known = {'genes_queries', 'proliferation_signatures', 'death_signatures', 'senescence_signatures',
             'proliferation_markers'}
    for col in gl.columns:
        genes = _values(gl, col) if col not in known and not str(col).startswith('_col') else []
        if genes:
            write(f'gene_list_{col}.txt', '\n'.join(map(str, genes)) + '\n')

    # Multiome links (peak_gene_links, tf_peak_links) and the files of tools (link_files): csv
    for name in ('peak_gene_links', 'tf_peak_links', 'link_files'):
        df = read_sheet(wb, name)
        df = df.loc[:, [c for c in df.columns if not str(c).startswith('_col')]] if len(df) else df
        if len(df):
            df.to_csv(os.path.join(out_dir, f'{name}.csv'), index=False)

    overrides = {}
    st_all = read_sheet(wb, 'stimulus_inference_schedule')
    inf_cols = sorted([c for c in st_all.columns if c.startswith('stimulus_') and st_all[c].notna().any()],
                      key=lambda c: int(c.split('_')[1]))
    st, st_over = _split_samples(st_all)
    if inf_cols and len(st.dropna(subset=inf_cols, how='all')):
        np.savetxt(os.path.join(out_dir, 'stimulus_schedule_inference.txt'), _schedule(st, inf_cols), fmt='%g')
        _schedule_times(st, inf_cols, os.path.join(out_dir, 'stimulus_schedule_inference_times.txt'))
    n_inf = max(1, len(inf_cols))
    _add_overrides(overrides, 'inference', st_over, inf_cols)

    te_all = read_sheet(wb, 'stimulus_test_schedule')
    te_cols = sorted([c for c in te_all.columns if c.startswith('stimulus_') and te_all[c].notna().any()],
                     key=lambda c: int(c.split('_')[1]))
    te, te_over = _split_samples(te_all)
    if te_cols and len(te.dropna(subset=te_cols, how='all')):
        np.savetxt(os.path.join(out_dir, 'stimulus_schedule_test.txt'), _schedule(te, te_cols), fmt='%g')
        _schedule_times(te, te_cols, os.path.join(out_dir, 'stimulus_schedule_test_times.txt'))
    _add_overrides(overrides, 'test', te_over, te_cols)

    # Inference stimuli (row all of perturbation_inference): targets STIMk and rate effects RATEk (RATEk of the row of a
    # sample: that sample only, replacing the row all for that stimulus)
    pi = read_sheet(wb, 'perturbation_inference')
    # Row of the inference stimuli: sample_id 'all' or empty (the rows of a sample carry its KO / OV, removal)
    is_all = (pi['sample_id'].map(_sample_label).str.lower().isin(['', 'all', 'nan', 'none'])
              if 'sample_id' in pi else pd.Series(True, index=pi.index))
    from .tools.perturbations import parse_rate
    lists, rates = {}, {'default': {}, 'samples': {}}
    for i, r in pi.iterrows():
        for c in pi.columns:
            m = re.fullmatch(r'(STIM|RATE)(\d+)', str(c))
            if not m or _is_empty(r[c]):
                continue
            k, cell = int(m.group(2)), str(_clean(r[c]))
            if m.group(1) == 'STIM':
                if not is_all[i]:
                    continue
                # A gene list of gene_lists, else comma-separated genes
                genes = _values(gl, cell) if cell in gl.columns else [g.strip() for g in re.split(r'[,\s]+', cell) if g.strip()]
                lists.setdefault(k, []).extend(str(g) for g in genes)
            else:
                dest = rates['default'] if is_all[i] else rates['samples'].setdefault(str(_clean(r['sample_id'])), {})
                dest.setdefault(k, []).extend(parse_rate(cell))
    rate_ks = set(rates['default']).union(*(set(v) for v in rates['samples'].values()))
    bad = sorted(k for k in set(lists) | rate_ks if k > n_inf)
    if bad:
        print(f"[CardamomOT] Warning: perturbation_inference describes inference stimuli {bad} but "
              f"stimulus_inference_schedule has {n_inf} stimulus column(s): ignored")
    if any(lists.get(k) for k in range(1, n_inf + 1)):
        cols = [lists.get(k, []) for k in range(1, n_inf + 1)]
        n = max(len(l) for l in cols)
        write('stimulus_targets.txt', '\n'.join('\t'.join(l[i] if i < len(l) else '' for l in cols)
                                                for i in range(n)) + '\n')
    keep = lambda d: {str(k): v for k, v in d.items() if k <= n_inf and v}
    rates = {'default': keep(rates['default']),
             'samples': {sid: keep(d) for sid, d in rates['samples'].items() if keep(d)}}
    if rates['default'] or rates['samples']:
        import json
        json.dump(rates, open(os.path.join(out_dir, 'stimulus_rates.json'), 'w'), indent=1)
    # Effects of the inference stimuli on the transition rates (TRANSk): row all = every sample, row of a sample = that
    # sample only (replaces the row all for that stimulus)
    from .tools.perturbations import parse_transition
    trans = {'default': {}, 'samples': {}}
    for i, r in pi.iterrows():
        for c in pi.columns:
            m = re.fullmatch(r'TRANS(\d+)', str(c))
            if not m or _is_empty(r[c]):
                continue
            k = int(m.group(1))
            if k > n_inf:
                print(f"[CardamomOT] Warning: perturbation_inference {c} but stimulus_inference_schedule has {n_inf} "
                      f"stimulus column(s): ignored")
                continue
            dest = trans['default'] if is_all[i] else trans['samples'].setdefault(str(_clean(r['sample_id'])), {})
            dest.setdefault(str(k), []).extend(parse_transition(_clean(r[c])))
    if trans['default'] or trans['samples']:
        import json
        json.dump(trans, open(os.path.join(out_dir, 'stimulus_transitions.json'), 'w'), indent=1)

    ss_all = read_sheet(wb, 'stimulus_simulation_schedule')
    s_inf = sorted([c for c in ss_all.columns if c.startswith('stimulus_') and ss_all[c].notna().any()],
                   key=lambda c: int(c.split('_')[1]))
    s_pert = sorted([c for c in ss_all.columns if re.fullmatch(r'STIM\d+', c) and ss_all[c].notna().any()],
                    key=lambda c: int(c[4:]))
    if 'scenario' in ss_all:
        scen = ss_all['scenario'].map(lambda v: '' if _is_empty(v) else str(_clean(v)))
    else:
        scen = pd.Series([''] * len(ss_all), index=ss_all.index, dtype=str)
    ss, ss_over = _split_samples(ss_all[scen == ''])
    _add_overrides(overrides, 'simulation', ss_over, s_inf + s_pert)
    bad = [c for c in ss_all.columns if re.fullmatch(r'stimulus_\d+', c) and int(c.split('_')[1]) > n_inf
           and ss_all[c].notna().any()]
    if bad:
        print(f"[CardamomOT] Warning: stimulus_simulation_schedule columns {bad} beyond the {n_inf} inference "
              f"stimuli of stimulus_inference_schedule: ignored")
        s_inf = [c for c in s_inf if c not in bad]

    def sim_matrix(rows, what):
        # (values: inference then perturbation stimuli, row times or None) of a simulation schedule
        rows = rows.dropna(subset=s_inf + s_pert, how='all')
        timed = 'time' in rows and rows['time'].notna().all() and len(rows) > 0
        if timed:
            rows = rows.sort_values('time')
        if not s_inf:
            # Inference stimuli not given: default schedule (0 at the first time, 1 after)
            print(f"[CardamomOT] Warning: {what} has perturbation stimuli but no inference stimulus column: "
                  f"default 0 at the first time and 1 after for the {n_inf} inference stimuli")
            inf = np.ones((len(rows), n_inf))
            inf[0] = 0
        else:
            inf = rows[s_inf].astype(float).ffill().fillna(1.0).to_numpy()
        pert = rows[s_pert].astype(float).fillna(1.0).to_numpy() if s_pert else np.zeros((len(rows), 0))
        return np.hstack([inf, pert]), ([float(t) for t in rows['time']] if timed else None)

    if (s_inf or s_pert) and len(ss.dropna(subset=s_inf + s_pert, how='all')):
        vals, times = sim_matrix(ss, 'sheet stimulus_simulation_schedule')
        np.savetxt(os.path.join(out_dir, 'stimulus_schedule_simulate.txt'), vals, fmt='%g')
        if times is not None:
            write('stimulus_schedule_simulate_times.txt', '\n'.join(f'{t:g}' for t in times) + '\n')
    # Alternative scenarios: {name: {"time": [...] or null, "values": [[...]], "n_inference": n}}
    scenarios = {}
    for name in sorted(set(scen) - {''}):
        rows = ss_all[scen == name]
        default_rows, per_sample = _split_samples(rows)
        if per_sample:
            print(f"[CardamomOT] Warning: scenario '{name}' of stimulus_simulation_schedule: per-sample rows "
                  f"{sorted(per_sample)} ignored (scenarios have one schedule for every sample)")
        if not (s_inf or s_pert) or not len(default_rows.dropna(subset=s_inf + s_pert, how='all')):
            print(f"[CardamomOT] Warning: scenario '{name}' of stimulus_simulation_schedule has no value: ignored")
            continue
        vals, times = sim_matrix(default_rows, f"scenario '{name}' of stimulus_simulation_schedule")
        scenarios[name] = {'time': times, 'values': vals.tolist(), 'n_inference': n_inf}
    if scenarios:
        import json
        json.dump(scenarios, open(os.path.join(out_dir, 'simulation_scenarios.json'), 'w'), indent=1)

    pt = read_sheet(wb, 'perturbation_simulation')
    pcols = [c for c in pt.columns if c in ('KO', 'OV', 'schedules') or re.fullmatch(r'(STIM|RATE)\d+', str(c))]
    if pcols and len(pt):
        lines = ['\t'.join(pcols)]
        for _, r in pt.iterrows():
            cells = ['0' if _is_empty(r[c]) else str(_clean(r[c])) for c in pcols]
            if any(v != '0' for c, v in zip(pcols, cells) if c != 'schedules'):
                lines.append('\t'.join(cells))
        if len(lines) > 1:
            write('KO_OV_Stim_simulate.txt', '\n'.join(lines) + '\n')

    ki = pi[~is_all] if len(pi) else pi
    if 'sample_id' in ki and len(ki):
        lines = ['SAMPLE_ID\tKO\tOV']
        for _, r in ki.iterrows():
            if not _is_empty(r['sample_id']) and (not _is_empty(r.get('KO')) or not _is_empty(r.get('OV'))):
                lines.append('\t'.join(['0' if _is_empty(r.get(c)) else str(_clean(r.get(c)))
                                        for c in ('sample_id', 'KO', 'OV')]))
        if len(lines) > 1:
            write('KO_OV_inference.txt', '\n'.join(lines) + '\n')

    # Samples held out of the inference (validation in infer_test), with their reference sample
    if 'sample_id' in ki and 'remove_from_inference' in ki and len(ki):
        info = {'removed': [], 'reference': {}}
        for _, r in ki.iterrows():
            if not _is_empty(r['sample_id']) and _truthy(r['remove_from_inference']):
                sid = str(_clean(r['sample_id']))
                info['removed'].append(sid)
                if not _is_empty(r.get('reference_sample')):
                    info['reference'][sid] = str(_clean(r['reference_sample']))
        if info['removed']:
            import json
            json.dump(info, open(os.path.join(out_dir, 'samples_info.json'), 'w'), indent=1)

    tm = read_sheet(wb, 'times')
    old = [c for c in ('times_to_inference', 'times_to_simulate') if c in tm.columns and tm[c].notna().any()]
    if old:
        print(f"[CardamomOT] Warning: sheet times: columns {old} ignored (now times_inference, times_simulation)")
    for col in ('times_inference', 'times_simulation', 'times_test'):
        vals = _values(tm, col)
        if vals:
            write(f'{col}.txt', '\n'.join(f'{float(v):g}' for v in vals) + '\n')

    if len(read_sheet(wb, 'population_sizes')):
        print("[CardamomOT] Warning: sheet population_sizes ignored (the population data are used upstream, to make "
              "proliferation_rates and transition_rates consistent with the data); upgrade_workbook removes it")

    # Proliferation anchors: rows without sample_id = default (proliferation_rates.txt: type, net, birth, death), the
    # others per sample (json); each row resolved to (net, birth, death) by resolve_proliferation_row
    pr = read_sheet(wb, 'proliferation_rates')
    if 'cell_type' in pr and any(c in pr for c in _RATE_COLUMNS.values()):
        pr = pr.dropna(subset=['cell_type'])
        default, per_sample = _split_samples(pr)
        table = lambda d: {k: v for k, v in (_proliferation_entry(row) for _, row in d.iterrows()) if v is not None}
        fmt = lambda v: '' if v is None else f'{v!r}'
        rows = table(default)
        if rows:
            write('proliferation_rates.txt', '\n'.join(f"{k}\t{fmt(v['net'])}\t{fmt(v['birth'])}\t{fmt(v['death'])}"
                                                       for k, v in rows.items()) + '\n')
        samples = {sid: t for sid, t in ((sid, table(d)) for sid, d in per_sample.items()) if t}
        if samples:
            import json
            json.dump(samples, open(os.path.join(out_dir, 'proliferation_rates_samples.json'), 'w'), indent=1)

    if overrides:
        import json
        json.dump(overrides, open(os.path.join(out_dir, 'stimulus_schedules.json'), 'w'), indent=1)

    mp = read_sheet(wb, 'model_parameters')
    if 'parameter' in mp and 'value' in mp:
        import json
        values = {str(k).strip(): _clean(v) for k, v in zip(mp['parameter'], mp['value'])
                  if not _is_empty(k) and not _is_empty(v)}
        if values:
            json.dump(values, open(os.path.join(out_dir, 'model_parameters.json'), 'w'), indent=1, default=str)

    tr = read_sheet(wb, 'transition_rates')
    if len(tr) and tr.shape[1] > 1:
        first = tr.columns[0]
        default, per_sample = _split_samples(tr)
        for sid, d in [(None, default)] + list(per_sample.items()):
            if not len(d):
                continue
            m = d.drop(columns=[c for c in ('sample_id',) if c in d]).set_index(first)
            m.index = m.index.astype(str)
            # empty columns dropped unless a cell type (its empty rates: unknown)
            m = m[[c for c in m.columns if str(c) in set(m.index) or m[c].notna().any()]]
            m.to_csv(os.path.join(out_dir, 'transition_rates.csv' if sid is None else f'transition_rates__{sid}.csv'))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_SYNCED = {}


def removed_samples(project, present=None):
    """(removed dataset_id, {removed: reference dataset_id}) of perturbation_inference; with `present` (dataset_id of
    the data), the samples absent from the data are ignored with a warning."""
    import json
    path = os.path.join(input_dir(project), 'samples_info.json')
    if not os.path.exists(path):
        return [], {}
    info = json.load(open(path))
    removed = [str(s) for s in info.get('removed', [])]
    ref = {str(k): str(v) for k, v in info.get('reference', {}).items()}
    if present is not None:
        present = {str(s) for s in present}
        absent = [s for s in removed if s not in present]
        if absent:
            print(f"[CardamomOT] Warning: remove_from_inference given for sample(s) {absent} absent from the data: ignored")
        removed = [s for s in removed if s in present]
        for s in [s for s in removed if s in ref and ref[s] not in present]:
            print(f"[CardamomOT] Warning: reference_sample '{ref[s]}' of sample {s} absent from the data: ignored")
            del ref[s]
        ref = {s: r for s, r in ref.items() if s in removed}
    return removed, ref


def proliferation_sample_anchors(project):
    """{dataset_id: {cell type: {'net', 'birth', 'death'}}} (h^-1) of the rows of proliferation_rates with a sample_id
    ({} if none)."""
    import json
    path = os.path.join(input_dir(project), 'proliferation_rates_samples.json')
    return json.load(open(path)) if os.path.exists(path) else {}


def load_transition_rates(project):
    """
    Transition rate matrices of the transition_rates sheet: {'default': DataFrame or None, dataset_id: DataFrame}
    (for NetworkModel._load_ot_constraints), None without any.
    """
    import glob
    d = input_dir(project)
    read = lambda f: pd.read_csv(f, sep=None, engine='python', index_col=0).rename(index=str).rename(columns=str)
    default = read(os.path.join(d, 'transition_rates.csv')) if os.path.exists(os.path.join(d, 'transition_rates.csv')) else None
    per = {os.path.basename(f)[len('transition_rates__'):-4]: read(f) for f in sorted(glob.glob(os.path.join(d, 'transition_rates__*.csv')))}
    return {'default': default, **per} if (per or default is not None) else None


def load_transition_effects(project):
    """Effects of the inference stimuli on the transition rates (TRANSk of perturbation_inference): {'default': {k:
    [(from, to, delta)]}, 'samples': {dataset_id: {k: [...]}}} (k = 1, 2...: stimulus_k), None without any."""
    import json
    path = os.path.join(input_dir(project), 'stimulus_transitions.json')
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    conv = lambda e: {int(k): [tuple(x) for x in v] for k, v in e.items()}
    return {'default': conv(d.get('default', {})), 'samples': {s: conv(e) for s, e in d.get('samples', {}).items()}}


def project_parameters(project):
    """{attribute: value} filled in the model_parameters sheet of the project."""
    import json
    path = os.path.join(input_dir(project), 'model_parameters.json')
    return json.load(open(path)) if os.path.exists(path) else {}


def fitted_depth(project):
    """Settings of the fitted mixture ({'use_depth_factor', 'depth_model', 'mixture_weights_by_cell_type',
    'mixture_type_min_cells'}, written by infer_mixture), or None."""
    import json
    path = os.path.join(project, 'cardamomOT', 'mixture_depth.json')
    return json.load(open(path)) if os.path.exists(path) else None


def apply_fitted_depth(model, project, verb=True):
    """use_depth_factor, depth_model, mixture_weights_by_cell_type and mixture_type_min_cells of the fitted mixture on
    model (the NB parameters and the basins were fitted with them; a fit without mixture_weights_by_cell_type used
    weights per time); a warning when the workbook now says otherwise (rerun infer_mixture to change them)."""
    fit = fitted_depth(project)
    if fit is None:
        return model
    fit = dict(fit)
    fit.setdefault('mixture_weights_by_cell_type', False)
    fit.setdefault('mixture_type_min_cells', model.mixture_type_min_cells)
    for attr in ('use_depth_factor', 'depth_model', 'mixture_weights_by_cell_type', 'mixture_type_min_cells'):
        v = type(getattr(model, attr))(fit[attr])
        if verb and getattr(model, attr) != v:
            print(f"[CardamomOT] Warning: {attr} = {getattr(model, attr)!r} in the workbook, but the mixture was fitted "
                  f"with {v!r}: {v!r} used (rerun infer_mixture to change it)")
        setattr(model, attr, v)
    return model


def depth_factor_used(project):
    """use_depth_factor of the run: that of the fitted mixture (mixture_depth.json), else the model_parameters sheet,
    else the default of NetworkModel."""
    fit = fitted_depth(project)
    if fit is not None:
        return bool(fit['use_depth_factor'])
    from .model.base import NetworkModel
    m = NetworkModel(1)
    m.apply_project_parameters(project, verb=False)
    return bool(m.use_depth_factor)


def depth_model_used(project):
    """depth_model of the run: that of the fitted mixture (mixture_depth.json), else the model_parameters sheet, else
    the default of NetworkModel."""
    fit = fitted_depth(project)
    if fit is not None:
        return str(fit['depth_model'])
    from .model.base import NetworkModel
    m = NetworkModel(1)
    m.apply_project_parameters(project, verb=False)
    return str(m.depth_model)


def input_dir(project):
    """
    Directory of the run inputs of a project (cardamomOT/inputs/), exported once per process from
    Data/CardamomOT_inputs.xlsx (empty without workbook: every default applies).
    """
    project = os.path.abspath(project)
    if project in _SYNCED:
        return _SYNCED[project]
    from openpyxl import load_workbook
    path = os.path.join(project, 'Data', WORKBOOK)
    out = os.path.join(project, CACHE)
    if os.path.exists(path):
        export(load_workbook(path), out)
    else:
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        print(f"[CardamomOT] No Data/{WORKBOOK}: defaults for every optional input (template: "
              f"{WORKBOOK} at the root of the repository)")
    _SYNCED[project] = out
    return out
