"""
CardamomOT
=====================================================================================

A gene regulatory network inference method adapted to time-course scRNA-seq datasets.

The algorithm consists of calibrating the parameters of a mechanistic model of gene
expression. The calibrated model can then be simulated to reproduce the dataset used
for inference. The simulators (protein PDMP / ODE, PDMP with explicit mRNA, chromatin
regions) are adapted from the Harissa package.

Key Features
------------
- Mechanistic inference of gene regulatory networks from scRNA-seq data
- Supports time-course and trajectory data
- Integration with mechanistic simulation models
- Network visualization and analysis tools

References
----------
1. Ventre E, et al. (2021). 
2. Ventre E, et al. (2023). 
3. Maugé Y. and Ventre E. (2026). CardamomOT: a mechanistic optimal transport-based framework for gene regulatory network inference, trajectory reconstruction and generative modeling. doi: 10.64898/2026.03.31.715390

Author
------
Elias Ventre
Yann Mauge

License
-------
MIT License
"""

from .logging import configure_logging, get_logger
from .config import (
    get_project_directories,
    get_default_parameters,
    find_data_file,
    read_gene_list,
    ensure_raw_counts,
    harmonize_obs,
    read_stimulus_targets,
    find_stimulus_schedule,
    n_inference_stimuli,
    simulation_schedule,
    stimulus_target_mask,
    resolve_cell_type_obs,
    check_stationary,
    STATIONARY_EXIT_CODE,
    STATIONARY_MESSAGE,
    DEFAULT_DATA_FOLDER,
    DEFAULT_CARDAMOM_FOLDER,
)

# Package version
__version__ = "2.0.0"

# pandas 3 changes the string columns of obs (pandas arrays, not numpy): CardamomOT is tested with pandas 2
import warnings as _warnings
import pandas as _pd
if int(_pd.__version__.split('.')[0]) >= 3:
    _warnings.warn(f"CardamomOT is tested with pandas < 3 (found {_pd.__version__}); some steps may fail: "
                   "pip install 'pandas<3' (or pip install -e . again in the CardamomOT folder)", stacklevel=2)
# Initialize logging with default configuration
logger = get_logger(__name__)

# joblib/loky restarts a worker whose memory grew by 300 MB since its first task (taken for a leak): the JIT of the numba
# kernels and the switch between the kinds of tasks of the loop exceed it, each restart re-importing the package
try:
    from joblib.externals.loky import process_executor as _loky_pe
    _loky_pe._MAX_MEMORY_LEAK_SIZE = max(int(getattr(_loky_pe, '_MAX_MEMORY_LEAK_SIZE', 0)), int(4e9))
except Exception:  # private constant of loky: nothing to do if it changes
    pass

# ============================================================================
# Core inference functionality
# ============================================================================
from .inference import (
    kon_ref_vector,
    select_DEgenes,
    extract_degradation_rates,
)

# ============================================================================
# Core model classes
# ============================================================================
from .model import NetworkModel, load_network_array, load_simul_parameters, load_state_growth

# ============================================================================
# Visualization and analysis tools
# ============================================================================
from .tools import (
    plot_data_distrib,
    plot_data_pmf_temporal,
    plot_data_pmf_total,
    compare_marginals,
    plot_data_umap_toref,
    plot_data_umap_altogether,
    predict_cell_types,
    train_classifier,
    plot_cell_type_proportions,
    check_cell_types_full,
    check_cell_types_mixture,
    classifier_method,
    classifier_options,
    make_classifier,
    plot_results_rna_mixture,
    plot_results_rna_clean,
    plot_results_prot,
    plot_results_sim_kov,
    compare_cell_types,
    analyse_reseau,
    reseau_top_regulateurs,
    plot_network,
    score_gene_sets,
    estimate_growth_rates,
    combine_growth_rates_with_reference,
    generate_report,
)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    # Logging utilities
    "configure_logging",
    "get_logger",
    # Configuration
    "get_project_directories",
    "get_default_parameters",
    "find_data_file",
    "read_gene_list",
    "resolve_cell_type_obs",
    "check_stationary",
    "STATIONARY_EXIT_CODE",
    "STATIONARY_MESSAGE",
    "DEFAULT_DATA_FOLDER",
    "DEFAULT_CARDAMOM_FOLDER",
    # Inference functions
    "kon_ref_vector",
    "select_DEgenes",
    "extract_degradation_rates",
    # Model
    "NetworkModel",
    "load_network_array",
    "load_simul_parameters",
    "load_state_growth",
    # Visualization
    "plot_data_distrib",
    "plot_data_pmf_temporal",
    "plot_data_pmf_total",
    "compare_marginals",
    "plot_data_umap_toref",
    "plot_data_umap_altogether",
    # Analysis tools
    "predict_cell_types",
    "train_classifier",
    "plot_cell_type_proportions",
    "check_cell_types_full",
    "check_cell_types_mixture",
    "classifier_method",
    "classifier_options",
    "make_classifier",
    # Post-analysis plotting
    "plot_results_rna_mixture",
    "plot_results_rna_clean",
    "plot_results_prot",
    # KO/OV perturbation analysis
    "plot_results_sim_kov",
    "compare_cell_types",
    # Network visualisation
    "analyse_reseau",
    "reseau_top_regulateurs",
    "plot_network",
    # Literature-based proliferation rate estimation
    "score_gene_sets",
    "estimate_growth_rates",
    "combine_growth_rates_with_reference",
    # Final PDF report
    "generate_report",
]

logger.debug(f"CARDAMOM {__version__} loaded successfully")
