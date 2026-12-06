"""Multiome extension of CardamomOT (article/multiomics.tex): ATAC data and joint RNA + ATAC mixture."""
from .atac import AtacData, atac_data, attach_atac, binom_logpmf, load_atac, read_h5mu, split_h5mu
from .mixture import (JointGrid, chromatin_regions, collect_chromatin, fit_gene_multiome, fit_joint_grid, gate_matrix,
                      joint_criterion, joint_state, load_chromatin_regions, load_joint_states, region_genes,
                      save_chromatin_mixture)
from .chromatin_fit import fit_chromatin_network
