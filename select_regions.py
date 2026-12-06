"""
select_regions.py
-----------------
Multiome step after select_genes: peaks of the model of each selected gene.

Among the peaks linked to the genes selected by select_genes (peak_gene_links: uns of Data/atac.h5ad, workbook sheet
peak_gene_links, files of the sheet link_files; CardamomOT/multiome/links.py), those whose accessibility varies across
the groups of train cells sample | time | cell type are selected (Pearson dispersion of their openness, fragments over
copies x capture, above its chi-square 0.999 quantile; CardamomOT/multiome/regions.py); the constant ones are left out
(closed chromatin transcribes at k_low: a constant peak would only be a gate offset). The weight of a peak in the gate of
its gene is its link score over the largest score of its method (methods on one scale), the largest over the methods.
The joint mixture (infer_mixture) groups the selected peaks of each gene into its chromatin modules.

Usage:
    python select_regions.py -i <project_path>
(multiome, atac_copies: model_parameters sheet)

Required input files:
    - Data/data_full.h5ad: genes selected by select_genes, obs['split'] (the train cells score the peaks)
    - Data/atac.h5ad: fragments of every peak, obs['atac_capture'] (estimate_atac_capture)
    - peak-gene links (uns['peak_gene_links'] of Data/atac.h5ad, workbook sheet peak_gene_links or link_files)
Optional:
    - TF-region links (tf_peak_links): number of selected genes binding each peak (column n_binders, information only)

Output:
    - cardamomOT/region_selection.csv: every peak linked to a selected gene (gene, peak, w, coverage, openness,
      dispersion, dynamic, n_binders, rank, selected), read by infer_mixture and build_reference_network
"""
import sys; sys.path += ['../']
import os
import numpy as np
import anndata as ad

from CardamomOT import harmonize_obs
from CardamomOT.run_options import parse_step_options, settings

TAG = "[select_regions]"


def main(argv):
    opts = parse_step_options(argv, 'select_regions', __doc__)
    p = opts.p
    cfg = settings(opts)
    if not cfg.multiome:
        print(f"{TAG} multiome = False: nothing to do")
        return
    from CardamomOT.multiome.links import collect_links
    from CardamomOT.multiome.regions import write_region_selection, SELECTION_FILE
    data_path = os.path.join(p, 'Data', 'data_full.h5ad')
    if not os.path.exists(data_path):
        print(f"{TAG} Error: {data_path} not found: run select_genes first")
        sys.exit(1)
    if not os.path.exists(os.path.join(p, 'Data', 'atac.h5ad')):
        print(f"{TAG} Error: Data/atac.h5ad not found (fragments of every peak, capture)")
        sys.exit(1)
    data = ad.read_h5ad(data_path, backed='r')
    genes = list(data.var_names)
    meta = ad.AnnData(obs=data.obs.copy())
    harmonize_obs(meta)
    obs = meta.obs
    if 'split' in obs:  # peaks scored on the train cells only, as the genes
        obs = obs[obs['split'].astype(str).isin(['train', 'full']).to_numpy()]
    print(f"{TAG} Peaks of the {len(genes)} selected genes, scored on {len(obs)} cells")
    links = collect_links(p)
    try:
        tab = write_region_selection(p, genes, obs, cfg, links)
    except KeyError as e:
        print(f"{TAG} Error: {e.args[0] if e.args else e}")
        sys.exit(1)
    if tab is None:
        print(f"{TAG} Error: no peak-gene link (uns['peak_gene_links'] of Data/atac.h5ad, workbook sheet "
              f"peak_gene_links or link_files): no gene has chromatin; give them or set multiome = False")
        sys.exit(1)
    sel = tab[tab['selected'].astype(bool)]
    if not len(sel):
        print(f"{TAG} Warning: no dynamic peak among the {len(tab)} peaks linked to the selected genes: no gene has "
              f"chromatin")
    else:
        n = sel.groupby('gene').size()
        print(f"{TAG} {len(n)} of the {len(genes)} genes with dynamic peaks (median {int(np.median(n))}, max {n.max()} "
              f"per gene); saved cardamomOT/{SELECTION_FILE}")


if __name__ == "__main__":
    main(sys.argv[1:])
