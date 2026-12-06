"""
Prior networks of the genes of Data/data_full.h5ad.

GRN (cardamomOT/ref_network.csv), the literature prior. Weight of an edge A -> B: 1 when OmniPath holds a path
A -> ... -> B of at most `depth` edges whose last edge is transcriptional (TF -> target) and whose intermediates are
not among the genes, or when the literature does not cover the pair; 1 / (k + 1) when every such path goes through k
observed genes; 0 without any path (raised to prior_network_pen during inference). Same computation as the prior
written by the gene selection (select_genes.py with select_genes, see CardamomOT/inference/literature.py): this part
is only needed for a gene list chosen without it.

Multiome (multiome = True): also the prior of the chromatin network (cardamomOT/ref_network_chrom.csv), regulators x the
peaks selected by select_regions (cardamomOT/region_selection.csv), from the TF-region links of the inputs
(tf_peak_links: SCENIC+ cistromes, Dictys footprints...; CardamomOT/multiome/links.py, chrom_prior): on a peak bound by
some TFs, these TFs at 1, the other regulators covered by the literature at 1 / (k + 1) when a literature path of at
most literature_depth - 1 edges reaches a binding TF (k observed genes on it), else 0 (raised to prior_network_pen);
regulators covered neither by the literature nor by binding data, and peaks without binding TF, at 1. The GRN prior
is then the same as without multiome: built here with build_prior_network, unless the gene selection built it.

Usage:
    python build_reference_network.py -i <project_path>
    (literature_depth, literature_resources, species, build_prior_network, multiome: model_parameters sheet; run by
    the pipeline when build_prior_network is True and the selection did not build the GRN prior, and always with
    multiome, after select_regions)
"""
import sys; sys.path += ['../']
import os
from CardamomOT.run_options import parse_step_options, settings, grn_prior_by_selection
import numpy as np
import pandas as pd
import anndata as ad

from CardamomOT.inference.literature import literature_graph
from CardamomOT.inference.halflife_db import detect_species

TAG = "[build_reference_network]"


def grn_prior(p, genes, m):
    """Literature prior of the GRN of the genes (cardamomOT/ref_network.csv)."""
    depth, species, resources = int(m.literature_depth), str(m.species).lower(), str(m.literature_resources).lower()
    out = os.path.join(p, 'cardamomOT', 'ref_network.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if depth > 0:
        if species == 'auto':
            species = detect_species(genes)[0]
        lg = literature_graph(species, resources)
        prior = lg.prior(genes, depth)
        reg, tgt = lg.coverage(genes)
        off = ~np.eye(len(genes), dtype=bool)
        print(f"{TAG} {species} ({resources}), depth {depth}: {reg.mean() * 100:.0f}% of the genes "
              f"covered as regulators, {tgt.mean() * 100:.0f}% as targets; {np.mean(prior[off] > 0) * 100:.0f}% of the "
              f"edges allowed ({int((prior[off] > 0).sum())} free interactions)")
    elif os.path.exists(out):
        print(f"{TAG} depth 0: existing {out} kept")
        return
    else:
        prior = np.ones((len(genes), len(genes)))
    up = [g.upper() for g in genes]  # infer_network_structure matches upper-case names
    pd.DataFrame(prior, index=up, columns=up).to_csv(out)
    print(f"{TAG} Saved {out}")


def main(argv):
    # Parameters of the gene selection (NetworkModel), so that both priors are identical
    opts = parse_step_options(argv, 'build_reference_network', __doc__)
    p = opts.p
    m = settings(opts)
    for name in ('data_full.h5ad', 'data_train.h5ad'):
        data_path = os.path.join(p, 'Data', name)
        if os.path.exists(data_path):
            break
    else:
        raise FileNotFoundError("No Data/data_full.h5ad nor Data/data_train.h5ad: run split_dataset and select_genes first")
    genes = list(ad.read_h5ad(data_path, backed='r').var_names)

    # GRN prior, as without multiome (with multiome, only when the pipeline needs it: build_prior_network, not built
    # by the selection)
    if not m.multiome:
        grn_prior(p, genes, m)
    elif not m.build_prior_network:
        print(f"{TAG} build_prior_network = False: no literature prior of the GRN")
    elif grn_prior_by_selection(m):
        print(f"{TAG} Literature prior of the GRN built by select_genes (cardamomOT/ref_network.csv)")
    else:
        grn_prior(p, genes, m)

    # Multiome: prior of the chromatin network on the peaks of select_regions, from the TF-region links
    if m.multiome:
        from CardamomOT.multiome.links import write_chrom_prior
        write_chrom_prior(p, genes, m)


if __name__ == "__main__":
    main(sys.argv[1:])
