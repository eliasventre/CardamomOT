"""
Regulatory links of the multiome inputs: peak-gene and TF-peak tables, read from Data/atac.h5ad (uns, written from
the .h5mu by split_h5mu), from the sheets of the same names of CardamomOT_inputs.xlsx and from the outputs of tools
listed in its sheet link_files (formats 'table', 'scenicplus' (region-to-gene, cistromes, eRegulons), 'dictys' (TF
binding in footprints), 'celloracle', 'archr').

Columns:
    peak_gene_links: peak, gene, score, method, force   (peaks of each gene: select_regions; weights of the gate)
    tf_peak_links:   tf, peak, score, sign, method, force   (prior of the chromatin network: build_reference_network)
    tf_gene_links:   tf, gene, score, sign, method, force   (read, not used by the pipeline: the GRN prior is the
                                                             literature one)
score: any scale (1 if empty), compared within its method only; sign: +1, -1 or empty (unknown); method: free label
(e.g. scenicplus, footprint); force True: signed prior (with a sign) whatever signed_priors_from_link_signs. Peaks
'chr:start-end' (':', '-' or '_' as separators), matched to the peaks of Data/atac.h5ad by name, else by overlap (at
least min_overlap of the shorter of the two). Gene and TF names are compared in upper case.
"""
import os
import re

import numpy as np
import pandas as pd

KINDS = {'peak_gene_links': ('peak', 'gene'), 'tf_peak_links': ('tf', 'peak'), 'tf_gene_links': ('tf', 'gene')}
COLUMNS = {'peak_gene_links': ['peak', 'gene', 'score', 'method', 'force'],
           'tf_peak_links': ['tf', 'peak', 'score', 'sign', 'method', 'force'],
           'tf_gene_links': ['tf', 'gene', 'score', 'sign', 'method', 'force']}
FORMATS = ('table', 'scenicplus', 'dictys', 'celloracle', 'archr')
ALIASES = {'region': 'peak', 'regions': 'peak', 'peak_id': 'peak', 'peakname': 'peak', 'loc': 'peak',
           'target': 'gene', 'target_gene': 'gene', 'gene_name': 'gene', 'gene_short_name': 'gene', 'genename': 'gene',
           'transcription_factor': 'tf', 'tf_name': 'tf', 'regulator': 'tf', 'w': 'score', 'weight': 'score',
           'importance': 'score'}
_PEAK = re.compile(r'^(.+?)[:_-](\d+)[-_](\d+)$')


def parse_peak(name):
    """(chromosome, start, end) of a peak name 'chr:start-end' (':', '-' or '_' separators), None if not one."""
    m = _PEAK.match(str(name).strip())
    return None if m is None else (m.group(1), int(m.group(2)), int(m.group(3)))


def match_peaks(names, ref, min_overlap=0.5):
    """Peaks of ref (names of Data/atac.h5ad) of each name of names: the same name, else the same coordinates, else
    the ref peak of largest overlap when it covers at least min_overlap of the shorter one; '' when none."""
    ref = [str(r) for r in ref]
    by_name = {r: r for r in ref}
    coords = {}
    for r in ref:
        c = parse_peak(r)
        if c is not None:
            by_name.setdefault('%s:%d-%d' % c, r)
            coords.setdefault(c[0], []).append((c[1], c[2], r))
    index = {ch: (np.array([s for s, _, _ in v]), np.array([e for _, e, _ in v]), [n for _, _, n in v])
             for ch, v in ((ch, sorted(v)) for ch, v in coords.items())}
    out = []
    for n in names:
        n = str(n).strip()
        if n in by_name:
            out.append(by_name[n])
            continue
        c = parse_peak(n)
        if c is None or c[0] not in index:
            out.append('')
            continue
        key = '%s:%d-%d' % c
        if key in by_name:
            out.append(by_name[key])
            continue
        st, en, nm = index[c[0]]
        lo = max(int(np.searchsorted(en, c[1], side='right')) - 1, 0)
        hi = int(np.searchsorted(st, c[2], side='left'))
        best, val = '', 0.0
        for i in range(lo, hi):
            ov = min(en[i], c[2]) - max(st[i], c[1])
            frac = ov / max(min(en[i] - st[i], c[2] - c[1]), 1)
            if ov > 0 and frac >= min_overlap and frac > val:
                best, val = nm[i], frac
        out.append(best)
    return np.array(out, dtype=object)


def _sign(v):
    """+1 / -1 / NaN of a sign cell (+, -, activator, repressor, a number)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower()
    if s in ('+', '+1', '1', 'activation', 'activator', 'activating', 'positive', 'up'):
        return 1.0
    if s in ('-', '-1', 'repression', 'repressor', 'repressing', 'negative', 'down', 'inhibition'):
        return -1.0
    try:
        x = float(s)
        return np.nan if x == 0 or np.isnan(x) else float(np.sign(x))
    except ValueError:
        return np.nan


def standardise(df, kind, method=None):
    """Table df of a kind of KINDS with the columns COLUMNS[kind] (aliases, defaults: score 1, sign NaN, method
    method or 'user', force False), names stripped, rows without both ends dropped."""
    cols = COLUMNS[kind]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)
    d = df.copy()
    d.columns = [ALIASES.get(str(c).strip().lower(), str(c).strip().lower()) for c in d.columns]
    d = d.loc[:, ~pd.Index(d.columns).duplicated()]
    a, b = KINDS[kind]
    if a not in d or b not in d:
        raise ValueError(f"{kind}: columns {a} and {b} needed (got {list(df.columns)})")
    out = pd.DataFrame({a: d[a].astype(str).str.strip(), b: d[b].astype(str).str.strip()})
    out['score'] = pd.to_numeric(d['score'], errors='coerce').fillna(1.0) if 'score' in d else 1.0
    if 'sign' in cols:
        out['sign'] = d['sign'].map(_sign) if 'sign' in d else np.nan
    if 'method' in d:
        m_ = d['method'].astype(str).str.strip()
        out['method'] = m_.where(~m_.isin(['', 'nan', 'None']), method or 'user')
    else:
        out['method'] = method or 'user'
    out['force'] = (d['force'].map(lambda v: str(v).strip().lower() in ('true', '1', 'yes')) if 'force' in d
                    else False)
    bad = out[a].isin(['', 'nan', 'None']) | out[b].isin(['', 'nan', 'None'])
    return out.loc[~bad, cols].reset_index(drop=True)


def read_table(path):
    """DataFrame of a csv / tsv / txt (gz or not) / parquet / feather file."""
    low = path.lower()
    if low.endswith('.parquet'):
        return pd.read_parquet(path)
    if low.endswith('.feather'):
        return pd.read_feather(path)
    sep = ',' if low.replace('.gz', '').endswith('.csv') else '\t'
    return pd.read_csv(path, sep=sep)


def _lower(df):
    return df.rename(columns={c: str(c).strip().lower() for c in df.columns})


def _infer_kind(df):
    cols = {ALIASES.get(str(c).strip().lower(), str(c).strip().lower()) for c in df.columns}
    for kind, (a, b) in KINDS.items():
        if a in cols and b in cols:
            return kind
    raise ValueError(f"cannot tell the kind of links of the columns {list(df.columns)} "
                     "(tf + peak, peak + gene or tf + gene)")


def _cistrome_tf(name):
    """TF of a SCENIC+ cistrome name (e.g. 'SOX10_direct', 'Sox10_(+)_(120r)'): the name up to its first '_', '(' or
    space."""
    return re.split(r'[_(\s]', str(name).strip(), maxsplit=1)[0]


def adapt_scenicplus(df, method='scenicplus'):
    """
    SCENIC+ outputs, recognised by their columns:
    - region-to-gene table (region, target, importance, rho; e.g. region_to_gene_adj.tsv): region -> gene, score the
      importance; links with rho < 0 dropped (an accessibility anticorrelated with the gene cannot gate it);
    - cistromes as a long table (TF or cistrome, region): TF -> region (the cistromes as an AnnData: adapt_cistromes);
    - eRegulon table (TF, Region, Gene, R2G_importance, eRegulon_name '<TF>_<+/->/<+/->' or a column regulation):
      TF -> region (sign of the TF-region relation), region -> gene (R2G importance; negative region-gene relations
      dropped), and TF -> gene (TF2G importance, sign = product of the two signs; not used by the pipeline).
    """
    d = _lower(df)
    cols = set(d.columns)
    score = lambda c: pd.to_numeric(d[c], errors='coerce') if c in d else 1.0
    if {'tf', 'region', 'gene'} <= cols:  # eRegulons
        reg = d['regulation'] if 'regulation' in d else d.get('eregulon_name', pd.Series('', index=d.index))
        pair = reg.astype(str).str.extract(r'([+-])/([+-])')
        s1, s2 = pair[0].map(_sign), pair[1].map(_sign)
        pos = ~(s2 < 0)
        return {
            'tf_peak_links': standardise(pd.DataFrame(dict(tf=d['tf'], peak=d['region'], sign=s1)), 'tf_peak_links',
                                         method),
            'peak_gene_links': standardise(pd.DataFrame(dict(peak=d['region'], gene=d['gene'],
                                                             score=score('r2g_importance')))[pos], 'peak_gene_links',
                                           method),
            'tf_gene_links': standardise(pd.DataFrame(dict(tf=d['tf'], gene=d['gene'], score=score('tf2g_importance'),
                                                           sign=s1 * s2)), 'tf_gene_links', method)}
    if 'region' in cols and cols & {'target', 'gene'}:  # region-to-gene
        gene = d['target'] if 'target' in d else d['gene']
        keep = pd.to_numeric(d['rho'], errors='coerce').fillna(0.0) >= 0 if 'rho' in d else pd.Series(True, index=d.index)
        out = pd.DataFrame(dict(peak=d['region'], gene=gene, score=score('importance')))[keep]
        return {'peak_gene_links': standardise(out, 'peak_gene_links', method)}
    if 'region' in cols and cols & {'tf', 'cistrome'}:  # cistromes, long table
        tf = d['tf'] if 'tf' in d else d['cistrome'].map(_cistrome_tf)
        return {'tf_peak_links': standardise(pd.DataFrame(dict(tf=tf, peak=d['region'])), 'tf_peak_links', method)}
    raise ValueError(f"scenicplus: region-to-gene (region, target, importance, rho), cistromes (TF, region) or "
                     f"eRegulon (TF, Region, Gene) columns expected (got {list(df.columns)})")


def adapt_cistromes(A, method='scenicplus'):
    """Cistromes of SCENIC+ as an AnnData (e.g. cistromes_direct.h5ad), regions x cistromes or cistromes x regions (the
    axis whose names are peaks 'chr:start-end' is the regions): TF -> region for each non-zero entry, the TF the
    cistrome name up to its first '_' or '('."""
    import scipy.sparse as sp
    frac = lambda names: float(np.mean([parse_peak(n) is not None for n in list(names)[:1000]])) if len(names) else 0.0
    X = sp.coo_matrix(A.X)
    if frac(A.obs_names) >= frac(A.var_names):
        regions, cis, r, c = A.obs_names, A.var_names, X.row, X.col
    else:
        regions, cis, r, c = A.var_names, A.obs_names, X.col, X.row
    nz = X.data != 0
    tfs = np.array([_cistrome_tf(n) for n in cis], dtype=object)
    out = pd.DataFrame(dict(tf=tfs[c[nz]], peak=np.asarray(regions, dtype=object)[r[nz]]))
    return {'tf_peak_links': standardise(out, 'tf_peak_links', method)}


def adapt_dictys(df, method='dictys'):
    """Dictys outputs: network as a matrix (first column the TFs, then one column per target gene, signed weights) or a
    long table (TF, target, weight), giving TF -> gene (sign and |weight|); footprints (TF, loc / region, score) giving
    TF -> region (method 'footprint')."""
    d = _lower(df)
    cols = set(d.columns)
    if cols & {'loc', 'region', 'peak'} and cols & {'tf', 'regulator', 'source'}:
        tf = next(c for c in ('tf', 'regulator', 'source') if c in d)
        pk = next(c for c in ('loc', 'region', 'peak') if c in d)
        out = pd.DataFrame(dict(tf=d[tf], peak=d[pk], score=d['score'] if 'score' in d else 1.0))
        return {'tf_peak_links': standardise(out, 'tf_peak_links', 'footprint')}
    if cols & {'tf', 'regulator', 'source'} and cols & {'target', 'gene'}:
        tf = next(c for c in ('tf', 'regulator', 'source') if c in d)
        tg = next(c for c in ('target', 'gene') if c in d)
        wc = next((c for c in ('weight', 'score', 'w', 'value') if c in d), None)
        w = pd.to_numeric(d[wc], errors='coerce') if wc else pd.Series(1.0, index=d.index)
    else:  # matrix: TFs in the first column
        m = df.set_index(df.columns[0])
        long = m.stack().reset_index()
        long.columns = ['tf', 'gene', 'w']
        long = long[pd.to_numeric(long['w'], errors='coerce').fillna(0) != 0]
        tf, tg, w, d = 'tf', 'gene', pd.to_numeric(long['w'], errors='coerce'), long
    out = pd.DataFrame(dict(tf=d[tf], gene=d[tg], score=w.abs(), sign=np.sign(w).replace(0, np.nan)))
    return {'tf_gene_links': standardise(out, 'tf_gene_links', method)}


def adapt_celloracle(df, method='celloracle'):
    """CellOracle: base GRN (peak_id, gene_short_name, one 0 / 1 column per TF) giving TF -> region and region -> gene,
    or the links of a GRN (source, target, coef_mean, p) giving TF -> gene (|coef_mean|, its sign)."""
    d = _lower(df)
    if 'peak_id' in d and 'gene_short_name' in d:
        tfs = [c for c in df.columns if str(c).strip().lower() not in ('peak_id', 'gene_short_name')]
        long = df.melt(id_vars=[c for c in df.columns if str(c).strip().lower() == 'peak_id'], value_vars=tfs,
                       var_name='tf', value_name='v')
        long = long[pd.to_numeric(long['v'], errors='coerce').fillna(0) > 0]
        pk = long.columns[0]
        return {'tf_peak_links': standardise(pd.DataFrame(dict(tf=long['tf'], peak=long[pk])), 'tf_peak_links',
                                             'motif'),
                'peak_gene_links': standardise(pd.DataFrame(dict(peak=d['peak_id'], gene=d['gene_short_name'])),
                                               'peak_gene_links', method)}
    if {'source', 'target'} <= set(d.columns):
        coef = pd.to_numeric(d['coef_mean'], errors='coerce') if 'coef_mean' in d else pd.Series(1.0, index=d.index)
        out = pd.DataFrame(dict(tf=d['source'], gene=d['target'], score=coef.abs(), sign=np.sign(coef).replace(0, np.nan)))
        return {'tf_gene_links': standardise(out, 'tf_gene_links', method)}
    raise ValueError(f"celloracle: base GRN (peak_id, gene_short_name, TFs) or links (source, target, coef_mean) "
                     f"expected (got {list(df.columns)})")


def adapt_archr(df, method='archr'):
    """ArchR peak-to-gene links (peak or seqnames / start / end, gene or geneName, Correlation): region -> gene."""
    d = _lower(df)
    if 'peak' in d:
        peak = d['peak']
    elif {'seqnames', 'start', 'end'} <= set(d.columns):
        peak = d['seqnames'].astype(str) + ':' + d['start'].astype(str) + '-' + d['end'].astype(str)
    else:
        raise ValueError(f"archr: peak or seqnames/start/end needed (got {list(df.columns)})")
    gene = d['gene'] if 'gene' in d else d['genename']
    score = pd.to_numeric(d['correlation'], errors='coerce') if 'correlation' in d else 1.0
    return {'peak_gene_links': standardise(pd.DataFrame(dict(peak=peak, gene=gene, score=score)), 'peak_gene_links',
                                           method)}


def read_link_file(path, fmt='table', method=None):
    """{kind: standardised table} of a file of links in the format fmt (FORMATS); an .h5ad file is read as the
    cistromes of SCENIC+ (adapt_cistromes)."""
    fmt = str(fmt or 'table').strip().lower()
    if path.lower().endswith('.h5ad'):
        if fmt not in ('table', 'scenicplus'):
            raise ValueError(f"link_files: an .h5ad file is read as SCENIC+ cistromes (format 'scenicplus'), not {fmt!r}")
        import anndata as ad
        return adapt_cistromes(ad.read_h5ad(path), method or 'scenicplus')
    df = read_table(path)
    if fmt == 'table':
        kind = _infer_kind(df)
        return {kind: standardise(df, kind, method)}
    adapters = dict(scenicplus=adapt_scenicplus, dictys=adapt_dictys, celloracle=adapt_celloracle, archr=adapt_archr)
    if fmt not in adapters:
        raise ValueError(f"link_files: format {fmt!r} not in {FORMATS}")
    return adapters[fmt](df, method or fmt) if method else adapters[fmt](df)


def _dedup(df, kind):
    """One row per (pair, method): highest score, sign kept when its rows agree (NaN otherwise), force if any."""
    if not len(df):
        return df
    a, b = KINDS[kind]
    g = df.groupby([a, b, 'method'], sort=False)
    out = g.agg(score=('score', 'max'), force=('force', 'any'))
    if 'sign' in df:  # vectorised: min = max over the non-NaN signs when they agree
        lo, hi = g['sign'].min(), g['sign'].max()
        out['sign'] = np.where(lo == hi, lo, np.nan)
    return out.reset_index()[COLUMNS[kind]]


def collect_links(project, peaks=None, min_overlap=0.5, verb=True):
    """
    Links of a project {kind: table} (union of Data/atac.h5ad uns, the workbook sheets peak_gene_links and
    tf_peak_links and the files of its sheet link_files, exported to cardamomOT/inputs/), the peaks matched to peaks
    (match_peaks; None: the peaks of Data/atac.h5ad), the links to no peak dropped, names of genes and TFs in upper
    case, one row per (pair, method).
    """
    from ..inputs import input_dir
    import anndata as ad
    parts = {k: [] for k in KINDS}
    atac_path = os.path.join(project, 'Data', 'atac.h5ad')
    if os.path.exists(atac_path):
        A = ad.read_h5ad(atac_path, backed='r')
        if not A.var_names.is_unique:
            dup = A.var_names[A.var_names.duplicated()].unique()
            raise ValueError(f"Data/atac.h5ad: {len(dup)} duplicated peak names (e.g. {dup[0]}); peaks must be unique")
        if peaks is None:
            peaks = list(A.var_names)
        for kind in KINDS:
            t = A.uns.get(kind)
            if t is not None:
                parts[kind].append(('Data/atac.h5ad', standardise(t if isinstance(t, pd.DataFrame)
                                                                  else pd.DataFrame(dict(t)), kind, 'h5mu')))
    inp = input_dir(project)
    for kind in KINDS:
        path = os.path.join(inp, f'{kind}.csv')
        if os.path.exists(path):
            parts[kind].append(('workbook', standardise(pd.read_csv(path), kind, 'user')))
    lf = os.path.join(inp, 'link_files.csv')
    if os.path.exists(lf):
        for _, r in pd.read_csv(lf).iterrows():
            path = str(r['path']).strip()
            if not os.path.isabs(path):
                path = os.path.join(project, 'Data', path)
            fmt = r.get('format', 'table')
            meth = r.get('method')
            meth = None if meth is None or (isinstance(meth, float) and np.isnan(meth)) or not str(meth).strip() \
                else str(meth).strip()
            for kind, t in read_link_file(path, 'table' if pd.isna(fmt) else fmt, meth).items():
                parts[kind].append((os.path.basename(path), t))
    out = {}
    for kind, (a, b) in KINDS.items():
        tabs = [t for _, t in parts[kind]]
        df = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame(columns=COLUMNS[kind])
        for c in (a, b):
            if c in ('tf', 'gene'):
                df[c] = df[c].astype(str).str.upper()
        n0 = len(df)
        if 'peak' in (a, b) and peaks is not None and n0:
            df['peak'] = match_peaks(df['peak'], peaks, min_overlap)
            df = df[df['peak'] != '']
        df = _dedup(df, kind)
        out[kind] = df.reset_index(drop=True)
        if verb and n0:
            print(f"[links] {kind}: {len(df)} links ({n0} read from " + ', '.join(sorted({s for s, _ in parts[kind]}))
                  + (f"; {n0 - len(df)} to no peak of Data/atac.h5ad or duplicated" if n0 > len(df) else "") + ")")
    return out


def strong_signs(df, quantile):
    """Signs (NaN where none) of the links df kept as signed priors: forced rows, and with quantile not None the rows
    whose score is at least its quantile within their method."""
    sign = df['sign'].astype(float).copy() if 'sign' in df else pd.Series(np.nan, index=df.index)
    keep = df['force'].astype(bool).copy()
    if quantile is not None:
        thr = df.groupby('method')['score'].transform(lambda s: s.quantile(float(quantile)))
        keep |= df['score'] >= thr
    return sign.where(keep & sign.notna())


SIGN_PRIOR = 2.0  # |value| of a signed prior in ref_network / ref_network_chrom (|v| > 1 forces the sign)


def chrom_prior(regulators, peaks, links, lit=None, depth=3, observed=None, signed_quantile=None):
    """
    Prior weights (regulators x regions) of the chromatin network (ref_network_chrom), as ref_network for the GRN:
    on a region with TFs binding it (tf_peak_links), 1 for these TFs; for any other regulator covered by the
    literature lit (LiteratureGraph, None: unused), 1 / (k + 1) when it reaches one of them by a path of at most
    depth - 1 edges (any kind; the binding is the last of depth edges), k the observed genes (observed, default the
    regulators) among its intermediates and the binding TF itself, 0 without such a path, as a TF with binding data
    that does not bind it (raised to prior_network_pen in the fit); 1 for the regulators neither covered by the
    literature nor with binding data. A region without binding TF: 1 everywhere (not covered). Signed priors:
    +-SIGN_PRIOR for the binding TFs whose link sign passes strong_signs (signed_quantile None: forced links only).
    Returns a DataFrame (index regulators in upper case, columns peaks).
    """
    regs = [str(g).upper() for g in regulators]
    peaks = [str(x) for x in peaks]
    obs = set(regs if observed is None else [str(g).upper() for g in observed])
    tp = links.get('tf_peak_links', pd.DataFrame(columns=COLUMNS['tf_peak_links']))
    with_binding = set(tp['tf'])  # TFs with binding data somewhere
    tp = tp[tp['peak'].isin(set(peaks))].copy()
    P = np.ones((len(regs), len(peaks)))
    if not len(tp):
        return pd.DataFrame(P, index=regs, columns=peaks)
    binders = tp.groupby('peak')['tf'].apply(set).to_dict()
    tfs = sorted(set(tp['tf']))
    col = {t: j for j, t in enumerate(tfs)}
    K, lit_cov = None, np.zeros(len(regs), bool)
    if lit is not None and depth > 1:
        K = lit.observed_hops(regs, depth - 1, observed=sorted(obs), targets=tfs, last='any')
        K = np.where(K >= 0, K + np.array([t in obs for t in tfs], dtype=int)[None, :], -1)  # binding TF observed
        lit_cov = lit.coverage(regs)[0]
    covered = lit_cov | np.array([g in with_binding for g in regs])
    pos = {g: i for i, g in enumerate(regs)}
    for r, pk in enumerate(peaks):
        B = binders.get(pk)
        if not B:
            continue
        w = np.where(covered, 0.0, 1.0)
        if K is not None:
            Kr = K[:, [col[t] for t in B]]
            best = np.where(Kr >= 0, Kr, np.iinfo(int).max).min(axis=1)
            w = np.where(best < np.iinfo(int).max, np.maximum(w, 1.0 / (best + 1.0)), w)
        for t in B:
            if t in pos:
                w[pos[t]] = 1.0
        P[:, r] = w
    sg = strong_signs(tp, signed_quantile)
    for (t, pk), v in zip(tp[['tf', 'peak']].itertuples(index=False), sg):
        if np.isfinite(v) and t in pos:
            P[pos[t], peaks.index(pk)] = v * SIGN_PRIOR
    return pd.DataFrame(P, index=regs, columns=peaks)


# Links in the GRN prior and in the gene selection (grn_link_edges, link_evidence, merge_grn_prior, merge_grn_links):
# not called by the pipeline (the GRN prior is the literature one, select_genes selects on the RNA only)
def grn_link_edges(genes, links, signed_quantile=None):
    """(allowed (G, G) bool, sign (G, G) in {-1, 0, 1}) of the GRN edges regulator -> target among genes supported by
    the links: tf_gene_links, and TF -> region -> gene (a TF of tf_peak_links binding a region of peak_gene_links of
    the gene); signs of the tf_gene_links passing strong_signs (signed_quantile None: forced links only)."""
    up = [str(g).upper() for g in genes]
    pos = {g: i for i, g in enumerate(up)}
    G = len(up)
    allowed, sign = np.zeros((G, G), bool), np.zeros((G, G))
    tg = links.get('tf_gene_links', pd.DataFrame(columns=COLUMNS['tf_gene_links']))
    tp = links.get('tf_peak_links', pd.DataFrame(columns=COLUMNS['tf_peak_links']))
    pg = links.get('peak_gene_links', pd.DataFrame(columns=COLUMNS['peak_gene_links']))
    via = tp[['tf', 'peak']].merge(pg[['peak', 'gene']], on='peak')[['tf', 'gene']] if len(tp) and len(pg) \
        else pd.DataFrame(columns=['tf', 'gene'])
    for t, g in pd.concat([tg[['tf', 'gene']], via]).itertuples(index=False):
        if t in pos and g in pos and t != g:
            allowed[pos[t], pos[g]] = True
    for (t, g), v in zip(tg[['tf', 'gene']].itertuples(index=False), strong_signs(tg, signed_quantile)):
        if np.isfinite(v) and t in pos and g in pos and t != g:
            sign[pos[t], pos[g]] = v
    return allowed, sign


def link_evidence(genes, links):
    """
    Binary evidence of the GRN edges regulator -> target among genes, one per method of the links, for the selection
    edge probabilities: 'binding:<method>' (a TF of tf_peak_links of that method binds a region linked to the target by
    peak_gene_links; covered pairs: its TFs x the targets with a linked region bound by some TF of the method) and
    'tf_gene:<method>' (pairs of tf_gene_links; covered: its TFs x its targets). Returns [(name, F, covered)], (G, G)
    boolean arrays.
    """
    up = [str(g).upper() for g in genes]
    pos = pd.Series(np.arange(len(up)), index=pd.Index(up)).groupby(level=0).first()
    G = len(up)
    empty = {k: pd.DataFrame(columns=COLUMNS[k]) for k in KINDS}
    pg = links.get('peak_gene_links', empty['peak_gene_links'])
    pg = pg[pg['gene'].isin(pos.index)]
    out = []

    def matrix(pairs):
        F = np.zeros((G, G), bool)
        i, j = pairs['tf'].map(pos), pairs['gene'].map(pos)
        ok = i.notna() & j.notna()
        F[i[ok].astype(int).to_numpy(), j[ok].astype(int).to_numpy()] = True
        return F

    tp = links.get('tf_peak_links', empty['tf_peak_links'])
    for m, t in tp.assign(method=tp['method'].fillna('unknown').astype(str)).groupby('method'):
        reg = np.isin(up, list(set(t['tf'])))
        tgt = np.isin(up, list(set(pg.loc[pg['peak'].isin(set(t['peak'])), 'gene'])))
        if reg.any() and tgt.any():
            out.append((f'binding:{m}', matrix(t[['tf', 'peak']].merge(pg[['peak', 'gene']], on='peak')),
                        reg[:, None] & tgt[None, :]))
    tg = links.get('tf_gene_links', empty['tf_gene_links'])
    for m, t in tg.assign(method=tg['method'].fillna('unknown').astype(str)).groupby('method'):
        reg, tgt = np.isin(up, list(set(t['tf']))), np.isin(up, list(set(t['gene'])))
        if reg.any() and tgt.any():
            out.append((f'tf_gene:{m}', matrix(t), reg[:, None] & tgt[None, :]))
    return out


def merge_grn_prior(prior, allowed, sign):
    """GRN prior (G, G) (None: no prior, every edge at 1) with the edges of the links at 1 at least (union) and their
    signed priors at +-SIGN_PRIOR."""
    P = np.ones(allowed.shape) if prior is None else np.array(prior, dtype=float)
    P = np.where(allowed & (np.abs(P) < 1.0), np.sign(np.where(P == 0, 1.0, P)), P)
    return np.where(sign != 0, sign * SIGN_PRIOR, P)


def _signed_quantile(model):
    return float(model.signed_priors_link_score_quantile) if model.signed_priors_from_link_signs else None


def _literature_of(genes, model, verb=True):
    """Literature graph of the run (literature_selection or build_prior_network), None otherwise or unavailable."""
    if not (model.literature_selection or model.build_prior_network) or int(model.literature_depth) <= 0:
        return None
    from ..inference.gene_selection import _literature
    species = str(model.species).lower()
    return _literature(genes, None if species == 'auto' else species, True,
                       str(model.literature_resources).lower(), verb)


def link_weights(pg):
    """Weights (peak, gene, w) of the peak-gene links pg (collect_links): the score of each link over the largest score
    of its method, so that the methods share one scale (1 at the strongest link of each method; 1 for every link of a
    method without positive score), then the largest over the methods of each pair. Non-positive weights are kept
    (the callers drop them)."""
    if pg is None or not len(pg):
        return pd.DataFrame(columns=['peak', 'gene', 'w'])
    s = pg['score'].astype(float).fillna(1.0)
    top = s.groupby(pg['method'].fillna('user').astype(str)).transform('max')
    w = np.where(top > 0, s / top.where(top > 0, 1.0), 1.0)
    return pg.assign(w=w).groupby(['peak', 'gene'], as_index=False)['w'].max()


def write_chrom_prior(project, genes, model, links=None, verb=True):
    """
    Prior of the chromatin network for the genes of the model (build_reference_network, multiome):
    cardamomOT/ref_network_chrom.csv = chrom_prior(the genes x the peaks selected by select_regions
    (cardamomOT/region_selection.csv), the TF-region links of the inputs (collect_links), the literature of the run);
    the modules of the mixture take the strongest prior of their peaks. Without region selection, TF-region link or
    selected peak, no prior (every regulator allowed), and the ref_network_chrom.csv of an earlier run is removed.
    Returns the prior (DataFrame) or None.
    """
    from .regions import selected_links
    out_dir = os.path.join(project, 'cardamomOT')
    os.makedirs(out_dir, exist_ok=True)
    chrom_path = os.path.join(out_dir, 'ref_network_chrom.csv')
    sel = selected_links(project)
    peaks = [] if sel is None else list(dict.fromkeys(sel.loc[sel['selected'].astype(bool), 'peak'].astype(str)))
    links = collect_links(project, verb=verb) if links is None else links
    why = ("no cardamomOT/region_selection.csv (run select_regions first)" if sel is None
           else "no selected peak" if not peaks else "no TF-region link" if not len(links['tf_peak_links']) else None)
    if why is not None:
        old = os.path.exists(chrom_path)
        if old:
            os.remove(chrom_path)
        if verb:
            print(f"[links] No prior of the chromatin network ({why}): every regulator allowed"
                  + ("; removed the ref_network_chrom.csv of an earlier run" if old else ""))
        return None
    up = [str(g).upper() for g in genes]
    lit = _literature_of(genes, model, verb)
    P = chrom_prior(up, peaks, links, lit, int(model.literature_depth), signed_quantile=_signed_quantile(model))
    P.to_csv(chrom_path)
    if verb:
        v = P.to_numpy()
        bound = np.mean(np.isin(peaks, links['tf_peak_links']['peak'].unique())) * 100
        print(f"[links] ref_network_chrom.csv: {len(up)} regulators x {P.shape[1]} selected peaks ({bound:.0f}% bound "
              f"by a TF), {np.mean(np.abs(v) > 0) * 100:.0f}% of the edges allowed, {int(np.sum(np.abs(v) > 1))} "
              f"signed priors" + ("" if lit is not None else " (no literature: regulators without binding data left "
                                                             "free)"))
    return P


def merge_grn_links(project, genes, model, links=None, verb=True):
    """Union of cardamomOT/ref_network.csv (if any) with the GRN edges of the links (grn_link_edges) and their signed
    priors; written with these only (every other edge at 1) when there is no literature prior and some signed
    prior."""
    ref_path = os.path.join(project, 'cardamomOT', 'ref_network.csv')
    links = collect_links(project, verb=False) if links is None else links
    allowed, sign = grn_link_edges(genes, links, _signed_quantile(model))
    if not allowed.any() and not sign.any():
        return
    up = [str(g).upper() for g in genes]
    prior = None
    if os.path.exists(ref_path):
        df = pd.read_csv(ref_path, index_col=0)
        df.index, df.columns = df.index.astype(str).str.upper(), df.columns.astype(str).str.upper()
        prior = df.reindex(index=up, columns=up).fillna(1.0).to_numpy()
    elif not sign.any():
        return  # no prior: the links allow edges already allowed
    P = merge_grn_prior(prior, allowed, sign)
    pd.DataFrame(P, index=up, columns=up).to_csv(ref_path)
    if verb:
        print(f"[links] ref_network.csv: {int(allowed.sum())} edges supported by the links (union with the "
              f"{'literature prior' if prior is not None else 'flat prior'}), {int((sign != 0).sum())} signed priors")
