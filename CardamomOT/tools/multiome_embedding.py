"""
Embeddings of the ATAC and joint RNA + ATAC data of the report (multiome), cached in cardamomOT/ like embedding_data.npz,
with the standard tools (muon, the Python port of Signac / Seurat):
- ATAC: peaks detected in at least MIN_CELLS_PEAK cells (Signac min.cells), TF-IDF of Signac (RunTFIDF method 1:
  log1p(counts / cell total x N / peak total x 1e4), muon.atac.pp.tfidf), LSI (RunSVD: N_LSI components, z-scored,
  muon.atac.tl.lsi), the first component dropped when it follows the depth (|corr with log fragments| >
  DEPTH_CORR_MAX, ArchR rule), UMAP on the first N_LSI_UMAP - 1 kept (Signac dims 2:30);
- joint: weighted nearest neighbours (Hao et al. 2021, muon.pp.neighbors, the port of Seurat FindMultiModalNeighbors)
  of the RNA PCA (embedding_data.npz) and of the ATAC LSI (dims 2:50), rows L2-normalised, WNN_K neighbours per
  modality; UMAP on the joint graph (muon.tl.umap), PHATE on its connectivities, or PCA of the two blocks ('pca').
Model stages (genes and regions of the model): blocks of equal total weight, the fragments of the regions smoothed
over the WNN_K nearest cells of the same stage in RNA (smooth_fragments: a few regions of 0 to 2 fragments otherwise
cut the cells into islands of fragment patterns), projected onto the embedding learned on the observed cells
(Embedder with feature weights).
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
from sklearn.neighbors import NearestNeighbors

from .embedding import data_embedding, embedding_name, _phate, N_NEIGHBORS, MIN_DIST

MIN_CELLS_PEAK, N_LSI, N_LSI_UMAP, DEPTH_CORR_MAX = 10, 50, 30, 0.75
WNN_K = 20
FACTOR_KEY = 'capture_factor'


def reference_capture(atac):
    """Reference capture q_ref of Data/atac.h5ad (estimate_atac_capture), else the median capture."""
    info = atac.uns.get('atac_capture', {})
    if isinstance(info, dict) and 'reference' in info:
        return float(info['reference'])
    return float(np.median(atac.obs['atac_capture'].to_numpy(float)))


def data_capture_factor(atac):
    """Capture factor q / q_ref of the observed cells (1 without obs['atac_capture'])."""
    if 'atac_capture' not in atac.obs:
        return np.ones(atac.n_obs)
    return atac.obs['atac_capture'].to_numpy(float) / reference_capture(atac)


def fragments_view(X, factor, rep, log=True):
    """Fragments as shown: / capture factor with capture_depth_for_representation (rep), raw otherwise; log1p (dense)."""
    X = np.asarray(X.toarray() if sp.issparse(X) else X, dtype=float)
    if rep:
        X = X / np.asarray(factor, dtype=float)[:, None]
    return np.log1p(X) if log else X


def smooth_fragments(F, R, k=WNN_K):
    """Fragments F (cells x regions) averaged over the k nearest cells (itself included) in the RNA features R of the
    same cells: an accessibility read on a neighbourhood, as the imputed views of Signac / ArchR."""
    k = min(int(k), len(F))
    if k <= 1:
        return np.asarray(F, dtype=float)
    idx = NearestNeighbors(n_neighbors=k).fit(R).kneighbors(R, return_distance=False)
    return np.asarray(F, dtype=float)[idx].mean(axis=1)


def _embed(P, method, seed):
    """2-D embedding of the points P (UMAP / first 2 PCs / PHATE)."""
    method = str(method).lower()
    if method == 'pca':
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=seed).fit_transform(P)
    if method == 'umap':
        from umap import UMAP
        return UMAP(n_neighbors=min(N_NEIGHBORS, len(P) - 1), min_dist=MIN_DIST, random_state=seed).fit(P).embedding_
    return _phate(P, seed)


def _cache_ok(path, obs_names, **keys):
    if not os.path.exists(path):
        return None
    E = dict(np.load(path, allow_pickle=True))
    if len(E.get('obs_names', [])) != len(obs_names) or not (E['obs_names'].astype(str) == obs_names).all():
        return None
    for k, v in keys.items():
        if k not in E or not np.array_equal(np.asarray(E[k]), np.asarray(v)):
            return None
    return E


def standard_lsi(X, n_comp=N_LSI, seed=0):
    """
    Signac / muon LSI of the fragments X (cells x peaks, sparse): peaks detected in at least MIN_CELLS_PEAK cells,
    TF-IDF (RunTFIDF method 1), SVD (RunSVD, z-scored components), the first component dropped when |corr with log
    fragments| > DEPTH_CORR_MAX. Returns (Z, dict(n_peaks, dropped, corr_depth)).
    """
    import muon as mu
    X = sp.csr_matrix(X, dtype=np.float32)
    keep = np.asarray((X > 0).sum(axis=0)).ravel() >= MIN_CELLS_PEAK
    A = ad.AnnData(X=X[:, keep])
    mu.atac.pp.tfidf(A, log_tf=False, log_idf=False, log_tfidf=True, scale_factor=1e4)
    np.random.seed(seed)  # ARPACK start of the SVD
    mu.atac.tl.lsi(A, n_comps=min(n_comp + 1, A.n_vars - 1, A.n_obs - 1))
    Z = np.asarray(A.obsm['X_lsi'], dtype=float)
    depth = np.log1p(np.asarray(X.sum(axis=1)).ravel())
    c_depth = float(np.corrcoef(Z[:, 0], depth)[0, 1]) if Z[:, 0].std() > 0 and depth.std() > 0 else 0.0
    drop = abs(c_depth) > DEPTH_CORR_MAX and Z.shape[1] > 2
    Z = Z[:, 1:] if drop else Z[:, :n_comp]
    return Z, dict(n_peaks=int(keep.sum()), dropped=bool(drop), corr_depth=c_depth)


def atac_embedding(p, seed=0, method='umap'):
    """
    Embedding of the ATAC data of every cell of Data/data.h5ad (standard_lsi of every peak of Data/atac.h5ad, UMAP on
    its first N_LSI_UMAP - 1 components). Cached in cardamomOT/embedding_atac.npz (cell names, 'emb', LSI, capture
    factor, method), reused while the cells and settings are the same. Returns (dict of arrays, obs of the RNA cells).
    """
    from ..config import harmonize_obs
    method = str(method).lower()
    obs = ad.read_h5ad(os.path.join(p, 'Data', 'data.h5ad'), backed='r').obs.copy()
    tmp = ad.AnnData(obs=obs)
    harmonize_obs(tmp)
    names = obs.index.values.astype(str)
    params = np.array([MIN_CELLS_PEAK, N_LSI, N_LSI_UMAP, DEPTH_CORR_MAX, N_NEIGHBORS, MIN_DIST, 3], dtype=float)
    cache = os.path.join(p, 'cardamomOT', 'embedding_atac.npz')
    E = _cache_ok(cache, names, method=method, params=params)
    if E is not None:
        return E, tmp.obs
    atac = ad.read_h5ad(os.path.join(p, 'Data', 'atac.h5ad'))
    missing = pd.Index(names).difference(atac.obs_names)
    if len(missing):
        raise ValueError(f"{len(missing)} cells of Data/data.h5ad without ATAC data (e.g. {missing[0]})")
    factor = data_capture_factor(atac)[atac.obs_names.get_indexer(names)]
    X = sp.csr_matrix(atac[names].X)
    Z, info = standard_lsi(X, seed=seed)
    print(f"[embedding] ATAC {embedding_name(method)} of the {len(names)} cells on {info['n_peaks']} peaks of "
          f"Data/atac.h5ad (Signac TF-IDF / LSI; cached in {cache})")
    emb = _embed(Z[:, :N_LSI_UMAP - 1], method, seed)
    corr_cap = float(np.nanmax(np.abs([np.corrcoef(Z[:, j], np.log(factor))[0, 1] if Z[:, j].std() > 0 else np.nan
                                       for j in range(Z.shape[1])]))) if np.std(factor) > 0 else 0.0
    E = dict(obs_names=names, emb=np.asarray(emb), lsi=Z, factor=factor, method=method, params=params,
             n_peaks=info['n_peaks'], dropped=info['dropped'], corr_depth=info['corr_depth'], corr_capture=corr_cap)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **E)
    return E, tmp.obs


def wnn(blocks, k=WNN_K, seed=0):
    """
    Weighted nearest neighbours (muon.pp.neighbors, Seurat FindMultiModalNeighbors) of the cells over the modalities
    blocks {name: (N, d)} (rows L2-normalised, k neighbours per modality). Returns the MuData (obsp 'wnn_distances',
    'wnn_connectivities', obs '<name>:mod_weight').
    """
    import scanpy as sc
    import mudata as md
    import muon as mu
    mods = {}
    for name, Z in blocks.items():
        A = ad.AnnData(obs=pd.DataFrame(index=pd.RangeIndex(len(Z)).astype(str)), obsm={'X_rep': np.asarray(Z, float)})
        mu.pp.l2norm(A, rep='X_rep')
        sc.pp.neighbors(A, n_neighbors=k, use_rep='X_rep', random_state=seed)
        mods[name] = A
    M = md.MuData(mods)
    mu.pp.neighbors(M, key_added='wnn', random_state=seed)
    return M


def joint_embedding(p, seed=0, depth=True, method='umap'):
    """
    Joint RNA + ATAC embedding of every cell of Data/data.h5ad: WNN (wnn) of the RNA PCA (data_embedding) and of the
    ATAC LSI (atac_embedding), then UMAP on the joint graph (muon.tl.umap), PHATE on its connectivities, or the first
    2 PCs of the two blocks ('pca'). Cached in cardamomOT/embedding_joint.npz (cell names, 'emb', 'pca' = the two
    L2-normalised blocks side by side, 'w_rna' = weight of the RNA in each cell). Returns (dict of arrays, obs).
    """
    method = str(method).lower()
    E_r, obs = data_embedding(p, seed=seed, depth=depth, method=method)
    E_a, _ = atac_embedding(p, seed=seed, method=method)
    names = E_r['obs_names'].astype(str)
    if not np.array_equal(names, E_a['obs_names'].astype(str)):
        raise ValueError('RNA and ATAC embeddings on different cells: remove cardamomOT/embedding_*.npz')
    params = np.array([WNN_K, N_NEIGHBORS, MIN_DIST, 3], dtype=float)  # 3: muon WNN
    cache = os.path.join(p, 'cardamomOT', 'embedding_joint.npz')
    E = _cache_ok(cache, names, depth=bool(E_r['depth']), method=method, params=params)
    if E is not None:
        return E, obs
    print(f"[embedding] Joint RNA + ATAC {embedding_name(method)} (WNN, muon) of the {len(names)} cells "
          f"(cached in {cache})")
    M = wnn({'rna': E_r['pca'], 'atac': E_a['lsi']}, seed=seed)
    P = np.hstack([M.mod['rna'].obsm['X_rep'], M.mod['atac'].obsm['X_rep']])
    if method == 'umap':
        import muon as mu
        mu.tl.umap(M, min_dist=MIN_DIST, random_state=seed, neighbors_key='wnn')
        emb = M.obsm['X_umap']
    elif method == 'pca':
        emb = _embed(P, method, seed)
    else:
        import phate
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            emb = phate.PHATE(knn_dist='precomputed_affinity', n_components=2, random_state=seed, verbose=0,
                              n_jobs=-1).fit_transform(M.obsp['wnn_connectivities'])
    E = dict(obs_names=names, emb=np.asarray(emb), pca=P, w_rna=M.obs['rna:mod_weight'].to_numpy(float),
             depth=bool(E_r['depth']), method=method, params=params)
    np.savez_compressed(cache, **E)
    return E, obs


def read_atac_stages(p, tag, suffix=''):
    """Fragments of the model stages (adata_atac_{traj, beta, theta, sim}<suffix>_<tag>.h5ad of check_sim_to_data, or
    with suffix '_test' of infer_test), virtual states left out as in read_model_stages: {stage: AnnData or None}."""
    names = (('Reference', 'traj'), ('NB mixture', 'beta'), ('Network', 'theta'), ('Simulation', 'sim'))
    out = {}
    for stage, name in names:
        path = os.path.join(p, 'cardamomOT', f'adata_atac_{name}{suffix}_{tag}.h5ad')
        A = ad.read_h5ad(path) if os.path.exists(path) else None
        if A is not None and 'observed' in A.obs and not A.obs['observed'].astype(bool).all():
            A = A[A.obs['observed'].astype(bool).values].copy()
        out[stage] = A
    return out


def data_atac_stage(p, obs_names, gene_names):
    """Fragments of the observed cells obs_names on the chromatin modules of the model (readouts of their member
    peaks, multiome.fragments.Fragments; gene_names: the genes of the data), with obs['capture_factor'] = q / q_ref
    (AnnData)."""
    from ..multiome.fragments import Fragments
    fr = Fragments(p, list(gene_names))
    Ym, q = fr.cells(obs_names)
    A = fr.adata(Ym, {}, q / fr.q_ref)
    A.obs_names = pd.Index([str(x) for x in obs_names])
    return A
