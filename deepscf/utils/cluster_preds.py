# cluster_from_lists.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence, Optional, Tuple, Dict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

try:
    import hdbscan

    _HAS_HDBSCAN = True
except Exception:
    _HAS_HDBSCAN = False


# ---------- feature builders ----------
@dataclass
class SeqFeatureCfg:
    mode: str = "summaries"  # "summaries" or "interp"
    n_quantiles: int = 8
    interp_len: int = 256
    include_derivatives: bool = True
    include_fft_energy: bool = True


def _safe(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def _seq_summaries(x: np.ndarray, cfg: SeqFeatureCfg) -> np.ndarray:
    if x.size == 0:
        base = (
            4
            + cfg.n_quantiles
            + (3 if cfg.include_derivatives else 0)
            + (1 if cfg.include_fft_energy else 0)
        )
        return np.zeros(base, dtype=np.float32)
    feats = [x.mean(), x.std(), x.min(), x.max()]
    feats += list(np.quantile(x, np.linspace(0, 1, cfg.n_quantiles, endpoint=True)))
    if cfg.include_derivatives:
        dx = np.diff(x) if x.size > 1 else np.array([0.0])
        feats += [dx.mean(), dx.std(), np.sqrt((dx**2).mean())]
    if cfg.include_fft_energy:
        X = np.fft.rfft(x - x.mean()) if x.size > 1 else np.array([0.0])
        feats += [float(np.sum(np.abs(X) ** 2) / max(1, x.size))]
    return _safe(np.asarray(feats, dtype=np.float32))


def _seq_interp(x: np.ndarray, cfg: SeqFeatureCfg) -> np.ndarray:
    m = cfg.interp_len
    if x.size == 0:
        base = m if not cfg.include_derivatives else 2 * m
        return np.zeros(base, dtype=np.float32)
    xp = np.linspace(0, 1, num=x.size)
    xq = np.linspace(0, 1, num=m)
    v = np.interp(xq, xp, x).astype(np.float32)
    if cfg.include_derivatives:
        dv = np.gradient(v).astype(np.float32)
        v = np.concatenate([v, dv], axis=0)
    return _safe(v)


def build_sequence_embeddings_from_lists(
    preds_list: List[Sequence[float] | np.ndarray], cfg: SeqFeatureCfg = SeqFeatureCfg()
) -> np.ndarray:
    """
    preds_list: list of 1D arrays/lists (variable length). If you accidentally pass 2D inner arrays
    (token *vector* embeddings), they will be averaged across the last dim first.
    returns: X [N, D_seq]
    """
    X = []
    for seq in preds_list:
        arr = np.asarray(seq)
        # If the inner entries are vectors (e.g., per-token feature vectors), reduce to scalar per token:
        if arr.ndim == 2:
            arr = arr.mean(
                axis=-1
            )  # simple reduce; swap for PCA per-token if you prefer
        arr = arr.astype(np.float32, copy=False)

        if cfg.mode == "summaries":
            v = _seq_summaries(arr, cfg)
        elif cfg.mode == "interp":
            v = _seq_interp(arr, cfg)
        else:
            raise ValueError("cfg.mode must be 'summaries' or 'interp'")
        X.append(v)
    return np.vstack(X)


# ---------- clustering ----------
@dataclass
class ClusterCfg:
    algo: str = "kmeans"  # "kmeans" | "gmm" | "hdbscan"
    k_min: int = 2
    k_max: int = 12
    gmm_cov: str = "full"
    scale: bool = True
    pca_dim: Optional[int] = None
    random_state: int = 42


@dataclass
class ClusterResult:
    Z: np.ndarray
    labels: np.ndarray
    centers: Optional[np.ndarray]
    proj2d: np.ndarray
    k: Optional[int]


def _choose_k_by_silhouette(
    Z: np.ndarray, k_min: int, k_max: int, seed: int
) -> Tuple[int, Dict[int, float]]:
    best_k, best_sc = None, -1.0
    scores = {}
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init="auto", random_state=seed)
        lab = km.fit_predict(Z)
        sc = silhouette_score(Z, lab) if len(set(lab)) > 1 else -1.0
        scores[k] = sc
        if sc > best_sc:
            best_sc, best_k = sc, k
    return best_k, scores


def cluster_sequences(X: np.ndarray, cfg: ClusterCfg) -> ClusterResult:
    Z = X.copy()
    if cfg.scale:
        Z = StandardScaler().fit_transform(Z)
    if cfg.pca_dim is not None and cfg.pca_dim < Z.shape[1]:
        Z = PCA(cfg.pca_dim, random_state=cfg.random_state).fit_transform(Z)

    centers, k = None, None
    if cfg.algo == "kmeans":
        k, _ = _choose_k_by_silhouette(Z, cfg.k_min, cfg.k_max, cfg.random_state)
        km = KMeans(n_clusters=k, n_init="auto", random_state=cfg.random_state)
        labels = km.fit_predict(Z)
        centers = km.cluster_centers_
    elif cfg.algo == "gmm":
        k, _ = _choose_k_by_silhouette(Z, cfg.k_min, cfg.k_max, cfg.random_state)
        gmm = GaussianMixture(
            n_components=k, covariance_type=cfg.gmm_cov, random_state=cfg.random_state
        )
        labels = gmm.fit_predict(Z)
        centers = gmm.means_
    elif cfg.algo == "hdbscan":
        if not _HAS_HDBSCAN:
            raise ImportError("hdbscan not installed: pip install hdbscan")
        clusterer = hdbscan.HDBSCAN(min_cluster_size=15, prediction_data=False)
        labels = clusterer.fit_predict(Z)
    else:
        raise ValueError("algo must be one of {'kmeans','gmm','hdbscan'}")

    # quick 2D PCA for plotting
    proj2d = PCA(2, random_state=cfg.random_state).fit_transform(Z)
    return ClusterResult(Z=Z, labels=labels, centers=centers, proj2d=proj2d, k=k)


# ---------- plotting ----------
def plot_clusters_2d(proj2d: np.ndarray, labels: np.ndarray, title: str = "Clusters"):
    plt.figure(figsize=(6, 5))
    for lab in np.unique(labels):
        idx = labels == lab
        name = f"cluster {lab}" if lab != -1 else "noise (-1)"
        plt.scatter(proj2d[idx, 0], proj2d[idx, 1], s=12, alpha=0.8, label=name)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
