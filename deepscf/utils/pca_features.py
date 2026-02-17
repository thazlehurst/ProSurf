# seq_pca_cluster.py
from __future__ import annotations
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# ---- optional UMAP, else t-SNE fallback ----
try:
    import umap

    _HAS_UMAP = True
except Exception:
    from sklearn.manifold import TSNE

    _HAS_UMAP = False


@torch.no_grad()
def collect_sequence_features_with_metadata(model, loader, device="cuda"):
    """
    Returns:
      X_seq : [N,H]  mean-pooled token features per sequence (post-LayerNorm)
      y_mean: [N]    mean target per sequence (valid tokens only)
      names : [N]    sequence names (from your loader)
      lengths: [N]   valid token counts per sequence
    """
    model.eval()
    X_list, y_list, names_list, len_list = [], [], [], []

    for emb, tgt, _, names in loader:
        emb = emb.to(device, non_blocking=True)  # [B,L,E]
        tgt = tgt.to(device, non_blocking=True)  # [B,L]
        B, L, _ = emb.shape

        mask_pad = emb.sum(dim=-1) == 0  # [B,L] True=PAD
        lengths = (~mask_pad).sum(dim=1)  # [B]
        lengths_list = lengths.to(torch.int64).tolist()

        # token feats + mean pool inside forward_with_features
        token_feats, _, seq_feats = model.forward_with_features(
            emb, lengths=lengths_list, pool="mean"
        )
        # seq_feats: [B,H] (mean over valid tokens)

        # mean target per sequence (valid tokens only)
        valid = ~mask_pad  # [B,L]
        denom = valid.sum(dim=1).clamp(min=1).unsqueeze(1)
        y_mean_b = (tgt.squeeze() * valid).sum(dim=1) / denom.squeeze(1)  # [B]

        X_list.append(seq_feats.detach().cpu().numpy())
        y_list.append(y_mean_b.detach().cpu().numpy())
        names_list.extend(list(names))
        len_list.extend(lengths_list)

    X_seq = (
        np.concatenate(X_list, axis=0) if X_list else np.zeros((0, 0), dtype=np.float32)
    )
    y_mean = (
        np.concatenate(y_list, axis=0) if y_list else np.zeros((0,), dtype=np.float32)
    )
    return X_seq, y_mean, names_list, np.array(len_list, dtype=np.int64)


def pca_fit_transform(X, n_components=16, standardize=True, random_state=42):
    scaler = StandardScaler() if standardize else None
    Xp = scaler.fit_transform(X) if scaler is not None else X
    pca = PCA(n_components=n_components, random_state=random_state)
    Z = pca.fit_transform(Xp)
    return Z, pca, scaler


def choose_k_by_silhouette(Z, k_min=2, k_max=10, random_state=42):
    best_k, best_sc = None, -1.0
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        lab = km.fit_predict(Z)
        sc = silhouette_score(Z, lab) if len(set(lab)) > 1 else -1.0
        if sc > best_sc:
            best_sc, best_k = sc, k
    return best_k, best_sc


def cluster_in_pca(Z, k=None, k_min=2, k_max=10, random_state=42):
    if k is None:
        k, sc = choose_k_by_silhouette(
            Z, k_min=k_min, k_max=k_max, random_state=random_state
        )
        print(f"[cluster] chosen k={k} (silhouette={sc:.3f})")
    km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    labels = km.fit_predict(Z)
    centers = km.cluster_centers_
    return labels, centers, k


def summarize_clusters(labels, y_mean, lengths, names, topn=3):
    import numpy as np

    K = int(labels.max()) + 1
    summary = []
    for k in range(K):
        idx = np.where(labels == k)[0]
        if idx.size == 0:
            continue
        mean_target = float(np.mean(y_mean[idx]))
        mean_len = float(np.mean(lengths[idx]))
        examples = [names[i] for i in idx[:topn]]
        summary.append(
            {
                "cluster": k,
                "n": int(idx.size),
                "mean_target": mean_target,
                "mean_length": mean_len,
                "examples": examples,
            }
        )
    return summary


def plot_explained_variance(pca, top=20, title="PCA: cumulative explained variance"):
    evr = pca.explained_variance_ratio_
    k = min(top, len(evr))
    xs = np.arange(1, k + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(xs, np.cumsum(evr[:k]), marker="o")
    plt.xlabel("Components")
    plt.ylabel("Cumulative explained variance")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_scatter_2d(Z2, color, title, cmap="viridis"):
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(Z2[:, 0], Z2[:, 1], c=color, s=12, alpha=0.85, cmap=cmap)
    if np.issubdtype(np.array(color).dtype, np.number):
        plt.colorbar(sc)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def embed_umap_or_tsne(Z, n_components_use=20, random_state=42):
    Z_use = Z[:, : min(n_components_use, Z.shape[1])]
    if _HAS_UMAP:
        reducer = umap.UMAP(random_state=random_state)
        return reducer.fit_transform(Z_use), "UMAP"
    else:
        Z2 = TSNE(
            n_components=2,
            perplexity=30,
            n_iter=1000,
            learning_rate="auto",
            init="pca",
            random_state=random_state,
        ).fit_transform(Z_use)
        return Z2, "t-SNE"
