import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from deepscf import LOGGING_PATH


# --- 1) name normalisation + left-join onto names_seq (not meta_data) ---
def _norm(n: str) -> str:
    n = str(n)
    n = n.split("/")[-1].split("\\")[-1]  # strip paths
    n = n.split(".")[0]  # strip extension
    n = n.split("_")[0]  # keep leftmost token
    return n.strip()


def _merge_key(n: str) -> str:
    # Compact ID for robust matching: remove whitespace and underscores.
    n = _norm(n)
    return n.replace(" ", "").replace("_", "")


def build_df_with_meta(names_seq, Z_seq, meta_data):
    # fix column typo if present
    if (
        "Tall End Feature" not in meta_data.columns
        and "Tell End Feature" in meta_data.columns
    ):
        meta_data = meta_data.rename(
            columns={"Tell End Feature": "Tall End Feature"}
        ).copy()

    # prepare meta mapping dicts keyed by normalised Protein ID
    meta = meta_data.copy()
    meta["Protein ID"] = (
        meta["Protein ID"].astype(str).str.replace(r"[ _]+", "", regex=True).str.strip()
    )
    meta["__norm__"] = meta["Protein ID"].map(_merge_key)
    meta = meta.drop_duplicates("__norm__", keep="first")

    # base df length == len(names_seq)
    df = pd.DataFrame({"name": names_seq})
    df["__norm__"] = df["name"].map(_merge_key)

    # left-merge (keeps all names_seq; unmatched -> NaN)
    df = df.merge(
        meta[
            [
                "__norm__",
                "Protein ID",
                "Cluster",
                "Tall Start Feature",
                "Tall End Feature",
                "Tall Middle Feature",
                "Multiple Tall Feature",
            ]
        ],
        on="__norm__",
        how="left",
    )

    # Fallback matching: handle cases where one ID is a shortened/extended version
    # of the other after normalization.
    value_cols = [
        "Protein ID",
        "Cluster",
        "Tall Start Feature",
        "Tall End Feature",
        "Tall Middle Feature",
        "Multiple Tall Feature",
    ]
    miss = df["Protein ID"].isna()
    if miss.any():
        meta_match = meta[["__norm__"] + value_cols].drop_duplicates(
            "__norm__", keep="first"
        )
        meta_keys = meta_match["__norm__"].tolist()
        meta_by_key = meta_match.set_index("__norm__")

        for i in df.index[miss]:
            key = df.at[i, "__norm__"]
            if not isinstance(key, str) or key == "":
                continue

            candidates = [
                mk
                for mk in meta_keys
                if mk.startswith(key)
                or key.startswith(mk)
                or (key in mk)
                or (mk in key)
            ]
            if not candidates:
                continue

            # Prefer closest length, then shorter candidate for deterministic tie-break.
            best = min(candidates, key=lambda mk: (abs(len(mk) - len(key)), len(mk)))
            for c in value_cols:
                df.at[i, c] = meta_by_key.at[best, c]

    df = df.drop(columns="__norm__")

    # attach first two PCs just for reference/plots
    df["pc1"] = Z_seq[:, 0]
    df["pc2"] = Z_seq[:, 1] if Z_seq.shape[1] >= 2 else 0.0
    return df


# --- 2) t-SNE on top PCs (N rows, same order as names_seq) ---
def tsne_from_pca(
    Z_seq, n_use=20, random_state=42, perplexity=30, learning_rate="auto", n_iter=1000
):
    Z_use = Z_seq[:, : min(n_use, Z_seq.shape[1])]
    Z_use = StandardScaler().fit_transform(Z_use)
    Z2 = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        learning_rate=learning_rate,
        init="pca",
        random_state=random_state,
        early_exaggeration=12.0,  # lower (8–12) = more compact clusters, higher = more separation
    ).fit_transform(Z_use)
    return Z2  # shape [N,2]


def tsne_from_pca_or_umap(
    Z_seq,
    n_use=20,
    random_state=42,
    perplexity=30,
    learning_rate="auto",
    n_iter=1000,
    use_umap=False,  # <— turn UMAP pre-compression on/off
    umap_dim=20,
    umap_neighbors=15,
    umap_min_dist=0.1,
):
    Z_use = Z_seq[:, : min(n_use, Z_seq.shape[1])]
    Z_use = StandardScaler().fit_transform(Z_use)

    if use_umap:
        try:
            import umap

            reducer = umap.UMAP(
                n_components=umap_dim,
                n_neighbors=umap_neighbors,
                min_dist=umap_min_dist,
                random_state=random_state,
            )
            Z_use = reducer.fit_transform(Z_use)  # now shape [N, umap_dim]
        except ImportError:
            print(
                "UMAP not installed; proceeding without UMAP (pip install umap-learn)"
            )

    Z2 = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        learning_rate=learning_rate,
        init="pca",
        random_state=random_state,
        early_exaggeration=12.0,
    ).fit_transform(Z_use)
    return Z2


# --- 3) Safe plotting that ignores NaNs and keeps shapes consistent ---
def plot_tsne_by_category(
    Z2, df, col="Cluster", title=None, savepdf=False, savecsv=False, csv_path=None
):
    # mask only rows that have a value for this column
    m = df[col].notna().to_numpy()  # length N
    Z2m = Z2[m]  # filtered points
    Z2names = df["name"][m]
    cats = df.loc[m, col].astype("category")
    plt.figure(figsize=(6, 5))
    cmap = plt.cm.get_cmap("tab10", len(cats.cat.categories))
    for i, cat in enumerate(cats.cat.categories):
        sel = (cats == cat).to_numpy()  # length == Z2m rows
        plt.scatter(
            Z2m[sel, 0], Z2m[sel, 1], s=18, alpha=0.85, c=[cmap(i)], label=str(cat)
        )
    plt.legend(title=col, fontsize=8)
    plt.title(title or f"t-SNE coloured by {col}")
    plt.tight_layout()
    if savepdf:
        plt.savefig(LOGGING_PATH / f"tsne_by_category_{col}.pdf")
    if savecsv:
        out_path = csv_path or (LOGGING_PATH / f"tsne_by_category_{col}.csv")
        pd.DataFrame(
            {
                "x": Z2m[:, 0],
                "y": Z2m[:, 1],
                col: cats.astype(str).to_numpy(),
                "protein": Z2names,
            }
        ).to_csv(out_path, index=False)
    plt.show()
    plt.close()


def plot_tsne_by_value(Z2, df, col, title=None, cmap="plasma"):
    vals = pd.to_numeric(df[col], errors="coerce")  # coerce bad strings -> NaN
    m = vals.notna().to_numpy()
    Z2m = Z2[m]
    vm = vals[m].to_numpy(dtype=float)
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(Z2m[:, 0], Z2m[:, 1], c=vm, s=18, alpha=0.9, cmap=cmap)
    cbar = plt.colorbar(sc)
    cbar.set_label(col)
    plt.title(title or f"t-SNE coloured by {col}")
    plt.tight_layout()
    plt.show()
