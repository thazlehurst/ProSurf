import pickle
from pathlib import Path

import os

import pandas as pd
import torch.nn.functional as F

from deepscf.training.train_ulits import TrainConfig, EarlyStopper
from deepscf.utils.args.dataset_args import DatasetArgs
from deepscf.visualization.clustering import tsne_from_pca, plot_tsne_by_category, plot_tsne_by_value, \
    build_df_with_meta, tsne_from_pca_or_umap

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

import numpy as np
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import torch
from torch.utils.tensorboard import SummaryWriter  # Import TensorBoard

from deepscf.data.dataset import ProteinSCFDatasetProtT, collate_fn
from deepscf.models.models import *
from deepscf.models.BiLSTM import TokenAWDLSTM, build_scf_awdlstm
from deepscf.utils.args.training_args import TrainingArgs
from deepscf.utils.data_utils import process_raw_data, process_class_data, align_metadata
from deepscf.utils.embedding import embeddingESM

from deepscf import ROOT_PATH, START_TIMESTAMP, logger, LOGGING_PATH, DEVICE
from deepscf.visualization.plots import plot_distance_comparison, loss_plot
from deepscf.utils.utils import print_args, str2bool, to_dict
import time
from typing import Tuple
from argparse import ArgumentParser, Namespace
from dill.source import getsource
from typing import Optional, Callable, Dict, Any
from functools import partial
from deepscf.utils.pca_features import (
    collect_sequence_features_with_metadata, pca_fit_transform, plot_explained_variance,
    cluster_in_pca, summarize_clusters, plot_scatter_2d, embed_umap_or_tsne
)

import yaml

torch.autograd.set_detect_anomaly(True)  # better backward traces


## this script is for running on a trained model

def parse_args(printout: bool = True) -> tuple[TrainingArgs, DatasetArgs, Namespace]:
    """
    Parse command line arguments and built in parameters
    """
    parser = ArgumentParser(description="Preprocess raw scf data")
    TrainingArgs.add_args(parser)
    DatasetArgs.add_args(parser)
    # parser.add_argument('--processed-path', type=str, default=ROOT_PATH / 'data' / 'processed',
    #                     help='Path to the processed scf data')

    # Do the parsing
    args = parser.parse_args()
    if printout:
        print_args(args)

    # Instantiate the parameter holders
    training_args = TrainingArgs.from_args(args)
    dataset_args = DatasetArgs.from_args(args)
    runtime_args = Namespace(
        # processed_path=args.processed_path,
    )

    return training_args, dataset_args, runtime_args

def dual_scale_loss(pred, trend, target, mask, trend_weight=0.5):
    valid = ~mask

    # Low-pass target via Gaussian blur or simple moving average
    smoothed_target = F.avg_pool1d(target.unsqueeze(1), kernel_size=11, stride=1, padding=5).squeeze(1)

    trend_loss = F.mse_loss(trend[valid], smoothed_target[valid])
    final_loss = F.mse_loss(pred[valid], target[valid])

    return final_loss + trend_weight * trend_loss

def smooth_scf(scf, kernel_size=51):
    weight = torch.ones(1, 1, kernel_size, device=scf.device) / kernel_size
    padding = kernel_size // 2
    return F.conv1d(scf.unsqueeze(1), weight, padding=padding).squeeze(1)
def smoothness_loss(pred):
    return ((pred[:, 1:] - pred[:, :-1]) ** 2).mean()

def smoothed_mse_loss(pred, target, mask, lambda_smooth=0.01):
    base_loss = ((pred - target) ** 2)[~mask].mean()
    smooth_penalty = smoothness_loss(pred)
    return base_loss + lambda_smooth * smooth_penalty

def default_loss(beta: float) -> Callable:
    # Smooth L1 / Huber. In recent PyTorch, F.smooth_l1_loss has 'beta' arg.
    return partial(F.smooth_l1_loss, beta=beta, reduction='mean')

@torch.no_grad()
def get_all_predictions(model, loader, device):
    model.eval()
    preds_list, targets_list, names_list = [], [], []
    for (embeddings, targets, target_maks, names) in loader:
        embeddings, targets = embeddings.to(device), targets.to(device)

        # Create padding mask (1 = ignore, 0 = keep)
        mask = (embeddings.sum(dim=-1) == 0).to(device)  # Shape: (batch, seq_len)
        predictions = model(embeddings)

        for (p, t, n, m) in zip(predictions, targets, names, mask):
            preds_list.append(p[~m].detach().cpu().numpy())
            targets_list.append(t[~m].detach().cpu().numpy())
            names_list.append(n)

        ...
    # preds = torch.cat(preds_list, dim=0)
    # targets = torch.cat(targets_list, dim=0)
    # names = names_list
    return preds_list, targets_list, names_list

def main():
    training_args, dataset_args, runtime_args = parse_args()
    logger.info(f"Arguments: {training_args}")

    # Initialize TensorBoard writer
    if training_args.tensorboard:
        writer = SummaryWriter(ROOT_PATH / Path("runs/" + training_args.model + "_" + START_TIMESTAMP))

    load_path_best = ROOT_PATH / "models//best_lstm_2layer.pth"

    # 1. Load sequences
    # get sequences
    processed_path = ROOT_PATH / 'data' / 'processed' / Path(training_args.dataset_path)
    file_pickle = open(processed_path, 'rb')
    # processed_data[x] is tuple length 3
    # processed_data[x][0] : protein name
    # processed_data[x][1] : protein sequence
    # processed_data[x][2] : scf ground truth
    processed_data = pickle.load(file_pickle)
    file_pickle.close()

    # # 2. Get embeddings


    full_dataset = ProteinSCFDatasetProtT(dst_args = dataset_args, processed_data = processed_data, processed_path = processed_path, model='ProtT')

    # Define batch size
    batch_size = 2

    # Create DataLoaders
    loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    def remap_head_keys(sd: dict) -> dict:
        sd = sd.copy()
        # Old -> new
        if "head.0.weight" in sd: sd["ln.weight"] = sd.pop("head.0.weight")
        if "head.0.bias" in sd: sd["ln.bias"] = sd.pop("head.0.bias")
        if "head.3.weight" in sd: sd["out.weight"] = sd.pop("head.3.weight")
        if "head.3.bias" in sd: sd["out.bias"] = sd.pop("head.3.bias")
        # Drop any leftover 'head.*' if present
        for k in list(sd.keys()):
            if k.startswith("head."):
                sd.pop(k)
        return sd


    scf_model = SCFPredictorLSTMTokenwise(embed_dim=1024,num_layers=training_args.lstm_layers).to(DEVICE) #SCFPredictorLSTMTokenwise works ok
    checkpoint = torch.load(load_path_best, map_location=DEVICE)
    sd = remap_head_keys(checkpoint["model_state"])
    scf_model.load_state_dict(sd)
    # scf_model.load_state_dict(checkpoint["model_state"]) only use other line if not retrained

    preds, targets, names = get_all_predictions(scf_model, loader, DEVICE)

    # plot predicitons
    num_print = 10
    fig, axes = plt.subplots(num_print // 2, 2, figsize=(8, 8))
    plt.suptitle(f"model: {scf_model.__class__.__name__}")

    ax_i = 0
    if ax_i < num_print:
        while (ax_i < num_print):
            row = ax_i // 2  # Determine row (integer division)
            col = ax_i % 2  # Determine column (modulus)
            ax = axes[row, col]

            plot_distance_comparison(ax,targets[ax_i], preds[ax_i], names[ax_i], row, col, num_print // 2, 2)
            ax_i += 1
    plt.tight_layout()
    plt.savefig(LOGGING_PATH / f'Predictions.png')



    meta_data = process_class_data("D:\\deepscf_data\\dbscan_cluster_results.xlsx")
    # clustering
    X_seq, y_mean, names_seq, lengths = collect_sequence_features_with_metadata(scf_model, loader, device=DEVICE)


    # 1) PCA
    Z_seq, pca, scaler = pca_fit_transform(X_seq, n_components=30, standardize=True)
    plot_explained_variance(pca, top=30)


    # 2) Cluster in PCA space (auto-choose k)
    labels, centers, k = cluster_in_pca(Z_seq[:, :10], k=None, k_min=2, k_max=10)

    # 3) Summaries per cluster (size, mean target, mean length, examples)
    summary = summarize_clusters(labels, y_mean, lengths, names_seq, topn=3)
    for s in summary:
        print(f"Cluster {s['cluster']}: n={s['n']}, mean_target={s['mean_target']:.4f}, "
              f"mean_len={s['mean_length']:.1f}, examples={s['examples']}")

    # 4) Visuals in PCA space (PC1 vs PC2)
    # plot_scatter_2d(Z_seq[:, :2], labels, title="PCA (2D) colored by cluster", cmap="tab10")
    plot_scatter_2d(Z_seq[:, :2], y_mean, title="PCA (2D) colored by mean SCF", cmap="viridis")

    # 5) UMAP (or t-SNE fallback) on top PCs
    Z2, meth = embed_umap_or_tsne(Z_seq, n_components_use=5)#10
    plot_scatter_2d(Z2, labels, title=f"{meth} of PCA features (colored by cluster)", cmap="tab10")
    plot_scatter_2d(Z2, y_mean, title=f"{meth} of PCA features (colored by mean SCF)", cmap="plasma")

    df = pd.DataFrame({
        "name": names_seq,
        "cluster": labels,
        "pc1": Z_seq[:, 0],
        "pc2": Z_seq[:, 1],
        "mean_target": y_mean,
        "length": lengths,
    })

    # add meta data column
    df["class"] = align_metadata(names_seq, meta_data, name_col="Protein ID", value_col="Cluster")
    df_copy = df.copy()
    # colour by class
    plt.figure(figsize=(6, 5))
    for c in sorted(df["class"].dropna().unique()):
        sel = df["class"] == c
        plt.scatter(df.loc[sel, "pc1"], df.loc[sel, "pc2"], s=20, alpha=0.8, label=c)
    plt.legend()
    plt.title("PCA (Cluster)")
    plt.show()

    plt.figure(figsize=(6, 5))

    plt.scatter(
        df["pc1"],
        df["pc2"],
        c=df["length"],  # colour by length
        s=20,
        alpha=0.8,
        cmap="viridis"  # (optional) choose a colormap
    )

    plt.colorbar(label="length")
    plt.title("PCA (coloured by length)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()

    # names_seq: list[str]  (length N)
    # Z_seq: np.ndarray shape [N, d]  (your PCA sequence features)
    # meta_data: pandas DataFrame with those columns

    df = build_df_with_meta(names_seq, Z_seq, meta_data)

    plot_scatter_2d(Z2, df["Cluster"], title=f"UMAP of PCA features (colored by mean SCF)", cmap="tab10")



    Z2 = tsne_from_pca(Z_seq, n_use=20,
                       perplexity=10, #try 10, 30, 50, 100
                       learning_rate=500, #try 50-500
                       n_iter=2000, random_state=42)

    # Z2 = tsne_from_pca_or_umap(
    #     Z_seq, n_use=30, use_umap=True,
    #     umap_dim=10, umap_neighbors=50, umap_min_dist=0.05,
    #     perplexity=50, learning_rate=500, n_iter=5000
    # )

    # Categorical colour (Cluster) — ignores non-matches automatically
    plot_tsne_by_category(Z2, df, col="Cluster", title="t-SNE by Cluster", savepdf=True, savecsv=True)
    # CLuster ID, Protein name, coords

    # Numeric meta columns — each plot auto-ignores NaNs/non-matches
    for col in ["Tall Start Feature", "Tall End Feature", "Tall Middle Feature", "Multiple Tall Feature"]:
        if col in df.columns:
            plot_tsne_by_value(Z2, df, col, title=f"t-SNE by {col}")

    df['length'] = df_copy['length'].values
    plot_tsne_by_value(Z2, df, "length", title=f"t-SNE by {"length"}")


if __name__ == "__main__":
    main()