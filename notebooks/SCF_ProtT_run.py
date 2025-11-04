import pickle
from pathlib import Path

import os
import torch.nn.functional as F

from deepscf.training.train_ulits import TrainConfig, EarlyStopper
from deepscf.utils.args.dataset_args import DatasetArgs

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
from deepscf.utils.data_utils import process_raw_data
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
from deepscf.utils.cluster_preds import (
    SeqFeatureCfg, ClusterCfg,
    build_sequence_embeddings_from_lists,
    cluster_sequences, plot_clusters_2d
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
    for (embeddings, targets, names) in loader:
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


    full_dataset = ProteinSCFDatasetProtT(dst_args = dataset_args, processed_data = processed_data, model='ProtT')

    # Define batch size
    batch_size = 2

    # Create DataLoaders
    loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)


    scf_model = SCFPredictorLSTMTokenwise(embed_dim=1024,num_layers=training_args.lstm_layers).to(DEVICE) #SCFPredictorLSTMTokenwise works ok
    checkpoint = torch.load(load_path_best, map_location=DEVICE)
    scf_model.load_state_dict(checkpoint["model_state"])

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


    # clustering
    # 1) Build per-sequence features (choose one)
    # A) Compact stats (good default, robust):
    # 1) Turn each sequence into a fixed-size vector
    # X = build_sequence_embeddings_from_lists(
    #     preds,
    #     SeqFeatureCfg(mode="summaries", n_quantiles=8, include_derivatives=True, include_fft_energy=True)
    # )
    X = build_sequence_embeddings_from_lists(preds, SeqFeatureCfg(mode="interp", interp_len=256, include_derivatives=True))
    # 2) Cluster (auto-picks k with silhouette when using kmeans/gmm)
    res = cluster_sequences(X, ClusterCfg(algo="kmeans", k_min=2, k_max=12, scale=True, pca_dim=50))

    print("Chosen k:", res.k)
    print("Cluster sizes:", {int(l): int((res.labels == l).sum()) for l in np.unique(res.labels)})

    # 3) Visualise
    plot_clusters_2d(res.proj2d, res.labels, title="Sequence clusters from tokenwise predictions")


if __name__ == "__main__":
    main()