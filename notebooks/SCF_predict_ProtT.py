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

import yaml

torch.autograd.set_detect_anomaly(True)  # better backward traces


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

def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: optim.Optimizer,
                    loss_fn: Callable, scaler: Optional[torch.cuda.amp.GradScaler],
                    device: torch.device, grad_clip_norm: Optional[float]) -> float:
    model.train()
    running = 0.0
    n = 0
    for (embeddings, targets, names) in loader:
        embeddings, targets = embeddings.to(device), targets.to(device)

        # Create padding mask (1 = ignore, 0 = keep)
        mask = (embeddings.sum(dim=-1) == 0).to(device)  # Shape: (batch, seq_len)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                predictions = model(embeddings)
                loss = loss_fn(predictions[~mask], targets[~mask])
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            predictions = model(embeddings)
            loss = loss_fn(predictions[~mask], targets[~mask])
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        bs = embeddings.shape[0] if hasattr(embeddings, 'shape') else 1
        running += loss.item() * bs
        n += bs
    return running / max(n, 1)

@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, loss_fn: Callable, device: torch.device) -> Dict[str, float]:
    model.eval()
    running = 0.0
    mae = 0.0
    n = 0
    for (embeddings, targets, names) in loader:
        embeddings, targets = embeddings.to(device), targets.to(device)

        # Create padding mask (1 = ignore, 0 = keep)
        mask = (embeddings.sum(dim=-1) == 0).to(device)  # Shape: (batch, seq_len)

        predictions = model(embeddings)
        loss = loss_fn(predictions[~mask], targets[~mask])
        # MAE for interpretability (scale-agnostic)
        mae_batch = torch.mean(torch.abs(predictions[~mask] - targets[~mask])).item()

        bs = embeddings.shape[0] if hasattr(embeddings, 'shape') else 1
        running += loss.item() * bs
        mae += mae_batch * bs
        n += bs
    return {"val_loss": running / max(n, 1), "val_mae": mae / max(n, 1)}


def main():
    training_args, dataset_args, runtime_args = parse_args()
    logger.info(f"Arguments: {training_args}")

    # Initialize TensorBoard writer
    if training_args.tensorboard:
        writer = SummaryWriter(ROOT_PATH / Path("runs/" + training_args.model + "_" + START_TIMESTAMP))

    save_path_best = ROOT_PATH / "models/ best_lstm_3layers.pth"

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

    # Split dataset into train (80%) and test (20%)
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

    # Define batch size
    batch_size = 2

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    logger.info(f"Training Samples: {len(train_dataset)}, Testing Samples: {len(test_dataset)}")
    # Training loop
    num_epochs = training_args.epochs
    logger.info(f"Number of epochs: {num_epochs}")
    logger.info(f"Using model: {training_args.model}")


    # scf_model = SCFPredictor(embed_dim=1024).to(DEVICE) #SCFPredictorLSTMTokenwise
    scf_model = SCFPredictorLSTMTokenwise(embed_dim=1024,num_layers=training_args.lstm_layers).to(DEVICE) #SCFPredictorLSTMTokenwise works ok
    # scf_model = SCFTokenBiGRU(embed_dim=1024).to(DEVICE) #SCFPredictorLSTMTokenwise works ok
    # scf_model = SCFTokenTransformer(embed_dim=1024).to(DEVICE) #SCFPredictorLSTMTokenwise
    # scf_model = SCFTokenConformerLite(embed_dim=1024).to(DEVICE) #SCFPredictorLSTMTokenwise
    # scf_model = SCFTokengMLP(embed_dim=1024).to(DEVICE) #SCFPredictorLSTMTokenwise  #runs quite well, but do it again on arc
    # scf_model = build_scf_awdlstm(embed_dim=1024).to(DEVICE)

    # criterion = nn.MSELoss()
    # criterion = F.smooth_l1_loss

    cfg = TrainConfig()
    criterion = default_loss(cfg.beta_huber)
    optimizer = optim.AdamW(scf_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=cfg.plateau_factor,
        patience=cfg.plateau_patience,
        threshold=cfg.plateau_threshold,
        cooldown=cfg.plateau_cooldown,
        min_lr=cfg.min_lr,
    )

    scaler = torch.amp.GradScaler(DEVICE) if (cfg.use_amp and DEVICE.type == "cuda") else None
    early = EarlyStopper(patience=cfg.early_patience, min_delta=cfg.early_min_delta)

    history = {"train_loss": [], "val_loss": [], "val_mae": [], "lr": []}
    best_val = float('inf')

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(scf_model, train_loader, optimizer, criterion, scaler, DEVICE, cfg.grad_clip_norm)
        metrics = validate(scf_model, test_loader, criterion, DEVICE)
        val_loss, val_mae = metrics["val_loss"], metrics["val_mae"]

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_mae)
        history["lr"].append(current_lr)

        # Save best
        if val_loss < best_val - cfg.early_min_delta:
            best_val = val_loss
            torch.save({"model_state": scf_model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "epoch": epoch,
                        "val_loss": val_loss}, save_path_best)

        preds, targets, names = get_all_predictions(scf_model, test_loader, DEVICE)

        # plot predicitons
        num_print = 10
        fig, axes = plt.subplots(num_print // 2, 2, figsize=(8, 8))
        plt.suptitle(f"Predicted vs. True SCF Epoch  {epoch}, model: {scf_model.__class__.__name__}")

        ax_i = 0
        if ax_i < num_print:
            while (ax_i < num_print):
                row = ax_i // 2  # Determine row (integer division)
                col = ax_i % 2  # Determine column (modulus)
                ax = axes[row, col]

                plot_distance_comparison(ax,targets[ax_i], preds[ax_i], names[ax_i], row, col, num_print // 2, 2)
                ax_i += 1
        plt.tight_layout()
        plt.savefig(LOGGING_PATH / f'Test_{epoch}.png')

        loss_plot(history,LOGGING_PATH / f'Loss.png')

        # Early stopping
        early.step(val_loss)
        print(
            f"Epoch {epoch:03d} | train {train_loss:.6f} | val {val_loss:.6f} | MAE {val_mae:.6f} | lr {current_lr:.2e}")
        if early.should_stop:
            print(f"Early stopping at epoch {epoch} (best val {best_val:.6f}).")
            break

    return {"history": history, "best_val_loss": best_val}

    # for epoch in range(num_epochs):
    #
    #     train_one_epoch(scf_model, train_loader, optimizer, )
    #     ## Train Phase ##
    #     scf_model.train()
    #     total_train_loss = 0.0
    #
    #     num_print = 8
    #     fig, axes = plt.subplots(num_print // 2, 2)
    #     plt.suptitle(f"TRAINING: Predicted vs. True SCF Epoch {epoch}, model: {scf_model.__class__.__name__}")
    #     ax_i = 0
    #
    #     history = {"train_loss": [], "val_loss": [], "val_mae": [], "lr": []}
    #     best_val = float('inf')

        # for batch_idx, (embeddings, targets, names) in enumerate(train_loader):
        #     embeddings, targets = embeddings.to(DEVICE), targets.to(DEVICE)
        #
        #     # Create padding mask (1 = ignore, 0 = keep)
        #     mask = (embeddings.sum(dim=-1) == 0).to(DEVICE)  # Shape: (batch, seq_len)
        #
        #
        #     # Forward pass
        #
        #     # Compute loss only on non-padded values
        #
        #     ## linear
        #     predictions = scf_model(embeddings)
        #     loss = criterion(predictions[~mask], targets[~mask])
        #
        #     total_train_loss += loss#.item()
        #
        #     # Backpropagation
        #     optimizer.zero_grad()
        #     loss.backward()
        #     optimizer.step()
        #
        #     # Log only the first batch for visualization
        #     if ax_i < num_print:
        #         j = 0
        #         while (j < batch_size) and (ax_i < num_print):
        #             row = ax_i // 2  # Determine row (integer division)
        #             col = ax_i % 2  # Determine column (modulus)
        #             ax = axes[row, col]
        #             i = ax_i % batch_size
        #             # # Convert predictions and targets to NumPy arrays
        #             pred_np = predictions[i][~mask[i]].detach().cpu().numpy()
        #             target_np = targets[i][~mask[i]].detach().cpu().numpy()
        #             # pred_np = predictions[i].cpu().numpy()
        #             # target_np = targets[i].cpu().numpy()
        #
        #             plot_distance_comparison(ax,target_np, pred_np, names[j], row, col, num_print // 2, 2)
        #             ax_i += 1
        #             j += 1
        #
        #     if training_args.tensorboard:
        #         # Log batch loss to TensorBoard
        #         writer.add_scalar("Train/Loss_per_batch", loss.item(), epoch * len(train_loader) + batch_idx)
        #
        # plt.savefig(LOGGING_PATH / f'Train_{epoch}.png')
        # if training_args.tensorboard:
        #     # Log the plot to TensorBoard
        #     writer.add_figure("Train/TRAINING: Predicted_vs_True_SCF", plt.gcf(), global_step=epoch)
        # plt.close()
        #
        # avg_train_loss = total_train_loss / len(train_loader)
        #
        # ## Test Phase ##
        # scf_model.eval()
        # val_losses = []
        # total_test_loss = 0.0
        # num_print = 8
        # fig, axes = plt.subplots(num_print // 2, 2)
        # plt.suptitle(f"Predicted vs. True SCF Epoch  {epoch}, model: {scf_model.__class__.__name__}")
        # ax_i = 0
        # with torch.no_grad():
        #     for batch_idx, (embeddings, targets, names) in enumerate(test_loader):
        #         embeddings, targets = embeddings.to(DEVICE), targets.to(DEVICE)
        #
        #         # Create padding mask
        #         mask = (embeddings.sum(dim=-1) == 0).to(DEVICE)
        #
        #         # Forward pass
        #
        #         # Compute loss only on non-padded values
        #         if training_args.model in ["Transformer","Conv"]:
        #             predictions = scf_model(embeddings, mask)
        #             loss = criterion(predictions[~mask], targets[~mask])
        #         elif training_args.model == "Dual":
        #             predictions, trend, residual = scf_model(embeddings, mask)
        #             loss = dual_scale_loss(predictions, trend, targets, mask)
        #         elif training_args.model == "Smoothed":
        #             targets = smooth_scf(targets, kernel_size=51)
        #             predictions = scf_model(embeddings)
        #             predictions = smooth_scf(predictions)
        #             loss = smoothed_mse_loss(predictions, targets, mask)
        #         else:
        #             predictions = scf_model(embeddings)#, mask)
        #             # mask_expanded = mask.unsqueeze(-1).expand_as(predictions)  # Ensure correct shape
        #             loss = criterion(predictions[~mask], targets[~mask])
        #         total_test_loss += loss.item()
        #
        #         # Log only the first batch for visualization
        #         if ax_i < num_print:
        #             j = 0
        #             while (j < batch_size) and (ax_i < num_print):
        #                 row = ax_i // 2  # Determine row (integer division)
        #                 col = ax_i % 2  # Determine column (modulus)
        #                 ax = axes[row, col]
        #                 i = ax_i % batch_size
        #                 # # Convert predictions and targets to NumPy arrays
        #                 pred_np = predictions[i][~mask[i]].cpu().numpy()
        #                 target_np = targets[i][~mask[i]].cpu().numpy()
        #                 # pred_np = predictions[i].cpu().numpy()
        #                 # target_np = targets[i].cpu().numpy()
        #
        #                 plot_distance_comparison(ax,target_np, pred_np, names[j], row, col, num_print // 2, 2)
        #                 ax_i += 1
        #                 j += 1
        #
        #
        #             first_batch_logged = True  # Ensure we only log one batch
        #         if training_args.tensorboard:
        #             writer.add_scalar("Test/Loss_per_batch", loss.item(), epoch * len(test_loader) + batch_idx)
        #
        #     plt.savefig(LOGGING_PATH / f'Test_{epoch}.png')
        #     if training_args.tensorboard:
        #         # Log the plot to TensorBoard
        #         writer.add_figure("Predicted_vs_True_SCF", plt.gcf(), global_step=epoch)
        #     plt.close()
        # avg_test_loss = total_test_loss / len(test_loader)
        #
        # if training_args.tensorboard:
        #     # Log epoch loss to TensorBoard
        #     writer.add_scalar("Train/Loss_per_epoch", avg_train_loss, epoch)
        #     writer.add_scalar("Test/Loss_per_epoch", avg_test_loss, epoch)
        #
        # val_loss = np.mean(val_losses)
        # scheduler.step(val_loss)
        #
        # # if val_loss < min_val_loss:
        # #     min_val_loss = val_loss
        # #     early_stop_count = 0
        # # else:
        # #     early_stop_count += 1
        # #
        # # if early_stop_count >= 5:
        # #     print("Early stopping!")
        # #     break
        #
        # logger.info(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}")
        # ...

    if training_args.tensorboard:
        # Close TensorBoard writer
        writer.close()

if __name__ == "__main__":
    main()