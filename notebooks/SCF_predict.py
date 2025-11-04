import pickle
from pathlib import Path

import os
import torch.nn.functional as F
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

from deepscf.data.dataset import ProteinSCFDatasetESM, collate_fn
from deepscf.models.models import TransformerSCFPredictor, LSTM_SCFPredictor, TransformerLSTM_SCFPredictor, \
    SCFTransformerRegressor, BarebonesTransformerRegressor, PerResidueMLP, SimpleHybrid, \
    RelativeTransformerSCFRegressor, ConvSCFRegressor, ESM_CNN_BiLSTM_GlobalRegressor, \
    ESM_CNN_BiLSTM_GlobalEnhancedRegressor, ESM_DualScaleSCFRegressor, GlobalSCFTrendRegressor, \
    GlobalSCFTrendMultiScaleRegressor, SCFPredictor
from deepscf.utils.args.training_args import TrainingArgs
from deepscf.utils.data_utils import process_raw_data
from deepscf.utils.embedding import embeddingESM

from deepscf import ROOT_PATH, START_TIMESTAMP, logger, LOGGING_PATH, DEVICE
from deepscf.visualization.plots import plot_distance_comparison
from deepscf.utils.utils import print_args, str2bool, to_dict
import time
from typing import Tuple
from argparse import ArgumentParser, Namespace

import yaml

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


def main():
    training_args, dataset_args, runtime_args = parse_args()
    logger.info(f"Arguments: {training_args}")

    # Initialize TensorBoard writer
    if training_args.tensorboard:
        writer = SummaryWriter(ROOT_PATH / Path("runs/" + training_args.model + "_" + START_TIMESTAMP))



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
    # ESM = embeddingESM(DEVICE)
    #
    # # 3. Get dataSCF dataset with embeddings
    # logger.info("processing sequences...")
    #
    # sequences = []
    # embeddings = []
    # scfs = []
    #
    # # check if embeddings already exist:
    #
    # for data in tqdm(processed_data):
    #     sequence = data[1]
    #     scf = data[2]
    #     embedding = ESM.get_per_residue_embeddings(sequence)
    #
    #     sequences.append(sequence)
    #     embeddings.append(embedding)
    #     scfs.append(scf)

    full_dataset = ProteinSCFDatasetESM(dst_args = dataset_args, processed_data = processed_data, esm_model=  dataset_args.esm_model)
    # full_dataset = ProteinSCFDataset(sequences, embeddings, scfs)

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
    match training_args.model:
        case "LSTM":
            scf_model = LSTM_SCFPredictor(num_layers=training_args.lstm_layers).to(DEVICE)
        case "Transformer":
            scf_model = ESM_CNN_BiLSTM_GlobalEnhancedRegressor().to(DEVICE)
            # scf_model = BarebonesTransformerRegressor().to(DEVICE)
            # scf_model = TransformerSCFPredictor().to(DEVICE)
        case "T_LSTM":
            scf_model = TransformerLSTM_SCFPredictor().to(DEVICE)
        case "Conv":
            # scf_model = ConvSCFRegressor().to(DEVICE)
            scf_model = ESM_CNN_BiLSTM_GlobalRegressor().to(DEVICE)
        case "Dual":
            scf_model = ESM_DualScaleSCFRegressor().to(DEVICE)
        case "Smoothed":
            scf_model = GlobalSCFTrendMultiScaleRegressor().to(DEVICE)
        case "New_v2":
            scf_model = SCFPredictor().to(DEVICE)
        case _:
            assert False, "unknown model"

    ##### THIS REQUIRES REWRITING SOME OF THE MODEL
    # Unfreeze the last few transformer layers
    for name, param in esm_model.named_parameters():
        if "layers.32" in name or "layers.31" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    criterion = nn.MSELoss()
    optimizer = optim.Adam(scf_model.parameters(), lr=0.001)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)

    early_stop_count = 0
    min_val_loss = float('inf')

    for epoch in range(num_epochs):
        ## Train Phase ##
        scf_model.train()
        total_train_loss = 0.0

        num_print = 8
        fig, axes = plt.subplots(num_print // 2, 2)
        plt.suptitle("TRAINING: Predicted vs. True SCF Epoch {}".format(epoch))
        ax_i = 0


        for batch_idx, (embeddings, targets, names) in enumerate(train_loader):
            embeddings, targets = embeddings.to(DEVICE), targets.to(DEVICE)

            # Create padding mask (1 = ignore, 0 = keep)
            mask = (embeddings.sum(dim=-1) == 0).to(DEVICE)  # Shape: (batch, seq_len)


            # Forward pass

            # Compute loss only on non-padded values
            if training_args.model in ["Transformer","Conv"]:
                predictions = scf_model(embeddings, mask)
                loss = criterion(predictions[~mask], targets[~mask])
            elif training_args.model == "Dual":
                predictions, trend, residual = scf_model(embeddings, mask)
                loss = dual_scale_loss(predictions, trend, targets, mask)
            elif training_args.model == "Smoothed":
                targets = smooth_scf(targets, kernel_size=51)
                predictions = scf_model(embeddings)
                predictions = smooth_scf(predictions)
                loss = smoothed_mse_loss(predictions, targets, mask)
            else:
                predictions = scf_model(embeddings)#, mask)
                # mask_expanded = mask.unsqueeze(-1).expand_as(predictions)  # Ensure correct shape
                loss = criterion(predictions[~mask], targets[~mask])
            total_train_loss += loss#.item()

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Log only the first batch for visualization
            if ax_i < num_print:
                j = 0
                while (j < batch_size) and (ax_i < num_print):
                    row = ax_i // 2  # Determine row (integer division)
                    col = ax_i % 2  # Determine column (modulus)
                    ax = axes[row, col]
                    i = ax_i % batch_size
                    # # Convert predictions and targets to NumPy arrays
                    pred_np = predictions[i][~mask[i]].detach().cpu().numpy()
                    target_np = targets[i][~mask[i]].detach().cpu().numpy()
                    # pred_np = predictions[i].cpu().numpy()
                    # target_np = targets[i].cpu().numpy()

                    plot_distance_comparison(ax,target_np, pred_np, names[j], row, col, num_print // 2, 2)
                    ax_i += 1
                    j += 1

            if training_args.tensorboard:
                # Log batch loss to TensorBoard
                writer.add_scalar("Train/Loss_per_batch", loss.item(), epoch * len(train_loader) + batch_idx)

        plt.savefig(LOGGING_PATH / f'Train_{epoch}.png')
        if training_args.tensorboard:
            # Log the plot to TensorBoard
            writer.add_figure("Train/TRAINING: Predicted_vs_True_SCF", plt.gcf(), global_step=epoch)
        plt.close()

        avg_train_loss = total_train_loss / len(train_loader)

        ## Test Phase ##
        scf_model.eval()
        val_losses = []
        total_test_loss = 0.0
        num_print = 8
        fig, axes = plt.subplots(num_print // 2, 2)
        plt.suptitle("Predicted vs. True SCF Epoch {}".format(epoch))
        ax_i = 0
        with torch.no_grad():
            for batch_idx, (embeddings, targets, names) in enumerate(test_loader):
                embeddings, targets = embeddings.to(DEVICE), targets.to(DEVICE)

                # Create padding mask
                mask = (embeddings.sum(dim=-1) == 0).to(DEVICE)

                # Forward pass

                # Compute loss only on non-padded values
                if training_args.model in ["Transformer","Conv"]:
                    predictions = scf_model(embeddings, mask)
                    loss = criterion(predictions[~mask], targets[~mask])
                elif training_args.model == "Dual":
                    predictions, trend, residual = scf_model(embeddings, mask)
                    loss = dual_scale_loss(predictions, trend, targets, mask)
                elif training_args.model == "Smoothed":
                    targets = smooth_scf(targets, kernel_size=51)
                    predictions = scf_model(embeddings)
                    predictions = smooth_scf(predictions)
                    loss = smoothed_mse_loss(predictions, targets, mask)
                else:
                    predictions = scf_model(embeddings)#, mask)
                    # mask_expanded = mask.unsqueeze(-1).expand_as(predictions)  # Ensure correct shape
                    loss = criterion(predictions[~mask], targets[~mask])
                total_test_loss += loss.item()

                # Log only the first batch for visualization
                if ax_i < num_print:
                    j = 0
                    while (j < batch_size) and (ax_i < num_print):
                        row = ax_i // 2  # Determine row (integer division)
                        col = ax_i % 2  # Determine column (modulus)
                        ax = axes[row, col]
                        i = ax_i % batch_size
                        # # Convert predictions and targets to NumPy arrays
                        pred_np = predictions[i][~mask[i]].cpu().numpy()
                        target_np = targets[i][~mask[i]].cpu().numpy()
                        # pred_np = predictions[i].cpu().numpy()
                        # target_np = targets[i].cpu().numpy()

                        plot_distance_comparison(ax,target_np, pred_np, names[j], row, col, num_print // 2, 2)
                        ax_i += 1
                        j += 1


                    first_batch_logged = True  # Ensure we only log one batch
                if training_args.tensorboard:
                    writer.add_scalar("Test/Loss_per_batch", loss.item(), epoch * len(test_loader) + batch_idx)

            plt.savefig(LOGGING_PATH / f'Test_{epoch}.png')
            if training_args.tensorboard:
                # Log the plot to TensorBoard
                writer.add_figure("Predicted_vs_True_SCF", plt.gcf(), global_step=epoch)
            plt.close()
        avg_test_loss = total_test_loss / len(test_loader)

        if training_args.tensorboard:
            # Log epoch loss to TensorBoard
            writer.add_scalar("Train/Loss_per_epoch", avg_train_loss, epoch)
            writer.add_scalar("Test/Loss_per_epoch", avg_test_loss, epoch)

        val_loss = np.mean(val_losses)
        scheduler.step(val_loss)

        # if val_loss < min_val_loss:
        #     min_val_loss = val_loss
        #     early_stop_count = 0
        # else:
        #     early_stop_count += 1
        #
        # if early_stop_count >= 5:
        #     print("Early stopping!")
        #     break

        logger.info(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}")
        ...

    if training_args.tensorboard:
        # Close TensorBoard writer
        writer.close()

if __name__ == "__main__":
    main()