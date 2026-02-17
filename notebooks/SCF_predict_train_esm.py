# ruff: noqa: E402
import pickle
from pathlib import Path

import os
from deepscf.utils.args.dataset_args import DatasetArgs

"""
This version is a bit different as it unfreezes the last 3 layers of esm to do the additional trianing
"""

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

import numpy as np
from matplotlib import pyplot as plt
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split

import torch
from torch.utils.tensorboard import SummaryWriter  # Import TensorBoard
import esm

# from deepscf.data.dataset import ProteinSCFDataset, collate_fn
# from deepscf.models.models import TransformerSCFPredictor, LSTM_SCFPredictor, TransformerLSTM_SCFPredictor, \
#     SCFTransformerRegressor, BarebonesTransformerRegressor, PerResidueMLP, SimpleHybrid, \
#     RelativeTransformerSCFRegressor, ConvSCFRegressor, ESM_CNN_BiLSTM_GlobalRegressor, \
#     ESM_CNN_BiLSTM_GlobalEnhancedRegressor, ESM_DualScaleSCFRegressor, GlobalSCFTrendRegressor, \
#     GlobalSCFTrendMultiScaleRegressor, SCFPredictor
from deepscf.utils.args.training_args import TrainingArgs

from deepscf import ROOT_PATH, START_TIMESTAMP, logger, LOGGING_PATH, DEVICE
from deepscf.visualization.plots import plot_distance_comparison
from deepscf.utils.utils import print_args
from argparse import ArgumentParser, Namespace


from torch.utils.data import Dataset


# Dataset
class ProteinSCFDataset(Dataset):
    def __init__(self, sequences, scfs, alphabet):
        self.sequences = sequences
        self.scfs = scfs
        self.batch_converter = alphabet.get_batch_converter()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], torch.tensor(self.scfs[idx], dtype=torch.float32)

    def collate_fn(self, batch):
        sequences, scfs = zip(*batch)
        labels = list(zip(range(len(sequences)), sequences))
        _, _, tokens = self.batch_converter(labels)

        # Pad SCF values to max length
        max_len = tokens.size(1)
        padded_scfs = torch.zeros(len(scfs), max_len)
        mask = torch.ones(len(scfs), max_len)  # Initialize mask as padding (1)

        for i, scf in enumerate(scfs):
            length = len(scf)
            padded_scfs[i, :length] = scf
            mask[i, :length] = 0  # 0 indicates valid positions, 1 indicates padding

        return tokens, padded_scfs, mask


class SCFSeqPredictor(nn.Module):
    def __init__(self, esm_model, embed_dim=1280, hidden_dim=512):
        super().__init__()
        self.esm_model = esm_model
        self.regressor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Predict SCF value per position
        )

    def forward(self, tokens):
        with torch.no_grad():
            results = self.esm_model(tokens, repr_layers=[33], return_contacts=False)
            embeddings = results["representations"][33]  # [batch, seq_len, embed_dim]
        scf_pred = self.regressor(embeddings).squeeze(-1)  # [batch, seq_len]
        return scf_pred


def masked_mse_loss(pred, target, mask):
    valid_mask = (mask == 0).float()
    loss = ((pred - target) ** 2) * valid_mask
    return loss.sum() / valid_mask.sum()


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


def main():
    training_args, dataset_args, runtime_args = parse_args()
    logger.info(f"Arguments: {training_args}")
    training_args.model = "ESM_fine_tuning"
    # Initialize TensorBoard writer
    if training_args.tensorboard:
        writer = SummaryWriter(
            ROOT_PATH / Path("runs/" + training_args.model + "_" + START_TIMESTAMP)
        )

    # 1. Load sequences
    # get sequences
    processed_path = ROOT_PATH / "data" / "processed" / Path(training_args.dataset_path)
    file_pickle = open(processed_path, "rb")
    # processed_data[x] is tuple length 3
    # processed_data[x][0] : protein name
    # processed_data[x][1] : protein sequence
    # processed_data[x][2] : scf ground truth
    processed_data = pickle.load(file_pickle)
    file_pickle.close()

    # 2. Get embeddings
    # Load pretrained ESM model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model = esm_model.to(device)
    esm_model.eval()

    # Prepare dataset and dataloader
    logger.info("processing sequences...")
    sequences = [x[1] for x in processed_data]
    scfs = [x[2] for x in processed_data]
    dataset = ProteinSCFDataset(sequences, scfs, alphabet)

    # Split dataset into train (80%) and test (20%)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    # Define batch size
    batch_size = 1

    # Create DataLoaders
    train_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate_fn
    )
    test_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate_fn
    )

    logger.info(
        f"Training Samples: {len(train_dataset)}, Testing Samples: {len(test_dataset)}"
    )
    # Training loop
    num_epochs = training_args.epochs
    logger.info(f"Number of epochs: {num_epochs}")
    logger.info(f"Using model: {training_args.model}")
    scf_model = SCFSeqPredictor(esm_model).to(device)

    ##### THIS REQUIRES REWRITING SOME OF THE MODEL
    # Unfreeze the last few transformer layers
    for name, param in esm_model.named_parameters():
        if "layers.32" in name or "layers.31" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, scf_model.parameters()), lr=1e-5
    )
    scheduler = ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=3)

    for epoch in range(num_epochs):
        ## Train Phase ##
        scf_model.train()
        total_train_loss = 0.0

        num_print = 8
        fig, axes = plt.subplots(num_print // 2, 2)
        plt.suptitle("TRAINING: Predicted vs. True SCF Epoch {}".format(epoch))
        ax_i = 0

        for batch_idx, (tokens, scf_true, mask) in enumerate(train_loader):
            tokens, scf_true, mask = (
                tokens.to(DEVICE),
                scf_true.to(DEVICE),
                mask.to(DEVICE),
            )
            # Create padding mask (1 = ignore, 0 = keep)
            # Forward pass
            scf_pred = scf_model(tokens)
            # Compute loss only on non-padded values
            loss = masked_mse_loss(scf_pred, scf_true, mask)
            loss.backward()

            # Backpropagation
            # optimizer.zero_grad()
            optimizer.step()
            total_train_loss += loss.item()

            # Log only the first batch for visualization
            if ax_i < num_print:
                j = 0
                while (j < batch_size) and (ax_i < num_print):
                    row = ax_i // 2  # Determine row (integer division)
                    col = ax_i % 2  # Determine column (modulus)
                    ax = axes[row, col]
                    i = ax_i % batch_size
                    # # Convert predictions and targets to NumPy arrays
                    pred_np = scf_pred[i][~mask[i].bool()].detach().cpu().numpy()
                    target_np = scf_true[i][~mask[i].bool()].detach().cpu().numpy()
                    # pred_np = predictions[i].cpu().numpy()
                    # target_np = targets[i].cpu().numpy()

                    plot_distance_comparison(
                        ax, target_np, pred_np, "", row, col, num_print // 2, 2
                    )
                    ax_i += 1
                    j += 1

            if training_args.tensorboard:
                # Log batch loss to TensorBoard
                writer.add_scalar(
                    "Train/Loss_per_batch",
                    loss.item(),
                    epoch * len(train_loader) + batch_idx,
                )

        plt.savefig(LOGGING_PATH / f"Train_{epoch}.png")
        if training_args.tensorboard:
            # Log the plot to TensorBoard
            writer.add_figure(
                "Train/TRAINING: Predicted_vs_True_SCF", plt.gcf(), global_step=epoch
            )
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
            for batch_idx, (tokens, scf_true, mask) in enumerate(test_loader):
                tokens, scf_true, mask = (
                    tokens.to(DEVICE),
                    scf_true.to(DEVICE),
                    mask.to(DEVICE),
                )

                # Forward pass
                scf_pred = scf_model(tokens)
                # Compute loss only on non-padded values
                loss = masked_mse_loss(scf_pred, scf_true, mask)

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
                        pred_np = scf_pred[i][~mask[i].bool()].cpu().numpy()
                        target_np = scf_true[i][~mask[i].bool()].cpu().numpy()
                        # pred_np = predictions[i].cpu().numpy()
                        # target_np = targets[i].cpu().numpy()

                        plot_distance_comparison(
                            ax, target_np, pred_np, "", row, col, num_print // 2, 2
                        )
                        ax_i += 1
                        j += 1

                if training_args.tensorboard:
                    writer.add_scalar(
                        "Test/Loss_per_batch",
                        loss.item(),
                        epoch * len(test_loader) + batch_idx,
                    )

            plt.savefig(LOGGING_PATH / f"Test_{epoch}.png")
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

        logger.info(
            f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}"
        )
        ...

    if training_args.tensorboard:
        # Close TensorBoard writer
        writer.close()


if __name__ == "__main__":
    main()
