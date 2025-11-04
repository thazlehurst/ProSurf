import torch
import esm
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

from deepscf.data.dataset import ProteinSCFDataset

# Load ESM model
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Function to get per-residue embeddings
def get_per_residue_embeddings(sequences):
    """Extract per-residue embeddings from ESM."""
    model.eval()
    dataset = ProteinSCFDataset(sequences)
    # Define batch size
    batch_size = 2
    # Create DataLoader
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=batch_converter)

    for batch_labels, batch_strs, batch_tokens in data_loader:
        batch_tokens = batch_tokens.to(device)

        # Forward pass through ESM
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)

        # Extract per-sequence embeddings
        embeddings = results["representations"][33].mean(dim=1)  # Shape: (batch_size, 1280)



