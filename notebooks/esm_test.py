import torch
import esm
from torch.utils.data import DataLoader

from deepscf.data.dataset import ProteinDataset
from deepscf.utils.data_utils import process_raw_data

# Load the ESM-2 model and tokenizer
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()

# Enable GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Example protein sequence
# sequence_data = [("protein1", "MSTNPKPQRKTKRNTNRRPQDVKFPGG")]
# # Tokenize the sequence
# batch_labels, batch_strs, batch_tokens = batch_converter(sequence_data)
# batch_tokens = batch_tokens.to(device)

sequences = process_raw_data("C:\\Users\\prctha\\PycharmProjects\\deepscf\\data\\raw")

dataset = ProteinDataset(sequences)

# Define batch size
batch_size = 2

# Create DataLoader
data_loader = DataLoader(
    dataset, batch_size=batch_size, shuffle=True, collate_fn=batch_converter
)

# Forward pass through the model to get embeddings
for batch_labels, batch_strs, batch_tokens in data_loader:
    batch_tokens = batch_tokens.to(device)

    # Forward pass through ESM
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=False)

    # Extract per-sequence embeddings
    embeddings = results["representations"][33].mean(dim=1)  # Shape: (batch_size, 1280)

    print(f"Batch Embedding Shape: {embeddings.shape}")  # Expected: (batch_size, 1280)

# Extract embeddings from the last layer
token_embeddings = results["representations"][33]

# Print embedding shape
print(f"Embedding shape for the protein: {token_embeddings.shape}")
