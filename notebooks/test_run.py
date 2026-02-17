import torch
import esm
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

# Load ESM model
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()

# Enable GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model = model.to(device)


def get_per_residue_embeddings(sequence):
    """Extract per-residue embeddings from ESM."""
    model.eval()
    batch_labels, batch_strs, batch_tokens = batch_converter([("protein", sequence)])
    batch_tokens = batch_tokens.to(device)

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=False)

    # Extract per-residue representations
    token_embeddings = results["representations"][33][0, 1:-1, :].cpu().numpy()
    # Shape: (sequence_length, 1280)

    return token_embeddings


# Example sequence
sequence = "MSTNPKPQRKTKRNTNRRPQDVKFPGG"
embeddings = get_per_residue_embeddings(sequence)
print(f"Per-residue embedding shape: {embeddings.shape}")  # (seq_len, 1280)


### training


# Load dataset (example CSV: 'sequence', 'scf_distances')
df = pd.read_csv("protein_scf_data.csv")

# Convert SCF distances from string to numpy arrays
df["scf_distances"] = df["scf_distances"].apply(
    lambda x: np.array([float(i) for i in x.split()])
)

# Extract per-residue embeddings for each sequence
df["embeddings"] = df["sequence"].apply(get_per_residue_embeddings)

# Ensure embeddings and target SCF distances have the same length
df = df[
    df.apply(lambda row: len(row["embeddings"]) == len(row["scf_distances"]), axis=1)
]

print(f"Processed {len(df)} sequences.")

# Prepare feature-target pairs
X = np.vstack(df["embeddings"].values)  # Shape: (total residues, 1280)
y = np.hstack(df["scf_distances"].values)  # Shape: (total residues,)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train an MLP regressor
mlp = MLPRegressor(
    hidden_layer_sizes=(512, 256), activation="relu", max_iter=1000, random_state=42
)
mlp.fit(X_train, y_train)

# Predict on test set
y_pred = mlp.predict(X_test)

# Evaluate model performance
mse = mean_squared_error(y_test, y_pred)
print(f"Test MSE: {mse:.4f}")


### predict

# Example new sequence
new_sequence = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)

# Extract per-residue embeddings
new_embeddings = get_per_residue_embeddings(new_sequence)

# Predict SCF distances
predicted_scf = mlp.predict(new_embeddings)

# Print results
for i, value in enumerate(predicted_scf):
    print(f"Residue {i+1}: Predicted SCF Distance = {value:.4f}")
