import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import esm
import numpy as np

# Dummy data: Replace with real data
protein_sequences = [
    'MKTAILVLLYTAVASAL',
    'AVTQRWMVKVYAPVAPAD',
    'MLTVYQLVFLKAVFTMAQ'
]

# Simulated SCF values for each sequence (1D length = 300)
scf_values = [np.random.rand(300) for _ in protein_sequences]

# Dataset
class ProteinSCFDataset(Dataset):
    def __init__(self, sequences, scfs, alphabet):
        self.sequences = sequences
        self.scfs = scfs
        self.batch_converter = alphabet.get_batch_converter()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        scf = self.scfs[idx]
        return seq, torch.tensor(scf, dtype=torch.float32)

    def collate_fn(self, batch):
        sequences, scfs = zip(*batch)
        labels = list(zip(range(len(sequences)), sequences))
        _, _, tokens = self.batch_converter(labels)
        scfs = torch.stack(scfs)
        return tokens, scfs

# Model
class SCFPredictor(nn.Module):
    def __init__(self, esm_model, embed_dim=1280, hidden_dim=512, output_dim=300):
        super().__init__()
        self.esm_model = esm_model
        self.regressor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, tokens):
        with torch.no_grad():
            results = self.esm_model(tokens, repr_layers=[33])
            embeddings = results["representations"][33].mean(1)
        return self.regressor(embeddings)

# Load pretrained ESM model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
esm_model = esm_model.to(device)
esm_model.eval()

# Prepare dataset and dataloader
dataset = ProteinSCFDataset(protein_sequences, scf_values, alphabet)
loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=dataset.collate_fn)

# Initialize predictor model
model = SCFPredictor(esm_model).to(device)
optimizer = torch.optim.Adam(model.regressor.parameters(), lr=1e-4)
criterion = nn.MSELoss()

# Training loop
epochs = 5
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for tokens, scf_true in loader:
        tokens, scf_true = tokens.to(device), scf_true.to(device)
        optimizer.zero_grad()
        scf_pred = model(tokens)
        loss = criterion(scf_pred, scf_true)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(loader):.4f}")

# Predict example (post-training)
model.eval()
with torch.no_grad():
    tokens, scf_true = next(iter(loader))
    tokens = tokens.to(device)
    predictions = model(tokens).cpu().numpy()
    print(f"True SCF shape: {scf_true.shape}, Predicted SCF shape: {predictions.shape}")
