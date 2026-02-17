import hashlib
import math
import os
import pickle

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from deepscf.utils.args.dataset_args import DatasetArgs
from deepscf.utils.embedding import embeddingESM, embeddingProtT

from deepscf import ROOT_PATH, START_TIMESTAMP, logger, LOGGING_PATH, CACHE_PATH, DEVICE

# Custom collate function for padding sequences
def collate_fn(batch):
    """
    Pads variable-length sequences to the max length in a batch.
    """
    embeddings, targets, target_masks, names = zip(*batch)  # Extract lists of embeddings, targets, masks

    # Convert lists to tensors
    # embeddings = [torch.tensor(e.detach().clone(), dtype=torch.float32) for e in embeddings]
    embeddings = [e.squeeze().to(dtype=torch.float32) for e in embeddings]
    # targets = [torch.tensor(t.detach().clone(), dtype=torch.float32) for t in targets]
    targets =[t.to(dtype=torch.float32) for t in targets]
    target_masks = [m.to(dtype=torch.bool) for m in target_masks]

    # Find max sequence length in the batch
    max_len = max(e.shape[0] for e in embeddings)

    # Pad sequences to max length
    embeddings_padded = pad_sequence(embeddings, batch_first=True)  # Shape: (batch_size, max_len, 1280)
    targets_padded = pad_sequence(targets, batch_first=True)        # Shape: (batch_size, max_len, 2)
    target_masks_padded = pad_sequence(target_masks, batch_first=True)  # Shape: (batch_size, max_len)

    assert embeddings_padded.shape[1] == targets_padded.shape[1], "Embeddings and targets must have same size"
    assert embeddings_padded.shape[1] == target_masks_padded.shape[1], "Embeddings and target masks must have same size"

    return embeddings_padded, targets_padded, target_masks_padded, names


class CachedDataset(Dataset):
    def __init__(self, dst_args: DatasetArgs, cache_dir=None, processed_path = None, model=None, **params):
        if cache_dir is None:
            cache_dir = CACHE_PATH
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.dst_args = dst_args
        self.model = model


        # Generate a unique hash key from the processed path
        if processed_path is None:
            raise ValueError("processed_path is required to build a cache key")
        processed_path = os.fspath(processed_path)
        self.hash_key = hashlib.md5(processed_path.encode()).hexdigest()
        self.cache_path = os.path.join(cache_dir, f"{self.hash_key}.pkl")
        if self.dst_args.force_recache:
            logger.info(f"Forced recaching..")
            self.data = self._build_dataset(**params)
            self._save_to_cache()
        elif os.path.exists(self.cache_path):
            logger.info(f"Loading dataset from cache: {self.cache_path}")
            self.data = self._load_from_cache()
        else:
            logger.info(f"Processing dataset (no cache found)...")
            self.data = self._build_dataset(**params)
            self._save_to_cache()

    def _build_dataset(self, **params):
        # Your data loading and processing logic here
        raise NotImplementedError("Subclasses must implement _build_dataset")

    def _save_to_cache(self):
        with open(self.cache_path, "wb") as f:
            pickle.dump(self.data, f)

    def _load_from_cache(self):
        with open(self.cache_path, "rb") as f:
            return pickle.load(f)

    def __len__(self):
        return len(self.data['sequences'])

    def __getitem__(self, idx):
        # return torch.tensor(self.data['embeddings'][idx], dtype=torch.float32), torch.tensor(self.data['scf_targets'] [idx], dtype=torch.float32), self.data['protein_names'][idx]
        emb = self.data['embeddings'][idx]
        scf_target = self.data['scf_targets'][idx]
        emb_len = emb.shape[1]
        missing_target = scf_target is None or scf_target == "None"
        if missing_target:
            # Placeholder target; downstream loss should ignore it using target_mask.
            target = torch.zeros((emb_len,), dtype=torch.float32)
            target_mask = torch.zeros((emb_len,), dtype=torch.bool)
        else:
            target = torch.tensor(scf_target, dtype=torch.float32)
            target_mask = torch.ones((target.shape[0],), dtype=torch.bool)

        return emb.detach().clone().to(torch.float32), target, target_mask, \
        self.data['protein_names'][idx]
class ProteinSCFDatasetESM(CachedDataset):
    """Dataset to map per-residue ESM embeddings to SCF (n,2) targets."""

    def _build_dataset(self,processed_data: list):
        # 2. Get embeddings
        ESM = embeddingESM(self.model,DEVICE)

        # 3. Get dataSCF dataset with embeddings
        logger.info("processing sequences...")
        names = []
        sequences = []
        embeddings = []
        scf_targets = []
        self.data = {}

        # check if embeddings already exist:

        for data in tqdm(processed_data):
            name = data[0]
            sequence = data[1]
            scf = data[2]
            embedding = ESM.get_per_residue_embeddings(sequence) # ( len(sequence) x 1280)

            names.append(name)
            sequences.append(sequence)
            embeddings.append(embedding)
            scf_targets.append(scf)

        self.data['protein_names'] = names
        self.data['sequences'] = sequences
        self.data['embeddings'] = embeddings
        self.data['scf_targets'] = scf_targets

        return self.data

class ProteinSCFDatasetProtT(CachedDataset):
    """Dataset to map per-residue ProtTrans to SCF (n,2) targets."""

    def _build_dataset(self, processed_data: list):
        # 2. Get embeddings
        ProtT = embeddingProtT(DEVICE)

        # 3. Get dataSCF dataset with embeddings
        logger.info("processing sequences...")
        names = []
        sequences = []
        embeddings = []
        scf_targets = []
        self.data = {}

        # check if embeddings already exist:

        for data in tqdm(processed_data):
            name = data[3]
            sequence = data[1]
            if not isinstance(sequence,str):
                continue
            scf = data[2]
            embedding = ProtT.get_per_residue_embeddings(sequence) # gives embedding 1024 long
            ##### figure out why embedding is 1 longer than scf/sequence
            names.append(name)
            sequences.append(sequence)
            embeddings.append(embedding[0])
            scf_targets.append(scf)

        self.data['protein_names'] = names
        self.data['sequences'] = sequences
        self.data['embeddings'] = embeddings
        self.data['scf_targets'] = scf_targets

        return self.data


if __name__ == '__main__':
    # Create dataset
    dataset = ProteinSCFDatasetESM(sequences)

    # Define batch size
    batch_size = 2

    # Create DataLoader
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=batch_converter)
