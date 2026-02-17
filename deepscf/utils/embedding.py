import re

import torch
from transformers import T5EncoderModel, T5Tokenizer


class embeddingProtT:
    def __init__(self, device):
        self.device = device
        self.tokenizer = T5Tokenizer.from_pretrained(
            "Rostlab/prot_t5_xl_half_uniref50-enc", do_lower_case=False
        )
        self.model = T5EncoderModel.from_pretrained(
            "Rostlab/prot_t5_xl_half_uniref50-enc"
        ).to(device)

    def get_per_residue_embeddings(self, sequences):
        if not isinstance(sequences, list):
            sequences = [sequences]
        sequences = [
            " ".join(list(re.sub(r"[UZOB]", "X", sequence))) for sequence in sequences
        ]
        ids = self.tokenizer(sequences, add_special_tokens=False, padding="longest")
        input_ids = torch.tensor(ids["input_ids"]).to(self.device)
        attention_mask = torch.tensor(ids["attention_mask"]).to(self.device)

        with torch.no_grad():
            embedding_repr = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            )

        return embedding_repr
