import esm
import torch
from transformers import AutoTokenizer, EsmForProteinFolding

class embeddingESM():
    def __init__(self,esm_model, device):
        self.esm_model = esm_model
        self.device = device
        # Load ESM model for embeddings
        if self.esm_model in ["ESMfold"]:
            self.model = esm.pretrained.esmfold_v1()
        elif self.esm_model in ["ESMfold_v1"]:
            self.tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
            self.model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
        else:
            # self.model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
            self.model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            self.batch_converter = alphabet.get_batch_converter()
        self.model = self.model.to(self.device)
    
    
    def get_per_residue_embeddings(self,sequence):
        """Extract per-residue embeddings from ESM."""
        self.model.eval()

        if self.esm_model in ["ESMfold"]:
            with torch.no_grad():
                result = self.model.infer_pdb(sequence)
                coords = result['positions']  # [L, 3]
                representations = result['representations'][32]  # layer 32 embeddings [L, D]
            return representations
        elif self.esm_model in ["ESMfold_v1"]:
            tokenized_input = self.tokenizer([sequence], return_tensors="pt", add_special_tokens=False)['input_ids']
            tokenized_input = tokenized_input.to(self.device)
            with torch.no_grad():
                output = self.model(tokenized_input)
            return output
        else:

            batch_labels, batch_strs, batch_tokens = self.batch_converter([("protein", sequence)])
            batch_tokens = batch_tokens.to(self.device)

            with torch.no_grad():
                results = self.model(batch_tokens, repr_layers=[33], return_contacts=False)

            # Extract per-residue representations
            token_embeddings = results["representations"][33][0, 1:-1, :].cpu().numpy()
            # Shape: (sequence_length, 1280)
    
        return token_embeddings