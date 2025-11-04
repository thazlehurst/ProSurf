from transformers import T5Tokenizer, T5EncoderModel
import torch
import re
from deepscf.data.dataset import ProteinSCFDatasetProtT
from deepscf import ROOT_PATH, START_TIMESTAMP, logger, LOGGING_PATH, CACHE_PATH, DEVICE
from deepscf.utils.embedding import embeddingProtT

device = DEVICE

# Load the tokenizer
tokenizer = T5Tokenizer.from_pretrained('Rostlab/prot_t5_xl_half_uniref50-enc', do_lower_case=False)

# Load the model
model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc").to(device)

# only GPUs support half-precision currently; if you want to run on CPU use full-precision (not recommended, much slower)
if device == torch.device("cpu"):
    model.to(torch.float32)

# prepare your protein sequences as a list
sequence_examples = ["PRTEINO", "SEQWENCE"]
# sequence_examples = "PRTEINO"

#
# dataset = ProteinSCFDatasetProtT(sequence_examples)
#
# print(dataset)

emb = embeddingProtT(DEVICE)
embedding = emb.get_per_residue_embeddings(sequence_examples)
print(embedding)

# # replace all rare/ambiguous amino acids by X and introduce white-space between all amino acids
# sequence_examples = [" ".join(list(re.sub(r"[UZOB]", "X", sequence))) for sequence in sequence_examples]
#
# # tokenize sequences and pad up to the longest sequence in the batch
# ids = tokenizer(sequence_examples, add_special_tokens=True, padding="longest")
#
# input_ids = torch.tensor(ids['input_ids']).to(device)
# attention_mask = torch.tensor(ids['attention_mask']).to(device)
#
# # generate embeddings
# with torch.no_grad():
#     embedding_repr = model(input_ids=input_ids, attention_mask=attention_mask)
#
# # extract residue embeddings for the first ([0,:]) sequence in the batch and remove padded & special tokens ([0,:7])
# emb_0 = embedding_repr.last_hidden_state[0,:7] # shape (7 x 1024)
# # same for the second ([1,:]) sequence but taking into account different sequence lengths ([1,:8])
# emb_1 = embedding_repr.last_hidden_state[1,:8] # shape (8 x 1024)
#
# # if you want to derive a single representation (per-protein embedding) for the whole protein
# emb_0_per_protein = emb_0.mean(dim=0) # shape (1024)
#
# print(emb_0_per_protein)


