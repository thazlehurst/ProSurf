import pickle
from pathlib import Path

processed_path = Path(
    "C:/Users/prctha/PycharmProjects/deepscf/data/processed/Simha_fold/Simha_fold.pickle"
)

file_pickle = open(processed_path, "rb")
processed_data = pickle.load(file_pickle)
file_pickle.close()
...
