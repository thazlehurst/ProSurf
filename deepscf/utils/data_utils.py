import pickle
from pathlib import Path
import numpy as np
import pandas as pd

from deepscf import ROOT_PATH, logger

# ROOT_PATH = Path(__file__).parent.parent.parent


def _read_fasta_records(fasta_path: Path):
    records = []
    current_header = None
    seq_chunks = []

    with fasta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    records.append(
                        {
                            "id": current_header.split()[0],
                            "description": current_header,
                            "sequence": "".join(seq_chunks),
                        }
                    )
                current_header = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line)

    if current_header is not None:
        records.append(
            {
                "id": current_header.split()[0],
                "description": current_header,
                "sequence": "".join(seq_chunks),
            }
        )

    return records


def check_and_load_single_xlsx_and_fasta(raw_data_folder):
    raw_data_folder = Path(raw_data_folder)
    if not raw_data_folder.exists():
        raise FileNotFoundError(f"raw_data_folder does not exist: {raw_data_folder}")
    if not raw_data_folder.is_dir():
        raise NotADirectoryError(
            f"raw_data_folder is not a directory: {raw_data_folder}"
        )

    xlsx_files = list(raw_data_folder.glob("*.xlsx"))
    fasta_files = list(raw_data_folder.glob("*.fasta"))

    if len(xlsx_files) != 1 or len(fasta_files) != 1:
        raise ValueError(
            f"Expected exactly one .xlsx and one .fasta in {raw_data_folder}. "
            f"Found {len(xlsx_files)} .xlsx and {len(fasta_files)} .fasta."
        )

    xlsx_file = xlsx_files[0]
    fasta_file = fasta_files[0]

    df = pd.read_excel(xlsx_file)
    fasta_records = _read_fasta_records(fasta_file)

    return df, fasta_records, xlsx_file, fasta_file


def add_fasta_sequence_column(
    df,
    fasta_records,
    description_col="FASTA_Original_Description",
    output_col="FASTA_Sequence",
):
    if description_col not in df.columns:
        raise KeyError(f"Missing required column: {description_col}")

    description_to_sequence = {
        rec["description"]: rec["sequence"] for rec in fasta_records
    }
    df[output_col] = df[description_col].map(description_to_sequence)
    return df


def process_raw_data(raw_data_folder, cache_path="cached_data.pkl"):
    """
    Recursively searches for subdirectories in raw_data_folder, extracts data from .txt and .dist files,
    and matches it with entries in final_df.

    :param raw_data_folder: Path to the main raw data directory.
    :param final_df: DataFrame containing extracted data to match against.
    :return: A list of dictionaries containing extracted and matched data.
    """
    if cache_path is None:
        cache_file = "cached_data.pkl"
        cache_path = ROOT_PATH / Path("data/processed") / Path(cache_file)
    else:
        cache_path = Path(cache_path)

    i = [0, 0]

    # Load cache if it exists
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            print("Loading cached data...")
            return pickle.load(f)

    raw_data_folder = Path(raw_data_folder)
    results = []

    final_df = extract_dataset(raw_data_folder)

    # Recursively find all subdirectories
    for sub_dir in raw_data_folder.glob("**/"):  # Search all subdirectories
        if not sub_dir.is_dir():
            continue  # Skip if not a directory

        # Find the .txt and .dist files in the subdirectory
        txt_files = [
            f for f in sub_dir.glob("*.txt") if f.name.lower() != "template.txt"
        ]
        dist_files = list(sub_dir.glob("*.dist"))

        if len(txt_files) != 1 or len(dist_files) != 1:
            print(f"Skipping {sub_dir}, requires exactly one .txt and one .dist file.")
            i[1] += 1
            continue

        txt_file = txt_files[0]
        dist_file = dist_files[0]

        protein = txt_file.stem
        # Extract data from .txt file
        # protein, organism = extract_protein_organism(txt_file)
        #
        # if protein is None or organism is None:
        #     print(f"Skipping {sub_dir}, could not extract protein/organism data.")
        #     i[1] += 1
        #     continue

        # Extract data from .dist file
        dist_data = extract_dist_data_np(dist_file)

        if dist_data.size == 0:
            print(f"Skipping {sub_dir}, .dist file has no valid data.")
            i[1] += 1
            continue

        # Find matching row in final_df based on Protein Name
        # matched_entry = final_df[final_df['Protein ID'].apply(lambda x: protein.startswith(x))]
        # matched_entry = final_df[final_df['Protein names'].str.strip().str[:49] == protein.strip()[:49]]
        matched_entry = final_df[
            final_df["Identifier"].str.strip().str[:49] == protein.strip()[:49]
        ]

        if matched_entry.empty:
            matched_entry = final_df[
                final_df["Identifier"].str.strip().str[:49]
                == final_df["Protein ID"] + "_" + protein.strip()[:49]
            ]
            if matched_entry.empty:
                print(f"No match found in final_df for Protein: {protein}")
                i[1] += 1
                continue

        # Extract Protein Name and Sequence
        protein_name = matched_entry.iloc[0]["Organism Name"]
        sequence = matched_entry.iloc[0]["Sequence"]
        scf = np.array(dist_data[:, 1])
        protein_id = matched_entry.iloc[0]["Identifier"]

        if len(sequence) != len(scf):
            print("Sequence length mismatch")
            i[1] += 1
            continue

        # Append the tuple (Protein Name, Sequence)
        i[0] += 1
        results.append((protein_name, sequence, scf, protein_id))
        print(f"processed {protein_id}")

    # Open a file and use dump()
    with open(cache_path, "wb") as f:
        # A new file will be created
        pickle.dump(results, f)

    logger.info(f"Processed {i[0]} proteins and skipped {i[1]} proteins.")
    return results


def extract_dataset(raw_path):

    raw_path = Path(raw_path)

    # 1. look for all excel files

    # Define the columns to extract
    # columns_to_extract = ['Protein ID', 'Organism Name', 'Sequence']
    columns_to_extract = ["Identifier", "Protein ID", "Organism Name", "Sequence"]

    # Initialize an empty list to store DataFrames
    data_frames = []

    # Loop through all Excel files in the folder
    for file in raw_path.glob("*.xlsx"):  # Adjust extension if necessary
        try:
            # Read the Excel file
            df = pd.read_excel(file, usecols=columns_to_extract)

            # Append to the list
            data_frames.append(df)
        except Exception as e:
            print(f"Error processing {file}: {e}")

    # Concatenate all DataFrames
    if data_frames:
        final_df = pd.concat(data_frames, ignore_index=True)
        print("Successfully combined all data!")
    else:
        final_df = pd.DataFrame(columns=columns_to_extract)
        print("No valid data found!")

    # remove |
    final_df["Protein ID"] = final_df["Protein ID"].str.replace("|", "", regex=False)

    return final_df

    # 2. get protein name
    # 3. look up protein on refprot90
    # 4. get the .dist file and find the corresponding protein name (which is in the text file in the corresponding folder)
    # 5. get column 1 and 3. 1 is the amino acid number, and 3 is distance from the plate.


def extract_protein_organism(read_txt_name):
    """
    Reads the given text file and extracts the values after "Protein: " and "Organism: "
    from the first two lines.

    :param read_txt_name: Path to the text file.
    :return: A tuple (protein_name, organism_name), or (None, None) if an error occurs.
    """
    try:
        # Open the file and read the first two lines
        with Path(read_txt_name).open("r", encoding="utf-8") as file:
            lines = [
                file.readline().strip(),
                file.readline().strip(),
            ]  # Read only first two lines

        # Extract values after "Protein: " and "Organism: "
        protein_name = (
            lines[0].replace("Protein name: ", "", 1)
            if lines[0].startswith("Protein name: ")
            else None
        )
        organism_name = (
            lines[1].replace("Organism: ", "", 1)
            if lines[1].startswith("Organism: ")
            else None
        )
        return protein_name, organism_name
    except Exception as e:
        print(f"Error reading file {read_txt_name}: {e}")
        return None, None  # Return None in case of an error


def extract_dist_data_np(dist_file_path):
    """
    Extracts the first and third columns from a .dist file, starting from the 4th line,
    and returns them as a NumPy array.

    :param dist_file_path: Path to the .dist file.
    :return: A NumPy array with two columns: ['Amino Acid Number', 'Distance'].
    """
    try:
        # Read the file, skipping the first 3 lines
        with Path(dist_file_path).open("r", encoding="utf-8") as file:
            lines = file.readlines()[3:]  # Skip first three lines

        # Process data into a list of tuples
        data = []
        for line in lines:
            parts = line.strip().split()  # Split by whitespace
            if len(parts) >= 3:  # Ensure at least three columns exist
                data.append(
                    (float(parts[0]), float(parts[2]))
                )  # Convert to float if numerical

        # Convert to NumPy array
        return np.array(data, dtype=float)

    except Exception as e:
        print(f"Error processing {dist_file_path}: {e}")
        return np.empty((0, 2))  # Return an empty NumPy array if an error occurs


def process_class_data(raw_data_path):
    """
    :param raw_data_path: Path to the raw data.
    :param final_df: DataFrame containing extracted data to match against.
    :return: A list of dictionaries containing extracted and matched data.
    """

    # Read only the desired columns
    columns_to_read = [
        "Protein ID",
        "Cluster",
        "Tall Start Feature",
        "Tall End Feature",
        "Tall Middle Feature",
        "Multiple Tall Feature",
    ]

    # Load the Excel file (reads first sheet by default)
    df = pd.read_excel(raw_data_path, usecols=columns_to_read)

    return df


def align_metadata(names_seq, meta_data, name_col="Protein ID", value_col="Cluster"):
    """
    Aligns metadata values to the list of names_seq.
    Returns an array of same length as names_seq, with matched meta-data values
    (NaN if not found).
    """
    # Build mapping dict from meta_data
    mapping = dict(zip(meta_data[name_col], meta_data[value_col]))

    # Map each name (NaN if not found)
    aligned_values = [mapping.get(n, np.nan) for n in names_seq]
    return np.array(aligned_values, dtype=object)


def process_formated_data(raw_data_folder, cache_path="cached_data.pkl"):
    # Open a file and use dump()
    if cache_path is None:
        cache_file = "cached_data.pkl"
        cache_path = ROOT_PATH / Path("data/processed") / Path(cache_file)
    else:
        cache_path = Path(cache_path)

    # Load cache if it exists
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            print("Loading cached data...")
            return pickle.load(f)

    df, fasta_records, _, _ = check_and_load_single_xlsx_and_fasta(raw_data_folder)
    df = add_fasta_sequence_column(df, fasta_records)
    results = []
    for _, row in df.iterrows():
        protein_name = row["FASTA_Original_Description"]
        sequence = row["FASTA_Sequence"]
        scf = None
        protein_id = row["Matched_Key"]
        results.append((protein_name, sequence, scf, protein_id))

    # Open a file and use dump()
    with open(cache_path, "wb") as f:
        # A new file will be created
        pickle.dump(results, f)

    return results


if __name__ == "__main__":
    # process_class_data("D:\\deepscf_data\\dbscan_cluster_results.xlsx")
    process_formated_data(
        "C:\\Users\\prctha\\CODERepository\\deepscf\\data\\Tom_clustering"
    )
    # process_raw_data("C:\\Users\\prctha\\PycharmProjects\\deepscf\\data\\raw")
    # extract_dist_data_np('C:\\Users\\prctha\\PycharmProjects\\deepscf\\data\\raw\\Finished_files\\1-cys_peroxiredoxin_arodiopsis\\totalmo.dist')
