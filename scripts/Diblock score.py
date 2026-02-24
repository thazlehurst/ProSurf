#Defining and creating programs for the hydrophobicity scale splitting

!pip install Biopython

%%writefile parameters.py
import pandas as pd
from Bio.SeqUtils.ProtParam import ProtParamData

setof_scalename = list(ProtParamData.gravy_scales.keys())
reverse = False

def setscale(scalename, normalize=True):
    tempscale = ProtParamData.gravy_scales[scalename]
    scale = tempscale.copy()

    if normalize:
        minscale = min(float(v) for v in scale.values())
        maxscale = max(float(v) for v in scale.values())
        for aa in scale:
            scale[aa] = (float(scale[aa]) - minscale) / (maxscale - minscale)

    return scale


%%writefile diblocks.py

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.SeqUtils.ProtParam import ProtParamData
import parameters


def diblockiness(proteins, protein, scale):


    seq = str(protein.seq)
    if parameters.reverse:
        seq=seq[::-1]

    length = len(seq)
    threshold = 0
    max_diblockiness = 0
    orientation = 1
    for i in range(length):

        block1 = seq[:i]
        block2 = seq[i:]
        if len(block1) < 2 or len(block2) < 2:
            continue

        diblockiness = diblock_score(block1, block2, scale)

        if diblockiness > max_diblockiness:

            max_diblockiness = diblockiness
            threshold = i
            orientation = 1

        diblockiness_1 = diblock_score(block2, block1, scale)

        if diblockiness_1 > max_diblockiness:

            max_diblockiness = diblockiness_1
            threshold = i
            orientation = -1


    return max_diblockiness, threshold, orientation


def diblock_score(block1, block2, scale):

    block1_hydrophobicity = gravy(block1, scale)
    block2_hydrophobicity = gravy(block2, scale)

    score = score_function(block1, block1_hydrophobicity, block2, block2_hydrophobicity)
    return score


def score_function(block1, hydrophobicity1, block2, hydrophobicity2):
    # Example scoring function based on hydrophobicity difference

    hydrophilicity1 = 1 - hydrophobicity1
    l1 = len(block1)
    l2 = len(block2)

    len1 = float(l1) / (float(l1) + float(l2))
    len2 = float(l2) / (float(l1) + float(l2))




    return (2.0**(2*hydrophilicity1*len1)-1.0)*(2.0**(2*hydrophobicity2*len2)-1.0) # score formula



def gravy(seq, scale):

    total = 0.0
    for a in seq:  total += float(scale[a])

    return total/float(len(seq))


import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import parameters
import deblocks

#Segmentation script to segment based on the highest deblock score

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.SeqUtils.ProtParam import ProtParamData
import parameters


def diblockiness(proteins, protein, scale):


    seq = str(protein.seq)
    if parameters.reverse:
        seq=seq[::-1]

    length = len(seq)
    threshold = 0
    max_diblockiness = 0
    orientation = 1
    for i in range(length):

        block1 = seq[:i]
        block2 = seq[i:]
        if len(block1) < 2 or len(block2) < 2:
            continue

        diblockiness = diblock_score(block1, block2, scale)

        if diblockiness > max_diblockiness:

            max_diblockiness = diblockiness
            threshold = i
            orientation = 1

        diblockiness_1 = diblock_score(block2, block1, scale)

        if diblockiness_1 > max_diblockiness:

            max_diblockiness = diblockiness_1
            threshold = i
            orientation = -1


    return max_diblockiness, threshold, orientation


def diblock_score(block1, block2, scale):

    block1_hydrophobicity = gravy(block1, scale)
    block2_hydrophobicity = gravy(block2, scale)

    score = score_function(block1, block1_hydrophobicity, block2, block2_hydrophobicity)
    return score


def score_function(block1, hydrophobicity1, block2, hydrophobicity2):
    # Example scoring function based on hydrophobicity difference

    hydrophilicity1 = 1 - hydrophobicity1
    l1 = len(block1)
    l2 = len(block2)

    len1 = float(l1) / (float(l1) + float(l2))
    len2 = float(l2) / (float(l1) + float(l2))




    return (2.0**(2*hydrophilicity1*len1)-1.0)*(2.0**(2*hydrophobicity2*len2)-1.0) # score formula



def gravy(seq, scale):

    total = 0.0
    for a in seq:  total += float(scale[a])

    return total/float(len(seq))


#Script to run the codes

from pathlib import Path

# Read FASTA into a DataFrame
fasta_path = Path("")
#fasta_path = Path("")
records = list(SeqIO.parse(str(fasta_path), "fasta"))

proteins_df = pd.DataFrame({
    "id": [rec.id for rec in records],
    "name": [rec.name for rec in records],
    "description": [rec.description for rec in records],
    "sequence": [str(rec.seq) for rec in records],
})
proteins_df["length"] = proteins_df["sequence"].str.len()
proteins = records


for Sname in parameters.setof_scalename:
    scale=parameters.setscale(Sname, normalize=True)
    print(f"Using scale: {Sname}")
    # print("Using reversed strings")
    data = []

    for protein in proteins:
        #print(f"Analyzing protein {protein.id}, {protein.description}")
        diblockiness, threshold, orientation = diblocks.diblockiness(proteins, protein, scale)
        # add protein id, diblockiness, threshold, orientation to parameters.diblock_data
        #print(f"  Max diblockiness: {diblockiness:.4f} at threshold {threshold}, orientation {orientation}")
        data.append([protein.description, diblockiness, threshold, orientation])

    # create a dataframe from data
    diblock_data = pd.DataFrame(data, columns=["protein_id", "diblockiness", "threshold", "orientation"])

    if parameters.reverse:
        output_csv = Path(f"")
    else:
        output_csv = Path(f"")

    diblock_data.to_csv(output_csv, index=False)
    print(f"Saved diblock data to {output_csv}")


import pandas as pd
from Bio import SeqIO
from pathlib import Path

# Ensure data directory exists
Path('Data').mkdir(parents=True, exist_ok=True)

# Define paths
fasta_path = Path("")
distance_data_dir = Path("")

# Load protein sequences from FASTA
records = list(SeqIO.parse(fasta_path, "fasta"))

# Create proteins DataFrame
proteins_df = pd.DataFrame({
    "id": [rec.id for rec in records],
    "name": [rec.name for rec in records],
    "description": [rec.description for rec in records],
    "sequence": [str(rec.seq) for rec in records],
})
proteins_df["length"] = proteins_df["sequence"].str.len()

# Load cluster data
clusters = pd.read_excel('')

# Load matchmap data-matchmap is the df/excel where the cluster data, protein ID and distance file name are stored so they can be accessed and checked for mapping when needed
matchmap = pd.read_excel('')

print("Protein sequences, cluster data, and matchmap loaded successfully.")
print(f"Proteins DataFrame head:\n{proteins_df.head()}")
print(f"Clusters DataFrame head:\n{clusters.head()}")
print(f"Matchmap DataFrame head:\n{matchmap.head()}")


#Redoing the deblock script to use dstance as scale rather than hydrophobicity scales
%%writefile diblocks_distscale.py

import pandas as pd

def calculate_hydrophobicity_from_distance(distance_value):
    if distance_value < 1.2:
        return 1.0
    elif 1.2 <= distance_value <= 4.0:
        return 0.5
    else:
        return 0.0

def diblockiness(protein_seq_str, distance_data_df):

    length = len(protein_seq_str)
    threshold = 0
    max_diblockiness = 0
    orientation = 1
    for i in range(1, length):

        if i < 2 or (length - i) < 2:
            continue

        block1_distances = distance_data_df.loc[distance_data_df['Amino Acid Number'] <= i, 'Distance']
        block2_distances = distance_data_df.loc[distance_data_df['Amino Acid Number'] > i, 'Distance']

        diblockiness_score = diblock_score(block1_distances, block2_distances)

        if diblockiness_score > max_diblockiness:
            max_diblockiness = diblockiness_score
            threshold = i
            orientation = 1

        diblockiness_score_rev = diblock_score(block2_distances, block1_distances)

        if diblockiness_score_rev > max_diblockiness:
            max_diblockiness = diblockiness_score_rev
            threshold = i
            orientation = -1

    return max_diblockiness, threshold, orientation


def diblock_score(block1_distances, block2_distances):

    block1_hydrophobicity = gravy(block1_distances)
    block2_hydrophobicity = gravy(block2_distances)

    score = score_function(len(block1_distances), block1_hydrophobicity, len(block2_distances), block2_hydrophobicity)
    return score


def score_function(l1, hydrophobicity1, l2, hydrophobicity2):
    # Example scoring function based on hydrophobicity difference

    hydrophilicity1 = 1 - hydrophobicity1

    if (l1 + l2) == 0: # Avoid division by zero if both blocks are empty (should not happen with length checks)
        return 0.0

    len1 = float(l1) / (float(l1) + float(l2))
    len2 = float(l2) / (float(l1) + float(l2))

    return (2.0**(2*hydrophilicity1*len1)-1.0)*(2.0**(2*hydrophobicity2*len2)-1.0) # score formula


def gravy(distances):
    # Ensure distances is a list or pandas Series
    if isinstance(distances, pd.Series):
        hydrophobicity_scores = distances.apply(calculate_hydrophobicity_from_distance)
    elif isinstance(distances, list):
        hydrophobicity_scores = [calculate_hydrophobicity_from_distance(d) for d in distances]
    else:
        # Handle other iterable types or raise an error
        try:
            hydrophobicity_scores = [calculate_hydrophobicity_from_distance(d) for d in distances]
        except TypeError:
            raise ValueError("Input 'distances' must be a list, pandas Series, or other iterable.")


    if len(hydrophobicity_scores) == 0:
        return 0.0
    return sum(hydrophobicity_scores) / len(hydrophobicity_scores)


#Run the code for distance based diblockiness score


import importlib
import diblocks_distscale as diblocks
importlib.reload(diblocks)
import pandas as pd # Ensure pandas is imported for pd.isna

diblock_results = []

for index, protein_row in proteins_df.iterrows():
    protein_id = protein_row['id']
    protein_sequence = protein_row['sequence']
    protein_description = protein_row['description']

    # Find the corresponding Distance_Filename from matchmap
    matched_row = matchmap[matchmap['FASTA_Original_Description'] == protein_description]

    #Exclusion Point 1: No match in matchmap
    if not matched_row.empty:
        distance_filename_raw = matched_row['Distance_Filename'].iloc[0]

        #Exclusion Point 2: Invalid or missing Distance_Filename in matchmap
        if not isinstance(distance_filename_raw, str):
            print(f"Warning: Invalid or missing distance filename for {protein_id}. Skipping protein. Value: {distance_filename_raw}")
            continue # Skip to the next protein

        # Clean the filename: remove '~$' if present
        distance_filename = distance_filename_raw.replace('~$', '')

        distance_file_path = distance_data_dir / distance_filename

        try:
            # Read the Excel file into a pandas DataFrame without header
            current_distance_df = pd.read_excel(distance_file_path, header=None)
            # Rename columns
            current_distance_df.rename(columns={0: 'Amino Acid Number', 1: 'Distance'}, inplace=True)

            # Drop the initial descriptive row (index 0) and reset index
            current_distance_df = current_distance_df.drop(0).reset_index(drop=True)

            # Convert 'Amino Acid Number' to integer type
            current_distance_df['Amino Acid Number'] = current_distance_df['Amino Acid Number'].astype(int)
            # Convert 'Distance' to numeric type
            current_distance_df['Distance'] = pd.to_numeric(current_distance_df['Distance'])

            # Call the updated diblockiness function
            diblockiness_score, threshold, orientation = diblocks.diblockiness(protein_sequence, current_distance_df)

            # Append results to the list (Only if successful)
            diblock_results.append({
                'protein_id': protein_id,
                'diblockiness': diblockiness_score,
                'threshold': threshold,
                'orientation': orientation
            })
        #Exclusion Point 3: File not found or error during processing
        except FileNotFoundError:
            print(f"Warning: Distance file not found for {protein_id}: {distance_file_path}")
        except Exception as e:
            print(f"Error processing {protein_id} with file {distance_file_path}: {e}")
    else:
        print(f"Warning: No matching distance file found in matchmap for protein: {protein_id}")

# Convert the results list to a DataFrame
diblock_scores_df = pd.DataFrame(diblock_results)

print("Diblockiness calculation complete.")
print(f"Diblock scores DataFrame head:\n{diblock_scores_df.head()}")

# Add the new print statements as requested
print(f"Number of proteins found in matchmap: {found_in_matchmap_count}")
print(f"Total proteins successfully processed in distance analysis: {len(diblock_results)}")

#Ensure the scores are matched to the right id and saved

import pandas as pd

# Merge diblock_scores_df with matchmap
diblock_scores_matched = pd.merge(
    diblock_scores_df,
    matchmap,
    left_on='protein_id',
    right_on='FASTA_Original_Description',
    how='inner'
)

# Merge diblock_scores_matched with clusters
final_diblock_scores_with_clusters = pd.merge(
    diblock_scores_matched,
    clusters,
    left_on='Matched_Key',
    right_on='cleaned_key',
    how='left'
)

# Display the head of the final DataFrame
print("Head of final_diblock_scores_with_clusters DataFrame:")
print(final_diblock_scores_with_clusters.head())

