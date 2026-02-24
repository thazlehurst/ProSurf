#Code snippet for the segmentation of the diblocks identified from DBSCAN into attached and free segments

import os
import numpy as np
import pandas as pd # Import pandas to read Excel files

# Define the directory containing the distance graphs in excel format
DISTANCE_GRAPHS_DIR = ""

# Define the threshold for distance
distance_threshold = 1.8

# Define the window size for the sliding window average
sliding_window_size = 10

#cluster 2 has N-terminal attached and C-terminal free and cluster 3 has N-terminal free and C-terminal attached. So the 2 clusters are mirror images needing different segmentatiobn logics

# Create lists to store results for each cluster
results_cluster_2 = []
results_cluster_3 = []

# Get a list of all Excel files in the distance graphs directory
distance_files = [f for f in os.listdir(DISTANCE_GRAPHS_DIR) if f.endswith('.xlsx')] # Assuming distance files are Excel format


# Create a dictionary from the cluster_2_3_df for efficient lookup of protein IDs and their clusters
protein_cluster_lookup = cluster_2_3_df.set_index('Protein ID')['Cluster'].to_dict()
# Create a lookup for the first 10 characters of the protein ID for matching with filenames
protein_id_short_lookup = {protein_id[:10]: protein_id for protein_id in protein_cluster_lookup.keys()}


print(f"Searching for distance files in {DISTANCE_GRAPHS_DIR}...")

# Iterate through the distance files
for file_name in distance_files:
    # Extract the potential protein ID (first 10 characters of the filename before .xlsx)
    file_protein_id_short = file_name[:10]

    # Check if this short protein ID exists in our lookup from the cluster DataFrame
    if file_protein_id_short in protein_id_short_lookup:
        # Get the full protein ID
        protein_id_full = protein_id_short_lookup[file_protein_id_short]
        # Get the cluster label for this protein ID
        cluster_label = protein_cluster_lookup[protein_id_full]

        # Construct the file path
        dist_file_path = os.path.join(DISTANCE_GRAPHS_DIR, file_name)

        # Read the distance data from the Excel file (assuming index in col 1, distance in col 2)
        distances = []
        try:
            # Read the Excel file, skipping the header and specifying data type for column 1
            df_dist = pd.read_excel(dist_file_path, header=None, skiprows=1, dtype={1: float})

            # Extract distance values from the second column (index 1) and ensure they are floats
            distances = pd.to_numeric(df_dist.iloc[:, 1], errors='coerce').dropna().tolist()

        except Exception as e:
            print(f"Error reading distance file {file_name}: {e}")
            continue # Skip to the next file if reading fails

        if not distances:
            print(f"No valid numeric distance data found in {file_name}")
            continue # Skip if no distances were read or all were invalid

        distances = np.array(distances)

        
        if len(distances) >= sliding_window_size:

            smoothed_distances = distances
        else:
            # If the curve is shorter than the window, the smoothed value is just the mean of the whole curve
            smoothed_distances = np.array([np.mean(distances)]) if len(distances) > 0 else np.array([])
       


        # Find the index based on the cluster
        if cluster_label == 2:
            # For cluster 2, find the first index from the beginning < distance_threshold
            # Search in the smoothed_distances array
            indices_less_than_threshold = np.where(smoothed_distances < distance_threshold)[0]
            if len(indices_less_than_threshold) > 0:

                # We need to map the index back to the original index and split the curve with this index as start of the segment
                first_original_index = indices_less_than_threshold[0] # This is the starting index of the window


                # Let's record the original index that corresponds to the start of the first window below the threshold,
                # and the value from the *smoothed* distances at that index.
                first_index = first_original_index
                first_value = smoothed_distances[first_index]

                results_cluster_2.append({'Protein ID': protein_id_full, 'First Index (<1.8)': first_index, 'Value at First Index': first_value})
            else:
                # Optionally record proteins where no index meets the criteria
                results_cluster_2.append({'Protein ID': protein_id_full, 'First Index (<1.8)': None, 'Value at First Index': None})

        elif cluster_label == 3:
            # For cluster 3, find the first index from the end < distance_threshold
            # Search in the smoothed_distances array, but reverse it
            smoothed_distances_reversed = smoothed_distances[::-1]
            indices_less_than_threshold_reversed = np.where(smoothed_distances_reversed < distance_threshold)[0]

            if len(indices_less_than_threshold_reversed) > 0:
                # The first index in the reversed smoothed array corresponds to an index from the end
                first_index_reversed_smoothed = indices_less_than_threshold_reversed[0]
                # Convert this reversed index back to the original smoothed index
                original_smoothed_index_from_end = len(smoothed_distances) - 1 - first_index_reversed_smoothed

                # Map this smoothed index back to the original index range (start of the window)
                original_index_from_end = original_smoothed_index_from_end # This is the starting index of the window
                first_value_from_end = smoothed_distances[original_smoothed_index_from_end] # Value from smoothed distances

                results_cluster_3.append({'Protein ID': protein_id_full, 'First Index from End (<1.8)': original_index_from_end, 'Value at First Index from End': first_value_from_end})
            else:

                 results_cluster_3.append({'Protein ID': protein_id_full, 'First Index from End (<1.8)': None, 'Value at First Index from End': None})
    # else:
        # print(f"No matching protein ID (first 10 chars) found in cluster data for file: {file_name}") # Optional: print if no match found in cluster data


print(f"Processed {len(results_cluster_2)} proteins in Cluster 2.")
print(f"Processed {len(results_cluster_3)} proteins in Cluster 3.")



# Define X and Y for training random forest classifier to identify attached and free segments

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os # Import os for path joining

# --- Configuration and Data Setup ---

# List of your Excel files containing attached and free segments for deblocks (one attached and one free for two orientations of deblock each), assuming they are in the current working directory.
FILE_NAMES = [
    '',
    '',
    '',
    '',
]

# Column indices corresponding to your raw counts and calculated ratios
# We will use the raw counts to calculate the final features, but reference your own column indices.

COL_HYDROPHILIC_AA = 7 # 8th column
COL_HYDROPHOBIC_AA = 8 # 9th column
COL_CHARGED_AA = 9 # 10th column
COL_TOTAL_AA = 10 # 11th column

# Ratios you want to use as features (Columns 12-17 are indices 11-16)
FEATURE_COLUMNS = [11, 12, 13, 14, 15, 16]

# The name of the new length feature we will create
LENGTH_FEATURE = 'Segment_Length'
TARGET_COLUMN = 'Is_Attached'

# --- 1. Data Loading and Assembly ---

all_segments = []

def load_and_label_data(filepath):
    """Loads an Excel file and adds the 'Is_Attached' label based on the filename."""
    try:
        df = pd.read_excel(filepath)

    except FileNotFoundError:
        print(f"Warning: File not found at {filepath}. Skipping.")
        return pd.DataFrame()

    # Determine the target label (Is_Attached)
    is_attached = 1 if 'attached' in filepath.lower() else 0
    df[TARGET_COLUMN] = is_attached

    return df

# Load all files and concatenate them
for filename in FILE_NAMES:
    df_segment = load_and_label_data(filename)
    if not df_segment.empty:
        all_segments.append(df_segment)

if not all_segments:
    print("Error: No data files were successfully loaded. Check file paths.")
    # Exit or raise error if critical data is missing
    # In this interactive environment, let's just print and not exit
    pass # Continue execution even if no files loaded, but subsequent steps may fail

df_combined = pd.concat(all_segments, ignore_index=True)
total_segments = len(df_combined)
print(f"Total segments loaded for training: {total_segments}")

#2. Feature Preparation and Selection

# Add the segment length as a feature (from column 11, index 10)
# This is crucial for controlling the high variance due to block length differences.
df_combined[LENGTH_FEATURE] = df_combined.iloc[:, COL_TOTAL_AA]

# Define the final list of feature names used for the model
# We map the indices to custom names for better interpretability
feature_names = [
    'Ratio_Hydrophilic_vs_Hydrophobic', # Col 12 (Index 11)
    'Ratio_Charged_vs_Hydrophobic', # Col 13 (Index 12)
    'Ratio_Charged_vs_Hydrophilic', # Col 14 (Index 13)
    'Ratio_Hydrophobic_vs_Total', # Col 15 (Index 14)
    'Ratio_Hydrophilic_vs_Total', # Col 16 (Index 15)
    'Ratio_Charged_vs_Total', # Col 17 (Index 16)
    'LENGTH_FEATURE' # Segment Length
]

# Extract the feature matrix (X) and the target vector (y)
X = df_combined.iloc[:, FEATURE_COLUMNS] # Features from existing ratio columns
X[LENGTH_FEATURE] = df_combined[LENGTH_FEATURE] # Add the length feature
X.columns = feature_names # Rename columns for the model
y = df_combined[TARGET_COLUMN]

# Handle infinite or NaN values that arise from division by zero in ratios
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.mean(), inplace=True) # Simple imputation by replacing NaNs with the mean

print("Data loaded and X and y DataFrames are now defined.")


#Code for running random forest with grouped K-fold cross validation to ensure proteins split are kept together in training and/or test set in each run

from sklearn.model_selection import GroupKFold # Import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_curve, roc_auc_score # Import roc_curve and roc_auc_score
import numpy as np
import pandas as pd

# Assuming X (features), y (target) DataFrames are available
# Assuming df_combined (DataFrame containing Protein ID) is available from previous steps

print("Performing Grouped K-Fold Cross-Validation based on Protein ID...")

# Extract the group labels (Protein ID)

groups = df_combined['Protein ID']

# Initialize GroupKFold
n_splits = 5 # Using 5 splits as an example, can be adjusted
# GroupKFold does not have a shuffle parameter, shuffling is done implicitly based on the group distribution.
gkf = GroupKFold(n_splits=n_splits)


# Lists to store metrics and feature importances for each fold
accuracy_scores = []
precision_scores = []
recall_scores = []
f1_scores = []
feature_importances_folds = []
auc_scores=[]
tprs =[]
aucs =[]
mean_fpr = np.linspace(0,1,100)

# Get feature names from the DataFrame
feature_names = X.columns

# Loop through each fold, using gkf.split which yields train/validation indices based on groups
for fold, (train_index, val_index) in enumerate(gkf.split(X, y, groups=groups)):
    print(f"\n--- Fold {fold + 1}/{n_splits} ---")

    # Split data into training and validation sets using the indices from GroupKFold
    X_train_fold, X_val_fold = X.iloc[train_index], X.iloc[val_index]
    y_train_fold, y_val_fold = y.iloc[train_index], y.iloc[val_index]

    # Initialize and train the Random Forest Classifier
    model_fold = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model_fold.fit(X_train_fold, y_train_fold)

    # Make predictions on the validation data
    y_pred_fold = model_fold.predict(X_val_fold)
    y_pred_proba_fold =model_fold.predict_proba(X_val_fold)[:,1]

    fpr,tpr,thresholds = roc_curve(y_val_fold, y_pred_proba_fold)
    tprs.append(np.interp(mean_fpr,fpr,tpr))
    tprs[-1][0]=0.0


    # Calculate evaluation metrics

    accuracy_fold = accuracy_score(y_val_fold, y_pred_fold)
    # Calculate auc metrics
    auc_fold = roc_auc_score(y_val_fold, y_pred_proba_fold)
    auc_scores.append(auc_fold)
    # Use zero_division=0 to avoid warnings/errors if a class is not present in a fold's validation set
    report_fold = classification_report(y_val_fold, y_pred_fold, output_dict=True, zero_division=0)

    accuracy_scores.append(accuracy_fold)
    # Safely get precision, recall, f1 for class '1' (Attached)
    precision_scores.append(report_fold.get('1', {}).get('precision', 0.0))
    recall_scores.append(report_fold.get('1', {}).get('recall', 0.0))
    f1_scores.append(report_fold.get('1', {}).get('f1-score', 0.0))


    print(f"Fold {fold + 1} Accuracy: {accuracy_fold:.4f}")
    print(f"Fold {fold + 1} Classification Report:\n{classification_report(y_val_fold, y_pred_fold, zero_division=0)}")


    # Store feature importances
    feature_importances_folds.append(model_fold.feature_importances_)

# Calculate average and standard deviation of metrics across all folds
avg_accuracy = np.mean(accuracy_scores)
std_accuracy = np.std(accuracy_scores)
avg_precision = np.mean(precision_scores)
std_precision = np.std(precision_scores)
avg_recall = np.mean(recall_scores)
std_recall = np.std(recall_scores)
avg_f1 = np.mean(f1_scores)
std_f1 = np.std(f1_scores)
avg_auc = np.mean(auc_scores)
std_auc = np.std(auc_scores)
mean_tpr=np.mean(tprs,axis=0)
mean_tpr[-1]=1.0


# Calculate average feature importance across all folds
avg_feature_importances = np.mean(feature_importances_folds, axis=0)
avg_feature_importances_series = pd.Series(avg_feature_importances, index=feature_names)


print("\n" + "="*50)
print("GROUPED K-FOLD CROSS-VALIDATION RESULTS SUMMARY (by Protein ID)")
print("="*50)
print(f"Average Accuracy: {avg_accuracy:.4f} (+/- {std_accuracy:.4f})")
print(f"Average Precision (Attached): {avg_precision:.4f} (+/- {std_precision:.4f})")
print(f"Average Recall (Attached): {avg_recall:.4f} (+/- {std_recall:.4f})")
print(f"Average F1-score (Attached): {avg_f1:.4f} (+/- {std_f1:.4f})")
print(f"Average AUC (Attached):{avg_auc:.4f}(+/-{std_auc:.4f})")

print("\nAverage Feature Importance Across Folds:")
print(avg_feature_importances_series.sort_values(ascending=False).to_markdown())

print("\nGrouped K-Fold Cross-Validation completed.")

#plot average AUC curve
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score # Re-import for clarity
import os # Import os for saving

# Assuming fpr, tpr (from roc_curve) and auc_score (from roc_auc_score) are available from previous steps
# Assuming RF_SAVE_DIR is defined

print("Generating the ROC curve plot...")

# Create the plot with specified figure size
plt.figure(figsize=(100, 80)) # Adjust figure size for readability

# Plot the ROC curve
plt.plot(fpr, tpr, color='darkorange', lw=25, label=f'ROC curve (AUC = {avg_auc:.4f})')

# Plot the diagonal line representing random chance
plt.plot([0, 1], [0, 1], color='gray', lw=10, linestyle='--', label='Random Chance')

# Add labels and title
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.grid(True)

# Apply formatting (already set in a previous cell using plt.rcParams)

plt.show()

print("\nROC curve plot generated and saved.")


#Euclidean distance based on feature importance and reference protein (P02666 Bcasein)

#Step 1: Target protein identification

import pandas as pd
import numpy as np

# Assuming df_combined_features DataFrame is available from the previous step

print("Identifying the feature vector for the target protein 'P02666_Bcasein_nan'...")

# Define the target protein ID
target_protein_id = 'P02666_Bcasein'

# Find the row corresponding to the target protein ID in the combined feature data
target_protein_row = df_combined_features[df_combined_features['Protein ID'] == target_protein_id]

# Check if the target protein was found
if target_protein_row.empty:
    print(f"Error: Target protein '{target_protein_id}' not found in the combined feature data.")
    target_protein_feature_vector = None # Set to None to indicate not found
else:
    # Extract the feature values (all columns except 'Protein ID')
    # Ensure we handle cases where there might be multiple rows (though unlikely for a unique ID)
    # Assuming only one row is expected for the target protein
    target_protein_feature_vector = target_protein_row.iloc[0, 1:].values # Get feature values as a NumPy array

    print(f"\nFeature vector for '{target_protein_id}' extracted successfully.")
    # Display the extracted feature vector (first few values)
    print("First 5 values of the target protein feature vector:")
    print(target_protein_feature_vector[:14])
    print(f"Shape of the target protein feature vector: {target_protein_feature_vector.shape}")


print("\nTarget protein feature vector identification completed.")

#Step 2: Applying distance calculation using the features and their importance calculated from random forest

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances
import scienceplots


#Define weights for 7 features that were used in random forest classifier. These are weights that are the random forest classifier feature importance results from code above. We use this to scale the features before creating a distance metric using them 
weights_single = np.array([
    0.122358,   # Polar vs hydrophobic
    0.190227,   # Charged vs hydrophobic
    0.0658316,  # Charged vs polar
    0.0870108,  # Fraction polar
    0.241817,   # Fraction hydrophobic
    0.141299,   # Fraction charged
    0.151456    # Total
])
weights_single = weights_single / weights_single.sum()  # Normalize

# Repeat weights for two sets (14 features)
weights = np.tile(weights_single, 2)  # [w1..w7, w1..w7]

# Prepare feature matrix and target vector
# Drop Protein ID for numeric calculations
numeric_cols = [col for col in df_combined_features.columns if col != 'Protein ID']
feature_matrix = df_combined_features[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy()



# Apply weights to first 14 features. We are scaling each feature to match its importance in assigning whether it is attached or free, derived from the feature importance from the Random Forest Classifier code from above.

weighted_matrix = feature_matrix.copy()
weighted_matrix[:, :14] *= weights

# Reshape target vector and apply weights
target_vector = target_protein_feature_vector.reshape(1, -1)
#target_vector_scaled = scaler.transform(target_vector)
weighted_target = target_vector.copy()
weighted_target[:, :14] *= weights

#Compute weighted Euclidean distances
distances = pairwise_distances(weighted_matrix, weighted_target, metric='euclidean').flatten()

# Combine with Protein IDs
result = pd.DataFrame({
    'Protein ID': df_combined_features['Protein ID'],
    'Weighted_Distance': distances
}).sort_values(by='Weighted_Distance')

#Show top 10 closest and farthest
print("Top 10 closest proteins:")
print(result.head(10))
print("\nTop 10 farthest proteins:")
print(result.tail(10))

#Save to Excel ---
output_file = ""
result.to_excel(output_file, index=False)
print(f"Weighted distances saved to {output_file}")

