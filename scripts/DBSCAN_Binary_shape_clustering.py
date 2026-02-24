# Step 3: Load Spectra and Extract Features
import os
import numpy as np
from scipy.interpolate import interp1d

# Define necessary functions and variables
MAIN_DIR = ""
DIST_FILE = 'totalmo.dist'
common_length = 600
x_common = np.linspace(0, 1, common_length)

def interp_and_area_normalize(curve):
    x_orig = np.linspace(0, 1, len(curve))
    f = interp1d(x_orig, curve, kind='linear', fill_value='extrapolate')
    interp_curve = f(x_common)
    area = np.trapz(np.abs(interp_curve), x=x_common)
    if area > 0:
        interp_curve = interp_curve / area
    return interp_curve

def read_profile(folder_path):
    dist_path = os.path.join(folder_path, DIST_FILE)
    if not os.path.isfile(dist_path):
        return None, None
    try:
        with open(dist_path, 'r') as f:
            lines = f.readlines()[3:]
            distances = []
            for line in lines:
                if line.strip():
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            distances.append(float(parts[2]))
                        except ValueError:
                            continue
            if len(distances) == 0:
                return None, None
            return os.path.basename(folder_path), np.array(distances)
    except Exception as e:
        print(f"Error reading {dist_path}: {e}")
        return None, None

# Define the binary feature extraction function 

def extract_binary_features(curve):
    """
    Extracts binary features based on "tall sections" in a curve.

    Args:
        curve: A NumPy array representing the curve (original, non-normalized).

    Returns:
        A NumPy array of shape (4,) representing the binary features:
        [tall_start, tall_end, tall_middle, multiple_tall].
    """
    tall_start = 0
    tall_end = 0
    tall_middle = 0
    multiple_tall = 0

    # Criteria for "tall sections" (based on original curves)
    min_height = 4
    min_length = 10
    # Relative height threshold: 50% or higher height as the tallest section
    relative_height_threshold = 0.5

    max_curve_height = np.max(curve)
    # Avoid division by zero if the curve is all zeros
    if max_curve_height == 0 or max_curve_height < min_height:
         # If max height is less than min_height, no tall sections meeting criteria exist
         return np.array([0, 0, 0, 0])


    # Find sections above the absolute height threshold
    above_threshold_indices = np.where(curve >= min_height)[0]

    tall_sections = []
    if len(above_threshold_indices) > 0:
        # Group contiguous indices
        # This is a common way to find contiguous blocks of indices
        split_indices = np.where(np.diff(above_threshold_indices) != 1)[0] + 1
        contiguous_blocks = np.split(above_threshold_indices, split_indices)

        # Filter contiguous blocks by minimum length
        for block in contiguous_blocks:
            if len(block) >= min_length:
                # Check relative height criteria for the block
                # The tallest section's height is max_curve_height.
                # We need to check if any point in this block is >= 50% of max_curve_height.
                # or the *tallest point* in the block must be >= 50% of overall max.
                # Let's interpret "at least one of those is ... 50% or taller than the tallest section"
                # as meaning the maximum value within the block must be >= 50% of the overall max height.
                if np.max(curve[block]) >= relative_height_threshold * max_curve_height:
                     tall_sections.append((block[0], block[-1])) # Store start and end index of the section


    num_tall_sections = len(tall_sections)

    if num_tall_sections > 0:
        curve_length = len(curve)
        # Define start and end regions as a fixed number of points or percentage
        # The "first 20 points" for the average check
        start_region_end = 20
        end_region_start = curve_length - 20 # Assuming 20 points at the end

        # Check for tall section at start (section starts before the end of the start region)
        # Let's stick to the "tall section" definition (length >= 10, height >= 4, relative height >= 50%)
        # and check if such a section exists within the first 20 points.
        for start, end in tall_sections:
            # Check for tall section at start: section starts within the first 20 points
            if start < start_region_end:
                tall_start = 1
            # Check for tall section at end: section ends within the last 20 points
            elif end >= end_region_start: # Section ends at or after the start of the end region
                tall_end = 1
            # Check for tall section in middle: section is not an end section and is present
            # A simpler middle check: if a tall section exists and is NOT an end section
            # This definition is a bit ambiguous with multiple tall sections.
            # Let's define "middle" as a tall section that is entirely *outside* the defined end regions.
            elif start >= start_region_end and end < end_region_start:
                 tall_middle = 1


        # Multiple tall sections feature
        if num_tall_sections > 1:
            # Check if at least one of the multiple sections meets the length and relative height criteria.
            # The way tall_sections list is populated already ensures this.
            # So, if num_tall_sections > 1, the multiple_tall feature is 1.
            multiple_tall = 1

        # Refine middle feature: Only set if there is a tall section that is NOT at an end.
        # If all tall sections are at the start or end, tall_middle should be 0.
        found_middle_section = False
        for start, end in tall_sections:
             if start >= start_region_end and end < end_region_start:
                  found_middle_section = True
                  break
        tall_middle = 1 if found_middle_section else 0

        # Refine start/end: If multiple_tall is 1, the simple start/end check might be misleading.
        # However, the user's description implies checking for a tall section *specifically located* at the start or end.
        # Let's keep the current start/end logic based on region overlap, as it matches the user's description.


    return np.array([tall_start, tall_end, tall_middle, multiple_tall])


# Load original data
folders = [os.path.join(MAIN_DIR, f) for f in os.listdir(MAIN_DIR) if os.path.isdir(os.path.join(MAIN_DIR, f))]
identifiers, spectra = [], [] # spectra will store original curves
for folder in folders:
    ident, spec = read_profile(folder)
    if ident is not None and spec is not None:
        identifiers.append(ident)
        spectra.append(spec) # Store original curve

# Interpolate and normalize original data curves for other steps if needed
spectra_interp = np.array([interp_and_area_normalize(curve) for curve in spectra])


# Extract binary features from the *original* spectra data
spectra_features = np.array([extract_binary_features(curve) for curve in spectra])


print("Step 3: Original spectra data loaded and features extracted.")
print("Shape of spectra_features:", spectra_features.shape)
print("First few rows of spectra_features:\n", spectra_features[:5])


combined_features = spectra_features

#Implement DBSCAN Clustering on Features

from sklearn.cluster import DBSCAN
import numpy as np

# Assuming combined_features is available

print("Implementing DBSCAN clustering on combined features...")

dbscan = DBSCAN(eps=0.5, min_samples=5) # Initial parameters - may need tuning

# Fit the model and get the cluster labels on the combined feature data

dbscan_feature_labels = dbscan.fit_predict(combined_features)

print(" DBSCAN clustering on combined features completed.")
print(f"Shape of dbscan_feature_labels: {dbscan_feature_labels.shape}")

# Analyze the DBSCAN results
# Number of clusters in labels, ignoring noise if present.
n_clusters_dbscan = len(set(dbscan_feature_labels)) - (1 if -1 in dbscan_feature_labels else 0)
n_noise_dbscan = list(dbscan_feature_labels).count(-1)

print(f"Estimated number of clusters (excluding noise): {n_clusters_dbscan}")
print(f"Estimated number of noise points: {n_noise_dbscan}")

# Distribution of DBSCAN clustering labels
unique_labels, counts = np.unique(dbscan_feature_labels, return_counts=True)
print("Distribution of DBSCAN clustering labels on features:")
for label, count in zip(unique_labels, counts):

    print(f"Cluster {label}: {count} points")

#Visualization of the DBSCAN clusters

%pip install umap-learn

#UMAP embeddings
from umap import UMAP
import numpy as np

# Assuming combined_features (from Step 5) is available

print("Step 12: Applying UMAP dimensionality reduction...")

# Instantiate UMAP
# Use n_components=2 for a 2D embedding for visualization
umap_features = UMAP(n_components=2, random_state=42)

# Fit the model to the combined_features and transform
combined_features_umap_embedded = umap_features.fit_transform(combined_features)

# Print the shape of the UMAP embedding
print("Step 12: UMAP dimensionality reduction completed.")
print(f"Shape of combined_features_umap_embedded: {combined_features_umap_embedded.shape}")

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm # Import colormap
import os # Import os for saving file
import matplotlib.font_manager as fm # Import for fonts
import re # Import re for legend label cleaning
import cycler # Import cycler

print("Step 20: Visualizing UMAP embedding colored by DBSCAN labels with enhanced formatting...")

# Define the base path to save the files (ensure it's defined)
SAVE_DIR = "*"
os.makedirs(SAVE_DIR, exist_ok=True) # Create directory if it doesn't exist
plot_save_path = os.path.join(SAVE_DIR, "*.pdf") # Save as pdf

# Set font family (e.g., sans-serif)
plt.rcParams['font.family'] = 'sans-serif'

# Set font sizes as per user example
plt.rcParams.update({
    'font.size': 200,
    'axes.labelsize': 200,
    'xtick.labelsize': 200,
    'ytick.labelsize': 200,
    'legend.fontsize': 200
})

plt.rcParams['text.usetex'] = False

# Set tick parameters (major and minor)
plt.rcParams['xtick.major.size'] = 80 # Increased tick size as per user example
plt.rcParams['xtick.minor.size'] = 80 # Increased minor tick size as per user example (using same as major for simplicity as minor not specified)
plt.rcParams['ytick.major.size'] = 80 # Increased tick size as per user example
plt.rcParams['ytick.minor.size'] = 80 # Increased minor tick size as per user example
plt.rcParams['xtick.direction'] = 'inout'
plt.rcParams['ytick.direction'] = 'inout'

# Set axis and plot border thickness and color
plt.rcParams['axes.linewidth'] = 25 # Increased axis line thickness as per user example
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
# axes.labelsize is already set in plt.rcParams.update above

#Create the Plot
# Define the position of the plot area within the figure (adjust these values as needed)
plot_left = 0.1  # Adjusted values slightly to fit the plot area
plot_right = 0.8 # Adjusted values slightly
plot_bottom = 0.1 # Adjusted values slightly
plot_top = 0.9 # Adjusted values slightly

fig, ax = plt.subplots(figsize=(100, 80)) # Increased figure size as per user example
fig.subplots_adjust(left=plot_left, right=plot_right, bottom=plot_bottom, top=plot_top)

# DBSCAN can produce noise points labeled as -1. Handle noise color separately.
unique_labels = np.unique(dbscan_feature_labels)
n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0) # Number of actual clusters

# Use a categorical colormap with enough distinct colors (e.g., tab20)
try:
    # Using the recommended way to get colormaps in newer matplotlib versions
    cmap = plt.colormaps['tab20'] # Keep tab20 as requested
    # Create a list of colors, handling noise
    colors = [cmap(label % cmap.N) if label != -1 else (0.5, 0.5, 0.5, 1) for label in dbscan_feature_labels] # Grey for noise
except AttributeError: # Fallback for older matplotlib versions where plt.colormaps doesn't exist
     cmap = cm.get_cmap('tab20', n_clusters) # Get tab20 colormap with number of actual clusters
     colors = [cmap(label % n_clusters) if label != -1 else (0.5, 0.5, 0.5, 1) for label in dbscan_feature_labels] # Grey for noise


scatter = ax.scatter(combined_features_umap_embedded[:, 0], combined_features_umap_embedded[:, 1],
                      c=colors, s=200, alpha=0.8) # Increased size and alpha

ax.set_xlabel("UMAP Component 1")
ax.set_ylabel("UMAP Component 2")

# Create Legend
legend_handles = []
legend_labels = []

# Add legend entries for each cluster (only positive labels)
for label in sorted(unique_labels):
    if label != -1: # Only add legend entries for non-noise clusters
        # Need to get the color corresponding to this label from the applied colors list
        # Find an index where this label occurs to get its color
        sample_idx = np.where(dbscan_feature_labels == label)[0][0]
        cluster_color = colors[sample_idx]
        legend_handles.append(plt.Line2D([0], [0], marker='o', color='w', label=f'Cluster {label}',
                                         markerfacecolor=cluster_color, markersize=120))
        legend_labels.append(f'Cluster {label}')


# Place legend outside the plot area with the specified font size
ax.legend(handles=legend_handles, labels=legend_labels, title="DBSCAN Clusters",
           bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., # Keep outside for now, adjust as needed
           fontsize=200) # Set legend font size as per user example


plt.savefig(plot_save_path, dpi=600, bbox_inches='tight') # Save with high DPI and tight bounding box
plt.show()
print(f"\nStep 20: Enhanced DBSCAN UMAP visualization saved to {plot_save_path}.")

