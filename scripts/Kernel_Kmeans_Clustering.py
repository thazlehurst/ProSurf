import pandas as pd

# Path to the Excel file
file_path =" "
# Load the Excel file into a pandas DataFrame
prot = pd.read_excel(file_path)

# Replace NaN values with 0
prot.fillna(0, inplace=True)

# Verify that there are no more NaN values
print('Missing values after replacing with 0:', prot.isnull().sum().sum())

# Standardize the data and perform k-means clustering
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
# Select numerical columns for clustering
numerical_data = prot.select_dtypes(include=['float64', 'int64'])
#numerical_data.replace([np.inf, -np.inf], np.nan, inplace=True)
# Standardize the data
scaler = StandardScaler()
standardized_data = scaler.fit_transform(numerical_data)

standardized_df = pd.DataFrame(standardized_data, columns=numerical_data.columns)

# Save the standardized data to an Excel file
standardized_df.to_excel("standardized_data.xlsx", index=True, engine='openpyxl')

# Check if standardized data has any NaN values
print('NaN values in standardized data:', pd.isnull(standardized_data).sum().sum())


#Testing the first Kernal K-means clustering
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.cluster import KMeans
import numpy as np

# Compute the RBF kernel (Gaussian kernel) for the standardized data
gamma = 0.15 # You can adjust the gamma parameter as needed
kernel_matrix = rbf_kernel(standardized_data, gamma=gamma)

# Perform K-Means clustering on the kernel matrix
n_clusters = 3  # Number of clusters
kmeans_kernel = KMeans(n_clusters=n_clusters, random_state=42)
kmeans_kernel.fit(kernel_matrix)

# Output the cluster labels
kernel_kmeans_labels = kmeans_kernel.labels_
print("Kernel K-Means cluster labels:", kernel_kmeans_labels)


# List of k values for elbow plot for kernel Kmeans
import warnings
warnings.filterwarnings("ignore")
k_values = range(1, 21)
import scienceplots

# Dictionary to store inertia for each k
kernel_inertia_values = {}
# Perform Kernel K-Means clustering for each k
for k in k_values:
    kmeans_kernel = KMeans(n_clusters=k, random_state=42)
    kmeans_kernel.fit(kernel_matrix)
    kernel_inertia_values[k] = kmeans_kernel.inertia_

# Plot inertia values against k
plt.figure(figsize=(50, 40))
plt.plot(list(kernel_inertia_values.keys()), list(kernel_inertia_values.values()), marker='o', linestyle='-', color='b')
#plt.title('Elbow Method for Kernel K-Means')
plt.xlabel('Number of Clusters (k)', fontname = "Sans-serif")
plt.ylabel('Inertia', fontname = "Sans-serif")

plt.xticks(k_values, fontname='Sans-serif')
plt.yticks(fontname='Arial')
plt.grid(False)

plt.gca().spines['top'].set_color('#000000')
plt.gca().spines['right'].set_color('#000000')
plt.gca().spines['bottom'].set_color('#000000')
plt.gca().spines['left'].set_color('#000000')
plt.gca().spines['top'].set_linewidth(25)
plt.gca().spines['right'].set_linewidth(25)
plt.gca().spines['bottom'].set_linewidth(25)
plt.gca().spines['left'].set_linewidth(25)


plt.gca().xaxis.set_major_locator(plt.MultipleLocator(2))
plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(1))


plt.savefig("kernel_elbow_plot.pdf", dpi=600)
plt.show()


from sklearn.metrics.pairwise import rbf_kernel
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import numpy as np
from sklearn.decomposition import KernelPCA
import matplotlib.pyplot as plt
import scienceplots

# Compute the RBF kernel (Gaussian kernel) for the standardized data
gamma = 0.15  # You can adjust the gamma parameter as needed
kernel_matrix = rbf_kernel(standardized_data, gamma=gamma)

# Perform Kernel PCA using the precomputed kernel matrix
kpca = KernelPCA(n_components=2, kernel='precomputed')  # Adjust n_components as needed
transformed_data = kpca.fit_transform(kernel_matrix)

# Approximate explained variance ratio
explained_variance_ratio_kpca = np.var(transformed_data, axis=0) / np.sum(np.var(transformed_data, axis=0))
print(f'Approximate explained variance ratio (Kernel PCA): {explained_variance_ratio_kpca}')

# Apply K-means clustering on the Kernel PCA transformed plot
kmeans = KMeans(n_clusters=3)  # Adjust n_clusters as needed
kmeans_labels = kmeans.fit_predict(transformed_data)

# Calculate silhouette score to understand the quality of the clustering
silhouette_avg = silhouette_score(transformed_data, kmeans_labels)
print(f'Silhouette Score: {silhouette_avg}')

# Calculate Calinski-Harabasz Index
calinski_harabasz_avg = calinski_harabasz_score(transformed_data, kmeans_labels)
print(f'Calinski-Harabasz Index: {calinski_harabasz_avg}')
# Calculate Davies-Bouldin Index
davies_bouldin_avg = davies_bouldin_score(transformed_data, kmeans_labels)
print(f'Davies-Bouldin Index: {davies_bouldin_avg}')

plt.style.use('high-vis')
plt.figure(figsize=(50, 40))
plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=kmeans_labels, cmap='tab10', marker='o', s =200)

plt.xlabel('Principal Component 1', fontname="Sans-serif")
plt.ylabel('Principal Component 2', fontname="Sans-serif")
plt.grid(False)
plt.xticks(fontname='Sans-serif')
plt.yticks(fontname='Sans-serif')

# Spines
for spine in plt.gca().spines.values():
    spine.set_color('#000000')
    spine.set_linewidth(25)

plt.savefig("kpca_cluster.pdf", dpi=600)
plt.show()



