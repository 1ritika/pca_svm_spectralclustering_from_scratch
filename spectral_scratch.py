import numpy as np
from sklearn.datasets import make_moons, make_circles
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from scipy.linalg import eigh # More stable for symmetric matrices like Laplacian
import warnings

# Ignore specific FutureWarnings from KMeans to keep output clean
warnings.filterwarnings("ignore", category=FutureWarning, module='sklearn.cluster._kmeans')


def rbf_kernel(X, gamma):
    """ Computes the RBF kernel affinity matrix """
    # Pairwise squared Euclidean distances
    # Using sklearn's implementation for stability and efficiency
    from sklearn.metrics.pairwise import euclidean_distances
    pairwise_sq_dists = euclidean_distances(X, X, squared=True)

    affinity_matrix = np.exp(-gamma * pairwise_sq_dists)
    # Optional: Set diagonal to 0 if you don't want self-similarity
    # np.fill_diagonal(affinity_matrix, 0)
    return affinity_matrix

def spectral_clustering_from_scratch(X, n_clusters, gamma=1.0):
    """
    Performs Spectral Clustering from scratch using NumPy and Scikit-learn's KMeans.

    Args:
        X (np.ndarray): Input data (n_samples, n_features).
        n_clusters (int): The number of clusters to find.
        gamma (float): Parameter for the RBF kernel.

    Returns:
        np.ndarray: Cluster labels for each data point.
    """
    print(f"\n--- Running Spectral Clustering for {n_clusters} clusters ---")
    n_samples = X.shape[0]

    # 1. Build Affinity Matrix (using RBF Kernel)
    affinity_matrix = rbf_kernel(X, gamma)
    print("Affinity matrix (W) computed using RBF kernel.")
    # [Image showing a heatmap of an affinity matrix]

    # 2. Compute the Normalized Graph Laplacian (L_sym = I - D^-1/2 * W * D^-1/2)
    # Degree matrix D
    D = np.diag(np.sum(affinity_matrix, axis=1))
    # D^(-1/2) - handle potential division by zero
    D_inv_sqrt_diag = 1.0 / (np.sqrt(np.diag(D)) + 1e-9) # Calculate inverse sqrt of diagonal elements
    D_inv_sqrt = np.diag(D_inv_sqrt_diag) # Form the diagonal matrix

    # Calculate L_sym using matrix multiplication
    L_sym = np.eye(n_samples) - D_inv_sqrt @ affinity_matrix @ D_inv_sqrt
    print("Normalized Laplacian matrix (L_sym) computed.")

    # 3. Find Eigenvectors (corresponding to smallest eigenvalues)
    # Using scipy.linalg.eigh which is optimized for symmetric matrices
    # It returns eigenvalues in ascending order
    # We need the first 'n_clusters' eigenvectors
    try:
        # Requesting n_clusters + 1 just in case the first is trivial, though eigh sorts ascending
        # eigvals_sorted contains the k smallest eigenvalues
        # eigvecs_sorted contains the corresponding eigenvectors as columns
        eigenvalues, eigenvectors = eigh(L_sym, subset_by_index=[0, n_clusters-1])
    except np.linalg.LinAlgError:
         print("Eigenvalue decomposition failed. Check your affinity matrix or gamma.")
         return None

    print(f"Computed smallest {len(eigenvalues)} eigenvalues/vectors of the Laplacian.")

    # Select the first n_clusters eigenvectors
    embedding_space = eigenvectors # Shape: (n_samples, n_clusters)
    print(f"Selected first {n_clusters} eigenvectors.")

    # Optional: Normalize rows of the embedding space (sometimes done in literature)
    # row_norms = np.linalg.norm(embedding_space, axis=1, keepdims=True)
    # embedding_space = embedding_space / (row_norms + 1e-9) # Add epsilon for stability

    # 4. Cluster Eigenvectors using K-Means
    print("Applying K-Means to the eigenvector embedding space...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto') # Suppress future warning
    labels = kmeans.fit_predict(embedding_space)
    print("--- Spectral Clustering Complete ---")

    return labels

# --- Helper function for plotting ---
def plot_clusters(X, labels, title, filename):
    plt.figure(figsize=(8, 6))
    if labels is not None:
        plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50, alpha=0.8)
    else:
        plt.scatter(X[:, 0], X[:, 1], s=50, alpha=0.8, color='gray') # Plot raw data if clustering failed
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.grid(True)
    plt.savefig(filename)
    print(f"\nSaved clustering visualization to {filename}")
    # plt.show() # Comment out for server run

# --- Main execution block ---
if __name__ == "__main__":
    n_samples = 300
    n_clusters_spectral = 2
    noise = 0.05

    # --- Dataset 1: Moons (Non-convex) ---
    print("\n=== Dataset: Moons ===")
    X_moons, y_moons = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    X_moons_std = StandardScaler().fit_transform(X_moons)

    # Apply Spectral Clustering
    # Gamma needs tuning - higher gamma focuses on closer points
    labels_spectral_moons = spectral_clustering_from_scratch(
        X_moons_std, n_clusters=n_clusters_spectral, gamma=15
    )
    plot_clusters(X_moons_std, labels_spectral_moons,
                  'Spectral Clustering on Moons Dataset (gamma=15)', 'spectral_moons.png')

    # Compare with K-Means (expected to fail here)
    print("\nApplying K-Means directly to Moons data (for comparison)...")
    kmeans_moons = KMeans(n_clusters=n_clusters_spectral, random_state=42, n_init='auto')
    labels_kmeans_moons = kmeans_moons.fit_predict(X_moons_std)
    plot_clusters(X_moons_std, labels_kmeans_moons,
                  'K-Means Clustering on Moons Dataset', 'kmeans_moons.png')


    # --- Dataset 2: Circles (Non-convex) ---
    print("\n=== Dataset: Circles ===")
    X_circles, y_circles = make_circles(n_samples=n_samples, factor=0.5, noise=noise, random_state=42)
    X_circles_std = StandardScaler().fit_transform(X_circles)

    # Apply Spectral Clustering
    # Gamma needs tuning
    labels_spectral_circles = spectral_clustering_from_scratch(
        X_circles_std, n_clusters=n_clusters_spectral, gamma=10
    )
    plot_clusters(X_circles_std, labels_spectral_circles,
                  'Spectral Clustering on Circles Dataset (gamma=10)', 'spectral_circles.png')

    # Compare with K-Means (expected to fail here)
    print("\nApplying K-Means directly to Circles data (for comparison)...")
    kmeans_circles = KMeans(n_clusters=n_clusters_spectral, random_state=42, n_init='auto')
    labels_kmeans_circles = kmeans_circles.fit_predict(X_circles_std)
    plot_clusters(X_circles_std, labels_kmeans_circles,
                  'K-Means Clustering on Circles Dataset', 'kmeans_circles.png')