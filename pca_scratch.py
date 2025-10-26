import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def pca_from_scratch(X, n_components):
    """
    Performs PCA from scratch using NumPy.

    Args:
        X (np.ndarray): Input data (n_samples, n_features).
        n_components (int): Number of principal components to keep.

    Returns:
        np.ndarray: Transformed data (n_samples, n_components).
        np.ndarray: Eigenvectors (principal components).
        np.ndarray: Eigenvalues.
    """
    print(f"\n--- Running PCA for {n_components} components ---")

    # 1. Standardize the data
    X_std = StandardScaler().fit_transform(X)
    print("Data standardized.")

    # 2. Compute the Covariance Matrix
    cov_matrix = np.cov(X_std, rowvar=False)
    print("Covariance matrix computed.")
    # 

    # 3. Calculate Eigenvectors and Eigenvalues
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    print("Eigenvectors and eigenvalues calculated.")
    # [Image showing eigenvectors representing directions]

    # 4. Sort Eigenvectors by Eigenvalues (descending)
    eigen_pairs = [(np.abs(eigenvalues[i]), eigenvectors[:, i]) for i in range(len(eigenvalues))]
    eigen_pairs.sort(key=lambda pair: pair[0], reverse=True)
    print("Eigenvectors sorted by eigenvalues.")

    # 5. Select Principal Components (Top k eigenvectors)
    top_k_eigenvectors = [pair[1] for pair in eigen_pairs[:n_components]]
    W = np.hstack([vec.reshape(-1, 1) for vec in top_k_eigenvectors])
    print(f"Selected top {n_components} eigenvectors to form projection matrix W.")

    # 6. Project the Data
    X_pca = X_std.dot(W)
    print(f"Data projected onto {n_components} dimensions.")

    # Calculate explained variance ratio
    total_variance = sum(np.abs(eigenvalues)) # Use abs for safety with potential numerical issues
    explained_variance_ratio = [np.abs(val) / total_variance for val in sorted(eigenvalues, reverse=True)]
    cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
    print(f"Explained variance ratio by component: {[f'{x:.4f}' for x in explained_variance_ratio]}")
    print(f"Cumulative explained variance ratio: {[f'{x:.4f}' for x in cumulative_variance_ratio]}")
    if n_components > 0:
      print(f"Variance explained by first {n_components} components: {cumulative_variance_ratio[n_components-1]:.4f}")

    return X_pca, W, eigenvalues

# --- Example Usage with Iris Dataset ---
if __name__ == "__main__":
    # Load Iris data
    iris = load_iris()
    X = iris.data # Shape (150, 4)
    y = iris.target # Shape (150,)

    # Perform PCA to reduce to 2 components
    n_components_pca = 2
    X_pca_result, pca_vectors, pca_values = pca_from_scratch(X, n_components_pca)

    # Visualize the result
    plt.figure(figsize=(8, 6))
    colors = ['r', 'g', 'b']
    for i, target_name in enumerate(iris.target_names):
        plt.scatter(X_pca_result[y == i, 0], X_pca_result[y == i, 1],
                    color=colors[i], lw=2, label=target_name)
    plt.title('PCA of Iris dataset (2 Components)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(loc='best', shadow=False, scatterpoints=1)
    plt.grid(True)
    plt.savefig("pca_iris_visualization.png")
    print("\nSaved PCA visualization to pca_iris_visualization.png")
    # plt.show() # Can comment out plt.show() if running on a server without display