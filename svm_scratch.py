import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

 
print("--- svm_scratch.py STARTED ---") # <-- ADD THIS LINE

class LinearSVM:
    """
    Simple Linear SVM classifier implemented using gradient descent.
    Uses the Hinge Loss function.
    """
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param # Regularization parameter
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        print(f"Initialized LinearSVM (lr={self.lr}, lambda={self.lambda_param}, iters={self.n_iters})")

    def _hinge_loss_gradient(self, x_i, y_i):
        """ Calculates gradients for hinge loss + L2 regularization """
        condition = y_i * (np.dot(x_i, self.weights) - self.bias) >= 1

        if condition:
            # Derivative of regularization term only
            dw = 2 * self.lambda_param * self.weights
            db = 0
        else:
            # Derivative of loss term + regularization term
            dw = 2 * self.lambda_param * self.weights - x_i * y_i # Corrected dot product
            db = y_i

        return dw, db

    def fit(self, X, y):
        """ Train the SVM model """
        n_samples, n_features = X.shape

        # Important: SVM assumes labels are -1 and 1
        y_ = np.where(y <= 0, -1, 1)

        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0

        print("\n--- Training Linear SVM ---")
        # Stochastic Gradient Descent (more common for basic SVM from scratch)
        for i in range(self.n_iters):
            # Iterate through each sample
            for idx in range(n_samples):
                x_i = X[idx]
                y_i = y_[idx]

                dw, db = self._hinge_loss_gradient(x_i, y_i)

                # Update weights and bias
                self.weights -= self.lr * dw
                self.bias -= self.lr * db

            # Optional: Print progress
            if (i + 1) % (self.n_iters // 10) == 0:
                 print(f"SVM Iteration {i+1}/{self.n_iters}")
        print("--- SVM Training Complete ---")


    def predict(self, X):
        """ Predict class labels for samples in X """
        # Linear model prediction: sign(w.x - b)
        linear_output = np.dot(X, self.weights) - self.bias
        # Return labels as 0 or 1 (matching original Iris labels)
        predictions = np.sign(linear_output)
        return np.where(predictions == -1, 0, 1)

# --- Visualize SVM Decision Boundary Function ---
def plot_svm_boundary(X, y, model, title="SVM Decision Boundary", feature_names=None):
    plt.figure(figsize=(8, 6))

    # Plot data points (only works for 2 features)
    if X.shape[1] != 2:
        print("Warning: Cannot plot decision boundary for > 2 features.")
        return

    colors = ['r', 'g'] # Assuming two classes 0 and 1
    class_names = ['Class 0', 'Class 1'] # Generic names
    for i, target_name in enumerate(class_names):
         plt.scatter(X[y == i, 0], X[y == i, 1],
                     color=colors[i], lw=2, label=target_name, alpha=0.8)

    # Create a mesh grid
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 50),
                         np.linspace(ylim[0], ylim[1], 50))

    # Predict on the grid points
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    # Need to have a predict_raw or decision_function for contours ideally
    # We'll use the linear output before sign for the contour levels
    Z_linear = np.dot(grid_points, model.weights) - model.bias
    Z = Z_linear.reshape(xx.shape)


    # Plot the decision boundary (where linear_output = 0)
    # Plot margins (where linear_output = -1 and +1)
    ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5,
               linestyles=['--', '-', '--'])

    plt.title(title)
    if feature_names:
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
    else:
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
    plt.legend(loc='best', shadow=False, scatterpoints=1)
    plt.grid(True)
    plt.savefig("svm_iris_visualization.png")
    print("\nSaved SVM visualization to svm_iris_visualization.png")
    # plt.show() # Can comment out if running on a server

# --- Main execution block ---
if __name__ == "__main__":
    print("--- RUNNING MAIN BLOCK ---")
    # Load Iris data
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names

    # Use only 2 classes (e.g., Versicolor vs Virginica, classes 1 and 2)
    # These are harder to separate linearly than Setosa vs Versicolor
    mask = (y == 1) | (y == 2)
    X_svm = X[mask]
    y_svm = y[mask]
    # Adjust labels to be 0 and 1 for easier processing with our SVM predict
    y_svm = np.where(y_svm == 1, 0, 1)

    # Use only 2 features for visualization (e.g., petal length and petal width)
    feature_idx1 = 2 # Petal length
    feature_idx2 = 3 # Petal width
    X_svm_2d = X_svm[:, [feature_idx1, feature_idx2]]
    feature_names_2d = [feature_names[feature_idx1], feature_names[feature_idx2]]


    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_svm_2d, y_svm, test_size=0.2, random_state=42, stratify=y_svm
    )

    # Standardize the features (important for SVM)
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test) # Use transform only on test data
    print("DEBUG: Reached SVM training section...") # Add this line
 
    # Train the SVM
    svm = LinearSVM(learning_rate=0.01, lambda_param=0.01, n_iters=1000)
    svm.fit(X_train_std, y_train)

    # Make predictions on the test set
    predictions = svm.predict(X_test_std)

    # Calculate Accuracy
    accuracy = np.mean(predictions == y_test)
    print(f"\nSVM Test Accuracy on Iris (Versicolor vs Virginica, 2 features): {accuracy * 100:.2f}%")

    # Visualize the decision boundary using the standardized training data
    plot_svm_boundary(X_train_std, y_train, svm,
                      title="Linear SVM Decision Boundary (Iris - Versicolor vs Virginica)",
                      feature_names=feature_names_2d)