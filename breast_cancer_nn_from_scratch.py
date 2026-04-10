import argparse
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray


class NeuralNetworkBinaryClassifier:
    """
    Simple fully-connected neural net:
    Input -> ReLU -> ReLU -> Sigmoid
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 16,
        hidden_layers: int = 2,
        learning_rate: float = 1e-2,
        l2_lambda: float = 1e-3,
        seed: int = 35,
    ) -> None:
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be at least 1")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.l2_lambda = l2_lambda
        self.rng = np.random.default_rng(seed)

        self.weights = []
        self.biases = []

        # He initialization for ReLU layers
        prev_dim = input_dim
        for _ in range(hidden_layers):
            w = self.rng.normal(0.0, np.sqrt(2.0 / prev_dim), size=(prev_dim, hidden_dim))
            b = np.zeros((1, hidden_dim))
            self.weights.append(w)
            self.biases.append(b)
            prev_dim = hidden_dim

        # Output layer
        w_out = self.rng.normal(0.0, np.sqrt(1.0 / prev_dim), size=(prev_dim, 1))
        b_out = np.zeros((1, 1))
        self.weights.append(w_out)
        self.biases.append(b_out)

        self.loss_history = []

    def forward(self, X: np.ndarray):
        activations = [X]
        pre_activations = []

        A = X
        for layer_idx in range(self.hidden_layers):
            Z = A @ self.weights[layer_idx] + self.biases[layer_idx]
            A = relu(Z)
            pre_activations.append(Z)
            activations.append(A)

        Z_out = A @ self.weights[-1] + self.biases[-1]
        A_out = sigmoid(Z_out)

        pre_activations.append(Z_out)
        activations.append(A_out)

        return activations, pre_activations

    def compute_loss(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        data_loss = binary_cross_entropy(y_true, y_prob)

        l2_term = 0.0
        for w in self.weights:
            l2_term += np.sum(w ** 2)
        l2_term = 0.5 * self.l2_lambda * l2_term / len(y_true)

        return data_loss + l2_term

    def backward(self, y_true: np.ndarray, activations, pre_activations):
        m = y_true.shape[0]

        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)

        # Output layer derivative for BCE + sigmoid
        A_out = activations[-1]  # shape (m, 1)
        dZ = A_out - y_true.reshape(-1, 1)

        grad_w[-1] = (activations[-2].T @ dZ) / m + self.l2_lambda * self.weights[-1]
        grad_b[-1] = np.sum(dZ, axis=0, keepdims=True) / m

        dA_prev = dZ @ self.weights[-1].T

        # Hidden layers backprop
        for layer_idx in range(self.hidden_layers - 1, -1, -1):
            dZ = dA_prev * relu_derivative(pre_activations[layer_idx])
            grad_w[layer_idx] = (activations[layer_idx].T @ dZ) / m + self.l2_lambda * self.weights[layer_idx]
            grad_b[layer_idx] = np.sum(dZ, axis=0, keepdims=True) / m

            if layer_idx > 0:
                dA_prev = dZ @ self.weights[layer_idx].T

        return grad_w, grad_b

    def step(self, grad_w, grad_b) -> None:
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grad_w[i]
            self.biases[i] -= self.learning_rate * grad_b[i]

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 2000, verbose_every: int = 100) -> None:
        for epoch in range(1, epochs + 1):
            activations, pre_activations = self.forward(X)
            y_prob = activations[-1].ravel()

            loss = self.compute_loss(y, y_prob)
            self.loss_history.append(loss)

            grad_w, grad_b = self.backward(y, activations, pre_activations)
            self.step(grad_w, grad_b)

            if epoch % verbose_every == 0 or epoch == 1 or epoch == epochs:
                train_preds = (y_prob >= 0.5).astype(int)
                train_acc = accuracy_score(y, train_preds)
                print(f"Epoch {epoch:4d} | Loss: {loss:.6f} | Train Acc: {train_acc:.4f}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        activations, _ = self.forward(X)
        return activations[-1].ravel()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    return Metrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        confusion=confusion_matrix(y_true, y_pred),
    )


def print_metrics(title: str, metrics: Metrics) -> None:
    print(f"\n{'=' * 60}")
    print(title)
    print(f"{'=' * 60}")
    print(f"Accuracy : {metrics.accuracy:.4f}")
    print(f"Precision: {metrics.precision:.4f}")
    print(f"Recall   : {metrics.recall:.4f}")
    print(f"F1 Score : {metrics.f1:.4f}")
    print("Confusion Matrix:")
    print(metrics.confusion)


def load_and_prepare_data(csv_path: str, seed: int = 35, train_size: int = 100):
    df = pd.read_csv(csv_path)

    # Match the Wisconsin Breast Cancer dataset layout used in your MATLAB code:
    # first useful label column is diagnosis
    if "diagnosis" not in df.columns:
        raise ValueError("Expected a 'diagnosis' column in the CSV.")

    # Drop obvious non-feature columns
    drop_cols = [col for col in ["id", "Unnamed: 32"] if col in df.columns]
    feature_df = df.drop(columns=drop_cols)

    # Shuffle data
    rng = np.random.default_rng(seed)
    shuffled_idx = rng.permutation(len(feature_df))
    feature_df = feature_df.iloc[shuffled_idx].reset_index(drop=True)

    train_df = feature_df.iloc[:train_size].copy()
    test_df = feature_df.iloc[train_size:].copy()

    # Labels: B -> 0, M -> 1
    y_train = (train_df["diagnosis"] == "M").astype(int).to_numpy()
    y_test = (test_df["diagnosis"] == "M").astype(int).to_numpy()

    X_train = train_df.drop(columns=["diagnosis"]).to_numpy(dtype=np.float64)
    X_test = test_df.drop(columns=["diagnosis"]).to_numpy(dtype=np.float64)

    # Normalize using train statistics only
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, y_train, X_test, y_test


def run_logistic_regression_baseline(X_train, y_train, X_test, y_test):
    model = LogisticRegression(max_iter=5000, random_state=35)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = compute_metrics(y_test, preds)
    print_metrics("Logistic Regression Baseline", metrics)

    print("\nClassification Report:")
    print(classification_report(y_test, preds, digits=4, zero_division=0))

    return model, metrics


def plot_loss(loss_history, save_path=None):
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(loss_history) + 1), loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"\nSaved loss plot to: {save_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Breast cancer classification with a from-scratch neural network.")
    parser.add_argument("--csv", type=str, default="data.csv", help="Path to CSV dataset")
    parser.add_argument("--train-size", type=int, default=100, help="Number of training samples")
    parser.add_argument("--epochs", type=int, default=2000, help="Training epochs")
    parser.add_argument("--hidden-dim", type=int, default=16, help="Hidden units per layer")
    parser.add_argument("--hidden-layers", type=int, default=2, help="Number of hidden layers")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 regularization strength")
    parser.add_argument("--seed", type=int, default=35, help="Random seed")
    parser.add_argument("--plot-path", type=str, default="training_loss.png", help="Where to save the loss plot")
    args = parser.parse_args()

    try:
        X_train, y_train, X_test, y_test = load_and_prepare_data(
            csv_path=args.csv,
            seed=args.seed,
            train_size=args.train_size,
        )
    except Exception as exc:
        print(f"Failed to load data: {exc}")
        sys.exit(1)

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape : {X_test.shape}")
    print(f"Train malignant ratio: {y_train.mean():.4f}")
    print(f"Test malignant ratio : {y_test.mean():.4f}")

    # Baseline
    _, baseline_metrics = run_logistic_regression_baseline(X_train, y_train, X_test, y_test)

    # From-scratch neural net
    model = NeuralNetworkBinaryClassifier(
        input_dim=X_train.shape[1],
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        learning_rate=args.lr,
        l2_lambda=args.l2,
        seed=args.seed,
    )

    model.fit(X_train, y_train, epochs=args.epochs, verbose_every=100)

    test_probs = model.predict_proba(X_test)
    test_preds = (test_probs >= 0.5).astype(int)

    nn_metrics = compute_metrics(y_test, test_preds)
    print_metrics("From-Scratch Neural Network", nn_metrics)

    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, digits=4, zero_division=0))

    print("\nSample predicted probabilities (first 10):")
    print(np.round(test_probs[:10], 4))

    print("\nModel comparison summary:")
    print(f"Baseline Logistic Regression Accuracy : {baseline_metrics.accuracy:.4f}")
    print(f"Neural Network Accuracy              : {nn_metrics.accuracy:.4f}")

    plot_loss(model.loss_history, save_path=args.plot_path)


if __name__ == "__main__":
    main()