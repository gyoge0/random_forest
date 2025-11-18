"""Train a random forest classifier on the fetal health dataset."""

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from random_forest.bagging import build_bagged_tree


def load_data(filepath: str):
    """Load data from CSV file.

    Args:
        filepath: Path to CSV file

    Returns:
        Tuple of (features, labels) where:
            - features: array of shape (num_features, num_samples)
            - labels: array of shape (1, num_samples)
    """
    # Load CSV data
    data = np.loadtxt(filepath, delimiter=",", skiprows=1)

    # Split into features and labels
    features = data[:, :-1].T  # All columns except last, transposed to (features, samples)
    labels = data[:, -1:].T  # Last column, transposed to (1, samples)

    # Convert to JAX arrays
    features = jnp.array(features)
    labels = jnp.array(labels, dtype=jnp.int32)

    return features, labels


def train_test_split(features, labels, train_ratio=0.8, key=None):
    """Split data into training and test sets.

    Args:
        features: Feature matrix of shape (num_features, num_samples)
        labels: Label array of shape (1, num_samples)
        train_ratio: Fraction of data to use for training
        key: JAX random key for shuffling

    Returns:
        Tuple of (train_features, train_labels, test_features, test_labels)
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    num_samples = features.shape[1]
    num_train = int(num_samples * train_ratio)

    # Shuffle indices
    indices = jax.random.permutation(key, num_samples)

    # Split indices
    train_indices = indices[:num_train]
    test_indices = indices[num_train:]

    # Split data
    train_features = features[:, train_indices]
    train_labels = labels[:, train_indices]
    test_features = features[:, test_indices]
    test_labels = labels[:, test_indices]

    return train_features, train_labels, test_features, test_labels


def evaluate_accuracy(model, features, labels, verbose=False, batch_size=100):
    """Evaluate model accuracy.

    Args:
        model: Trained model with predict method
        features: Feature matrix of shape (num_features, num_samples)
        labels: True labels of shape (1, num_samples)
        verbose: If True, show progress bar
        batch_size: Number of samples to process in each batch for progress updates

    Returns:
        Tuple of (accuracy, predictions) where:
            - accuracy: float between 0 and 1
            - predictions: array of predicted labels
    """
    num_samples = features.shape[1]
    correct = 0
    predictions = []

    # Process in batches for progress tracking
    num_batches = (num_samples + batch_size - 1) // batch_size

    iterator = range(num_batches)
    if verbose:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Evaluating", unit="batch")
        except ImportError:
            pass

    for batch_idx in iterator:
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num_samples)

        # Predict for each sample in batch
        for i in range(start_idx, end_idx):
            prediction = model.predict(features[:, i])
            predictions.append(prediction)
            if prediction == labels[0, i]:
                correct += 1

    return correct / num_samples, np.array(predictions)


def compute_confusion_matrix(y_true, y_pred, num_classes):
    """Compute confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        num_classes: Number of classes

    Returns:
        Confusion matrix of shape (num_classes, num_classes)
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[int(true) - 1, int(pred) - 1] += 1  # Subtract 1 because classes are 1,2,3
    return cm


def plot_confusion_matrix(cm, class_names, title, filename):
    """Plot and save confusion matrix.

    Args:
        cm: Confusion matrix
        class_names: List of class names
        title: Plot title
        filename: File to save plot to
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Create heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    # Set ticks and labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           xlabel='Predicted Label',
           ylabel='True Label',
           title=title)

    # Rotate the tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to {filename}")
    plt.close()


def main():
    """Train and evaluate a random forest classifier."""
    print("Loading fetal health data...")
    features, labels = load_data("scripts/data/fetal_health.csv")

    print(f"Data shape: {features.shape[0]} features, {features.shape[1]} samples")
    print(f"Classes: {jnp.unique(labels)}")

    # Split data
    print("\nSplitting data into train/test sets...")
    key = jax.random.PRNGKey(42)
    key, subkey = jax.random.split(key)
    train_features, train_labels, test_features, test_labels = train_test_split(
        features, labels, train_ratio=0.8, key=subkey
    )

    print(f"Training samples: {train_features.shape[1]}")
    print(f"Test samples: {test_features.shape[1]}")

    # Train random forest
    print("\nTraining random forest...")
    key, subkey = jax.random.split(key)

    # Calculate m = sqrt(num_features) for random forest
    m = int(jnp.sqrt(features.shape[0]))
    print(f"Using m={m} random features per split")

    # Custom stopping function for faster training
    def stop_early(group, depth):
        # Stop if depth > 15 or too few samples
        return depth > 15 or group.shape[1] <= 5

    model = build_bagged_tree(
        group=train_features,
        labels=train_labels,
        bags=5,  # Reduced from 10 for faster training
        m=m,
        key=subkey,
        stopping_func=stop_early,
        verbose=True,
    )

    print(f"Trained {len(model.trees)} trees")

    # Evaluate on training set
    print("\nEvaluating on training set...")
    train_accuracy, train_predictions = evaluate_accuracy(
        model, train_features, train_labels, verbose=True
    )
    print(f"Training accuracy: {train_accuracy:.4f}")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_accuracy, test_predictions = evaluate_accuracy(
        model, test_features, test_labels, verbose=True
    )
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Compute and plot confusion matrices
    print("\nGenerating confusion matrices...")
    num_classes = len(jnp.unique(labels))
    class_names = [f"Class {i}" for i in range(1, num_classes + 1)]

    # Training confusion matrix
    train_cm = compute_confusion_matrix(
        train_labels[0], train_predictions, num_classes
    )
    plot_confusion_matrix(
        train_cm,
        class_names,
        "Training Set Confusion Matrix",
        "scripts/confusion_matrix_train.png"
    )

    # Test confusion matrix
    test_cm = compute_confusion_matrix(
        test_labels[0], test_predictions, num_classes
    )
    plot_confusion_matrix(
        test_cm,
        class_names,
        "Test Set Confusion Matrix",
        "scripts/confusion_matrix_test.png"
    )

    print("\nPer-class performance (Test Set):")
    for i in range(num_classes):
        # Calculate precision and recall for each class
        tp = test_cm[i, i]
        fp = test_cm[:, i].sum() - tp
        fn = test_cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        print(f"  {class_names[i]}: Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")


if __name__ == "__main__":
    main()
