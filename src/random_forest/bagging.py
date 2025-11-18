import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from random_forest.build_tree import _stop_too_deep, build_tree
from random_forest.tree import GuessNode, SplitNode


@dataclass
class BaggedTreeNode:
    """A collection of trees that predicts via majority vote."""

    trees: list[SplitNode | GuessNode]

    def predict(self, x):
        """Predict by taking the mode of all tree predictions.

        Args:
            x: Input features

        Returns:
            Most common prediction across all trees
        """
        # Get predictions from all trees
        predictions = jnp.array([tree.predict(x) for tree in self.trees])

        # Return the mode (most common value)
        values, counts = jnp.unique(predictions, return_counts=True)
        return values[jnp.argmax(counts)]


def build_bagged_tree(
    group,
    labels,
    bags: int,
    stopping_func: typing.Callable = _stop_too_deep,
    m: int | None = None,
    key: jax.Array | None = None,
    verbose: bool = False,
):
    """Build multiple decision trees on bootstrap samples (bagging).

    Args:
        group: Feature matrix of shape (num_features, num_samples)
        labels: Label array of shape (1, num_samples)
        bags: Number of trees to build
        stopping_func: Function to determine when to stop splitting
        m: Number of random features to consider at each split. If None, considers all features.
        key: JAX random key for bootstrap sampling and feature selection
        verbose: If True, show progress bar using tqdm

    Returns:
        BaggedTreeNode containing all the trees
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    num_samples = group.shape[1]
    trees = []

    # Setup progress bar if verbose
    iterator = range(bags)
    if verbose:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Building trees", unit="tree")
        except ImportError:
            pass  # Fall back to regular range if tqdm not available

    for i in iterator:
        # Split key for bootstrap sampling and tree building
        key, subkey_bootstrap, subkey_tree = jax.random.split(key, 3)

        # Create bootstrap sample (sample with replacement)
        bootstrap_indices = jax.random.choice(
            subkey_bootstrap, num_samples, shape=(num_samples,), replace=True
        )

        # Get bootstrap sample
        bootstrap_group = group[:, bootstrap_indices]
        bootstrap_labels = labels[:, bootstrap_indices]

        # Build tree on bootstrap sample
        tree = build_tree(
            group=bootstrap_group,
            labels=bootstrap_labels,
            stopping_func=stopping_func,
            depth=0,
            m=m,
            key=subkey_tree if m is not None else None,
        )

        trees.append(tree)

    return BaggedTreeNode(trees=trees)
