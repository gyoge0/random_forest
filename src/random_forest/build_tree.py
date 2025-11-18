import typing

import jax
import jax.numpy as jnp

from random_forest.loss import gini_masked
from random_forest.tree import GuessNode, SplitNode


def _stop_too_deep(group, depth: int):
    return depth > 50 or group.shape[1] <= 1


def _guess(labels):
    values, counts = jnp.unique(labels, return_counts=True)
    if len(values) == 0:
        return GuessNode(classification=0)
    most_common = values[jnp.argmax(counts)]
    return GuessNode(classification=int(most_common))


def build_tree(
    group,
    labels,
    stopping_func: typing.Callable = _stop_too_deep,
    depth: int = 0,
    m: int | None = None,
    key: jax.Array | None = None,
):
    """Build a decision tree.

    Args:
        group: Feature matrix of shape (num_features, num_samples)
        labels: Label array of shape (1, num_samples)
        stopping_func: Function to determine when to stop splitting
        depth: Current depth in the tree
        m: Number of random features to consider at each split. If None, considers all features.
        key: JAX random key for feature selection. Required if m is specified.

    Returns:
        A SplitNode or GuessNode representing the tree
    """
    if stopping_func(group=group, depth=depth):
        return _guess(labels)

    def compute_split_loss_vectorized(feature_idx, thresholds):
        """Compute loss for all thresholds of a given feature using JAX."""
        # thresholds shape: (num_thresholds,)
        # Broadcast comparison: (num_thresholds, num_samples)
        below_masks = group[feature_idx, :][None, :] < thresholds[:, None]

        # For each threshold, compute the loss using masks (JAX-friendly!)
        def loss_for_threshold(below_mask):
            below_loss = gini_masked(labels[0], below_mask)
            above_loss = gini_masked(labels[0], ~below_mask)
            return below_loss + above_loss

        # vmap over thresholds - now JAX-compatible!
        losses = jax.vmap(loss_for_threshold)(below_masks)
        return losses

    # Determine which features to consider
    num_features = group.shape[0]
    if m is None:
        # Consider all features
        features_to_try = range(num_features)
    else:
        # Randomly select m features
        assert key is not None, "key must be provided when m is specified"
        # Split key for this node and children
        key, subkey = jax.random.split(key)
        # Sample m features without replacement
        m_actual = min(m, num_features)
        features_to_try = jax.random.choice(
            subkey, num_features, shape=(m_actual,), replace=False
        )

    best_feature = None
    best_threshold = None
    best_loss = jnp.inf

    for f in features_to_try:
        f = int(f)  # Convert from JAX array to Python int
        x = jnp.sort(group[f, :]) / 2.0
        thresholds = x[1:] + x[:-1]
        if len(thresholds) == 0:
            continue

        # Compute losses for all thresholds at once using JAX
        losses = compute_split_loss_vectorized(f, thresholds)
        min_idx = jnp.argmin(losses)
        min_loss = losses[min_idx]

        if min_loss < best_loss:
            best_feature = f
            best_threshold = thresholds[min_idx]
            best_loss = min_loss

    if best_feature is None:
        return _guess(labels)

    below_mask = group[best_feature, :] < best_threshold
    above_mask = ~below_mask

    # Split key for left and right children if using random features
    if m is not None and key is not None:
        key_left, key_right = jax.random.split(key)
    else:
        key_left, key_right = None, None

    return SplitNode(
        best_feature,
        best_threshold,
        left_child=build_tree(
            group=group[:, below_mask],
            labels=labels[:, below_mask],
            stopping_func=stopping_func,
            depth=depth + 1,
            m=m,
            key=key_left,
        ),
        right_child=build_tree(
            group=group[:, above_mask],
            labels=labels[:, above_mask],
            stopping_func=stopping_func,
            depth=depth + 1,
            m=m,
            key=key_right,
        ),
    )
