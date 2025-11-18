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
):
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

    best_feature = None
    best_threshold = None
    best_loss = jnp.inf

    for f in range(group.shape[0]):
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

    return SplitNode(
        best_feature,
        best_threshold,
        left_child=build_tree(
            group=group[:, below_mask],
            labels=labels[:, below_mask],
            stopping_func=stopping_func,
            depth=depth + 1,
        ),
        right_child=build_tree(
            group=group[:, above_mask],
            labels=labels[:, above_mask],
            stopping_func=stopping_func,
            depth=depth + 1,
        ),
    )
