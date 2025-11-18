import jax
import jax.numpy as jnp


def gini_masked(labels, mask):
    """Compute Gini impurity for masked labels (JAX-friendly for vmap).

    Args:
        labels: 1D array of labels
        mask: 1D boolean array indicating which labels to include

    Returns:
        Gini impurity for masked labels
    """
    # Get all unique labels to count
    unique_vals = jnp.unique(labels)

    # For each unique value, count occurrences where mask is True
    def count_class(val):
        return jnp.sum(jnp.where(mask & (labels == val), 1.0, 0.0))

    counts = jax.vmap(count_class)(unique_vals)
    total = jnp.sum(counts)

    # Avoid division by zero
    proportions = jnp.where(total > 0, counts / total, 0.0)
    return 1.0 - jnp.sum(proportions**2)
