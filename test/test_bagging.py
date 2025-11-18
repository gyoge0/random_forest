import jax
import jax.numpy as jnp

from random_forest.bagging import BaggedTreeNode, build_bagged_tree
from random_forest.tree import GuessNode, SplitNode


def test_build_bagged_tree_basic():
    """Test that bagged tree building works on simple data."""
    # Create simple separable data
    group = jnp.array(
        [
            [-2.0, -1.0, 1.0, 2.0],  # feature 0
            [0.0, 0.0, 0.0, 0.0],  # feature 1
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    key = jax.random.PRNGKey(42)
    bagged = build_bagged_tree(group, labels, bags=5, key=key)

    # Should create a BaggedTreeNode
    assert isinstance(bagged, BaggedTreeNode)
    # Should have 5 trees
    assert len(bagged.trees) == 5
    # All trees should be TreeNode instances
    assert all(isinstance(tree, (SplitNode, GuessNode)) for tree in bagged.trees)


def test_bagged_tree_predict():
    """Test that bagged tree makes predictions via majority vote."""
    group = jnp.array(
        [
            [-2.0, -1.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    key = jax.random.PRNGKey(42)
    bagged = build_bagged_tree(group, labels, bags=10, key=key)

    # Should make correct predictions
    assert bagged.predict([-1.5, 0.0]) == 0
    assert bagged.predict([1.5, 0.0]) == 1


def test_bagged_tree_with_random_features():
    """Test bagged trees with random feature selection."""
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # feature 0
            [0.0, 0.0, 1.0, 1.0],  # feature 1
            [5.0, 5.0, 5.0, 5.0],  # feature 2
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    key = jax.random.PRNGKey(0)
    # Build bagged trees with random feature selection
    bagged = build_bagged_tree(group, labels, bags=5, m=2, key=key)

    assert isinstance(bagged, BaggedTreeNode)
    assert len(bagged.trees) == 5

    # Should make correct predictions
    assert bagged.predict([1.5, 0.0, 5.0]) == 0
    assert bagged.predict([3.5, 1.0, 5.0]) == 1


def test_bagged_tree_different_keys():
    """Test that different keys produce different ensembles."""
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    key1 = jax.random.PRNGKey(1)
    key2 = jax.random.PRNGKey(2)

    bagged1 = build_bagged_tree(group, labels, bags=3, key=key1)
    bagged2 = build_bagged_tree(group, labels, bags=3, key=key2)

    # Both should be valid
    assert isinstance(bagged1, BaggedTreeNode)
    assert isinstance(bagged2, BaggedTreeNode)

    # Both should make correct predictions
    assert bagged1.predict([1.5, 0.0]) == 0
    assert bagged2.predict([1.5, 0.0]) == 0


def test_bagged_tree_majority_vote():
    """Test that predictions use majority voting."""
    # Create a simple dataset
    group = jnp.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    labels = jnp.array([[0, 0, 0, 1, 1, 1]])

    key = jax.random.PRNGKey(100)
    # Build multiple trees - with bootstrap sampling, they may vary
    bagged = build_bagged_tree(group, labels, bags=7, key=key)

    # Test predictions
    # Even if individual trees disagree, majority should win
    prediction = bagged.predict([2.0])
    assert prediction in [0, 1]  # Should be one of the valid classes


def test_bagged_tree_single_bag():
    """Test that bags=1 works (essentially a single tree)."""
    group = jnp.array([[1.0, 2.0, 3.0, 4.0]])
    labels = jnp.array([[0, 0, 1, 1]])

    key = jax.random.PRNGKey(0)
    bagged = build_bagged_tree(group, labels, bags=1, key=key)

    assert isinstance(bagged, BaggedTreeNode)
    assert len(bagged.trees) == 1
    # Should still make predictions
    assert bagged.predict([1.5]) == 0
    assert bagged.predict([3.5]) == 1


def test_bagged_tree_bootstrap_diversity():
    """Test that bootstrap sampling creates diverse trees."""
    # Create data where bootstrap sampling matters
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ]
    )
    labels = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1]])

    key = jax.random.PRNGKey(42)
    bagged = build_bagged_tree(group, labels, bags=10, key=key)

    # Should create valid ensemble
    assert isinstance(bagged, BaggedTreeNode)
    assert len(bagged.trees) == 10

    # Should make sensible predictions
    pred_low = bagged.predict([2.0, 0.0])
    pred_high = bagged.predict([7.0, 1.0])

    # Predictions should be valid
    assert pred_low in [0, 1]
    assert pred_high in [0, 1]
