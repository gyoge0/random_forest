import jax
import jax.numpy as jnp

from random_forest.build_tree import build_tree
from random_forest.tree import GuessNode, SplitNode


def test_build_tree_on_simple_data():
    """Test that build_tree creates a valid tree on simple separable data."""
    # Create simple linearly separable data:
    # Class 0: x[0] < 0
    # Class 1: x[0] >= 0
    group = jnp.array(
        [
            [-2.0, -1.0, 1.0, 2.0],  # feature 0
            [0.0, 0.0, 0.0, 0.0],  # feature 1 (not useful)
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    tree = build_tree(group, labels)

    # Should create a split node
    assert isinstance(tree, SplitNode)

    # Verify predictions
    assert tree.predict([-1.5, 0.0]) == 0
    assert tree.predict([1.5, 0.0]) == 1


def test_build_tree_stops_at_depth_limit():
    """Test that build_tree respects depth stopping condition."""
    # Create data that could be split deeply
    group = jnp.array([[0.0, 1.0, 2.0, 3.0]])
    labels = jnp.array([[0, 1, 0, 1]])

    def shallow_stop(group, depth):
        return depth >= 1  # Stop after depth 0

    tree = build_tree(group, labels, stopping_func=shallow_stop)

    # Should be a split node at depth 0, but children should be leaves
    assert isinstance(tree, SplitNode)
    assert isinstance(tree.left_child, GuessNode)
    assert isinstance(tree.right_child, GuessNode)


def test_build_tree_single_sample():
    """Test that build_tree creates a leaf when there's only one sample."""
    group = jnp.array([[1.0]])
    labels = jnp.array([[5]])

    tree = build_tree(group, labels)

    assert isinstance(tree, GuessNode)
    assert tree.classification == 5


def test_build_tree_all_same_label():
    """Test that build_tree handles data with all same labels."""
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 1.0, 2.0, 3.0],
        ]
    )
    labels = jnp.array([[7, 7, 7, 7]])

    tree = build_tree(group, labels)

    # Could be either a leaf or a split, but should predict 7
    assert tree.predict([1.5, 0.5]) == 7
    assert tree.predict([3.5, 2.5]) == 7


def test_build_tree_xor_pattern():
    """Test build_tree on XOR-like pattern requiring multiple splits."""
    # XOR pattern: label is 1 if features differ in sign
    group = jnp.array(
        [
            [-1.0, -1.0, 1.0, 1.0],  # feature 0
            [-1.0, 1.0, -1.0, 1.0],  # feature 1
        ]
    )
    labels = jnp.array([[0, 1, 1, 0]])

    tree = build_tree(group, labels)

    # Should create splits to handle this pattern
    assert isinstance(tree, SplitNode)

    # Verify predictions
    assert tree.predict([-1.0, -1.0]) == 0
    assert tree.predict([-1.0, 1.0]) == 1
    assert tree.predict([1.0, -1.0]) == 1
    assert tree.predict([1.0, 1.0]) == 0


def test_build_tree_returns_most_common_label():
    """Test that leaf nodes return the most common label."""
    # More 0s than 1s
    group = jnp.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    labels = jnp.array([[0, 0, 0, 1, 1]])

    def immediate_stop(group, depth):
        return True  # Always stop

    tree = build_tree(group, labels, stopping_func=immediate_stop)

    assert isinstance(tree, GuessNode)
    assert tree.classification == 0  # Most common label


def test_build_tree_no_valid_splits():
    """Test build_tree when all feature values are identical."""
    # All feature values are the same, so no valid split is possible
    group = jnp.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
        ]
    )
    labels = jnp.array([[0, 1, 0]])

    # With a shallow depth limit to prevent deep recursion on degenerate splits
    def shallow_stop(group, depth):
        return depth > 2 or group.shape[1] <= 1

    tree = build_tree(group, labels, stopping_func=shallow_stop)

    # Will create splits until depth limit, then create leaves
    # The important thing is it doesn't crash and makes a prediction
    assert tree.predict([1.0, 2.0]) in [0, 1]  # Should predict one of the labels


def test_build_tree_chooses_best_feature():
    """Test that build_tree chooses the feature that best splits the data."""
    # Feature 0 perfectly separates the classes
    # Feature 1 doesn't help
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # feature 0: perfect separator at 2.5
            [5.0, 5.0, 5.0, 5.0],  # feature 1: all same, useless
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    tree = build_tree(group, labels)

    assert isinstance(tree, SplitNode)
    # Should choose feature 0 since it perfectly separates
    assert tree.feature == 0
    assert 2.0 < tree.threshold < 3.0


def test_build_tree_with_random_features():
    """Test that build_tree works with random feature selection."""
    # Create data with multiple features
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # feature 0
            [0.0, 0.0, 1.0, 1.0],  # feature 1
            [5.0, 5.0, 5.0, 5.0],  # feature 2 (useless)
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    # Build tree considering only 2 random features at each split
    key = jax.random.PRNGKey(42)
    tree = build_tree(group, labels, m=2, key=key)

    # Should still create a valid tree
    assert isinstance(tree, SplitNode)
    # Should make correct predictions
    assert tree.predict([1.5, 0.0, 5.0]) == 0
    assert tree.predict([3.5, 1.0, 5.0]) == 1


def test_build_tree_random_features_different_keys():
    """Test that different random keys can produce different trees."""
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # feature 0: perfect separator at 2.5
            [0.0, 0.0, 1.0, 1.0],  # feature 1: also perfect separator at 0.5
            [5.0, 6.0, 7.0, 8.0],  # feature 2: also perfect separator
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    # Build trees with different keys, considering only 1 feature
    key1 = jax.random.PRNGKey(1)
    key2 = jax.random.PRNGKey(2)

    tree1 = build_tree(group, labels, m=1, key=key1)
    tree2 = build_tree(group, labels, m=1, key=key2)

    # Both should be valid trees
    assert isinstance(tree1, SplitNode)
    assert isinstance(tree2, SplitNode)

    # They might use different features (not guaranteed, but likely)
    # The important thing is they both make correct predictions
    assert tree1.predict([1.5, 0.0, 5.0]) == 0
    assert tree2.predict([1.5, 0.0, 5.0]) == 0


def test_build_tree_m_equals_num_features():
    """Test that m=num_features behaves similarly to no restriction."""
    group = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 5.0, 5.0, 5.0],
        ]
    )
    labels = jnp.array([[0, 0, 1, 1]])

    # Build without restriction
    tree_unrestricted = build_tree(group, labels)

    # Build with m = num_features
    key = jax.random.PRNGKey(0)
    tree_restricted = build_tree(group, labels, m=2, key=key)

    # Both should make same predictions
    test_points = [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]]
    for point in test_points:
        assert tree_unrestricted.predict(point) == tree_restricted.predict(point)


def test_build_tree_m_larger_than_features():
    """Test that m > num_features is handled gracefully."""
    group = jnp.array([[1.0, 2.0, 3.0, 4.0]])
    labels = jnp.array([[0, 0, 1, 1]])

    key = jax.random.PRNGKey(0)
    # Request more features than available
    tree = build_tree(group, labels, m=10, key=key)

    # Should still work (will just use all available features)
    assert isinstance(tree, SplitNode)
    assert tree.predict([1.5]) == 0
    assert tree.predict([3.5]) == 1
