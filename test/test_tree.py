import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from random_forest.tree import GuessNode, SplitNode


def tree_nodes(max_depth=3):
    """Strategy for generating tree nodes with bounded depth."""
    leaf = st.builds(GuessNode, classification=st.integers(min_value=0, max_value=10))

    if max_depth == 0:
        return leaf

    # Recursive case: can be either a leaf or a split node
    split = st.builds(
        SplitNode,
        feature=st.integers(min_value=0, max_value=10),
        threshold=st.floats(
            min_value=-100, max_value=100, allow_nan=False, allow_infinity=False
        ),
        left_child=st.deferred(lambda: tree_nodes(max_depth - 1)),
        right_child=st.deferred(lambda: tree_nodes(max_depth - 1)),
    )
    return st.one_of(leaf, split)


@given(tree=tree_nodes(max_depth=10))
def test_predict_returns_leaf_value(tree):
    """Test that predict eventually returns a value from a GuessNode leaf."""
    # Create a random input vector with enough features
    x = np.random.randn(11)

    result = tree.predict(x)

    # Result should be an integer (the feature value from a GuessNode)
    assert isinstance(result, int)
    assert 0 <= result <= 10


@given(
    threshold=st.floats(
        min_value=-100, max_value=100, allow_nan=False, allow_infinity=False
    ),
    feature_idx=st.integers(min_value=0, max_value=10),
    left_value=st.integers(min_value=0, max_value=10),
    right_value=st.integers(min_value=0, max_value=10),
)
def test_split_node_branches_correctly(threshold, feature_idx, left_value, right_value):
    """Test that SplitNode correctly branches based on threshold."""
    # Create a simple tree with two leaf children
    left_child = GuessNode(classification=left_value)
    right_child = GuessNode(classification=right_value)
    tree = SplitNode(
        feature=feature_idx,
        threshold=threshold,
        left_child=left_child,
        right_child=right_child,
    )

    # Test with value less than threshold -> should go left
    x_left = np.zeros(11)
    x_left[feature_idx] = threshold - 1
    assert tree.predict(x_left) == left_value

    # Test with value greater than or equal to threshold -> should go right
    x_right = np.zeros(11)
    x_right[feature_idx] = threshold + 1
    assert tree.predict(x_right) == right_value

    # Test exact threshold value -> should go right
    x_threshold = np.zeros(11)
    x_threshold[feature_idx] = threshold
    assert tree.predict(x_threshold) == right_value


def test_deep_tree_predict():
    """Test predict on a manually constructed deep tree."""
    # Build a tree:
    #         split(feature=0, threshold=0.5)
    #        /                              \
    #   split(feature=1, threshold=1.5)    GuessNode(3)
    #   /                           \
    # GuessNode(1)              GuessNode(2)

    tree = SplitNode(
        feature=0,
        threshold=0.5,
        left_child=SplitNode(
            feature=1,
            threshold=1.5,
            left_child=GuessNode(classification=1),
            right_child=GuessNode(classification=2),
        ),
        right_child=GuessNode(classification=3),
    )

    # x[0] < 0.5 and x[1] < 1.5 -> left-left -> GuessNode(1)
    assert tree.predict([0.0, 0.0]) == 1

    # x[0] < 0.5 and x[1] >= 1.5 -> left-right -> GuessNode(2)
    assert tree.predict([0.0, 2.0]) == 2

    # x[0] >= 0.5 -> right -> GuessNode(3)
    assert tree.predict([1.0, 0.0]) == 3
    assert tree.predict([1.0, 2.0]) == 3
