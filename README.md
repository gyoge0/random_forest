# Random Forest Implementation in JAX

A from-scratch implementation of Random Forest classifier using JAX for numerical computing. This project demonstrates building decision trees with bootstrap aggregating (bagging) and random feature selection, all accelerated with JAX's vectorization capabilities.

## Features

- **Pure JAX Implementation**: Leverages JAX for automatic differentiation, vectorization, and GPU acceleration
- **Decision Trees**: Recursive tree building with Gini impurity loss
- **Random Forests**: Bootstrap aggregating with random feature selection
- **Pytree Integration**: Tree nodes registered as JAX pytrees for functional transformations
- **Progress Tracking**: Built-in tqdm support for monitoring training progress
- **Comprehensive Testing**: Full test suite with hypothesis property-based testing

## Project Structure

```
random_forest/
├── src/random_forest/
│   ├── tree.py           # Tree node classes (SplitNode, GuessNode)
│   ├── build_tree.py     # Decision tree construction algorithm
│   ├── bagging.py        # Random forest bagging implementation
│   └── loss.py           # Loss functions (Gini impurity)
├── test/
│   ├── test_tree.py      # Tree prediction tests
│   ├── test_build_tree.py # Tree building tests
│   ├── test_bagging.py   # Bagging tests
│   └── test_loss.py      # Loss function tests
├── scripts/
│   ├── fetal_health.py   # Example: fetal health classification
│   └── data/
│       └── fetal_health.csv
└── README.md
```

## Installation

This project uses [pixi](https://pixi.sh) for dependency management:

```bash
# Install dependencies
pixi install

# Activate the environment
pixi shell -e dev
```

## Usage

### Training a Random Forest

```python
import jax
import jax.numpy as jnp
from random_forest.bagging import build_bagged_tree

# Prepare data (features: num_features × num_samples, labels: 1 × num_samples)
features = jnp.array(...)  # Shape: (num_features, num_samples)
labels = jnp.array(...)     # Shape: (1, num_samples)

# Train random forest
key = jax.random.PRNGKey(42)
model = build_bagged_tree(
    group=features,
    labels=labels,
    bags=10,                    # Number of trees
    m=4,                        # Random features per split
    key=key,
    verbose=True                # Show progress bar
)

# Make predictions
prediction = model.predict(test_sample)
```

### Running the Fetal Health Example

```bash
pixi run -e dev python scripts/fetal_health.py
```

This will:
1. Load the fetal health dataset
2. Train a random forest classifier
3. Evaluate on train/test splits
4. Generate confusion matrices
5. Report per-class metrics (precision, recall, F1)

## Dataset

The example script uses the **Fetal Health Classification** dataset from Kaggle:

- **Source**: https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification
- **Features**: 21 numeric features extracted from cardiotocogram exams
- **Classes**: 3 classes (Normal, Suspect, Pathological)
- **Samples**: 2,126 total

### Results

With the default configuration (5 trees, max depth 15):

- **Test Accuracy**: 82.86%
- **Training Time**: ~2 minutes

**Per-Class Performance:**
- Class 1 (Normal): F1=0.903, Recall=0.994
- Class 2 (Suspect): F1=0.031, Recall=0.016 ⚠️
- Class 3 (Pathological): F1=0.788, Recall=0.722

## Key Implementation Details

### Random Feature Selection

At each split, the algorithm randomly samples `m` features (typically `√num_features`) to consider:

```python
m = int(jnp.sqrt(num_features))
```

### Bootstrap Sampling

Each tree is trained on a bootstrap sample (random sample with replacement):

```python
bootstrap_indices = jax.random.choice(key, num_samples, shape=(num_samples,), replace=True)
```

### JAX-Friendly Loss Computation

The Gini impurity uses masked loss computation to work with `vmap`:

```python
def gini_masked(labels, mask):
    # Count labels where mask is True using jnp.where
    counts = jax.vmap(lambda val: jnp.sum(jnp.where(mask & (labels == val), 1.0, 0.0)))(unique_vals)
    proportions = counts / jnp.sum(counts)
    return 1.0 - jnp.sum(proportions ** 2)
```

## Testing

Run the full test suite:

```bash
pixi run -e dev pytest test/ -v
```

The test suite includes:
- **Property-based tests** using Hypothesis for tree structures
- **Unit tests** for tree building and prediction
- **Integration tests** for random forests with bagging

## Performance Optimization Opportunities

Current bottlenecks:
1. **Prediction loop**: Individual predictions are not vectorized
2. **Tree building**: Recursive Python code with threshold evaluation
3. **Loss computation**: Could use simpler weighted sum approach

Future improvements:
- Vectorize/batch predictions
- JIT-compile tree building (challenging due to dynamic recursion)
- Flatten tree structure for GPU-friendly inference
- Parallel tree building

## Dependencies

- JAX (numerical computing, GPU acceleration)
- NumPy (data manipulation)
- Matplotlib (visualization)
- tqdm (progress bars)
- pytest (testing)
- hypothesis (property-based testing)

## License

This is an educational implementation for learning purposes.
