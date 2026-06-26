from .utils import md, code, make_notebook


def notebook_06():
    return make_notebook([

        md("""\
# Notebook 06: Decision Trees and Random Forests

All the models so far (linear regression, logistic regression) have been
**linear** — they draw straight lines and flat planes. They cannot model
curves, corners, or complex interactions without hand-crafted features.

**Decision trees** take a completely different approach.
They ask a sequence of yes/no questions, like a doctor's diagnosis flowchart
or a game of 20 questions, to arrive at a prediction.

And the best part: they are completely explainable. You can print the tree
and see EXACTLY why the model made any prediction.

**What you will learn:**
1. How decision trees make decisions (splitting rules)
2. Gini impurity — how we measure the quality of a split
3. Building a tree from scratch
4. Why deep trees overfit — and how to control it
5. Random forests — an ensemble that combines many trees
6. Feature importance — what the model thinks matters most

**Estimated time:** 75 minutes
"""),

        # ── Part 1: How decision trees work ──────────────────────────────────
        md("""\
---
## Part 1: How Decision Trees Work

A decision tree answers questions about your input features one at a time.
At each **node**, it checks a single feature against a threshold:

```
Is feature[i] <= threshold?
    YES → go left
    NO  → go right
```

At the **leaf nodes**, it outputs a prediction:
- Regression: average of all training samples that fell into this leaf
- Classification: most common class of all training samples in this leaf

The key question: **how do we choose which feature and which threshold to split on?**

We need a way to measure how "pure" each split makes the child groups.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

# ── Visualise what a decision tree does geometrically ──
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import make_classification

np.random.seed(42)
X, y = make_classification(n_samples=100, n_features=2,
                            n_redundant=0, n_informative=2,
                            random_state=42, n_clusters_per_class=1)

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X, y)

# ── Plot decision regions ──
h = 0.02
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = tree.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

ax = axes[0]
ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
ax.scatter(X[y==0, 0], X[y==0, 1], color='royalblue', s=60, edgecolors='white', zorder=5)
ax.scatter(X[y==1, 0], X[y==1, 1], color='crimson',   s=60, edgecolors='white', zorder=5)
ax.set_title("Decision tree: AXIS-ALIGNED rectangular regions\\n"
             "(each region = one path through the tree)", fontsize=11)
ax.set_xlabel('Feature 0'); ax.set_ylabel('Feature 1')
ax.grid(True, alpha=0.3)

# Right: the tree itself
plt.sca(axes[1])
plot_tree(tree, filled=True, feature_names=['Feature 0', 'Feature 1'],
          class_names=['Class 0', 'Class 1'], fontsize=9,
          impurity=False, proportion=False)
axes[1].set_title("The tree structure (depth=3)", fontsize=11)

plt.tight_layout()
plt.show()

print()
print("Notice: the decision boundaries are always horizontal or vertical lines.")
print("Each split cuts the feature space in half along ONE axis.")
print("Enough splits can approximate any decision boundary.")
"""),

        # ── Part 2: Gini impurity ─────────────────────────────────────────────
        md("""\
---
## Part 2: Gini Impurity — Measuring Split Quality

When we split a node, we want each child to be as **pure** as possible:
ideally, all samples in one child are class 0 and all in the other are class 1.

**Gini impurity** measures how mixed a group is:

```
Gini(node) = 1 - Σ pₖ²
```

Where `pₖ` is the proportion of class k samples in the node.

- Pure node (one class only): Gini = 1 - 1² = 0  (best possible)
- Perfectly mixed (50/50): Gini = 1 - (0.5² + 0.5²) = 0.5  (worst)

When evaluating a split, we compute the **weighted average** Gini of both children:

```
Gini_split = (n_left/n) × Gini(left) + (n_right/n) × Gini(right)
```

We choose the split that **minimises** this weighted Gini.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

def gini(labels):
    '''Compute Gini impurity for a list of labels.'''
    if len(labels) == 0:
        return 0.0
    classes, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    return 1.0 - np.sum(probs**2)

def weighted_gini(left_labels, right_labels):
    '''Weighted Gini impurity after a split.'''
    n = len(left_labels) + len(right_labels)
    return (len(left_labels)/n * gini(left_labels) +
            len(right_labels)/n * gini(right_labels))

# ── Visualise Gini impurity ──
p_class1 = np.linspace(0, 1, 200)
p_class0 = 1 - p_class1
gini_values = 1 - (p_class0**2 + p_class1**2)

plt.figure(figsize=(8, 4))
plt.plot(p_class1, gini_values, 'steelblue', linewidth=3)
plt.scatter([0, 0.5, 1.0], [0, 0.5, 0], color='crimson', s=150, zorder=5)
plt.annotate('Pure: all class 0\\nGini = 0', xy=(0, 0), xytext=(0.05, 0.35),
             fontsize=9, arrowprops=dict(arrowstyle='->', color='grey'))
plt.annotate('Pure: all class 1\\nGini = 0', xy=(1, 0), xytext=(0.7, 0.35),
             fontsize=9, arrowprops=dict(arrowstyle='->', color='grey'))
plt.annotate('50/50 mix\\nGini = 0.5\\n(worst)', xy=(0.5, 0.5), xytext=(0.55, 0.45),
             fontsize=9, arrowprops=dict(arrowstyle='->', color='grey'))
plt.xlabel('Proportion of class 1', fontsize=11)
plt.ylabel('Gini impurity', fontsize=11)
plt.title('Gini impurity: 0 = perfectly pure, 0.5 = maximally mixed', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ── Example: evaluating two possible splits ──
labels = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 1])
print("Labels:", labels)
print(f"Node Gini before split: {gini(labels):.4f}")
print()

# Split A: first 5 vs last 5
left_A,  right_A  = labels[:5], labels[5:]
print(f"Split A: left={left_A}, right={right_A}")
print(f"  Gini(left)={gini(left_A):.4f}, Gini(right)={gini(right_A):.4f}")
print(f"  Weighted Gini = {weighted_gini(left_A, right_A):.4f}")
print()

# Split B: [0,0,0,0,0] vs [1,1,1,1,1]
left_B  = np.array([0, 0, 0, 0, 0])
right_B = np.array([1, 1, 1, 1, 1])
print(f"Split B: left={left_B}, right={right_B}")
print(f"  Gini(left)={gini(left_B):.4f}, Gini(right)={gini(right_B):.4f}")
print(f"  Weighted Gini = {weighted_gini(left_B, right_B):.4f}")
print()
print("Split B is perfect (Gini=0) — the tree would pick it.")
"""),

        # ── Part 3: Building a tree from scratch ─────────────────────────────
        md("""\
---
## Part 3: Building a Decision Tree from Scratch

Here is the algorithm in plain English:

```
function GROW_TREE(data, current_depth):
    if current_depth >= max_depth or all samples same class:
        return Leaf(majority_class)

    best_feature, best_threshold = find_best_split(data)

    left_data  = data[data[best_feature] <= best_threshold]
    right_data = data[data[best_feature] >  best_threshold]

    left_child  = GROW_TREE(left_data,  current_depth + 1)
    right_child = GROW_TREE(right_data, current_depth + 1)

    return Node(feature=best_feature, threshold=best_threshold,
                left=left_child, right=right_child)
```

And `find_best_split` tries every feature and every possible threshold,
picking the one that minimises weighted Gini impurity.
"""),

        code("""\
import numpy as np

# ── Minimal decision tree implementation ──

class Leaf:
    def __init__(self, value):
        self.value = value  # majority class (classification) or mean (regression)

class Node:
    def __init__(self, feature, threshold, left, right):
        self.feature   = feature
        self.threshold = threshold
        self.left      = left
        self.right     = right

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1.0 - np.sum(probs**2)

def best_split(X, y):
    best_gini = float('inf')
    best_feat, best_thresh = None, None

    for feat in range(X.shape[1]):
        thresholds = np.unique(X[:, feat])
        for thresh in thresholds:
            left_mask  = X[:, feat] <= thresh
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            n = len(y)
            g = (left_mask.sum()/n * gini(y[left_mask]) +
                 right_mask.sum()/n * gini(y[right_mask]))
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh

    return best_feat, best_thresh

def grow_tree(X, y, depth=0, max_depth=4):
    # Pure node or max depth reached?
    if depth >= max_depth or len(np.unique(y)) == 1:
        return Leaf(np.bincount(y.astype(int)).argmax())

    feat, thresh = best_split(X, y)
    if feat is None:
        return Leaf(np.bincount(y.astype(int)).argmax())

    left_mask  = X[:, feat] <= thresh
    left  = grow_tree(X[left_mask],  y[left_mask],  depth+1, max_depth)
    right = grow_tree(X[~left_mask], y[~left_mask], depth+1, max_depth)
    return Node(feat, thresh, left, right)

def predict_one(node, x):
    if isinstance(node, Leaf):
        return node.value
    if x[node.feature] <= node.threshold:
        return predict_one(node.left, x)
    else:
        return predict_one(node.right, x)

def predict(tree, X):
    return np.array([predict_one(tree, x) for x in X])

# ── Test it ──
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tree = grow_tree(X_train, y_train, max_depth=4)
y_pred = predict(tree, X_test)
acc = (y_pred == y_test).mean()

print(f"Our scratch-built decision tree accuracy: {acc*100:.1f}%")
print()

# Compare with sklearn's tree
from sklearn.tree import DecisionTreeClassifier
sk_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
sk_tree.fit(X_train, y_train)
sk_acc = sk_tree.score(X_test, y_test)
print(f"Sklearn decision tree accuracy:           {sk_acc*100:.1f}%")
"""),

        # ── Part 4: Depth vs overfitting ─────────────────────────────────────
        md("""\
---
## Part 4: Tree Depth vs Overfitting

A deeper tree can fit the training data perfectly — it can create a tiny leaf
for each training sample. But that perfectly memorises the noise.

The `max_depth` hyperparameter is the most important one for trees.
Just like polynomial degree from Notebook 05, bigger is not always better.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

np.random.seed(42)
X, y = make_moons(n_samples=200, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

depths = [1, 2, 4, 8, 16]
fig, axes = plt.subplots(1, len(depths), figsize=(20, 4))

h = 0.02
x_min, x_max = X[:, 0].min()-0.5, X[:, 0].max()+0.5
y_min, y_max = X[:, 1].min()-0.5, X[:, 1].max()+0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

for ax, depth in zip(axes, depths):
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    clf.fit(X_train, y_train)
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    train_acc = clf.score(X_train, y_train)
    test_acc  = clf.score(X_test,  y_test)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
    ax.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1],
               color='royalblue', s=30, alpha=0.8)
    ax.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1],
               color='crimson',   s=30, alpha=0.8)
    ax.set_title(f"depth={depth}\\ntrain={train_acc:.2f} test={test_acc:.2f}",
                 fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

plt.suptitle('Decision tree: depth vs complexity\n(fragmented = overfitting)',
             fontsize=12, y=1.02)
plt.tight_layout()
plt.show()
"""),

        # ── Part 5: Random Forests ────────────────────────────────────────────
        md("""\
---
## Part 5: Random Forests — Many Trees, Better Predictions

A single decision tree has high variance — small changes in the training data
can produce a very different tree. This is overfitting.

**The ensemble idea:** build many different trees and average their predictions.
Errors that are random will cancel out. Signal that all trees agree on will remain.

**Random forests** make each tree different in two ways:
1. **Bootstrap sampling:** each tree trains on a random sample-with-replacement of the data
2. **Feature subsampling:** at each split, only consider a random subset of features

These two sources of randomness ensure the trees are diverse.
Diversity is what makes averaging work — if all trees made the same mistake,
averaging wouldn't help.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

np.random.seed(42)
X, y = make_moons(n_samples=300, noise=0.3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

h = 0.02
xx, yy = np.meshgrid(np.arange(X[:,0].min()-0.5, X[:,0].max()+0.5, h),
                     np.arange(X[:,1].min()-0.5, X[:,1].max()+0.5, h))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

models = [
    (DecisionTreeClassifier(max_depth=None, random_state=42), 'Single deep tree\n(overfits heavily)'),
    (RandomForestClassifier(n_estimators=10,  random_state=42), 'Random Forest\n(10 trees)'),
    (RandomForestClassifier(n_estimators=200, random_state=42), 'Random Forest\n(200 trees)'),
]

for ax, (model, title) in zip(axes, models):
    model.fit(X_train, y_train)
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    train_acc = model.score(X_train, y_train)
    test_acc  = model.score(X_test,  y_test)

    ax.contourf(xx, yy, Z, alpha=0.35, cmap='RdBu')
    ax.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1],
               color='royalblue', s=40, alpha=0.8)
    ax.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1],
               color='crimson', s=40, alpha=0.8)
    ax.set_title(f"{title}\\ntrain={train_acc:.3f}  test={test_acc:.3f}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

plt.suptitle('Single tree vs Random Forest\n(more trees → smoother, more generalised boundaries)',
             fontsize=12, y=1.02)
plt.tight_layout()
plt.show()
"""),

        # ── Part 6: Feature importance ────────────────────────────────────────
        md("""\
---
## Part 6: Feature Importance

After training a random forest, you can ask: **which features mattered most?**

Feature importance in random forests is computed by measuring how much
each feature reduces Gini impurity across all splits in all trees.
Higher = more important.

This is very useful for:
- Understanding what's driving predictions
- Removing irrelevant features to simplify the model
- Detecting data leakage (a feature that's suspiciously important might be leaking)
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

print(f"Random Forest accuracy: {rf.score(X_test, y_test)*100:.1f}%")

# Sort by importance
importances = rf.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

plt.figure(figsize=(12, 5))
plt.bar(range(len(importances)), importances[sorted_idx], color='steelblue', alpha=0.8)
plt.xticks(range(len(importances)),
           [feature_names[i] for i in sorted_idx],
           rotation=60, ha='right', fontsize=8)
plt.xlabel('Feature')
plt.ylabel('Importance (Gini reduction)')
plt.title('Random Forest: feature importance on breast cancer dataset', fontsize=12)
plt.tight_layout()
plt.show()

print()
print("Top 5 most important features:")
for i in sorted_idx[:5]:
    print(f"  {feature_names[i]:35s}  {importances[i]:.4f}")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Implement Gini impurity from scratch

Implement `gini(labels)` and `weighted_gini(left, right)` without using sklearn.
Verify your implementation matches the examples we showed above.

Hint: `from helpers.hints import hint; hint("06_ex1")`
"""),

        code("""\
import numpy as np

def my_gini(labels):
    '''
    Compute Gini impurity of an array of class labels.
    - labels: 1D array of integers (class indices)
    Returns: float in [0, 0.5] for binary classification
    '''
    # YOUR CODE HERE
    pass

def my_weighted_gini(left_labels, right_labels):
    '''Weighted Gini after splitting into left and right groups.'''
    # YOUR CODE HERE
    pass

# Test:
# perfect = np.array([0, 0, 0, 0, 0])
# mixed   = np.array([0, 1, 0, 1, 0, 1])
# print(f"Pure node Gini: {my_gini(perfect):.4f}  (should be 0)")
# print(f"Mixed node Gini: {my_gini(mixed):.4f}  (should be 0.5)")
#
# left  = np.array([0, 0, 0])
# right = np.array([1, 1, 1])
# print(f"Perfect split weighted Gini: {my_weighted_gini(left, right):.4f}  (should be 0)")
"""),

        md("""\
### Exercise 2: Find the best split manually

Given a 1D dataset with feature `x` and labels `y`, find the threshold
that minimises weighted Gini impurity. Try all midpoints between consecutive unique values.

Hint: `hint("06_ex2")`
"""),

        code("""\
import numpy as np

# Simple 1D dataset:
x = np.array([1.2, 2.4, 3.1, 3.8, 4.5, 5.6, 6.0, 7.2, 8.1, 9.0])
y = np.array([0,   0,   0,   0,   1,   1,   1,   1,   1,   1  ])

def find_best_threshold(x, y):
    '''
    Try all possible split thresholds for a 1D feature.
    Return the threshold that minimises weighted Gini.
    '''
    best_gini  = float('inf')
    best_thresh = None
    unique_vals = np.sort(np.unique(x))
    thresholds  = (unique_vals[:-1] + unique_vals[1:]) / 2  # midpoints

    for thresh in thresholds:
        left_mask  = x <= thresh
        right_mask = ~left_mask

        # YOUR CODE HERE:
        # Compute weighted Gini using my_weighted_gini
        # Update best_gini and best_thresh if this is better
        pass

    return best_thresh, best_gini

# best_t, best_g = find_best_threshold(x, y)
# print(f"Best threshold: {best_t}")
# print(f"Weighted Gini at best split: {best_g:.4f}  (should be 0 — perfect split exists!)")
print("Complete the implementation!")
"""),

        md("""\
### Exercise 3: Random forest from scratch (using sklearn trees)

Build a random forest manually:
1. Sample-with-replacement (bootstrap) to create 50 different training sets
2. Train a sklearn DecisionTreeClassifier on each
3. Make predictions: let each tree vote, majority wins

Compare your manual RF accuracy to sklearn's RandomForestClassifier.

Hint: `hint("06_ex3")`
"""),

        code("""\
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def my_random_forest(X_train, y_train, X_test, n_trees=50, max_depth=4):
    '''
    Build a random forest by:
    1. Bootstrap sampling
    2. Training individual trees
    3. Majority vote at prediction time
    '''
    n_samples = len(X_train)
    trees = []

    for i in range(n_trees):
        # Step 1: bootstrap sample (sample WITH replacement)
        idx = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X_train[idx]
        y_boot = y_train[idx]

        # Step 2: train a tree on the bootstrap sample
        tree = DecisionTreeClassifier(max_depth=max_depth, random_state=i)
        # YOUR CODE HERE: fit and store
        pass

    # Step 3: predict with each tree, majority vote
    # predictions = np.array([tree.predict(X_test) for tree in trees])  # (n_trees, n_test)
    # majority vote: most common prediction across all trees for each sample
    pass

# preds = my_random_forest(X_train, y_train, X_test)
# accuracy = (preds == y_test).mean()
# print(f"My random forest accuracy: {accuracy*100:.1f}%")

print("Complete the implementation!")
"""),

        md("""\
### Exercise 4: Feature importance on your own dataset

Use a Random Forest to find the most and least important features
of the California Housing dataset.

Remove the 2 least important features and retrain. Does accuracy change much?

Hint: `hint("06_ex4")`
"""),

        code("""\
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

data = fetch_california_housing()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# YOUR CODE HERE:
# 1. Train a RandomForestRegressor (n_estimators=100)
# 2. Print feature importances (sorted)
# 3. Remove the 2 LEAST important features
# 4. Retrain and compare RMSE

print("Start implementing!")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 06 Complete!

You now have two powerful families of models in your toolkit.

| Concept | Summary |
|---|---|
| **Decision tree** | Sequence of yes/no splits on one feature at a time |
| **Gini impurity** | Measures how mixed a group is; 0 = pure, 0.5 = perfectly mixed |
| **max_depth** | Key hyperparameter; too deep = overfitting, too shallow = underfitting |
| **Random forest** | Ensemble of diverse trees; averaging reduces variance |
| **Bootstrap** | Sample-with-replacement to make each tree see different data |
| **Feature importance** | How much each feature reduces impurity across all splits |

**Gradient descent vs decision trees:**
- Trees don't use gradients at all — they use a greedy search for best splits
- Trees are interpretable; neural networks are not
- For **tabular data**, random forests are often competitive with or better than neural networks
- For **images and text**, neural networks win decisively

**Next:** Open `07_neural_networks.ipynb` — build a neural network completely from scratch.
"""),
    ])
