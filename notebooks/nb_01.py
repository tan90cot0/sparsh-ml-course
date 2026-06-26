from .utils import md, code, make_notebook


def notebook_01():
    return make_notebook([

        md("""\
# Notebook 01: What Is Machine Learning?

Before we write a single line of model code, let's build a crystal-clear
mental model of what machine learning actually is.

Not the hype version. Not the buzzword version.
The honest, concrete, from-first-principles version.

**What you will learn:**
1. The core idea behind ML — function approximation
2. The three types of ML problems
3. What a "dataset" really is (X and y)
4. What a "model" really is (a parameterised function)
5. What a "loss function" really is (a measure of wrongness)
6. What "training" really is (adjusting parameters to reduce loss)
7. Explore a real dataset from scratch

**Estimated time:** 45 minutes
"""),

        # ── Part 1: The Core Idea ────────────────────────────────────────────
        md("""\
---
## Part 1: What Machine Learning Actually Is

Here is the honest, one-paragraph description:

> **Machine learning is finding a function that maps inputs to outputs,
> by adjusting the function's parameters until it fits the data well enough.**

That's it. No magic. No "thinking machines". No mystery.

Let's unpack that sentence word by word.

---

### "Finding a function"

A function takes something in and produces something out.

```
input ──→ f(input) ──→ output
```

Examples:
- `height ──→ f ──→ predicted weight`
- `photo of cat or dog ──→ f ──→ "cat" or "dog"`
- `email text ──→ f ──→ "spam" or "not spam"`
- `28×28 pixel image ──→ f ──→ digit 0–9`
- `patient symptoms ──→ f ──→ disease probability`

ML is about finding the right `f`.

---

### "By adjusting parameters"

The function `f` has knobs — called **parameters** (or **weights**).
Turning the knobs changes the function's behaviour.

```
f(x; w, b) = w * x + b
```

Here `w` and `b` are parameters. Different values of `w` and `b` give
completely different functions. Learning = finding the right values.

---

### "Until it fits the data well enough"

We measure "well enough" with a **loss function** — a number that says
how wrong our current function is on our training data.

Training = repeatedly adjusting parameters to make this number smaller.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)

# ── The simplest possible ML problem ──
# We want to predict a person's weight from their height.
# This is a function: weight = f(height)

# Some real-ish data (height in cm, weight in kg):
heights = np.array([155, 160, 163, 165, 168, 170, 172, 175, 178, 180,
                    182, 185, 188, 190, 193])
weights = np.array([ 55,  58,  61,  62,  65,  67,  70,  73,  76,  78,
                     80,  84,  87,  89,  92])

# ── Plot the data ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(heights, weights, color='steelblue', s=80, zorder=3)
axes[0].set_xlabel('Height (cm)', fontsize=12)
axes[0].set_ylabel('Weight (kg)', fontsize=12)
axes[0].set_title('The data: height → weight', fontsize=13)
axes[0].grid(True, alpha=0.3)

# ── Try three different functions (three different lines) ──
h_range = np.linspace(150, 200, 100)

# Function 1: bad guess
w1, b1 = 0.3, 10
# Function 2: better
w2, b2 = 0.6, -35
# Function 3: pretty good
w3, b3 = 0.7, -56

axes[1].scatter(heights, weights, color='steelblue', s=80, zorder=3, label='actual data')
axes[1].plot(h_range, w1*h_range + b1, 'r--', linewidth=2, label=f'guess 1: y={w1}x+{b1}')
axes[1].plot(h_range, w2*h_range + b2, 'orange', linewidth=2, linestyle='--',
             label=f'guess 2: y={w2}x+{b2}')
axes[1].plot(h_range, w3*h_range + b3, 'seagreen', linewidth=2,
             label=f'guess 3: y={w3}x+{b3}')
axes[1].set_xlabel('Height (cm)', fontsize=12)
axes[1].set_ylabel('Weight (kg)', fontsize=12)
axes[1].set_title('Three candidate functions', fontsize=13)
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("The goal of ML: find the function (the line) that fits the data best.")
print("'Training' is the process of automatically finding that function.")
"""),

        code("""\
import numpy as np

# ── How do we know which function is "best"? ──
# We need a number that measures how wrong a function is.
# That number is the LOSS (or error, or cost).

heights = np.array([155, 160, 163, 165, 168, 170, 172, 175, 178, 180,
                    182, 185, 188, 190, 193], dtype=float)
weights = np.array([ 55,  58,  61,  62,  65,  67,  70,  73,  76,  78,
                     80,  84,  87,  89,  92], dtype=float)

def predict(h, w, b):
    return w * h + b

def mean_squared_error(y_true, y_pred):
    # Average of (actual - predicted)^2
    # Squaring makes all errors positive and penalises big errors more
    return np.mean((y_true - y_pred) ** 2)

# Compare the three guesses from before:
guesses = [
    (0.3,  10,  'guess 1 (bad)'),
    (0.6, -35,  'guess 2 (better)'),
    (0.7, -56,  'guess 3 (good)'),
]

print("How wrong is each function? (lower loss = better fit)")
print()
for w, b, label in guesses:
    preds = predict(heights, w, b)
    loss = mean_squared_error(weights, preds)
    print(f"  {label:20s}  w={w:.1f}, b={b:4.0f}  →  loss = {loss:.2f}")

print()
print("The 'best' function has the LOWEST loss.")
print("Training is the process of automatically finding w and b that minimise loss.")
"""),

        # ── Part 2: Three types of ML ────────────────────────────────────────
        md("""\
---
## Part 2: Three Types of Machine Learning Problems

Not all ML problems are the same. There are three broad categories.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
np.random.seed(7)

# ── 1. Regression ──
# Output is a continuous number.
# Example: predict house price (not a category, but a number)
ax = axes[0]
x = np.linspace(0, 10, 50)
y = 2.5 * x + 5 + np.random.randn(50) * 2
ax.scatter(x, y, color='steelblue', s=40, alpha=0.7)
ax.plot(x, 2.5*x + 5, 'crimson', linewidth=2)
ax.set_title('Regression\\nOutput: a continuous number\\n(e.g. house price, temperature)', fontsize=11)
ax.set_xlabel('Input feature')
ax.set_ylabel('Output (continuous)')
ax.grid(True, alpha=0.3)
ax.annotate('The model predicts\\nany real number', xy=(7, 20), fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# ── 2. Classification ──
# Output is a category (class).
# Example: is this email spam? Is this tumour benign or malignant?
ax2 = axes[1]
n = 50
x_class0 = np.random.randn(n, 2) + np.array([2, 2])
x_class1 = np.random.randn(n, 2) + np.array([5, 5])
ax2.scatter(x_class0[:,0], x_class0[:,1], color='royalblue', s=50,
            label='Class 0 (e.g. benign)', zorder=3)
ax2.scatter(x_class1[:,0], x_class1[:,1], color='crimson', s=50,
            label='Class 1 (e.g. malignant)', zorder=3)
# Decision boundary
x_line = np.linspace(-1, 9, 100)
ax2.plot(x_line, x_line, 'k--', linewidth=2, label='decision boundary')
ax2.set_title('Classification\\nOutput: a category\\n(e.g. spam/not-spam, cat/dog)', fontsize=11)
ax2.legend(fontsize=8, loc='upper left')
ax2.grid(True, alpha=0.3)

# ── 3. Clustering (unsupervised) ──
# No labels. The algorithm finds structure on its own.
# Example: group customers by behaviour, find similar documents
ax3 = axes[2]
centres = np.array([[2, 2], [7, 7], [2, 8]])
for i, centre in enumerate(centres):
    pts = np.random.randn(30, 2) * 0.8 + centre
    colors = ['royalblue', 'seagreen', 'crimson']
    ax3.scatter(pts[:,0], pts[:,1], color=colors[i], s=50, alpha=0.7,
                label=f'Group {i+1}')
    ax3.scatter(*centre, color=colors[i], s=200, marker='*', edgecolors='black',
                linewidth=1, zorder=5)
ax3.set_title('Clustering (unsupervised)\\nNo labels given\\n(e.g. customer segments)', fontsize=11)
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

plt.suptitle('Three types of ML problems', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()

print()
print("This course focuses on SUPERVISED learning (regression + classification).")
print("Supervised = you have labelled data: (input, correct output) pairs.")
print("Unsupervised = you only have inputs; the algorithm finds structure itself.")
"""),

        # ── Part 3: What is a dataset ────────────────────────────────────────
        md("""\
---
## Part 3: What Is a Dataset?

In supervised ML, a dataset is always two things:

**X** — the feature matrix
- Shape: `(n_samples, n_features)`
- Each row = one sample (one house, one patient, one email, one image)
- Each column = one feature (one measurement or attribute)

**y** — the target vector
- Shape: `(n_samples,)`
- Each element = the "correct answer" for the corresponding row of X
- For regression: a number (e.g. 450000 for house price)
- For classification: a category (e.g. 0 for "benign", 1 for "malignant")

That's all a dataset is. A table of inputs and a column of answers.
"""),

        code("""\
import numpy as np
from sklearn.datasets import load_iris

# ── Load a real dataset ──
# The Iris dataset: 150 flowers, each described by 4 measurements
# Goal: classify which of 3 species each flower is
iris = load_iris()

X = iris.data     # shape (150, 4)
y = iris.target   # shape (150,)

print("=== The Iris Dataset ===")
print()
print(f"X.shape = {X.shape}  → {X.shape[0]} samples (flowers), {X.shape[1]} features each")
print(f"y.shape = {y.shape}  → {y.shape[0]} labels (one per flower)")
print()
print(f"Feature names: {iris.feature_names}")
print(f"Target names:  {iris.target_names}")
print()
print("First 5 rows of X (features):")
print("  sepal_len  sepal_wid  petal_len  petal_wid")
for row in X[:5]:
    print(f"  {row[0]:.1f}       {row[1]:.1f}       {row[2]:.1f}       {row[3]:.1f}")
print()
print("First 5 values of y (targets):")
for i, label in enumerate(y[:5]):
    print(f"  y[{i}] = {label}  ({iris.target_names[label]})")
print()
print("So the ML task is: given a flower's measurements (X), predict its species (y).")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target
colors = ['royalblue', 'seagreen', 'crimson']

# ── Visualise the dataset ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: sepal length vs petal length
ax = axes[0]
for class_idx in range(3):
    mask = y == class_idx
    ax.scatter(X[mask, 0], X[mask, 2],
               color=colors[class_idx],
               label=iris.target_names[class_idx],
               s=60, alpha=0.8)
ax.set_xlabel('Sepal length (cm)', fontsize=12)
ax.set_ylabel('Petal length (cm)', fontsize=12)
ax.set_title('Feature space: sepal length vs petal length', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

# Right: petal length distribution per class
ax2 = axes[1]
for class_idx in range(3):
    mask = y == class_idx
    ax2.hist(X[mask, 2], bins=12, alpha=0.6,
             color=colors[class_idx],
             label=iris.target_names[class_idx],
             edgecolor='white')
ax2.set_xlabel('Petal length (cm)', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Petal length distribution by species', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print()
print("Notice: just by looking at these plots, petal length already separates")
print("the three species fairly well. The ML model needs to formalise this.")
"""),

        # ── Part 4: What is a model ──────────────────────────────────────────
        md("""\
---
## Part 4: What Is a Model?

A **model** is a parameterised function:

```
ŷ = f(X; θ)
```

Where:
- `X` = your input features
- `θ` (theta) = the model's parameters (also called weights)
- `ŷ` (y-hat) = the model's predicted output

The **hat** on ŷ means "predicted" — not the true answer, but our best guess.

Before training, `θ` is random (or zero). The function makes terrible predictions.
After training, `θ` has been adjusted to make good predictions.

**The simplest model is a straight line:**
```
ŷ = w × x + b
```
Parameters: `w` (the slope) and `b` (the intercept, or bias).
This is called **linear regression**.

We will build this from scratch in Notebook 02.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)

# ── Visualise what "parameters" mean ──
# Same model structure (a line), but different parameters give different functions

x = np.linspace(0, 10, 100)

configs = [
    # (w,    b,    color,        label)
    (0.5,  2.0, 'royalblue',  'w=0.5, b=2  (gentle slope)'),
    (1.5,  0.0, 'seagreen',   'w=1.5, b=0  (steep slope)'),
    (-0.8, 8.0, 'crimson',    'w=-0.8, b=8 (negative slope)'),
    (0.0,  5.0, 'orange',     'w=0.0, b=5  (flat line)'),
]

plt.figure(figsize=(10, 6))
for w, b, color, label in configs:
    plt.plot(x, w*x + b, color=color, linewidth=2.5, label=label)

plt.xlabel('Input x', fontsize=12)
plt.ylabel('Predicted output ŷ', fontsize=12)
plt.title('Same model structure (a line), different parameters → different functions',
          fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print()
print("KEY INSIGHT: The model's STRUCTURE is fixed (e.g., 'use a line').")
print("Training adjusts the PARAMETERS (w and b) to find the best-fitting line.")
print()
print("For more complex models (neural networks), there can be MILLIONS of parameters.")
print("But the idea is exactly the same: adjust them to fit the data.")
"""),

        # ── Part 5: What is a loss function ──────────────────────────────────
        md("""\
---
## Part 5: What Is a Loss Function?

A **loss function** (also called cost function or objective function) is a single number
that measures how wrong our model currently is.

```
Loss = L(y_true, y_predicted)
```

Properties of a good loss function:
- **Zero** when predictions are perfect
- **Large** when predictions are very wrong
- **Differentiable** (we need to compute gradients — more on this in Notebook 03)

The most common loss for **regression** is **Mean Squared Error (MSE)**:

```
MSE = (1/n) × Σ (y_true - y_pred)²
```

Why squared? Two reasons:
1. Squaring makes all errors positive (a miss of -5 is just as bad as +5)
2. Squaring penalises big errors more than small ones (a miss of 10 is penalised as 100, not 10)

We will cover the **classification loss** (cross-entropy) in Notebook 04.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── Visualise what the loss function is measuring ──
np.random.seed(3)

# True data: 10 points roughly following y = 1.2x + 3
x = np.linspace(1, 10, 10)
y_true = 1.2 * x + 3 + np.random.randn(10)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# Try two different models
models = [
    (0.5,  8.0, 'bad model',  'crimson'),
    (1.2,  3.0, 'good model', 'seagreen'),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (w, b, label, color) in zip(axes, models):
    y_pred = w * x + b
    residuals = y_true - y_pred
    loss = mse(y_true, y_pred)

    # Plot the line
    x_range = np.linspace(0, 11, 100)
    ax.plot(x_range, w*x_range + b, color=color, linewidth=2.5, label=f'ŷ = {w}x + {b}')

    # Plot actual data
    ax.scatter(x, y_true, color='black', s=60, zorder=5, label='actual y')

    # Plot residuals (errors) as vertical lines
    for xi, yi_true, yi_pred in zip(x, y_true, y_pred):
        ax.plot([xi, xi], [yi_true, yi_pred], 'k-', alpha=0.4, linewidth=1.5)
        # The vertical gap is the "error" for this point

    ax.set_title(f'{label}\nMSE = {loss:.2f}  (lower is better)', fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.annotate('Each vertical line\\nis one error\\n(residual)',
                xy=(3, 6), fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.suptitle('The loss function measures the total vertical gap between\nthe line and the actual data points',
             fontsize=12)
plt.tight_layout()
plt.show()

print()
for w, b, label, _ in models:
    loss = mse(y_true, w*x + b)
    print(f"{label:12s}  (w={w}, b={b:.0f})  →  MSE = {loss:.2f}")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── The loss as a function of a parameter ──
# This is the key idea behind training: we want to find the parameter value
# that gives the LOWEST loss.

np.random.seed(5)
x = np.linspace(1, 10, 20)
y_true = 1.2 * x + 3 + np.random.randn(20) * 0.5

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# Compute the loss for many different values of w (holding b fixed at 3)
w_values = np.linspace(-1, 4, 200)
losses = [mse(y_true, w * x + 3) for w in w_values]

best_w = w_values[np.argmin(losses)]
best_loss = min(losses)

plt.figure(figsize=(10, 5))
plt.plot(w_values, losses, 'royalblue', linewidth=2.5)
plt.axvline(best_w, color='crimson', linestyle='--', linewidth=2,
            label=f'best w = {best_w:.2f}  (loss = {best_loss:.2f})')
plt.scatter([best_w], [best_loss], color='crimson', s=100, zorder=5)
plt.xlabel('Parameter w (slope of the line)', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12)
plt.title('Loss as a function of w\\n(the U-shape means there is ONE best value)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print()
print(f"The loss is lowest when w ≈ {best_w:.2f}")
print(f"The true slope was 1.2  (close!)")
print()
print("INSIGHT: Training is just finding the bottom of this bowl.")
print("In Notebook 03, we will learn the algorithm that does this automatically.")
"""),

        # ── Part 6: The Training Loop ────────────────────────────────────────
        md("""\
---
## Part 6: The Training Loop

Now that we understand the pieces, here is the complete training loop.
Every ML training procedure — from the simplest linear regression to GPT —
follows this same pattern:

```
1. Start with random parameters θ
2. Feed X through the model → get predictions ŷ
3. Compute the loss L(y, ŷ)  ← how wrong are we?
4. Adjust θ to reduce L      ← the "learning" step
5. Go to step 2 and repeat   ← until loss is low enough
```

The key question is step 4: HOW do we adjust θ?
The answer is **gradient descent** — which we cover in Notebook 03.
For now, let's just see the loop in action with a very naive approach.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ── A very naive "training": just try random parameters and keep the best ──
# (This is NOT how real training works, but it shows the concept.)

x = np.linspace(1, 10, 30)
y_true = 1.2 * x + 3 + np.random.randn(30) * 0.8

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# Start with random parameters
best_w = np.random.uniform(-2, 4)
best_b = np.random.uniform(-5, 10)
best_loss = mse(y_true, best_w * x + best_b)

history = [best_loss]

print("Naive training: trying random parameters, keeping the best...")
print()
print(f"  Start:  w={best_w:.3f}, b={best_b:.3f}, loss={best_loss:.3f}")

for step in range(1000):
    # Try a random small change to the parameters
    w_try = best_w + np.random.randn() * 0.1
    b_try = best_b + np.random.randn() * 0.1

    loss_try = mse(y_true, w_try * x + b_try)

    if loss_try < best_loss:     # only keep if it's better
        best_w, best_b, best_loss = w_try, b_try, loss_try

    history.append(best_loss)

print(f"  After 1000 steps: w={best_w:.3f}, b={best_b:.3f}, loss={best_loss:.3f}")
print(f"  True parameters:  w=1.200,       b=3.000")

# ── Plot the progress ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history, 'steelblue', linewidth=1.5)
axes[0].set_xlabel('Training step', fontsize=12)
axes[0].set_ylabel('Loss (MSE)', fontsize=12)
axes[0].set_title('Loss decreasing over training', fontsize=12)
axes[0].grid(True, alpha=0.3)

x_range = np.linspace(0, 11, 100)
axes[1].scatter(x, y_true, color='black', s=50, label='actual data')
axes[1].plot(x_range, best_w*x_range + best_b, 'crimson', linewidth=2,
             label=f'learned: ŷ={best_w:.2f}x+{best_b:.2f}')
axes[1].plot(x_range, 1.2*x_range + 3, 'seagreen', linewidth=2, linestyle='--',
             label='true: ŷ=1.2x+3')
axes[1].set_title('Learned vs true function', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
print()
print("This random-search approach works but is VERY slow and won't scale.")
print("Gradient descent (Notebook 03) is far more efficient.")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Explore the Iris dataset

Answer all questions in the code cell below.

Hint: `from helpers.hints import hint; hint("01_ex1")`
"""),

        code("""\
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

# 1. How many samples are there? How many features?
# print(X.shape)

# 2. Print the mean of each feature across ALL samples:

# 3. What fraction of samples belong to each class?
#    (There are 3 classes: 0, 1, 2)

# 4. Which feature has the largest range (max - min)?

# 5. For class 0 only, what is the mean of petal length (feature index 2)?
#    Compare to the mean for class 2.

print("Complete the exercises above by uncommenting and filling in the code!")
"""),

        md("""\
### Exercise 2: Try different lines

For the height/weight dataset below, manually try different values of `w` and `b`.
Find a combination that gives a loss under **5.0**.

Hint: `hint("01_ex2")`
"""),

        code("""\
import numpy as np

heights = np.array([155, 160, 163, 165, 168, 170, 172, 175, 178, 180,
                    182, 185, 188, 190, 193], dtype=float)
weights = np.array([ 55,  58,  61,  62,  65,  67,  70,  73,  76,  78,
                     80,  84,  87,  89,  92], dtype=float)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# Try different w and b values here:
w = 0.5   # change this
b = 0.0   # change this

y_pred = w * heights + b
loss = mse(weights, y_pred)

print(f"w={w}, b={b}  →  loss = {loss:.2f}")
print("Goal: get loss below 5.0")
"""),

        md("""\
### Exercise 3: Plot loss vs parameter

Building on Exercise 2 — instead of guessing, plot the MSE as a function of `w`
(with `b` fixed at the value you found). Can you see the minimum visually?

Hint: `hint("01_ex3")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

heights = np.array([155, 160, 163, 165, 168, 170, 172, 175, 178, 180,
                    182, 185, 188, 190, 193], dtype=float)
weights = np.array([ 55,  58,  61,  62,  65,  67,  70,  73,  76,  78,
                     80,  84,  87,  89,  92], dtype=float)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# 1. Fix b at some reasonable value (from Exercise 2):
b_fixed = 0.0  # use the b you found

# 2. Create a range of w values to try:
# w_values = np.linspace(...)

# 3. Compute the loss for each w:
# losses = [mse(weights, w * heights + b_fixed) for w in w_values]

# 4. Plot loss vs w:
# plt.plot(w_values, losses)
# plt.xlabel('w')
# plt.ylabel('MSE loss')
# plt.title(...)
# plt.grid(True)
# plt.show()

# 5. What value of w gives the minimum loss?
# best_w = w_values[np.argmin(losses)]
# print(f"Best w: {best_w:.4f}")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 01 Complete!

You now understand exactly what machine learning is.

| Concept | Definition |
|---|---|
| **ML** | Finding a function that maps inputs to outputs by adjusting parameters |
| **Dataset** | X (feature matrix) + y (target vector) |
| **Model** | A parameterised function f(X; θ) |
| **Loss** | A number measuring how wrong the model currently is |
| **Training** | Repeatedly adjusting θ to reduce the loss |

The one missing piece: HOW do we adjust the parameters efficiently?
Trying random changes (like we did in the training loop above) works for tiny
problems but completely fails for neural networks with millions of parameters.

The answer is **gradient descent** — and we build to it through two notebooks:
- Notebook 02: Linear regression (build the full model from scratch)
- Notebook 03: Gradient descent (the algorithm that does the actual learning)

**Next:** Open `02_linear_regression.ipynb`
"""),

    ])
