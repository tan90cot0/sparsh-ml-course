from .utils import md, code, make_notebook


def notebook_00():
    return make_notebook([

        # ── Title ─────────────────────────────────────────────────────────────
        md("""\
# Notebook 00: The Math Behind Machine Learning

Before we build anything, we need to talk about the mathematical language
that all of machine learning is written in.

**Don't panic.** You do NOT need to be a mathematician.
You need to understand three things:

1. **Scalars** — a single number
2. **Vectors** — a list of numbers
3. **Matrices** — a grid of numbers

That's it. Every single algorithm in this course — from the simplest model
to a deep neural network — is just those three things combined cleverly.

**Why can't we skip this?**
When you train a neural network, every "layer" is a matrix multiplication.
When you "learn" from data, you're computing gradients of matrices.
If you understand the math, models stop being magic and start making sense.

**What you will learn:**
1. Scalars, vectors, and matrices — and how to picture them
2. NumPy — how Python works with these
3. Visualising vectors as arrows
4. The dot product — the single most important operation in all of ML
5. Matrix multiplication — many dot products at once
6. Broadcasting — NumPy's superpower for clean code
7. Statistics — mean, std, and why they matter

**How to work through this notebook:**
- Read every explanation cell carefully — they are not filler
- Run every code cell with `Shift + Enter`
- Do the `[ YOUR TURN ]` exercises yourself before peeking at hints
- If stuck: `from helpers.hints import hint; hint("00_ex1")`

**Estimated time:** 60–90 minutes
"""),

        # ── Part 1: Three types ────────────────────────────────────────────────
        md("""\
---
## Part 1: Scalars, Vectors, and Matrices

### Scalars — a single number

A **scalar** is just one number. Nothing special.

```
5       -3.14       0.001       100
```

In ML, scalars show up as: a single pixel's brightness, a model's final score,
one student's grade, the temperature today.

---

### Vectors — a list of numbers

A **vector** is an ordered list of numbers.

```
[1, 2, 3]                          ← a 3-element vector
[0.5, -1.2, 0.8, 3.3]             ← a 4-element vector
[1500, 3, 2, 1990]                 ← could be [sqft, bedrooms, bathrooms, year]
```

Each number in a vector is called an **element** or **component**.
The number of elements is the vector's **dimension** or **length**.

In ML, **a single data sample is a vector**.
If you have a house with 4 features (size, bedrooms, bathrooms, year),
that house is represented as a vector with 4 numbers.

---

### Matrices — a grid of numbers

A **matrix** is a 2D grid of numbers — rows and columns.

```
[[1, 2, 3],
 [4, 5, 6],
 [7, 8, 9]]    ← a 3×3 matrix (3 rows, 3 columns)
```

We describe a matrix's size as **(rows × columns)**.
In ML, **your entire dataset is a matrix**. Each row is one sample.
100 houses with 4 features each → a **100 × 4 matrix**.

The number of rows = number of samples.
The number of columns = number of features.
"""),

        code("""\
import numpy as np

# ── SCALARS ──
a = 5
b = 3.14
c = -0.001

print("=== Scalars ===")
print(f"a = {a}   (type: {type(a).__name__})")
print(f"b = {b}   (type: {type(b).__name__})")
print()

# ── VECTORS ──
# In NumPy, a vector is a 1-dimensional array
v1 = np.array([1, 2, 3])
v2 = np.array([0.5, -1.2, 0.8, 3.3])
house = np.array([1500, 3, 2, 1990])  # [sqft, bedrooms, bathrooms, year]

print("=== Vectors ===")
print(f"v1        = {v1}")
print(f"v1.shape  = {v1.shape}   ← (3,) means 3 elements, 1 dimension")
print(f"v1.dtype  = {v1.dtype}   ← what type are the numbers (int64, float64...)")
print()
print(f"house     = {house}")
print(f"house[0]  = {house[0]}   ← first element (sqft)")
print(f"house[-1] = {house[-1]}  ← last element (year) — negative index counts from end")
print()

# ── MATRICES ──
# A 2D array — rows and columns
dataset = np.array([
    [1500, 3, 2, 1990],   # house 1
    [2200, 4, 3, 2005],   # house 2
    [950,  2, 1, 1978],   # house 3
    [3000, 5, 4, 2019],   # house 4
    [1800, 3, 2, 2000],   # house 5
])

print("=== Matrix (our house dataset) ===")
print(dataset)
print()
print(f"dataset.shape = {dataset.shape}   ← {dataset.shape[0]} rows (houses), {dataset.shape[1]} columns (features)")
print()

# Accessing elements: [row_index, col_index]
print(f"dataset[0, :]  = {dataset[0, :]}   ← entire first row (house 1)")
print(f"dataset[:, 0]  = {dataset[:, 0]}   ← entire first column (all sizes)")
print(f"dataset[1, 2]  = {dataset[1, 2]}         ← row 1, col 2 (house 2's bathrooms)")
"""),

        # ── Part 2: NumPy array creation ──────────────────────────────────────
        md("""\
---
## Part 2: Creating NumPy Arrays

You'll create arrays constantly in ML. Here are all the tools you need.
"""),

        code("""\
import numpy as np

# ── From a Python list ──
v = np.array([10, 20, 30, 40])
M = np.array([[1, 2, 3],
              [4, 5, 6]])
print("From lists:")
print(f"  v = {v},  shape = {v.shape}")
print(f"  M =\\n{M},  shape = {M.shape}")
print()

# ── Special arrays ──
print("Special arrays:")
print(f"  np.zeros(5)        = {np.zeros(5)}")
print(f"  np.ones(4)         = {np.ones(4)}")
print(f"  np.zeros((2, 3)) =\\n{np.zeros((2,3))}")   # 2x3 matrix of zeros
print()

# ── Ranges ──
print("Ranges:")
print(f"  np.arange(0, 10, 2)    = {np.arange(0, 10, 2)}")        # [0,2,4,6,8]
print(f"  np.linspace(0, 1, 5)   = {np.linspace(0, 1, 5)}")       # 5 evenly spaced from 0→1
print()

# ── Random numbers ──
# np.random.randn: standard normal distribution (mean=0, std=1)
# This is how we initialise neural network weights!
np.random.seed(42)                    # <-- ALWAYS set a seed for reproducibility
r = np.random.randn(5)
print(f"  np.random.randn(5)     = {r}")
print()

# Why does the seed matter?
np.random.seed(42)
r1 = np.random.randn(3)
np.random.seed(42)
r2 = np.random.randn(3)
print(f"  Same seed 42:  {r1}")
print(f"  Same seed 42:  {r2}")
print(f"  Identical?     {np.allclose(r1, r2)}")   # True
print()
print("Without setting the seed, you'd get different numbers every run.")
print("ML experiments must be reproducible, so ALWAYS set np.random.seed(N).")
"""),

        # ── Part 3: Visualising vectors ────────────────────────────────────────
        md("""\
---
## Part 3: Visualising Vectors as Arrows

A 2D vector `[a, b]` is an arrow from the origin (0, 0) to the point (a, b).
This is the most useful mental model for understanding what vectors *are*.

Run the cell below and stare at it for a moment before moving on.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Left plot: vectors as arrows ──
ax = axes[0]

arrow_style = dict(angles='xy', scale_units='xy', scale=1, width=0.018)

# Draw three different vectors
ax.quiver(0, 0, 3, 1,   color='royalblue',  **arrow_style)
ax.quiver(0, 0, 1, 3,   color='crimson',    **arrow_style)
ax.quiver(0, 0, -2, 2,  color='seagreen',   **arrow_style)

ax.annotate('[3, 1]',  xy=(3.1, 1.0),  fontsize=12, color='royalblue',  fontweight='bold')
ax.annotate('[1, 3]',  xy=(1.1, 3.0),  fontsize=12, color='crimson',    fontweight='bold')
ax.annotate('[-2, 2]', xy=(-2.3, 2.1), fontsize=12, color='seagreen',   fontweight='bold')

# Draw the origin
ax.plot(0, 0, 'ko', markersize=6)
ax.annotate('origin (0,0)', xy=(0.1, -0.3), fontsize=10)

ax.set_xlim(-3.5, 4.5)
ax.set_ylim(-1.5, 4.5)
ax.axhline(y=0, color='black', linewidth=0.8)
ax.axvline(x=0, color='black', linewidth=0.8)
ax.grid(True, alpha=0.3)
ax.set_title('Vectors as arrows from the origin', fontsize=13, pad=12)
ax.set_xlabel('dimension 0  (first number in the vector)')
ax.set_ylabel('dimension 1  (second number in the vector)')

# ── Right plot: vector addition ──
ax2 = axes[1]
a = np.array([2.5, 0.5])
b = np.array([0.5, 2.5])
c = a + b

# a in blue
ax2.quiver(0, 0, a[0], a[1], color='royalblue', **arrow_style)
ax2.annotate('a = [2.5, 0.5]', xy=(1.2, 0.1), fontsize=11, color='royalblue')

# b starting from the TIP of a (this is what addition means visually!)
ax2.quiver(a[0], a[1], b[0], b[1], color='crimson', **arrow_style)
ax2.annotate('b = [0.5, 2.5]', xy=(2.8, 1.8), fontsize=11, color='crimson')

# a + b in purple (from origin to the final tip)
ax2.quiver(0, 0, c[0], c[1], color='purple', **arrow_style, linestyle='dashed')
ax2.annotate(f'a + b = {c}', xy=(1.0, 2.2), fontsize=11, color='purple', fontweight='bold')

# Dashed lines showing the parallelogram
ax2.plot([a[0], c[0]], [a[1], c[1]], 'k--', alpha=0.3, linewidth=1)
ax2.plot([b[0], c[0]], [b[1], c[1]], 'k--', alpha=0.3, linewidth=1)

ax2.set_xlim(-0.5, 4.5)
ax2.set_ylim(-0.5, 4.5)
ax2.axhline(y=0, color='black', linewidth=0.8)
ax2.axvline(x=0, color='black', linewidth=0.8)
ax2.grid(True, alpha=0.3)
ax2.set_title('Vector addition: chain arrows tip-to-tail', fontsize=13, pad=12)

plt.tight_layout()
plt.show()

print()
print("KEY INSIGHT: Adding two vectors means placing the second arrow")
print("at the tip of the first. The result is the arrow from start to final tip.")
print()
print("This is exactly how a neural network layer COMBINES information:")
print("each neuron adds up vectors of information from the previous layer.")
"""),

        # ── Part 4: Dot product ────────────────────────────────────────────────
        md("""\
---
## Part 4: The Dot Product

The dot product is **the most important operation in all of machine learning**.

Every single prediction in linear regression is a dot product.
Every single neuron in a neural network computes a dot product.
Understanding this one operation deeply is worth more than any other insight in this course.

### What it is

Given two vectors of the **same length**:

```
a = [a₀, a₁, a₂]
b = [b₀, b₁, b₂]

a · b  =  a₀×b₀  +  a₁×b₁  +  a₂×b₂
```

Multiply each matching pair of elements, then **sum everything up**.
Result: a single number (a scalar).

### What it means geometrically

The dot product measures **how much two vectors point in the same direction**.

- `a · b` is **large and positive** → they point in roughly the same direction
- `a · b` is **near zero** → they are perpendicular (unrelated to each other)
- `a · b` is **negative** → they point in roughly opposite directions

This "similarity measure" is why dot products are so useful: a neuron is asking
"how similar is this input to my learned pattern?"
"""),

        code("""\
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# ── Method 1: by hand, step by step ──
step1 = a[0] * b[0]   # 1×4 = 4
step2 = a[1] * b[1]   # 2×5 = 10
step3 = a[2] * b[2]   # 3×6 = 18
manual = step1 + step2 + step3

print("=== Computing the dot product of a=[1,2,3] and b=[4,5,6] ===")
print()
print(f"Step 1:  a[0] × b[0]  =  {a[0]} × {b[0]}  =  {step1}")
print(f"Step 2:  a[1] × b[1]  =  {a[1]} × {b[1]}  = {step2}")
print(f"Step 3:  a[2] × b[2]  =  {a[2]} × {b[2]}  = {step3}")
print(f"Total:   {step1} + {step2} + {step3}  =  {manual}")
print()

# ── Method 2: numpy (fast) ──
result_dot = np.dot(a, b)
result_at  = a @ b      # '@' is the modern dot-product / matrix-multiply operator

print(f"np.dot(a, b)  =  {result_dot}")
print(f"a @ b         =  {result_at}")
print(f"All match?    =  {manual == result_dot == result_at}")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── WHY IT MATTERS FOR ML ──
# Every model prediction is a dot product.
# Here's a concrete example: predicting a student's exam score.

# One student's features:
x = np.array([
    8.0,    # hours studied last night
    7.5,    # hours of sleep
    0.0,    # cups of coffee (this student didn't have any)
    85.0,   # their previous test score (out of 100)
])

# Our model's learned weights (how much each feature matters):
w = np.array([
    4.0,    # each study hour adds ~4 points
    2.5,    # each sleep hour adds ~2.5 points
   -1.0,    # each coffee subtracts 1 point (jitteriness!)
    0.1,    # 10% of previous score carries over
])

# The model's prediction is one dot product:
predicted_score = np.dot(w, x)

print("=== Student Score Prediction ===")
print()
print(f"  Feature          | Value | Weight | Contribution")
print(f"  -----------------|-------|--------|-------------")
print(f"  Hours studied    |  {x[0]:.1f}  |  {w[0]:.1f}   |  {x[0]*w[0]:.1f}")
print(f"  Sleep hours      |  {x[1]:.1f}  |  {w[1]:.1f}   |  {x[1]*w[1]:.2f}")
print(f"  Cups of coffee   |  {x[2]:.1f}  | {w[2]:.1f}   |  {x[2]*w[2]:.1f}")
print(f"  Previous score   | {x[3]:.1f}  |  {w[3]:.1f}   |  {x[3]*w[3]:.1f}")
print(f"  -----------------|-------|--------|-------------")
print(f"  PREDICTION       |       |        |  {predicted_score:.1f}")
print()
print(f"np.dot(w, x) = {predicted_score:.1f}")
print()
print("THIS IS LINEAR REGRESSION. We will formalize this in Notebook 02.")
print("But the core computation is just: dot product of weights and features.")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── VISUALISING DOT PRODUCT AS SIMILARITY ──
# Let's see how the dot product changes based on direction

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

reference = np.array([1.0, 0.0])   # pointing right along x-axis

test_vectors = {
    'Same direction\n[1, 0]':      (np.array([1.0,  0.0]),  'seagreen'),
    'Perpendicular\n[0, 1]':       (np.array([0.0,  1.0]),  'royalblue'),
    'Opposite direction\n[-1, 0]': (np.array([-1.0, 0.0]), 'crimson'),
}

arrow_kw = dict(angles='xy', scale_units='xy', scale=1, width=0.025)

for ax, (label, (v, color)) in zip(axes, test_vectors.items()):
    dp = np.dot(reference, v)

    ax.quiver(0, 0, reference[0], reference[1],
              color='black', **arrow_kw)
    ax.quiver(0, 0, v[0], v[1],
              color=color, **arrow_kw)

    ax.annotate('reference\n[1, 0]', xy=(0.55, 0.1), fontsize=10, color='black')
    ax.annotate(f'test {v}', xy=(v[0]*0.4 + 0.05, v[1]*0.4 + 0.1),
                fontsize=10, color=color)

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axhline(0, color='grey', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.set_title(f'{label}\\nDot product = {dp:.1f}', fontsize=11)

plt.suptitle('Dot product measures how much two vectors point the same way',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

print()
print("Positive dot product → vectors agree / reinforce each other")
print("Zero dot product     → vectors are unrelated (perpendicular)")
print("Negative dot product → vectors disagree / cancel each other")
print()
print("A neuron with large positive weights for a feature")
print("will fire strongly when that feature is present.")
"""),

        # ── Part 5: Matrix multiplication ────────────────────────────────────
        md("""\
---
## Part 5: Matrix Multiplication

Matrix multiplication is just **many dot products computed at once**.

When you multiply matrix A by matrix B:
- Each **row of A** is dot-producted with each **column of B**
- The result goes into the corresponding cell of C

**The shape rule:**
```
A  (m × n)  @  B  (n × k)  =  C  (m × k)
        ↑          ↑
   these two numbers MUST match!
   (A's columns must equal B's rows)
```

Why does this matter? In a neural network:
- X has shape `(1000 samples × 64 features)`
- W has shape `(64 features × 10 neurons)`
- X @ W has shape `(1000 × 10)` — predictions for ALL 1000 samples at once!
"""),

        code("""\
import numpy as np

# ── Walk through every single element ──
A = np.array([[1, 2, 3],
              [4, 5, 6]])   # shape (2, 3)

B = np.array([[7,  8],
              [9,  10],
              [11, 12]])    # shape (3, 2)

print("A =")
print(A)
print(f"A.shape = {A.shape}  (2 rows, 3 columns)")
print()
print("B =")
print(B)
print(f"B.shape = {B.shape}  (3 rows, 2 columns)")
print()
print("A @ B  →  shape will be (2, 2)  because  (2,3) @ (3,2) = (2,2)")
print()
print("="*55)
print("Computing each element of the result:")
print("="*55)

for i in range(A.shape[0]):
    for j in range(B.shape[1]):
        row = A[i, :]
        col = B[:, j]
        dot = int(np.dot(row, col))
        terms = ' + '.join(f'{r}×{c}' for r, c in zip(row, col))
        values = ' + '.join(f'{r*c}' for r, c in zip(row, col))
        print()
        print(f"  C[{i},{j}] = A[row {i}] · B[col {j}]")
        print(f"         = {row} · {col}")
        print(f"         = {terms}")
        print(f"         = {values}")
        print(f"         = {dot}")

C = A @ B
print()
print("="*55)
print(f"Final result C = A @ B =")
print(C)
print(f"C.shape = {C.shape}")
"""),

        code("""\
import numpy as np

# ── The real power: predict for ALL samples at once ──

# Imagine 5 students, each described by 3 features:
# [hours_studied, sleep_hours, previous_score]
X = np.array([
    [8.0, 7.5, 85.0],   # student 1
    [4.0, 6.0, 72.0],   # student 2
    [10.0, 8.0, 91.0],  # student 3
    [2.0, 5.0, 60.0],   # student 4
    [6.0, 7.0, 78.0],   # student 5
])

# Weight VECTOR (one weight per feature):
w = np.array([4.0, 2.5, 0.1])   # shape (3,)

print("=== Predicting for ALL 5 students at once ===")
print()
print(f"X.shape = {X.shape}   (5 students, 3 features)")
print(f"w.shape = {w.shape}   (3 weights)")
print()

# X @ w  →  one prediction per student
predictions = X @ w   # shape (5,)

print(f"Predictions (X @ w) = {predictions}")
print(f"Shape of predictions = {predictions.shape}")
print()

# Verify by computing student 1 manually:
manual_s1 = 8.0*4.0 + 7.5*2.5 + 85.0*0.1
print(f"Manual check for student 1: 8×4 + 7.5×2.5 + 85×0.1 = {manual_s1}")
print(f"X @ w for student 1:        {predictions[0]}")
print(f"Match? {abs(manual_s1 - predictions[0]) < 1e-9}")
print()
print("This one operation (X @ w) replaced 5 separate dot products.")
print("For 1,000,000 samples it still takes ONE line of code.")
print("This is why matrix math is the foundation of ML — it's fast and compact.")
"""),

        # ── Part 6: Broadcasting ──────────────────────────────────────────────
        md("""\
---
## Part 6: Broadcasting

Broadcasting is NumPy's rule for doing arithmetic on arrays of **different shapes**.

When shapes don't match, NumPy automatically "stretches" the smaller array
to match the larger one — without ever actually copying data.

You will use this constantly for:
- Subtracting the mean from every sample (normalising data)
- Adding a bias to every prediction
- Scaling features

**The mental model:** when shapes differ, imagine the smaller array being
tiled/repeated to match the larger array's shape.
"""),

        code("""\
import numpy as np

print("=== Broadcasting examples ===")
print()

# ── Example 1: scalar + array ──
x = np.array([1, 2, 3, 4, 5])
result = x + 10   # 10 is "broadcast" to match x's shape

print("1. Scalar + array:")
print(f"   {x} + 10 = {result}")
print(f"   (10 acts as if it were [10, 10, 10, 10, 10])")
print()

# ── Example 2: subtracting the column mean (centering data) ──
# This is one of the most common preprocessing steps in ML!
X = np.array([[10, 200, 0.5],
              [20, 150, 0.8],
              [15, 175, 0.6]])

col_means = X.mean(axis=0)   # mean of each column: shape (3,)
X_centered = X - col_means   # broadcast col_means across all rows

print("2. Centering data (subtract column mean):")
print(f"   X =\\n{X}")
print(f"   col_means = {col_means}")
print(f"   X - col_means =\\n{X_centered}")
print(f"   Check new means: {X_centered.mean(axis=0)}")   # should be [0,0,0]
print()

# ── Example 3: normalising (zero mean, unit variance) ──
# This makes every feature have mean=0 and std=1.
# You ALWAYS do this before training a neural network.
col_stds = X.std(axis=0)
X_normalised = (X - col_means) / col_stds

print("3. Normalising (zero mean, unit variance):")
print(f"   col_stds  = {col_stds}")
print(f"   X_normalised =\\n{X_normalised.round(3)}")
print(f"   New means: {X_normalised.mean(axis=0).round(10)}")
print(f"   New stds:  {X_normalised.std(axis=0).round(10)}")
"""),

        # ── Part 7: Statistics ────────────────────────────────────────────────
        md("""\
---
## Part 7: Statistical Operations

These are the tools for understanding your data before training anything.
You should always explore a dataset with these before touching a model.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# 20 exam scores
scores = np.array([72, 85, 90, 68, 95, 78, 82, 61, 88, 75,
                   91, 70, 84, 73, 93, 66, 87, 79, 83, 77])

print("=== Exploring a dataset of exam scores ===")
print()
print(f"Scores:   {scores}")
print()
print(f"n samples : {len(scores)}")
print(f"Min       : {scores.min()}")
print(f"Max       : {scores.max()}")
print(f"Mean      : {scores.mean():.1f}   ← average score")
print(f"Std Dev   : {scores.std():.1f}   ← how spread out the scores are")
print(f"Median    : {np.median(scores):.1f}   ← middle value (robust to outliers)")
print()
print(f"25th percentile: {np.percentile(scores, 25):.1f}  (bottom quarter scored below this)")
print(f"75th percentile: {np.percentile(scores, 75):.1f}  (top quarter scored above this)")

# ── Visualise the distribution ──
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].hist(scores, bins=8, color='steelblue', edgecolor='white', linewidth=1.2)
axes[0].axvline(scores.mean(), color='crimson', linewidth=2, linestyle='--',
                label=f'Mean = {scores.mean():.1f}')
axes[0].axvline(np.median(scores), color='seagreen', linewidth=2, linestyle='-.',
                label=f'Median = {np.median(scores):.1f}')
axes[0].set_title('Distribution of exam scores', fontsize=13)
axes[0].set_xlabel('Score')
axes[0].set_ylabel('Number of students')
axes[0].legend()

axes[1].boxplot(scores, vert=True, patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.6))
axes[1].set_title('Box plot (shows quartiles and outliers)', fontsize=13)
axes[1].set_ylabel('Score')
axes[1].set_xticks([])

plt.tight_layout()
plt.show()
"""),

        code("""\
import numpy as np

# ── Statistics on 2D arrays (datasets) ──
# axis=0 collapses rows → gives per-COLUMN statistics
# axis=1 collapses columns → gives per-ROW statistics

data = np.array([
    [80, 90, 70],   # student 1: [math, english, science]
    [60, 75, 65],   # student 2
    [95, 88, 92],   # student 3
    [72, 68, 80],   # student 4
])

print("data (students × subjects):")
print(data)
print()
print(f"Mean per subject  (axis=0): {data.mean(axis=0)}")   # [avg_math, avg_eng, avg_sci]
print(f"Mean per student  (axis=1): {data.mean(axis=1)}")   # [avg_s1, avg_s2, avg_s3, avg_s4]
print()
print(f"Best student (highest avg): student {data.mean(axis=1).argmax()}")
print(f"Hardest subject (lowest avg): subject {data.mean(axis=0).argmin()}")
print()
print("REMEMBER:")
print("  axis=0 collapses ROWS   → you get one value per COLUMN (per feature)")
print("  axis=1 collapses COLUMNS → you get one value per ROW (per sample)")
"""),

        # ── Exercises ────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises

Work through all four exercises. They build the exact intuitions you'll need
when we start building models in Notebook 02.
"""),

        md("""\
### Exercise 1: Dot product from scratch

A student's features are `x = [10.0, 8.0, 0.0]`
(hours studied, sleep hours, cups of coffee).

A model has weights `w = [4.5, 3.2, -0.5]`.

1. Calculate `w · x` **manually**, step by step in code (don't use `np.dot` yet)
2. Then verify with `np.dot(w, x)`
3. The weight on coffee is **-0.5** (negative). What does that mean in plain English?
   Write your answer as a comment.

Hint: `from helpers.hints import hint; hint("00_ex1")`
"""),

        code("""\
import numpy as np

x = np.array([10.0, 8.0, 0.0])    # student features
w = np.array([4.5,  3.2, -0.5])   # model weights

# 1. Calculate manually — show each step:
step1 = ...   # w[0] * x[0]
step2 = ...   # w[1] * x[1]
step3 = ...   # w[2] * x[2]
total = ...   # sum them

print(f"Step 1: w[0]*x[0] = {w[0]}*{x[0]} = ...")
print(f"Step 2: w[1]*x[1] = {w[1]}*{x[1]} = ...")
print(f"Step 3: w[2]*x[2] = {w[2]}*{x[2]} = ...")
print(f"Total: ...")

# 2. Verify with np.dot:
# result = np.dot(w, x)
# print(f"np.dot(w, x) = {result}")

# 3. Write your interpretation here:
# A negative weight on coffee means ...
"""),

        md("""\
### Exercise 2: Matrix multiplication shapes

**Without running code first**, decide which multiplications are valid
and what the output shape would be. Then verify by running the code.

| Operation | Valid? | Output shape |
|---|---|---|
| A (3, 4) @ B (4, 5) | ? | ? |
| C (2, 3) @ D (4, 5) | ? | ? |
| E (5, 1) @ F (1, 10) | ? | ? |
| G (100, 20) @ H (20,) | ? | ? |

Hint: `hint("00_ex2")`
"""),

        code("""\
import numpy as np

np.random.seed(0)

A = np.random.randn(3, 4)
B = np.random.randn(4, 5)

# Test A @ B:
# result = A @ B
# print(f"A @ B shape: {result.shape}")

# Test C @ D:
C = np.random.randn(2, 3)
D = np.random.randn(4, 5)
# Uncomment to test (expect an error):
# result = C @ D

# Test E @ F:
E = np.random.randn(5, 1)
F = np.random.randn(1, 10)
# result = E @ F
# print(f"E @ F shape: {result.shape}")

# Test G @ H:
G = np.random.randn(100, 20)
H = np.random.randn(20)
# result = G @ H
# print(f"G @ H shape: {result.shape}")
"""),

        md("""\
### Exercise 3: Explore a real dataset

Load the diabetes dataset from scikit-learn and answer the questions in the code.
This is the kind of dataset exploration you should always do before building any model.

Hint: `hint("00_ex3")`
"""),

        code("""\
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes()
X = data.data       # feature matrix
y = data.target     # target values (disease progression)

print("Feature names:", data.feature_names)
print()

# 1. What is the shape of X? What does each dimension mean?
# print(X.shape)

# 2. What is the mean and std of each feature?
# (Hint: use .mean(axis=0) and .std(axis=0))

# 3. Are the features already normalised (mean ≈ 0, std ≈ 1)?
# Print the means and stds and check.

# 4. What is the range of the target y (min and max)?

# 5. Which feature has the highest correlation with y?
# Hint: for each feature column i, compute np.corrcoef(X[:,i], y)[0,1]
# The feature with the highest absolute correlation is most predictive.
"""),

        md("""\
### Exercise 4: Shapes in a neural network

This is the most important shape exercise. Neural networks are just sequences
of matrix multiplications. If you can track shapes, you understand the network.

Fill in the output shapes in the comments, then verify.

Hint: `hint("00_ex4")`
"""),

        code("""\
import numpy as np
np.random.seed(42)

# We have 1000 images, each 28×28 pixels (like handwritten digits).
# We flatten each image to a vector of 784 numbers.
n_samples = 1000
n_pixels  = 28 * 28   # = 784

X = np.random.randn(n_samples, n_pixels)  # shape: (1000, 784)

# Layer 1: 784 inputs → 128 hidden neurons
W1 = np.random.randn(n_pixels, 128)       # shape: (784, 128)
b1 = np.zeros(128)                         # shape: (128,)

# Layer 2: 128 hidden neurons → 10 output classes (digits 0-9)
W2 = np.random.randn(128, 10)              # shape: (128, 10)
b2 = np.zeros(10)                          # shape: (10,)

# ── Forward pass through the network ──
# Fill in what you THINK the shapes will be BEFORE running:

Z1 = X @ W1 + b1    # shape = ???  uncomment to check: print(Z1.shape)
Z2 = Z1 @ W2 + b2   # shape = ???  uncomment to check: print(Z2.shape)

print("X.shape  =", X.shape)
print("W1.shape =", W1.shape)
print("Z1.shape =", Z1.shape, " ← what does each dimension mean?")
print("W2.shape =", W2.shape)
print("Z2.shape =", Z2.shape, " ← what does each dimension mean?")
print()
print("Think about it:")
print("  - Each ROW of Z2 is the scores for ONE image across 10 classes")
print("  - np.argmax(Z2, axis=1) would give the predicted digit for each image")
predictions = np.argmax(Z2, axis=1)
print(f"  - predictions.shape = {predictions.shape}  (one digit per image)")
print(f"  - First 5 predictions: {predictions[:5]}")
print("    (These are random since W1, W2 are not trained yet)")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Math Warmup Complete!

You now have the mathematical toolkit for the entire course.

| Concept | What it is | Where you will see it |
|---|---|---|
| **Scalar** | Single number | A loss value, one prediction |
| **Vector** | Ordered list of numbers | One data sample, weights |
| **Matrix** | 2D grid of numbers | Your whole dataset, weight matrix |
| **Dot product** | Multiply pairs + sum | Every neuron's core computation |
| **Matrix multiply** | Many dot products at once | Full layer computation |
| **Broadcasting** | Auto-stretch smaller arrays | Normalisation, bias addition |
| **Mean / Std** | Data statistics | Normalisation, evaluation |

If anything still feels shaky — that is completely normal.
You will see all of these operations hundreds of times throughout the course,
and each time they will feel more natural.

**Next:** Open `01_what_is_ml.ipynb` to understand what machine learning actually IS.
"""),

    ])
