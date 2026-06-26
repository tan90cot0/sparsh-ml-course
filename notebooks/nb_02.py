from .utils import md, code, make_notebook


def notebook_02():
    return make_notebook([

        md("""\
# Notebook 02: Linear Regression from Scratch

This is where we build our first real machine learning model.

Not using a library. Not calling `.fit()`. Building every line of mathematics
yourself so that when you eventually do use a library, you know exactly what it is doing.

**The problem we will solve:**
Predict house prices from features like size, number of bedrooms, and age.

**What you will learn:**
1. The model: what `ŷ = Xw + b` means, piece by piece
2. The loss function: Mean Squared Error (MSE) and why we use it
3. Visualising the loss landscape — the "bowl" we need to find the bottom of
4. The Normal Equation — the exact mathematical formula for the best parameters
5. Evaluating a model: MSE, RMSE, and R² explained
6. Multiple features: how the model extends naturally

**Estimated time:** 90 minutes
"""),

        # ── Part 1: The problem ──────────────────────────────────────────────
        md("""\
---
## Part 1: The Problem

We have data on houses. We want to predict the price.

This is a **regression** problem: the output is a continuous number,
not a category.

Let's start with just ONE feature — house size in square feet —
so we can visualise everything easily.
Then we will extend to multiple features.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)

# ── Generate a realistic house dataset ──
n = 50    # 50 houses

size_sqft = np.random.uniform(500, 3500, n)                     # size in sq ft
noise = np.random.randn(n) * 30000                              # random noise
price = 100 * size_sqft + 50000 + noise                        # price in dollars
# True relationship: price = 100 * size + 50000  (plus noise)

print("House dataset:")
print(f"  Number of houses: {n}")
print(f"  Size range: {size_sqft.min():.0f} – {size_sqft.max():.0f} sqft")
print(f"  Price range: ${price.min():,.0f} – ${price.max():,.0f}")
print()

# ── Plot the data ──
plt.figure(figsize=(9, 5))
plt.scatter(size_sqft, price, color='steelblue', s=60, alpha=0.7, zorder=3)
plt.xlabel('House size (sqft)', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.title('House prices vs size\\n(our training data)', fontsize=13)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("The data clearly has a trend: bigger houses → higher prices.")
print("Our model needs to capture this trend.")
"""),

        # ── Part 2: The model ────────────────────────────────────────────────
        md("""\
---
## Part 2: The Model — y = wx + b

The simplest model for regression is a straight line:

```
ŷ = w × x + b
```

Where:
- `x` is the input feature (house size)
- `w` is the **weight** (slope) — how much price changes per extra sqft
- `b` is the **bias** (intercept) — the base price even for a 0 sqft house
- `ŷ` (y-hat) is the **predicted price**

This has 2 parameters: `w` and `b`.
Training = finding the values of `w` and `b` that fit the data best.

**Why is `b` called a bias?**
Because it shifts the line up or down regardless of the input.
A model without bias would always pass through the origin (0, 0),
which is almost never the right fit for real data.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

# ── Visualise different (w, b) choices ──
x_line = np.linspace(0, 4000, 100)

configs = [
    (50,   100000, 'crimson',   'w=50, b=100k  (slope too gentle)'),
    (200,  -80000, 'orange',    'w=200, b=-80k (slope too steep)'),
    (100,   50000, 'seagreen',  'w=100, b=50k  (close to correct)'),
]

plt.figure(figsize=(10, 6))
plt.scatter(size_sqft, price, color='steelblue', s=50, alpha=0.7, zorder=3,
            label='actual data')

for w, b, color, label in configs:
    plt.plot(x_line, w*x_line + b, color=color, linewidth=2.5, label=label)

plt.xlabel('Size (sqft)', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.title('Same model, different parameters — which line fits best?', fontsize=12)
plt.legend(fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Your eye can already tell which line fits best.")
print("We need a mathematical way to measure 'best' — that's the loss function.")
"""),

        # ── Part 3: The loss function ────────────────────────────────────────
        md("""\
---
## Part 3: The Loss Function — Mean Squared Error

To find the best parameters, we need a number that measures how wrong we are.
That number is the **loss**.

For regression, the standard loss is **Mean Squared Error (MSE)**:

```
MSE = (1/n) × Σᵢ (yᵢ - ŷᵢ)²
```

Breaking this down:
- `yᵢ` = the actual price of house i
- `ŷᵢ` = our model's predicted price of house i
- `(yᵢ - ŷᵢ)` = the **residual** (the error for house i)
- `(yᵢ - ŷᵢ)²` = squared residual (always positive; penalises big errors more)
- `(1/n) × Σ` = take the average over all houses

**Why squared and not absolute value?**
1. Squaring makes the math cleaner — it's differentiable everywhere
2. It penalises large errors much more harshly (a 2× larger error → 4× the penalty)
3. It has a nice closed-form solution (the Normal Equation, coming up)
"""),

        code("""\
import numpy as np

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

def predict(x, w, b):
    return w * x + b

def mse(y_true, y_pred):
    residuals = y_true - y_pred
    squared_residuals = residuals ** 2
    return np.mean(squared_residuals)

def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))

# Test all three models from before:
print("=== Comparing models with MSE ===")
print()
configs = [
    (50,   100000, 'slope too gentle (w=50)'),
    (200,  -80000, 'slope too steep  (w=200)'),
    (100,   50000, 'good fit         (w=100)'),
]

for w, b, label in configs:
    y_pred = predict(size_sqft, w, b)
    loss = mse(price, y_pred)
    root_loss = rmse(price, y_pred)
    print(f"  {label}")
    print(f"    MSE  = {loss:>12,.0f}  (dollars²  — hard to interpret)")
    print(f"    RMSE = {root_loss:>10,.0f}  (dollars   — easier to interpret)")
    print()

print("RMSE interpretation: 'on average, our predictions are off by $X'")
print("A model with RMSE=$30,000 means our typical prediction is $30,000 off.")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# ── Visualise residuals for the best model ──
w, b = 100, 50000
y_pred = w * size_sqft + b
residuals = price - y_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: data + line + residuals
ax = axes[0]
x_line = np.linspace(0, 4000, 100)
ax.scatter(size_sqft, price, color='steelblue', s=50, zorder=3, label='actual')
ax.plot(x_line, w*x_line + b, 'crimson', linewidth=2.5, label=f'ŷ = {w}x + {b:,}')
for xi, yi, yi_hat in zip(size_sqft, price, y_pred):
    ax.plot([xi, xi], [yi, yi_hat], 'k-', alpha=0.25, linewidth=1)
ax.set_xlabel('Size (sqft)', fontsize=11)
ax.set_ylabel('Price ($)', fontsize=11)
ax.set_title(f'Model with RMSE = ${np.sqrt(mse(price, y_pred)):,.0f}\n(vertical lines = residuals)', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)

# Right: residual distribution
ax2 = axes[1]
ax2.hist(residuals, bins=15, color='steelblue', edgecolor='white')
ax2.axvline(0, color='crimson', linewidth=2, linestyle='--', label='perfect prediction')
ax2.axvline(residuals.mean(), color='seagreen', linewidth=2,
            label=f'mean residual = {residuals.mean():,.0f}')
ax2.set_xlabel('Residual (actual − predicted)', fontsize=11)
ax2.set_ylabel('Count', fontsize=11)
ax2.set_title('Residual distribution\n(should be centred near 0)', fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
"""),

        # ── Part 4: Loss landscape ────────────────────────────────────────────
        md("""\
---
## Part 4: The Loss Landscape — Visualising the Bowl

The MSE loss is a function of the parameters `w` and `b`.
For linear regression, this function is always a **bowl shape** (a paraboloid).

This bowl has exactly ONE minimum. The bottom of the bowl is the best (w, b).
Training is about finding that minimum.

Let's visualise this bowl — it is one of the most important mental images in ML.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# ── Build a grid of (w, b) values and compute loss at each point ──
w_range = np.linspace(40, 160, 60)
b_range = np.linspace(-50000, 150000, 60)
W, B = np.meshgrid(w_range, b_range)
Z = np.zeros_like(W)

for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        y_pred = W[i,j] * size_sqft + B[i,j]
        Z[i,j] = mse(price, y_pred)

# Rescale for readability
Z_scaled = Z / 1e9

fig = plt.figure(figsize=(16, 6))

# ── 3D surface ──
ax3d = fig.add_subplot(121, projection='3d')
surf = ax3d.plot_surface(W, B/1000, Z_scaled, cmap='viridis', alpha=0.85)
ax3d.set_xlabel('w (slope)', fontsize=10)
ax3d.set_ylabel('b (×1000)', fontsize=10)
ax3d.set_zlabel('MSE (×10⁹)', fontsize=10)
ax3d.set_title('Loss landscape: the bowl\\n(we want to find the bottom)', fontsize=11)
ax3d.view_init(elev=25, azim=225)

# Mark the true minimum
ax3d.scatter([100], [50], [mse(price, 100*size_sqft+50000)/1e9],
             color='red', s=100, zorder=5)

# ── 2D contour (top-down view) ──
ax2d = fig.add_subplot(122)
contour = ax2d.contourf(W, B/1000, Z_scaled, levels=30, cmap='viridis')
plt.colorbar(contour, ax=ax2d, label='MSE (×10⁹)')
ax2d.set_xlabel('w (slope)', fontsize=11)
ax2d.set_ylabel('b (×$1000)', fontsize=11)
ax2d.set_title('Top-down view of the bowl\\n(concentric rings = equal-loss contours)', fontsize=11)
ax2d.scatter([100], [50], color='red', s=150, zorder=5, label='minimum (w=100, b=50k)')
ax2d.legend()

plt.tight_layout()
plt.show()

print()
print("KEY INSIGHT: The loss surface for linear regression is ALWAYS a smooth bowl")
print("with exactly ONE minimum. This makes it easy to optimise.")
print("For neural networks the surface is much more complex — but the idea is the same.")
"""),

        # ── Part 5: The Normal Equation ──────────────────────────────────────
        md("""\
---
## Part 5: The Normal Equation — The Exact Solution

Because the loss surface for linear regression is a perfect bowl,
there is a **closed-form formula** that gives us the exact bottom in one shot:

```
w* = (XᵀX)⁻¹ Xᵀy
```

This is called the **Normal Equation**.

Let's break it down:
- `X` is the feature matrix with an extra column of 1s added (for the bias)
- `Xᵀ` is the transpose of X
- `(XᵀX)⁻¹` is the inverse of `XᵀX`
- `y` is the target vector

Why add a column of 1s? Because the bias `b` is just the weight for a feature
that's always 1. Appending that column lets us treat `w` and `b` as a single
weight vector — which is mathematically cleaner.

```
Original: ŷ = w × x + b
With bias column: X̃ = [x  1]  →  ŷ = [w  b] · [x  1]ᵀ
```
"""),

        code("""\
import numpy as np

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

# ── Step 1: Add the bias column ──
# X currently has shape (50,) — one feature per sample
# We need to turn it into (50, 2) — one column for size, one column of 1s

X = size_sqft.reshape(-1, 1)          # shape (50, 1)
ones = np.ones((n, 1))                 # shape (50, 1) — all ones
X_b = np.hstack([X, ones])            # shape (50, 2) — [size, 1]

y = price

print("=== Preparing the matrix ===")
print(f"X_b.shape = {X_b.shape}  ← 50 samples, 2 columns: [size, 1]")
print()
print("First 5 rows of X_b:")
print("  size      bias")
for row in X_b[:5]:
    print(f"  {row[0]:.1f}    {row[1]:.0f}")
print()

# ── Step 2: Apply the Normal Equation ──
# w_best = (X^T X)^{-1} X^T y
XtX     = X_b.T @ X_b                  # (2, 2) matrix
XtX_inv = np.linalg.inv(XtX)           # inverse of (2, 2)
Xty     = X_b.T @ y                    # (2,) vector
w_best  = XtX_inv @ Xty               # (2,) — [weight_for_size, bias]

w_learned = w_best[0]
b_learned = w_best[1]

print("=== Normal Equation Result ===")
print(f"Learned w (slope):     {w_learned:.4f}  (true value: 100)")
print(f"Learned b (intercept): {b_learned:.4f}  (true value: 50000)")
print()
print("The Normal Equation found the EXACT best parameters in one step!")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

X_b = np.hstack([size_sqft.reshape(-1,1), np.ones((n,1))])
w_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ price

w_learned, b_learned = w_best

# ── Visualise the result ──
x_line = np.linspace(200, 3800, 100)
y_pred_all = w_learned * size_sqft + b_learned

mse_val  = np.mean((price - y_pred_all)**2)
rmse_val = np.sqrt(mse_val)
ss_res   = np.sum((price - y_pred_all)**2)
ss_tot   = np.sum((price - price.mean())**2)
r_squared = 1 - ss_res / ss_tot

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(size_sqft, price, color='steelblue', s=50, alpha=0.7, label='actual')
axes[0].plot(x_line, w_learned*x_line + b_learned, 'crimson', linewidth=2.5,
             label=f'fitted: ŷ = {w_learned:.1f}x + {b_learned:,.0f}')
axes[0].set_xlabel('Size (sqft)', fontsize=11)
axes[0].set_ylabel('Price ($)', fontsize=11)
axes[0].set_title(f'Normal Equation fit\\nRMSE = ${rmse_val:,.0f},  R² = {r_squared:.3f}', fontsize=11)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Residuals vs predicted
axes[1].scatter(y_pred_all, price - y_pred_all, color='seagreen', s=50, alpha=0.7)
axes[1].axhline(0, color='black', linewidth=1.5, linestyle='--')
axes[1].set_xlabel('Predicted price ($)', fontsize=11)
axes[1].set_ylabel('Residual  (actual − predicted)', fontsize=11)
axes[1].set_title('Residuals vs predictions\\n(should be randomly scattered around 0)', fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"RMSE = ${rmse_val:,.0f}  (average prediction error)")
print(f"R²   = {r_squared:.4f}  (1.0 = perfect, 0.0 = as good as just predicting the mean)")
"""),

        # ── Part 6: R² explained ─────────────────────────────────────────────
        md("""\
---
## Part 6: R² — The Coefficient of Determination

MSE and RMSE measure error in the same units as the target (dollars).
But they don't tell you how good the model is *relative to doing nothing*.

**R² (R-squared)** answers: "How much of the variance in y does my model explain?"

```
R² = 1  -  SS_res / SS_tot

SS_res = Σ (y - ŷ)²          ← residual sum of squares (model's errors)
SS_tot = Σ (y - ȳ)²          ← total variance in y (baseline "error")
```

- **R² = 1.0** — perfect predictions. The model explains all variance.
- **R² = 0.0** — the model is no better than just predicting the mean every time.
- **R² < 0.0** — the model is actually WORSE than predicting the mean. Something is wrong.

For our house price model, R² ≈ 0.93 means we explain 93% of the price variance.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 50
size_sqft = np.random.uniform(500, 3500, n)
price = 100 * size_sqft + 50000 + np.random.randn(n) * 30000

X_b = np.hstack([size_sqft.reshape(-1,1), np.ones((n,1))])
w_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ price
w_learned, b_learned = w_best
y_pred = w_learned * size_sqft + b_learned

# ── R² visually ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x_line = np.linspace(200, 3800, 100)

# Left: baseline model (just predict the mean)
mean_price = price.mean()
axes[0].scatter(size_sqft, price, color='steelblue', s=50, alpha=0.7)
axes[0].axhline(mean_price, color='crimson', linewidth=2.5,
                label=f'baseline: always predict mean (${mean_price:,.0f})')
for xi, yi in zip(size_sqft, price):
    axes[0].plot([xi, xi], [yi, mean_price], 'r-', alpha=0.2, linewidth=1)
axes[0].set_title(f'Baseline model: predict the mean\\nSS_tot = {np.sum((price-mean_price)**2):.2e}', fontsize=11)
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Right: our trained model
ss_res = np.sum((price - y_pred)**2)
ss_tot = np.sum((price - mean_price)**2)
r2 = 1 - ss_res / ss_tot

axes[1].scatter(size_sqft, price, color='steelblue', s=50, alpha=0.7, label='actual')
axes[1].plot(x_line, w_learned*x_line + b_learned, 'seagreen', linewidth=2.5,
             label=f'trained model  (R² = {r2:.3f})')
for xi, yi, yi_hat in zip(size_sqft, price, y_pred):
    axes[1].plot([xi, xi], [yi, yi_hat], 'g-', alpha=0.2, linewidth=1)
axes[1].set_title(f'Trained model\\nSS_res = {ss_res:.2e}  →  R² = {r2:.3f}', fontsize=11)
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

for ax in axes:
    ax.set_xlabel('Size (sqft)', fontsize=11)
    ax.set_ylabel('Price ($)', fontsize=11)

plt.suptitle('R² = 1 − SS_res/SS_tot  =  fraction of variance explained by the model',
             fontsize=12)
plt.tight_layout()
plt.show()
"""),

        # ── Part 7: Multiple features ────────────────────────────────────────
        md("""\
---
## Part 7: Multiple Features

Real datasets have many features, not just one.
The beautiful thing about linear regression is that the math
extends to multiple features with **zero extra complexity**.

The model becomes:

```
ŷ = w₀x₀ + w₁x₁ + w₂x₂ + ... + b
```

Or in matrix form:

```
ŷ = Xw + b
```

Where `X` is now a matrix with one column per feature.
The Normal Equation is **identical** — just `X` is bigger.
"""),

        code("""\
import numpy as np

np.random.seed(42)
n = 100

# ── Three features: size, bedrooms, age ──
size     = np.random.uniform(500,  3500, n)    # sqft
bedrooms = np.random.randint(1, 6,       n).astype(float)
age      = np.random.uniform(0, 50,      n)    # years old

# True relationship:
# price = 100*size + 15000*bedrooms - 1000*age + 50000 + noise
price = (100 * size
       + 15000 * bedrooms
       - 1000 * age
       + 50000
       + np.random.randn(n) * 25000)

# ── Build X with all features + bias column ──
X = np.column_stack([size, bedrooms, age])   # shape (100, 3)
X_b = np.column_stack([X, np.ones(n)])        # shape (100, 4) — adds bias

print("=== Multiple Feature Dataset ===")
print(f"X.shape = {X.shape}  (100 houses, 3 features)")
print(f"y.shape = {price.shape}")
print()
print("First 3 rows of X:")
print("  size    bedrooms  age")
for row in X[:3]:
    print(f"  {row[0]:.0f}    {row[1]:.0f}         {row[2]:.1f}")
print()

# ── Normal Equation (identical formula, just bigger matrices) ──
w_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ price

feature_names = ['size', 'bedrooms', 'age', 'bias']
print("=== Learned Parameters ===")
for name, w, true_w in zip(feature_names,
                            w_best,
                            [100, 15000, -1000, 50000]):
    print(f"  {name:10s}: learned={w:>10.2f}   true={true_w:>7.0f}")

# ── Evaluate ──
y_pred = X_b @ w_best
rmse = np.sqrt(np.mean((price - y_pred)**2))
ss_res = np.sum((price - y_pred)**2)
ss_tot = np.sum((price - price.mean())**2)
r2 = 1 - ss_res/ss_tot

print()
print(f"RMSE = ${rmse:,.0f}")
print(f"R²   = {r2:.4f}")
print()
print("The model found parameters close to the true values!")
print("More features → better predictions (as long as the features are useful).")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Implement MSE and RMSE yourself

Implement both from scratch (without calling any sklearn function).
Verify your implementation matches numpy's own computations.

Hint: `from helpers.hints import hint; hint("02_ex1")`
"""),

        code("""\
import numpy as np

y_true = np.array([100000, 250000, 175000, 320000, 90000], dtype=float)
y_pred = np.array([112000, 238000, 191000, 305000, 98000], dtype=float)

def my_mse(y_true, y_pred):
    # YOUR CODE HERE
    # MSE = mean of squared differences
    pass

def my_rmse(y_true, y_pred):
    # YOUR CODE HERE
    # RMSE = square root of MSE
    pass

# Test your implementation:
# mse_val  = my_mse(y_true, y_pred)
# rmse_val = my_rmse(y_true, y_pred)
# print(f"My MSE:  {mse_val:.2f}")
# print(f"My RMSE: {rmse_val:.2f}")

# Verify with sklearn:
# from sklearn.metrics import mean_squared_error
# sklearn_mse = mean_squared_error(y_true, y_pred)
# print(f"sklearn MSE: {sklearn_mse:.2f}")
# print(f"Match: {abs(mse_val - sklearn_mse) < 1e-6}")
"""),

        md("""\
### Exercise 2: Implement predict() and the Normal Equation

Build the two core functions from scratch.

Hint: `hint("02_ex2")` and `hint("02_ex3")`
"""),

        code("""\
import numpy as np
np.random.seed(7)

# The dataset:
n = 60
X_raw = np.random.uniform(500, 3000, n)       # single feature: size
y = 120 * X_raw + 40000 + np.random.randn(n) * 20000

def predict(X_raw, w, b):
    '''
    Compute predictions for all samples.
    X_raw: shape (n,) — the raw feature values
    w: scalar weight
    b: scalar bias
    Returns: shape (n,) predictions
    '''
    # YOUR CODE HERE
    pass

def normal_equation(X_raw, y):
    '''
    Compute optimal w and b using the Normal Equation.
    X_raw: shape (n,) — raw feature values
    y: shape (n,) — targets
    Returns: (w, b)
    '''
    # Step 1: build X_b by adding a bias column of 1s
    # X_b = np.column_stack([X_raw.reshape(-1, 1), np.ones(len(X_raw))])

    # Step 2: w_best = inv(X_b^T @ X_b) @ X_b^T @ y
    # w_best = ...

    # Step 3: return the weight and bias separately
    # return w_best[0], w_best[1]
    pass

# Test your functions:
# w, b = normal_equation(X_raw, y)
# print(f"Learned w: {w:.2f}  (true: 120)")
# print(f"Learned b: {b:.2f}  (true: 40000)")
# y_pred = predict(X_raw, w, b)
# rmse = np.sqrt(np.mean((y - y_pred)**2))
# print(f"RMSE: ${rmse:,.0f}")
"""),

        md("""\
### Exercise 3: R² from scratch

Implement R² and verify it on the California housing dataset from sklearn.
Then answer: does a higher R² always mean the model is better?

Hint: `hint("02_ex4")`
"""),

        code("""\
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

housing = fetch_california_housing()
X, y = housing.data, housing.target
# y is median house value in $100,000s

# Split data 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

def r_squared(y_true, y_pred):
    # YOUR CODE HERE
    # R² = 1 - SS_res / SS_tot
    pass

def normal_equation_multi(X, y):
    '''Normal Equation for multi-feature datasets.'''
    n = len(y)
    X_b = np.column_stack([X, np.ones(n)])  # add bias column
    w_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    return w_best[:-1], w_best[-1]   # weights, bias

# 1. Fit the model:
# w, b = normal_equation_multi(X_train, y_train)

# 2. Predict on test set:
# X_test_b = np.column_stack([X_test, np.ones(len(y_test))])
# y_pred_test = X_test_b @ np.append(w, b)

# 3. Compute R² on test set:
# r2_test = r_squared(y_test, y_pred_test)
# print(f"Test R²: {r2_test:.4f}")

# 4. What does this R² mean in plain English?
# Write your interpretation here as a comment.
"""),

        md("""\
### Exercise 4: When does the Normal Equation fail?

Try computing the Normal Equation on a dataset with 50,000 samples and 100 features.
Measure how long it takes. Then answer: why would this be a problem for a dataset
with 1,000,000 samples and 10,000 features?

This motivates everything we build in the next notebook.

Hint: `hint("03_ex1")` — this one points forward to gradient descent.
"""),

        code("""\
import numpy as np
import time

np.random.seed(42)

# Test dataset sizes:
for n, p in [(1000, 10), (10000, 50), (50000, 100)]:
    X = np.random.randn(n, p)
    y = np.random.randn(n)
    X_b = np.column_stack([X, np.ones(n)])

    start = time.time()
    w = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    elapsed = time.time() - start

    print(f"n={n:6d}, p={p:3d} features  →  Normal Equation took {elapsed:.4f}s")

print()
print("Notice how the time grows quickly as n and p increase.")
print("For n=1,000,000 and p=10,000, inverting (X^T X) would be impractical.")
print("This is why we need gradient descent — the topic of the next notebook.")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 02 Complete!

You just built a full linear regression model from scratch.

Here is what you did:

1. **The model:** `ŷ = w × x + b` — a line with two parameters
2. **The loss:** MSE measures how wrong the predictions are
3. **The loss landscape:** a smooth bowl with exactly one minimum
4. **The Normal Equation:** `w* = (XᵀX)⁻¹Xᵀy` — the exact formula for the bottom of the bowl
5. **Evaluation:** RMSE (error in original units) and R² (fraction of variance explained)
6. **Multiple features:** the exact same math works — just use a bigger X matrix

**The limitation:** The Normal Equation requires computing a matrix inverse,
which scales as O(p³) where p is the number of features.
For modern neural networks with millions of parameters, this is completely infeasible.

**The solution:** Gradient descent — an iterative algorithm that finds the minimum
step by step, without ever computing a matrix inverse.

**Next:** Open `03_gradient_descent.ipynb`
"""),

    ])
