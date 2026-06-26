from .utils import md, code, make_notebook


def notebook_05():
    return make_notebook([

        md("""\
# Notebook 05: The ML Workflow

You can understand every model perfectly and still build a useless ML system.

The workflow *around* the model — how you split data, evaluate fairly, detect
overfitting, regularise, and tune hyperparameters — is where real projects
succeed or fail. This notebook is about that.

**What you will learn:**
1. Train / Validation / Test split — why you need three sets, not one
2. Data leakage — the silent killer of ML projects
3. Overfitting and underfitting — visualised clearly
4. Regularisation — L1 and L2 penalties to fight overfitting
5. Cross-validation — getting reliable estimates from small datasets
6. Baseline models — the sanity check before any real model

**Estimated time:** 60 minutes
"""),

        # ── Part 1: Train / Val / Test ───────────────────────────────────────
        md("""\
---
## Part 1: Train / Validation / Test Split

Here is the cardinal rule of machine learning:

> **The test set must NEVER be touched until you are completely done training.**

Why? Because the test set is the only honest measure of how your model will
perform on data it has never seen (real-world data). The moment you use it
to make any decision — even choosing a hyperparameter — it starts leaking
information into your model and your accuracy estimate becomes optimistic.

**Three splits:**

| Split | Size | Purpose |
|---|---|---|
| **Train** | ~70% | Fit model parameters (w, b, ...) |
| **Validation** | ~15% | Tune hyperparameters, choose architecture |
| **Test** | ~15% | Final honest evaluation — touch ONCE at the very end |

The validation set is your development feedback. You use it often.
The test set is your final exam. You use it exactly once.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

data = fetch_california_housing()
X, y = data.data, data.target

print(f"Full dataset: {X.shape[0]} samples, {X.shape[1]} features")
print()

# ── Two-step split ──
# Step 1: hold out the test set first
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42)

# Step 2: split the remainder into train and val
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.176, random_state=42)  # 0.176 × 0.85 ≈ 0.15

print(f"Train size:      {len(X_train):5d} samples  ({len(X_train)/len(X)*100:.0f}%)")
print(f"Validation size: {len(X_val):5d} samples  ({len(X_val)/len(X)*100:.0f}%)")
print(f"Test size:       {len(X_test):5d} samples  ({len(X_test)/len(X)*100:.0f}%)")
print()
print("The test set is now LOCKED AWAY.")
print("We will not look at y_test until we have completely finished developing our model.")

# ── Visualise the split ──
fig, ax = plt.subplots(figsize=(10, 2))
n = len(X)
train_end  = len(X_train)
val_end    = train_end + len(X_val)

ax.barh(0, train_end,          color='steelblue', height=0.5, label=f'Train ({len(X_train)})')
ax.barh(0, len(X_val), left=train_end,          color='seagreen', height=0.5, label=f'Val ({len(X_val)})')
ax.barh(0, len(X_test), left=val_end,            color='crimson',  height=0.5, label=f'Test ({len(X_test)}) 🔒')

ax.set_yticks([])
ax.set_xlabel('Sample index')
ax.set_title('Train / Validation / Test split')
ax.legend(loc='upper right')
plt.tight_layout()
plt.show()
"""),

        # ── Part 2: Data leakage ─────────────────────────────────────────────
        md("""\
---
## Part 2: Data Leakage — The Silent Killer

Data leakage happens when information from the **future** or from the **test set**
accidentally gets into your training process. Your model looks great in evaluation
but fails catastrophically in the real world.

**The most common leakage mistake: normalising before splitting.**

If you compute the mean and std on the FULL dataset (including test) and then
normalise everything, the test set has secretly influenced your training normalisation.
Your model is no longer being evaluated on truly unseen data.

**The correct order is always:**
1. Split first
2. Compute statistics (mean, std) on TRAIN only
3. Apply those statistics to transform TRAIN, VAL, and TEST
"""),

        code("""\
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

data = fetch_california_housing()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── WRONG way: normalise on full dataset ──
X_mean_wrong = X.mean(axis=0)     # uses TEST data!
X_std_wrong  = X.std(axis=0)
X_train_wrong = (X_train - X_mean_wrong) / X_std_wrong
X_test_wrong  = (X_test  - X_mean_wrong) / X_std_wrong

# ── CORRECT way: normalise using train statistics only ──
X_mean_correct = X_train.mean(axis=0)   # only train!
X_std_correct  = X_train.std(axis=0)
X_train_correct = (X_train - X_mean_correct) / X_std_correct
X_test_correct  = (X_test  - X_mean_correct) / X_std_correct  # apply train stats to test

print("Wrong approach: computed mean/std on full dataset (includes test)")
print(f"  Train mean[0]: {X_train_wrong.mean(axis=0)[0]:.6f}  (should be ~0, but slightly off)")
print()
print("Correct approach: computed mean/std on train only")
print(f"  Train mean[0]: {X_train_correct.mean(axis=0)[0]:.8f}  (exactly 0 on training set)")
print()
print("The difference looks small here, but in real applications")
print("leakage can make a mediocre model look great — until production.")
print()
print("RULE: fit your scalers/encoders/imputers on TRAIN only.")
print("      then transform() everything else using those fitted parameters.")
"""),

        # ── Part 3: Overfitting and underfitting ──────────────────────────────
        md("""\
---
## Part 3: Overfitting and Underfitting

These are the two failure modes of any ML model.

**Underfitting (High Bias):**
The model is too simple to capture the true pattern.
- Training loss is HIGH
- Validation loss is HIGH (roughly equal to train loss)
- The model hasn't learned enough

**Overfitting (High Variance):**
The model memorises the training data, including its noise.
- Training loss is LOW
- Validation loss is MUCH HIGHER than training loss
- The model has "memorised" rather than "learned"

**The Goldilocks zone:**
A model complex enough to capture the pattern, but not so complex that
it memorises the noise. Training loss and val loss are both low and close together.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ── Generate a dataset with a nonlinear pattern ──
n = 40
x = np.linspace(0, 1, n)
y_true = np.sin(2 * np.pi * x)
y_noisy = y_true + np.random.randn(n) * 0.3

x_train, y_train = x[:30], y_noisy[:30]
x_test,  y_test  = x[30:], y_noisy[30:]

x_dense = np.linspace(0, 1, 300)

# ── Fit polynomial models of different degrees ──
degrees = [1, 4, 20]
titles  = ['Degree 1 — UNDERFITTING\n(too simple)',
           'Degree 4 — GOOD FIT\n(just right)',
           'Degree 20 — OVERFITTING\n(memorised noise)']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, deg, title in zip(axes, degrees, titles):
    # Fit polynomial
    coeffs = np.polyfit(x_train, y_train, deg)
    p = np.poly1d(coeffs)

    train_preds = p(x_train)
    test_preds  = p(x_test)
    train_loss  = np.mean((y_train - train_preds)**2)
    test_loss   = np.mean((y_test  - test_preds)**2)

    # Plot
    ax.scatter(x_train, y_train, color='steelblue', s=60, zorder=5, label='train data', alpha=0.8)
    ax.scatter(x_test,  y_test,  color='crimson',   s=60, zorder=5, label='test data',  alpha=0.8, marker='^')
    ax.plot(x_dense, np.sin(2*np.pi*x_dense), 'grey', linewidth=1.5, linestyle='--', label='true pattern')
    ax.plot(x_dense, p(x_dense), 'seagreen', linewidth=2.5, label=f'degree {deg} fit')

    ax.set_ylim(-3, 3)
    ax.set_title(f'{title}\nTrain loss={train_loss:.3f}  Test loss={test_loss:.3f}',
                fontsize=10)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

plt.suptitle('Underfitting vs good fit vs overfitting', fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

print()
print("Degree  1: train=high, test=high      → UNDERFITTING")
print("Degree  4: train=low,  test=low       → GOOD FIT")
print("Degree 20: train=very low, test=high  → OVERFITTING")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 40
x = np.linspace(0, 1, n)
y_noisy = np.sin(2 * np.pi * x) + np.random.randn(n) * 0.3
x_train, y_train = x[:30], y_noisy[:30]
x_test,  y_test  = x[30:], y_noisy[30:]

# ── Learning curves: train and val loss vs model complexity ──
degrees = range(1, 18)
train_losses, test_losses = [], []

for deg in degrees:
    coeffs = np.polyfit(x_train, y_train, deg)
    p = np.poly1d(coeffs)
    train_losses.append(np.mean((y_train - p(x_train))**2))
    test_losses.append( np.mean((y_test  - p(x_test))**2))

plt.figure(figsize=(10, 5))
plt.plot(degrees, train_losses, 'steelblue', linewidth=2.5, marker='o', label='Train loss')
plt.plot(degrees, test_losses,  'crimson',   linewidth=2.5, marker='s', label='Val loss')
plt.axvline(4, color='seagreen', linewidth=2, linestyle='--', label='Best complexity (degree 4)')
plt.xlabel('Polynomial degree (model complexity)', fontsize=12)
plt.ylabel('MSE loss', fontsize=12)
plt.ylim(0, 0.5)
plt.title('Bias-Variance Tradeoff: train and val loss vs complexity\\n'
          '(left = high bias/underfitting, right = high variance/overfitting)', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print()
print("KEY INSIGHT: The sweet spot is where val loss is at its minimum.")
print("Left of it:  underfitting (model too simple)")
print("Right of it: overfitting  (model too complex)")
print()
print("Training loss ALWAYS goes down with more complexity.")
print("Val loss has a U-shape — it starts high, dips, then rises again.")
print("You want to stop at the bottom of that U.")
"""),

        # ── Part 4: Regularisation ────────────────────────────────────────────
        md("""\
---
## Part 4: Regularisation — Taming Overfitting

**Regularisation** adds a penalty to the loss function to discourage the model
from learning overly large weights. Large weights often signal overfitting —
the model is fitting the noise with extreme parameter values.

**L2 Regularisation (Ridge):**
```
L_reg = MSE + λ × Σ wᵢ²
```
Adds the sum of squared weights. Pushes all weights toward zero.
λ (lambda) controls the strength — larger λ = more regularisation.

**L1 Regularisation (Lasso):**
```
L_reg = MSE + λ × Σ |wᵢ|
```
Adds the sum of absolute weights. Tends to push *some* weights to exactly zero
(sparse solution). Useful for feature selection.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 30
x = np.linspace(0, 1, n)
y = np.sin(2 * np.pi * x) + np.random.randn(n) * 0.3

x_train, y_train = x[:22], y[:22]
x_val,   y_val   = x[22:], y[22:]

# ── Fit degree-12 polynomial with different L2 regularisation strengths ──
# We use a design matrix approach with explicit ridge regression
def poly_features(x, degree):
    return np.column_stack([x**d for d in range(degree+1)])

degree = 12
X_train = poly_features(x_train, degree)
X_val   = poly_features(x_val,   degree)
x_dense = np.linspace(0, 1, 300)
X_dense = poly_features(x_dense, degree)

lambdas = [0.0, 1e-4, 1e-2, 1.0]
colors  = ['crimson', 'orange', 'steelblue', 'seagreen']
labels  = ['λ=0 (no reg)', 'λ=0.0001', 'λ=0.01', 'λ=1.0']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: fitted curves
ax = axes[0]
ax.scatter(x_train, y_train, color='black', s=60, zorder=5, label='train data')
ax.plot(x_dense, np.sin(2*np.pi*x_dense), 'grey', linewidth=1.5, linestyle='--', label='true')
for lam, col, lab in zip(lambdas, colors, labels):
    I = np.eye(degree+1); I[0,0] = 0   # don't penalise bias
    w = np.linalg.inv(X_train.T @ X_train + lam * I) @ X_train.T @ y_train
    ax.plot(x_dense, X_dense @ w, color=col, linewidth=2, label=lab)
ax.set_ylim(-3, 3); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax.set_title('Effect of L2 regularisation on fitted curve', fontsize=11)

# Right: train vs val loss vs lambda
train_losses, val_losses = [], []
lambda_range = np.logspace(-5, 2, 50)
for lam in lambda_range:
    I = np.eye(degree+1); I[0,0] = 0
    w = np.linalg.inv(X_train.T @ X_train + lam * I) @ X_train.T @ y_train
    train_losses.append(np.mean((X_train @ w - y_train)**2))
    val_losses.append(  np.mean((X_val   @ w - y_val)**2))

axes[1].semilogx(lambda_range, train_losses, 'steelblue', linewidth=2, label='Train loss')
axes[1].semilogx(lambda_range, val_losses,   'crimson',   linewidth=2, label='Val loss')
best_lam = lambda_range[np.argmin(val_losses)]
axes[1].axvline(best_lam, color='seagreen', linewidth=2, linestyle='--',
                label=f'Best λ={best_lam:.4f}')
axes[1].set_xlabel('Regularisation strength λ (log scale)'); axes[1].set_ylabel('MSE')
axes[1].set_title('Train vs val loss vs regularisation', fontsize=11)
axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)

plt.tight_layout(); plt.show()
print(f"Best regularisation: λ = {best_lam:.5f}")
"""),

        # ── Part 5: Cross-validation ─────────────────────────────────────────
        md("""\
---
## Part 5: Cross-Validation

With a small dataset, a single train/val split can give unreliable estimates —
the split might have been "lucky" or "unlucky".

**K-Fold Cross-Validation** uses your data more efficiently:

1. Split data into K equal-sized folds
2. Train on K-1 folds, validate on the remaining 1
3. Repeat K times (each fold gets to be the validation set once)
4. Average the K validation scores

This gives a much more reliable estimate of real-world performance.
Typical values of K: 5 or 10.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler

data = load_diabetes()
X, y = data.data, data.target

# ── Visualise 5-fold CV ──
kf = KFold(n_splits=5, shuffle=True, random_state=42)
n = len(X)
folds = list(kf.split(X))

fig, ax = plt.subplots(figsize=(12, 2.5))
colors = ['steelblue', 'seagreen', 'crimson', 'orange', 'purple']

for fold_idx, (train_idx, val_idx) in enumerate(folds):
    ax.scatter(train_idx, [fold_idx]*len(train_idx),
               color=colors[fold_idx], s=3, alpha=0.5)
    ax.scatter(val_idx,   [fold_idx]*len(val_idx),
               color='black', s=8, zorder=5)

ax.set_xlabel('Sample index', fontsize=11)
ax.set_yticks(range(5))
ax.set_yticklabels([f'Fold {i+1}' for i in range(5)])
ax.set_title('5-Fold Cross-Validation\n(coloured = training, black dots = validation)', fontsize=12)
plt.tight_layout(); plt.show()

# ── Compare single split vs 5-fold CV ──
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = Ridge(alpha=1.0)

# Single split
X_tr, X_v = X_scaled[:350], X_scaled[350:]
y_tr, y_v = y[:350], y[350:]
model.fit(X_tr, y_tr)
single_score = model.score(X_v, y_v)

# 5-fold CV
cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')

print("Single split R²:       {:.4f}".format(single_score))
print()
print(f"5-Fold CV R² scores:   {[f'{s:.4f}' for s in cv_scores]}")
print(f"Mean CV R²:            {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print()
print("Cross-validation gives a more reliable estimate with an uncertainty band.")
print("The std tells you how sensitive performance is to the specific split.")
"""),

        # ── Part 6: Baseline models ──────────────────────────────────────────
        md("""\
---
## Part 6: Baseline Models — Always Start Simple

Before training any complex model, establish a **baseline**:
the simplest possible approach. If your fancy model can't beat the baseline,
something is wrong.

**Common baselines:**
- **Regression:** predict the mean of y for every input
- **Classification:** always predict the most common class
- **Time series:** predict the previous value

A model that can't beat these baselines has learned nothing useful.
"""),

        code("""\
import numpy as np
from sklearn.datasets import fetch_california_housing, load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score

print("="*55)
print("REGRESSION BASELINES — California Housing")
print("="*55)
data = fetch_california_housing()
X, y = data.data, data.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# Dumb baseline: always predict the training mean
mean_pred = np.full_like(yte, ytr.mean())
baseline_rmse = np.sqrt(mean_squared_error(yte, mean_pred))
print(f"  Baseline (predict mean):     RMSE = {baseline_rmse:.4f}")

# Linear regression
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xte_s = scaler.transform(Xte)
lr = LinearRegression().fit(Xtr_s, ytr)
lr_rmse = np.sqrt(mean_squared_error(yte, lr.predict(Xte_s)))
print(f"  Linear Regression:           RMSE = {lr_rmse:.4f}")
print(f"  Improvement over baseline:   {(1-lr_rmse/baseline_rmse)*100:.1f}%")

print()
print("="*55)
print("CLASSIFICATION BASELINES — Iris (3 classes)")
print("="*55)
iris = load_iris()
X2, y2 = iris.data, iris.target
Xtr2, Xte2, ytr2, yte2 = train_test_split(X2, y2, test_size=0.2, random_state=42)

# Dumb baseline: always predict the most common class
most_common = np.bincount(ytr2).argmax()
baseline_preds = np.full_like(yte2, most_common)
baseline_acc = accuracy_score(yte2, baseline_preds)
print(f"  Baseline (most common class = {most_common}):  Acc = {baseline_acc:.4f}")

# Logistic regression
scaler2 = StandardScaler()
Xtr2_s = scaler2.fit_transform(Xtr2)
Xte2_s = scaler2.transform(Xte2)
clf = LogisticRegression(max_iter=500).fit(Xtr2_s, ytr2)
lr_acc = accuracy_score(yte2, clf.predict(Xte2_s))
print(f"  Logistic Regression:          Acc = {lr_acc:.4f}")
print(f"  Improvement over baseline:    +{(lr_acc-baseline_acc)*100:.1f} percentage points")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Proper train/val/test split

Split the California Housing dataset 70/15/15, normalise properly
(using only train statistics), fit a linear regression model, and report
train loss, val loss, and test loss separately.

Compare: what would happen if you normalised on the full dataset first?

Hint: `from helpers.hints import hint; hint("05_ex1")`
"""),

        code("""\
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

data = fetch_california_housing()
X, y = data.data, data.target

# 1. Split 70/15/15:
# X_trainval, X_test, y_trainval, y_test = train_test_split(...)
# X_train, X_val, y_train, y_val = train_test_split(...)

# 2. Normalise using TRAIN statistics only:
# X_mean = X_train.mean(axis=0)
# X_std  = X_train.std(axis=0)
# X_train_n = (X_train - X_mean) / X_std
# X_val_n   = (X_val   - X_mean) / X_std
# X_test_n  = (X_test  - X_mean) / X_std

# 3. Fit linear regression (Normal Equation) on train:
# def normal_eq(X, y):
#     X_b = np.column_stack([X, np.ones(len(X))])
#     return np.linalg.lstsq(X_b, y, rcond=None)[0]

# 4. Compute RMSE on train, val, test:
# Report all three. If val or test RMSE >> train RMSE, you're overfitting.

print("Complete the exercise above!")
"""),

        md("""\
### Exercise 2: Visualise overfitting with learning curves

Train a polynomial regression model on a small dataset.
Plot both train and val loss vs number of training epochs.
Identify when overfitting begins.

Hint: `hint("05_ex2")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)
n = 50
x = np.sort(np.random.uniform(0, 1, n))
y = np.sin(2 * np.pi * x) + np.random.randn(n) * 0.25

x_train, y_train = x[:35], y[:35]
x_val,   y_val   = x[35:], y[35:]

# Fit polynomials of increasing degree and track train/val MSE:
degrees = list(range(1, 20))
train_mses, val_mses = [], []

for deg in degrees:
    # Fit polynomial using np.polyfit
    # Evaluate on train and val
    # Append to the lists
    pass

# Plot:
# plt.plot(degrees, train_mses, label='Train MSE')
# plt.plot(degrees, val_mses,   label='Val MSE')
# plt.xlabel('Polynomial degree')
# plt.ylabel('MSE')
# plt.ylim(0, 1)
# plt.legend(); plt.grid(True)
# plt.show()

# What degree gives the best val MSE?
print("Complete the exercise!")
"""),

        md("""\
### Exercise 3: L2 regularisation on gradient descent

Add L2 regularisation to the gradient descent from Notebook 03.
The only change needed is in the gradient update:

```
dw_reg = dw + 2 * lambda * w   (L2 gradient adds 2λw)
```

Train on an overfit setup and show that regularisation reduces val loss.

Hint: `hint("05_ex3")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)
# Small dataset — easy to overfit
n = 20
X = np.random.randn(n, 10)   # 10 features, only 20 samples (easy to overfit)
w_true = np.array([1, -1, 0.5, 0, 0, 0, 0, 0, 0, 0])
y = X @ w_true + np.random.randn(n) * 0.2

X_train, y_train = X[:15], y[:15]
X_val,   y_val   = X[15:], y[15:]

def train_with_l2(X_tr, y_tr, X_v, y_v, lr=0.01, epochs=500, lam=0.0):
    n_s, n_f = X_tr.shape
    w = np.zeros(n_f); b = 0.0
    train_losses, val_losses = [], []
    for _ in range(epochs):
        y_pred = X_tr @ w + b
        err    = y_pred - y_tr
        # YOUR CODE HERE:
        # dw = (2/n_s) * (X_tr.T @ err) + 2 * lam * w   ← L2 gradient
        # db = (2/n_s) * err.sum()
        # w -= lr * dw
        # b -= lr * db
        train_losses.append(np.mean(err**2))
        val_losses.append(np.mean((X_v @ w + b - y_v)**2))
    return train_losses, val_losses

# Compare λ=0 vs λ=0.1:
# tl0, vl0 = train_with_l2(X_train, y_train, X_val, y_val, lam=0.0)
# tl1, vl1 = train_with_l2(X_train, y_train, X_val, y_val, lam=0.1)

print("Complete the implementation above!")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 05 Complete!

These are the practices that separate real ML projects from toy examples.

| Practice | Why it matters |
|---|---|
| **Hold out test set first** | Ensures honest final evaluation |
| **Normalise on train only** | Prevents data leakage |
| **Plot train vs val loss** | Diagnoses overfitting vs underfitting |
| **Use regularisation** | Fights overfitting without reducing model size |
| **Cross-validate** | More reliable estimates with small datasets |
| **Beat a baseline** | Ensures your model learned something real |

**Next:** Open `06_decision_trees.ipynb` — a completely different family
of models that doesn't use gradients at all.
"""),
    ])
