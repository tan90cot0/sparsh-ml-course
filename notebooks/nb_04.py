from .utils import md, code, make_notebook


def notebook_04():
    return make_notebook([

        md("""\
# Notebook 04: Classification

So far we have predicted numbers — house prices, exam scores.
But most interesting ML problems ask for a **category**:
Is this email spam or not? Is this tumour malignant or benign?
Which digit (0–9) is in this image?

This notebook builds the tools for that.

**What you will learn:**
1. Why linear regression fails for classification
2. The sigmoid function — squashing any number into a probability
3. Logistic regression — the simplest classifier, built from scratch
4. Binary cross-entropy — the right loss function for probabilities
5. Decision boundaries — what a trained classifier has learned
6. Softmax — extending to more than 2 classes
7. Evaluation metrics beyond accuracy — precision, recall, F1, confusion matrix

**Estimated time:** 90 minutes
"""),

        # ── Part 1: Why linear regression fails ──────────────────────────────
        md("""\
---
## Part 1: Why Linear Regression Fails for Classification

Suppose we want to classify tumours as **benign (0)** or **malignant (1)**
based on tumour size.

The output we want is always 0 or 1.
What happens if we use a plain line (linear regression)?
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)

# Simulated tumour data
small_benign   = np.random.uniform(1, 4, 15)    # small tumours → benign
large_malignant = np.random.uniform(5, 9, 15)   # large tumours → malignant
# A few ambiguous cases
ambiguous = np.array([3.5, 4.5, 5.5])

sizes  = np.concatenate([small_benign, large_malignant, ambiguous])
labels = np.concatenate([np.zeros(15), np.ones(15), np.array([0, 1, 1])])

# ── Fit a line using linear regression ──
# (Normal Equation)
X_b = np.column_stack([sizes, np.ones_like(sizes)])
w = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ labels
slope, intercept = w

x_line = np.linspace(0, 12, 200)
y_line = slope * x_line + intercept

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: the line
ax = axes[0]
ax.scatter(sizes[labels==0], labels[labels==0], color='royalblue', s=80,
           zorder=5, label='Benign (0)')
ax.scatter(sizes[labels==1], labels[labels==1], color='crimson', s=80,
           zorder=5, label='Malignant (1)')
ax.plot(x_line, y_line, 'seagreen', linewidth=2.5, label='linear regression line')
ax.axhline(0.5, color='grey', linewidth=1, linestyle='--', label='threshold at 0.5')
ax.axhline(0,   color='black', linewidth=0.5, linestyle=':')
ax.axhline(1,   color='black', linewidth=0.5, linestyle=':')
ax.set_xlabel('Tumour size (cm)', fontsize=11)
ax.set_ylabel('Label (0=benign, 1=malignant)', fontsize=11)
ax.set_title('Linear regression on classification data', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Right: what happens when we add a very large tumour
extra_large = np.array([12.0])
extra_label = np.array([1.0])
sizes2  = np.concatenate([sizes, extra_large])
labels2 = np.concatenate([labels, extra_label])

X_b2 = np.column_stack([sizes2, np.ones_like(sizes2)])
w2 = np.linalg.inv(X_b2.T @ X_b2) @ X_b2.T @ labels2
slope2, intercept2 = w2
y_line2 = slope2 * x_line + intercept2

ax2 = axes[1]
ax2.scatter(sizes2[labels2==0], labels2[labels2==0], color='royalblue', s=80, zorder=5)
ax2.scatter(sizes2[labels2==1], labels2[labels2==1], color='crimson', s=80, zorder=5)
ax2.plot(x_line, y_line2, 'seagreen', linewidth=2.5, label='shifted line (with outlier)')
ax2.plot(x_line, y_line, 'orange', linewidth=2, linestyle='--', label='original line')
ax2.axhline(0.5, color='grey', linewidth=1, linestyle='--')
ax2.set_xlim(0, 13)
ax2.set_xlabel('Tumour size (cm)', fontsize=11)
ax2.set_ylabel('Label', fontsize=11)
ax2.set_title('One outlier shifts the line — now 5cm tumour looks benign!', fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print()
print("Problems with linear regression for classification:")
print("  1. Predictions can go below 0 or above 1 — meaningless as probabilities")
print("  2. The line is pulled by outliers, misclassifying other points")
print("  3. MSE loss treats small misses (0.49 → predicted 0.45) the same as")
print("     catastrophic misses (1.0 → predicted 0.1)")
print()
print("We need an output that is ALWAYS between 0 and 1: a probability.")
"""),

        # ── Part 2: The sigmoid function ─────────────────────────────────────
        md("""\
---
## Part 2: The Sigmoid Function

The **sigmoid** (or logistic) function squashes any real number into the range (0, 1):

```
σ(z) = 1 / (1 + e⁻ᶻ)
```

Properties:
- When z is very large (positive): σ(z) → 1
- When z = 0: σ(0) = 0.5
- When z is very negative: σ(z) → 0

So if our linear model outputs a score `z = wx + b`, wrapping it in sigmoid
gives us a **probability**: σ(z) = P(y=1 | x).

```
ŷ = σ(wx + b) = 1 / (1 + e^(-(wx+b)))
```

This is **logistic regression** — logistic because of the logistic/sigmoid function.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-8, 8, 400)
sig = sigmoid(z)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: sigmoid function
ax = axes[0]
ax.plot(z, sig, 'royalblue', linewidth=3)
ax.axhline(0.5, color='grey',  linewidth=1.5, linestyle='--', label='σ=0.5 (threshold)')
ax.axhline(1.0, color='black', linewidth=0.8, linestyle=':',  label='σ=1.0')
ax.axhline(0.0, color='black', linewidth=0.8, linestyle=':',  label='σ=0.0')
ax.axvline(0.0, color='crimson', linewidth=1.5, linestyle='--', label='z=0 → σ=0.5')

# Annotate key points
ax.annotate('σ(0) = 0.5\n(uncertain)', xy=(0, 0.5), xytext=(1.5, 0.35),
            fontsize=10, arrowprops=dict(arrowstyle='->', color='grey'))
ax.annotate('σ(5) ≈ 0.99\n(very confident = 1)', xy=(5, 0.99), xytext=(2.5, 0.7),
            fontsize=10, arrowprops=dict(arrowstyle='->', color='grey'))
ax.annotate('σ(-5) ≈ 0.01\n(very confident = 0)', xy=(-5, 0.01), xytext=(-7.5, 0.2),
            fontsize=10, arrowprops=dict(arrowstyle='->', color='grey'))

ax.set_xlabel('z  (raw score from the linear model)', fontsize=11)
ax.set_ylabel('σ(z)  (probability)', fontsize=11)
ax.set_title('The sigmoid function: any number → probability [0,1]', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Right: compare linear vs sigmoid predictions
ax2 = axes[1]
np.random.seed(42)
sizes = np.concatenate([np.random.uniform(1, 4, 15),
                        np.random.uniform(5, 9, 15)])
labels = np.concatenate([np.zeros(15), np.ones(15)])

# Fit weights for logistic reg (manual, good starting point)
w, b = 1.5, -8.0   # roughly right
x_range = np.linspace(0, 10, 300)

ax2.scatter(sizes[labels==0], labels[labels==0], color='royalblue', s=70,
            zorder=5, label='Benign (0)')
ax2.scatter(sizes[labels==1], labels[labels==1], color='crimson', s=70,
            zorder=5, label='Malignant (1)')
ax2.plot(x_range, sigmoid(w*x_range + b), 'seagreen', linewidth=3,
         label='logistic regression: σ(wx+b)')
ax2.axhline(0.5, color='grey', linewidth=1.5, linestyle='--',
            label='decision threshold (0.5)')
ax2.set_xlabel('Tumour size (cm)', fontsize=11)
ax2.set_ylabel('P(malignant)', fontsize=11)
ax2.set_title('Logistic regression output = probability', fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print()
print("The sigmoid 'S-curve' stays between 0 and 1 no matter the input.")
print("Large outliers only push it closer to 1 (not beyond it).")
print("This is why logistic regression is more stable for classification.")
"""),

        # ── Part 3: Binary cross-entropy ─────────────────────────────────────
        md("""\
---
## Part 3: Binary Cross-Entropy — The Right Loss for Probabilities

Why can't we just use MSE with the sigmoid output?

We CAN — but cross-entropy loss is better because:
1. It penalises confident wrong predictions **extremely** harshly
2. It gives cleaner gradients (no vanishing gradient problem near 0 and 1)
3. It is derived from maximum likelihood estimation — the statistically principled choice

**Binary Cross-Entropy (BCE) Loss:**

```
L = -(1/n) × Σ [ yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ) ]
```

Let's understand this term by term:
- When `yᵢ = 1` (true class is 1): only `log(ŷᵢ)` matters → we want ŷ close to 1
- When `yᵢ = 0` (true class is 0): only `log(1 - ŷᵢ)` matters → we want ŷ close to 0
- `log` near 0 is very negative (large penalty) → being confidently wrong is punished heavily
- `log` near 1 is close to 0 (small penalty) → being confidently right gets near-zero loss
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

def bce_loss(y_true, y_pred, eps=1e-15):
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# ── Visualise why cross-entropy penalises confident mistakes so harshly ──
pred_probs = np.linspace(0.001, 0.999, 300)

# True label = 1: loss as a function of predicted probability
loss_when_true1 = -np.log(pred_probs)
# True label = 0: loss as a function of predicted probability
loss_when_true0 = -np.log(1 - pred_probs)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(pred_probs, loss_when_true1, 'crimson', linewidth=2.5,
        label='True label = 1  →  loss = −log(ŷ)')
ax.plot(pred_probs, loss_when_true0, 'royalblue', linewidth=2.5,
        label='True label = 0  →  loss = −log(1−ŷ)')
ax.axvline(0.5, color='grey', linewidth=1.5, linestyle='--', label='threshold = 0.5')
ax.set_xlim(0, 1)
ax.set_ylim(0, 6)
ax.set_xlabel('Predicted probability ŷ', fontsize=11)
ax.set_ylabel('Loss', fontsize=11)
ax.set_title('Cross-entropy penalty by predicted probability\n(spikes near 0 and 1 — confident wrongs are punished)', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Annotate the key insight
ax.annotate('Confidently wrong →\nVERY large loss', xy=(0.02, 4.5), fontsize=9,
            color='crimson', bbox=dict(boxstyle='round', facecolor='lightyellow'))
ax.annotate('Confidently right →\nnear-zero loss', xy=(0.85, 0.5), fontsize=9,
            color='crimson', bbox=dict(boxstyle='round', facecolor='lightyellow'))

# Right: compare BCE vs MSE
ax2 = axes[1]
# If true label=1, how do losses compare as predicted prob varies?
mse_loss   = (1 - pred_probs)**2
bce_loss_p = -np.log(pred_probs)
bce_normalised = bce_loss_p / bce_loss_p.max() * mse_loss.max()

ax2.plot(pred_probs, mse_loss, 'orange', linewidth=2.5, label='MSE loss  (y−ŷ)²')
ax2.plot(pred_probs, bce_normalised, 'royalblue', linewidth=2.5, label='BCE loss  −log(ŷ)  (normalised)')
ax2.set_xlabel('Predicted probability ŷ  (true label = 1)', fontsize=11)
ax2.set_ylabel('Loss (normalised)', fontsize=11)
ax2.set_title('BCE vs MSE when true label = 1\n(BCE punishes low confidence much more)', fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
"""),

        # ── Part 4: Training logistic regression ──────────────────────────────
        md("""\
---
## Part 4: Training Logistic Regression from Scratch

The training loop is identical to gradient descent for linear regression.
The only differences:
1. We apply sigmoid to get probabilities
2. We use BCE loss instead of MSE
3. The gradient formula changes slightly (but actually becomes cleaner!)

**Gradient of BCE with logistic regression (derivation shown):**

```
∂L/∂w = (1/n) × Xᵀ(ŷ - y)
∂L/∂b = (1/n) × Σ(ŷ - y)
```

This is IDENTICAL to the MSE gradient formula for linear regression!
This is not a coincidence — it falls out of the math naturally.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ── Dataset: two features, two classes ──
n = 100
# Class 0: centred at (2, 2)
X0 = np.random.randn(n//2, 2) + np.array([2, 2])
# Class 1: centred at (5, 5)
X1 = np.random.randn(n//2, 2) + np.array([5, 5])

X = np.vstack([X0, X1])
y = np.array([0]*(n//2) + [1]*(n//2), dtype=float)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def bce_loss(y_true, y_pred, eps=1e-15):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def train_logistic(X, y, lr=0.1, epochs=300):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    loss_history = []
    acc_history  = []

    for epoch in range(epochs):
        # Forward pass
        z    = X @ w + b
        y_hat = sigmoid(z)

        # Loss
        loss = bce_loss(y, y_hat)
        loss_history.append(loss)

        # Accuracy
        preds = (y_hat >= 0.5).astype(float)
        acc_history.append((preds == y).mean())

        # Gradients (same form as linear regression!)
        error = y_hat - y
        dw = (1 / n_samples) * (X.T @ error)
        db = (1 / n_samples) * error.sum()

        # Update
        w -= lr * dw
        b -= lr * db

    return w, b, loss_history, acc_history

w, b, losses, accs = train_logistic(X, y, lr=0.5, epochs=200)

print(f"Final loss:     {losses[-1]:.4f}")
print(f"Final accuracy: {accs[-1]*100:.1f}%")

# ── Plot training curves ──
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(losses, 'steelblue', linewidth=2)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('BCE Loss')
axes[0].set_title('Loss over training'); axes[0].grid(True, alpha=0.3)

axes[1].plot(accs, 'seagreen', linewidth=2)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].set_title('Accuracy over training')
axes[1].set_ylim(0, 1.05); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Part 5: Decision boundary ────────────────────────────────────────
        md("""\
---
## Part 5: Decision Boundaries

The **decision boundary** is the line (or curve) where the model is exactly 50/50
uncertain — it predicts 0.5 probability.

For logistic regression, this boundary is always a **straight line**:
```
wx + b = 0   →   P(y=1) = σ(0) = 0.5
```

This is why logistic regression is called a **linear classifier** — it can only
draw straight-line boundaries. For non-linear boundaries, we need neural networks.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 100
X0 = np.random.randn(n//2, 2) + np.array([2, 2])
X1 = np.random.randn(n//2, 2) + np.array([5, 5])
X  = np.vstack([X0, X1])
y  = np.array([0]*(n//2) + [1]*(n//2), dtype=float)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# (Re-run train to get w, b)
w = np.zeros(2); b = 0.0
for _ in range(200):
    z = X @ w + b; yh = sigmoid(z); e = yh - y
    w -= 0.5 * (1/len(y)) * (X.T @ e)
    b -= 0.5 * (1/len(y)) * e.sum()

# ── Plot decision boundary ──
h = 0.05
x0_min, x0_max = X[:,0].min()-0.5, X[:,0].max()+0.5
x1_min, x1_max = X[:,1].min()-0.5, X[:,1].max()+0.5
xx, yy = np.meshgrid(np.arange(x0_min, x0_max, h),
                     np.arange(x1_min, x1_max, h))
Z = sigmoid(np.c_[xx.ravel(), yy.ravel()] @ w + b).reshape(xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: decision regions
ax = axes[0]
ax.contourf(xx, yy, Z, alpha=0.25, cmap='RdBu_r', levels=50)
ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2.5)
ax.scatter(X0[:,0], X0[:,1], color='royalblue', s=60, zorder=3, label='Class 0')
ax.scatter(X1[:,0], X1[:,1], color='crimson',   s=60, zorder=3, label='Class 1')
ax.set_title('Decision boundary (black line)\nColour = predicted probability', fontsize=11)
ax.legend(); ax.grid(True, alpha=0.3)

# Right: probability heatmap
ax2 = axes[1]
hm = ax2.contourf(xx, yy, Z, levels=50, cmap='RdBu_r')
plt.colorbar(hm, ax=ax2, label='P(class 1)')
ax2.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2.5)
ax2.scatter(X0[:,0], X0[:,1], color='white', s=50, edgecolors='royalblue', zorder=3)
ax2.scatter(X1[:,0], X1[:,1], color='white', s=50, edgecolors='crimson',   zorder=3)
ax2.set_title('Probability landscape\n(red=confident class 1, blue=confident class 0)', fontsize=11)
ax2.grid(True, alpha=0.3)

for ax in axes:
    ax.set_xlabel('Feature 0'); ax.set_ylabel('Feature 1')
plt.tight_layout(); plt.show()
"""),

        # ── Part 6: Evaluation metrics ────────────────────────────────────────
        md("""\
---
## Part 6: Evaluation Metrics Beyond Accuracy

**Accuracy** (correct predictions / total) sounds like the obvious metric,
but it hides important problems.

**Example:** A cancer screening test. 1% of patients actually have cancer.
A model that predicts "no cancer" for EVERYONE gets 99% accuracy — but it
catches ZERO cancers. Is that a good model?

We need metrics that capture *what kind* of mistakes the model makes.

**Confusion matrix:**
```
                    Predicted
                  Negative  Positive
Actual Negative |    TN    |   FP   |
       Positive |    FN    |   TP   |
```
- **TP** (True Positive): correctly predicted positive
- **TN** (True Negative): correctly predicted negative
- **FP** (False Positive): predicted positive, was actually negative (Type I error)
- **FN** (False Negative): predicted negative, was actually positive (Type II error)

**Key metrics:**
- **Precision** = TP / (TP + FP) → "of everything I labelled positive, how many actually were?"
- **Recall** = TP / (TP + FN) → "of all actual positives, how many did I catch?"
- **F1** = 2 × (Precision × Recall) / (Precision + Recall) → harmonic mean, balanced metric
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# ── Load a real classification dataset ──
data = load_breast_cancer()
X, y = data.data, data.target

# Normalise features
X_mean, X_std = X.mean(axis=0), X.std(axis=0)
X_norm = (X - X_mean) / X_std

X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y, test_size=0.2, random_state=42)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# Train logistic regression
w = np.zeros(X_train.shape[1]); b = 0.0
for _ in range(500):
    yh = sigmoid(X_train @ w + b)
    e  = yh - y_train
    w -= 0.05 * (1/len(y_train)) * (X_train.T @ e)
    b -= 0.05 * (1/len(y_train)) * e.sum()

# Predict on test set
y_pred_prob  = sigmoid(X_test @ w + b)
y_pred_label = (y_pred_prob >= 0.5).astype(int)

# ── Compute all metrics ──
TP = ((y_pred_label == 1) & (y_test == 1)).sum()
TN = ((y_pred_label == 0) & (y_test == 0)).sum()
FP = ((y_pred_label == 1) & (y_test == 0)).sum()
FN = ((y_pred_label == 0) & (y_test == 1)).sum()

accuracy  = (TP + TN) / len(y_test)
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print("=== Breast Cancer Classification ===")
print()
print(f"Accuracy:  {accuracy:.4f}  ({accuracy*100:.1f}%)")
print(f"Precision: {precision:.4f}  (of predicted malignant, {precision*100:.1f}% actually were)")
print(f"Recall:    {recall:.4f}  (caught {recall*100:.1f}% of all actual malignant cases)")
print(f"F1 Score:  {f1:.4f}")
print()
print(f"Confusion matrix:")
print(f"             Predicted")
print(f"           Neg    Pos")
print(f"Actual Neg  {TN:3d}    {FP:3d}")
print(f"Actual Pos  {FN:3d}    {TP:3d}")

# ── Plot confusion matrix ──
cm = np.array([[TN, FP], [FN, TP]])
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im, ax=ax)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{cm[i,j]}\\n{"TN" if (i,j)==(0,0) else "FP" if (i,j)==(0,1) else "FN" if (i,j)==(1,0) else "TP"}',
                ha='center', va='center', fontsize=16, fontweight='bold',
                color='white' if cm[i,j] > cm.max()/2 else 'black')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Predicted\\nNegative', 'Predicted\\nPositive'], fontsize=11)
ax.set_yticklabels(['Actual\\nNegative', 'Actual\\nPositive'], fontsize=11)
ax.set_title('Confusion Matrix', fontsize=13)
plt.tight_layout(); plt.show()
"""),

        # ── Part 7: Softmax ──────────────────────────────────────────────────
        md("""\
---
## Part 7: Softmax — Classification with More Than 2 Classes

Sigmoid outputs one probability for binary classification (class 1 vs class 0).
For **K classes**, we use **softmax**, which outputs K probabilities that sum to 1.

```
softmax(zₖ) = exp(zₖ) / Σⱼ exp(zⱼ)
```

The model computes one raw score (logit) per class, then softmax
normalises them into probabilities. The highest probability wins.
"""),

        code("""\
import numpy as np

def softmax(z):
    # Subtract max for numerical stability (avoids exp overflow)
    e = np.exp(z - z.max())
    return e / e.sum()

# Example: classifying a digit into 10 classes (0-9)
# These are the raw scores (logits) the model outputs before softmax
logits = np.array([0.2, -1.5, 3.8, 0.1, -0.5, 2.1, -0.3, 0.7, 1.2, -0.8])

probs = softmax(logits)

print("Logits (raw scores from the model):")
for i, (l, p) in enumerate(zip(logits, probs)):
    bar = '█' * int(p * 40)
    print(f"  Digit {i}: logit={l:5.1f}  prob={p:.4f}  {bar}")

print()
print(f"Sum of probabilities: {probs.sum():.6f}  (always sums to 1)")
print(f"Predicted class: {probs.argmax()} (digit with highest probability)")
print()
print("Multi-class cross-entropy loss = -log(prob of correct class)")
true_class = 2   # the actual digit was 2
loss = -np.log(probs[true_class])
print(f"If true class is {true_class}: loss = -log({probs[true_class]:.4f}) = {loss:.4f}")
print("(Low loss because the model was very confident about class 2 — correct!)")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Implement sigmoid and plot it

Implement sigmoid from scratch (no scipy/sklearn), plot it,
and verify these properties:
- σ(0) = 0.5
- σ(10) ≈ 1.0
- σ(-10) ≈ 0.0

Hint: `from helpers.hints import hint; hint("04_ex1")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

def my_sigmoid(z):
    # YOUR CODE HERE
    pass

# Test key values:
# print(f"σ(0)   = {my_sigmoid(0)}")
# print(f"σ(10)  = {my_sigmoid(10):.6f}")
# print(f"σ(-10) = {my_sigmoid(-10):.6f}")

# Plot:
# z = np.linspace(-10, 10, 400)
# plt.plot(z, my_sigmoid(z), linewidth=2.5)
# plt.axhline(0.5, linestyle='--', color='grey', label='y=0.5')
# plt.xlabel('z'); plt.ylabel('σ(z)')
# plt.title('Sigmoid function'); plt.grid(True); plt.legend()
# plt.show()
"""),

        md("""\
### Exercise 2: Implement binary cross-entropy

Implement BCE loss from scratch.
Show why it penalises confident wrong predictions much more than MSE.

Hint: `hint("04_ex2")`
"""),

        code("""\
import numpy as np

def my_bce(y_true, y_pred, eps=1e-15):
    '''
    y_true: array of 0s and 1s
    y_pred: array of probabilities in (0, 1)
    Returns: scalar loss value
    '''
    # Clip y_pred to avoid log(0)
    y_pred = np.clip(y_pred, eps, 1 - eps)
    # YOUR CODE HERE
    pass

# Test cases:
y_true = np.array([1.0, 1.0, 0.0, 0.0])
scenarios = {
    'Perfect':           np.array([0.99, 0.99, 0.01, 0.01]),
    'OK':                np.array([0.7,  0.6,  0.3,  0.4 ]),
    'Terrible':          np.array([0.01, 0.01, 0.99, 0.99]),
}

# for name, y_pred in scenarios.items():
#     loss = my_bce(y_true, y_pred)
#     print(f"{name:12s}: loss = {loss:.4f}")
"""),

        md("""\
### Exercise 3: Train logistic regression on a real dataset

Use the Iris dataset. Since logistic regression is binary, use only
classes 0 and 1 (setosa vs versicolor).

Train using gradient descent, then compute accuracy, precision and recall.

Hint: `hint("04_ex3")`
"""),

        code("""\
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
# Keep only classes 0 and 1:
mask = iris.target < 2
X = iris.data[mask]
y = iris.target[mask].astype(float)

# Normalise
X = (X - X.mean(axis=0)) / X.std(axis=0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# YOUR CODE HERE:
# 1. Initialise w (shape = n_features) and b = 0
# 2. Train for 500 epochs, lr=0.1
# 3. Predict on test set
# 4. Compute and print: accuracy, precision, recall

print("Complete the training loop above!")
"""),

        md("""\
### Exercise 4: The precision-recall tradeoff

Change the classification threshold from the default 0.5 to other values.
How do precision and recall change as you move the threshold?

Create a plot of precision and recall vs threshold (from 0.1 to 0.9).

Hint: `hint("04_ex4")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

# Assume you have trained a logistic regression model and have:
# y_test: true labels
# y_pred_prob: predicted probabilities

# (If you don't have these from ex3, create some fake data:)
np.random.seed(42)
n = 100
y_test = np.random.randint(0, 2, n)
y_pred_prob = np.clip(y_test + np.random.randn(n)*0.4, 0.01, 0.99)

thresholds = np.linspace(0.1, 0.9, 50)
precisions, recalls = [], []

for threshold in thresholds:
    y_pred = (y_pred_prob >= threshold).astype(int)
    TP = ((y_pred == 1) & (y_test == 1)).sum()
    FP = ((y_pred == 1) & (y_test == 0)).sum()
    FN = ((y_pred == 0) & (y_test == 1)).sum()

    prec = TP / (TP + FP + 1e-9)
    rec  = TP / (TP + FN + 1e-9)
    precisions.append(prec)
    recalls.append(rec)

# YOUR CODE HERE:
# 1. Plot precision and recall vs threshold on the same graph
# 2. Where do they cross? What threshold gives the best F1?
# 3. Why does increasing the threshold usually increase precision but decrease recall?
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 04 Complete!

You now have a complete classification toolkit.

| Concept | Summary |
|---|---|
| **Sigmoid** | Squashes any number to (0,1); output = probability |
| **Logistic regression** | Linear model + sigmoid = probability classifier |
| **BCE loss** | Penalises confident wrongs very harshly; the right loss for probabilities |
| **Decision boundary** | Where P(class 1) = 0.5; a straight line for logistic regression |
| **Softmax** | Generalises sigmoid to K classes; outputs K probabilities summing to 1 |
| **Precision** | Of my positive predictions, what fraction were correct? |
| **Recall** | Of all actual positives, what fraction did I catch? |
| **F1 score** | Harmonic mean of precision and recall; good single-number summary |

**Next:** Open `05_the_ml_workflow.ipynb` — the techniques that determine whether
real-world ML projects succeed or fail.
"""),
    ])
