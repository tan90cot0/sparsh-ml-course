from .utils import md, code, make_notebook


def notebook_03():
    return make_notebook([

        md("""\
# Notebook 03: Gradient Descent

This is the most important notebook in the course.

Every model you will ever train — linear regression, logistic regression,
neural networks, transformers — is trained using gradient descent or a
variation of it. Understanding this algorithm deeply is non-negotiable.

**The big idea:**
Instead of solving for the exact minimum (the Normal Equation),
we start at a random point and take small steps downhill.
Eventually we reach the bottom.

**What you will learn:**
1. Why the Normal Equation isn't enough
2. Derivatives from first principles — what they actually mean
3. Gradients — derivatives in multiple dimensions
4. The gradient descent update rule
5. Implementing gradient descent for linear regression
6. Learning rate: too big, too small, just right
7. Stochastic and mini-batch gradient descent

**Estimated time:** 90 minutes
"""),

        # ── Part 1: Why we need something else ──────────────────────────────
        md("""\
---
## Part 1: Why the Normal Equation Isn't Enough

The Normal Equation gives the EXACT answer in one step.
So why would we ever want anything else?

Two reasons:

**Reason 1: Scale**
The Normal Equation requires computing `(XᵀX)⁻¹` — a matrix inverse.
This costs O(p³) where p is the number of features.
- 100 features: fast
- 10,000 features: slow
- 1,000,000 features (common in image/text models): completely impossible

**Reason 2: Non-convexity**
The Normal Equation only works when the loss surface is a smooth bowl.
For neural networks, the loss surface has thousands of hills, valleys,
and saddle points. There is no closed-form formula for the minimum.

Gradient descent works for BOTH cases:
- Large-scale linear models
- Neural networks with millions of parameters
- Any differentiable loss function

This is why gradient descent is the engine of all of modern ML.
"""),

        # ── Part 2: Derivatives ───────────────────────────────────────────────
        md("""\
---
## Part 2: Derivatives — What They Actually Mean

Before we can do gradient descent, we need to understand derivatives.

**A derivative tells you the slope of a function at a specific point.**

More precisely: if you nudge the input by a tiny amount ε,
how much does the output change?

```
f'(x) = lim(ε→0)  [f(x + ε) - f(x)] / ε
```

This is the formal definition. In practice, you just need the intuition:
**a derivative is a slope — how steep is the function at this point?**

- Positive derivative → function is going UP at this point
- Negative derivative → function is going DOWN at this point
- Zero derivative → function is flat (possibly a minimum or maximum)

For ML, we care about the derivative of the LOSS with respect to a PARAMETER.
This tells us: "if I increase this parameter a tiny bit, does the loss go up or down?"
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

# ── Visualise what a derivative means ──
x = np.linspace(-3, 3, 300)
f = x**2 + 2*x - 1    # a parabola
f_prime = 2*x + 2      # its derivative (found analytically)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: the function and tangent lines at several points
ax = axes[0]
ax.plot(x, f, 'royalblue', linewidth=2.5, label='f(x) = x² + 2x − 1')

# Draw tangent lines at x = -2, 0, 1.5
tangent_points = [-2.0, 0.0, 1.5]
colors = ['crimson', 'seagreen', 'orange']
for xp, col in zip(tangent_points, colors):
    fp_val = 2*xp + 2       # derivative at xp
    yp = xp**2 + 2*xp - 1  # function value at xp

    # Tangent line: y = fp_val * (x - xp) + yp
    x_tan = np.linspace(xp - 0.8, xp + 0.8, 50)
    y_tan = fp_val * (x_tan - xp) + yp

    ax.plot(x_tan, y_tan, color=col, linewidth=2, linestyle='--',
            label=f"x={xp}: slope={fp_val:.1f}")
    ax.scatter([xp], [yp], color=col, s=100, zorder=5)

ax.set_ylim(-5, 10)
ax.set_title("The derivative is the slope of the tangent line", fontsize=12)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.axhline(0, color='grey', linewidth=0.5)
ax.axvline(0, color='grey', linewidth=0.5)

# Right: the derivative itself
ax2 = axes[1]
ax2.plot(x, f_prime, 'crimson', linewidth=2.5, label="f'(x) = 2x + 2")
ax2.axhline(0, color='black', linewidth=1.5, linestyle='--', label='f\'=0  (the minimum!)')
ax2.scatter([-1], [0], color='royalblue', s=150, zorder=5,
            label="minimum at x = -1  (f'=0)")

ax2.set_title("The derivative function\n(zero crossing = minimum of original function)", fontsize=12)
ax2.set_xlabel("x")
ax2.set_ylabel("f'(x)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print()
print("KEY INSIGHT: The minimum of f(x) is where f'(x) = 0.")
print("Gradient descent finds this zero by following the slope downhill.")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── Numerical derivative (computing the slope manually) ──
# We can approximate the derivative numerically:
# f'(x) ≈ [f(x + ε) - f(x)] / ε  for tiny ε

def f(x):
    return x**2 + 2*x - 1

def numerical_derivative(f, x, eps=1e-5):
    return (f(x + eps) - f(x)) / eps

def analytical_derivative(x):
    return 2*x + 2   # exact answer

# Compare at several points:
test_points = [-2.0, -1.0, 0.0, 1.0, 2.0]

print("Comparing numerical vs analytical derivative:")
print()
print(f"{'x':>6}  {'numerical':>12}  {'analytical':>12}  {'match':>8}")
print("-" * 48)
for xp in test_points:
    num  = numerical_derivative(f, xp)
    ana  = analytical_derivative(xp)
    match = abs(num - ana) < 0.001
    print(f"{xp:>6.1f}  {num:>12.6f}  {ana:>12.6f}  {'✓' if match else '✗':>8}")

print()
print("The numerical approximation is very close to the exact answer.")
print("In practice, ML frameworks like PyTorch compute derivatives analytically")
print("using 'automatic differentiation' — fast and exact.")
"""),

        # ── Part 3: Gradient ─────────────────────────────────────────────────
        md("""\
---
## Part 3: Gradients — Derivatives in Multiple Dimensions

Our model has multiple parameters: `w` (weight) and `b` (bias).
When we have multiple parameters, we need a **gradient** — not just one derivative,
but the derivative with respect to **each parameter separately**.

The gradient is written as ∇L (nabla L) and is a vector:

```
∇L = [∂L/∂w,  ∂L/∂b]
```

Where:
- `∂L/∂w` = "how much does the loss change when I increase w slightly?"
- `∂L/∂b` = "how much does the loss change when I increase b slightly?"

**The gradient always points in the direction of steepest ASCENT (uphill).**
So to go downhill (reduce the loss), we move in the **negative gradient direction**.

For linear regression with MSE loss, the gradients are:

```
∂L/∂w = (2/n) × Σ xᵢ(ŷᵢ - yᵢ)   =   (2/n) × Xᵀ(ŷ - y)
∂L/∂b = (2/n) × Σ (ŷᵢ - yᵢ)      =   (2/n) × mean(ŷ - y)
```

Don't worry about the derivation for now — the intuition is what matters.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── Visualise the gradient as a direction ──
# The gradient at a point on the loss surface tells us which way is uphill.
# We want to go the OPPOSITE direction.

np.random.seed(42)
n = 30
x = np.random.uniform(0, 5, n)
y_true = 2.0 * x + 1.0 + np.random.randn(n) * 0.5

def mse(w, b):
    y_pred = w * x + b
    return np.mean((y_true - y_pred)**2)

# Build a grid of (w, b) values for contour plot
w_grid = np.linspace(-1, 5, 60)
b_grid = np.linspace(-3, 5, 60)
W, B = np.meshgrid(w_grid, b_grid)
Z = np.vectorize(mse)(W, B)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: loss contours
ax = axes[0]
contour = ax.contourf(W, B, Z, levels=30, cmap='RdYlGn_r')
plt.colorbar(contour, ax=ax, label='MSE loss')

# Mark the true minimum
ax.scatter([2.0], [1.0], color='white', s=200, marker='*', zorder=10, label='minimum (w=2, b=1)')

# Draw gradient arrows at several points
def gradient(w, b):
    y_pred = w * x + b
    error = y_pred - y_true
    dw = 2 * np.mean(x * error)
    db = 2 * np.mean(error)
    return dw, db

points = [(4.0, -2.0), (0.5, 4.0), (4.0, 3.5), (0.5, -2.0)]
for wp, bp in points:
    gw, gb = gradient(wp, bp)
    scale = 0.3
    ax.annotate('', xy=(wp - scale*gw, bp - scale*gb),
                xytext=(wp, bp),
                arrowprops=dict(arrowstyle='->', color='white', lw=2.5))
    ax.scatter([wp], [bp], color='yellow', s=80, zorder=8)

ax.set_xlabel('w (slope)', fontsize=11)
ax.set_ylabel('b (intercept)', fontsize=11)
ax.set_title("Loss contours with gradient arrows\n(arrows point toward the minimum = downhill direction)", fontsize=11)
ax.legend(fontsize=9)

# Right: gradient descent path
ax2 = axes[1]
contour2 = ax2.contourf(W, B, Z, levels=30, cmap='RdYlGn_r')

# Run gradient descent and track the path
w_cur, b_cur = 4.0, -2.0
lr = 0.05
path_w, path_b = [w_cur], [b_cur]
for _ in range(50):
    gw, gb = gradient(w_cur, b_cur)
    w_cur -= lr * gw
    b_cur -= lr * gb
    path_w.append(w_cur)
    path_b.append(b_cur)

ax2.plot(path_w, path_b, 'white', linewidth=2, zorder=9)
ax2.scatter(path_w[0], path_b[0], color='yellow', s=150, zorder=10,
            label='start', marker='s')
ax2.scatter(path_w[-1], path_b[-1], color='white', s=200, zorder=10,
            label='end', marker='*')
ax2.scatter([2.0], [1.0], color='white', s=200, marker='*', alpha=0.4)

ax2.set_xlabel('w (slope)', fontsize=11)
ax2.set_ylabel('b (intercept)', fontsize=11)
ax2.set_title("Gradient descent path\n(50 steps from a bad starting point to the minimum)", fontsize=11)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.show()
"""),

        # ── Part 4: The update rule ──────────────────────────────────────────
        md("""\
---
## Part 4: The Update Rule

Now we have everything we need. Here is the gradient descent update rule:

```
θ  ←  θ  −  α × ∇L(θ)
```

Where:
- `θ` = current parameter values (w, b, or all weights in a neural network)
- `α` (alpha) = the **learning rate** — how big a step we take
- `∇L(θ)` = the gradient — which direction is uphill
- `−` = we go in the **opposite** direction (downhill)

Unpacked for w and b:

```
w  ←  w  −  α × ∂L/∂w
b  ←  b  −  α × ∂L/∂b
```

**The learning rate α is the most important hyperparameter in training.**
- Too large → we overshoot the minimum, the loss oscillates or explodes
- Too small → we creep toward the minimum very slowly (wastes compute)
- Just right → smooth, steady descent to a good solution

We will see all three scenarios in the code below.
"""),

        code("""\
import numpy as np

np.random.seed(42)
n = 50
x_data = np.random.uniform(0, 5, n)
y_true = 2.0 * x_data + 1.0 + np.random.randn(n) * 0.5

def compute_loss_and_gradients(w, b, x, y):
    '''Return MSE loss and gradients (dw, db).'''
    y_pred = w * x + b
    error = y_pred - y         # shape (n,)
    loss = np.mean(error**2)
    dw = 2 * np.mean(x * error)     # ∂L/∂w
    db = 2 * np.mean(error)         # ∂L/∂b
    return loss, dw, db

def gradient_descent(x, y, lr=0.01, epochs=200, w_init=0.0, b_init=0.0):
    '''
    Run gradient descent for `epochs` steps.
    Returns the final (w, b) and the loss history.
    '''
    w, b = w_init, b_init
    loss_history = []

    for epoch in range(epochs):
        loss, dw, db = compute_loss_and_gradients(w, b, x, y)
        loss_history.append(loss)

        # Update rule:  θ ← θ - α × ∂L/∂θ
        w = w - lr * dw
        b = b - lr * db

    return w, b, loss_history

# ── Run it ──
w_final, b_final, losses = gradient_descent(x_data, y_true, lr=0.01, epochs=200)

print("=== Gradient Descent Result ===")
print()
print(f"Learned w: {w_final:.6f}  (true: 2.0)")
print(f"Learned b: {b_final:.6f}  (true: 1.0)")
print()
print(f"Initial loss: {losses[0]:.4f}")
print(f"Final loss:   {losses[-1]:.4f}")
print()
print(f"Reduction: {(1 - losses[-1]/losses[0])*100:.1f}% lower than where we started")
"""),

        # ── Part 5: Learning rate ────────────────────────────────────────────
        md("""\
---
## Part 5: Learning Rate — The Most Important Hyperparameter

The learning rate `α` controls how big each step is.
Getting it right is crucial. Let's see all three scenarios side by side.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 50
x_data = np.random.uniform(0, 5, n)
y_true = 2.0 * x_data + 1.0 + np.random.randn(n) * 0.5

def run_gd(lr, epochs=150):
    w, b = 0.0, 0.0
    losses = []
    for _ in range(epochs):
        y_pred = w * x_data + b
        error  = y_pred - y_true
        loss   = np.mean(error**2)
        losses.append(loss)
        dw = 2 * np.mean(x_data * error)
        db = 2 * np.mean(error)
        w -= lr * dw
        b -= lr * db
    return losses

configs = [
    (0.0005, 'crimson',    'α = 0.0005  (too small — painfully slow)'),
    (0.01,   'seagreen',   'α = 0.010   (just right — smooth convergence)'),
    (0.08,   'orange',     'α = 0.080   (too big — overshoots and oscillates)'),
    (0.15,   'purple',     'α = 0.150   (way too big — diverges!)'),
]

plt.figure(figsize=(12, 6))

for lr, color, label in configs:
    losses = run_gd(lr)
    # Cap for visualisation
    losses_capped = [min(l, 50) for l in losses]
    plt.plot(losses_capped, color=color, linewidth=2, label=label)

plt.ylim(0, 35)
plt.xlabel('Training epoch', fontsize=12)
plt.ylabel('MSE Loss', fontsize=12)
plt.title('Effect of learning rate on training\n(same model, same data, only α changes)', fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print()
print("Rules of thumb for choosing a learning rate:")
print("  - Start with α = 0.01 and see how training goes")
print("  - If loss oscillates or increases → reduce α by 10×")
print("  - If loss decreases very slowly → increase α by 10×")
print("  - Loss should decrease smoothly and then plateau")
"""),

        # ── Part 6: Full implementation ───────────────────────────────────────
        md("""\
---
## Part 6: Full Implementation — Training Linear Regression with Gradient Descent

Now let's put it all together into a clean, complete implementation
that handles multiple features — the way you'd actually write it.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ── Dataset: multiple features ──
n = 100
size     = np.random.uniform(500,  3000, n)
bedrooms = np.random.randint(1, 5, n).astype(float)
age      = np.random.uniform(0, 40, n)

# True: price = 100*size + 12000*bedrooms - 800*age + 40000 + noise
price = 100*size + 12000*bedrooms - 800*age + 40000 + np.random.randn(n)*20000

# Normalise features (critical for gradient descent to work well!)
def normalise(X):
    mean = X.mean(axis=0)
    std  = X.std(axis=0)
    return (X - mean) / std, mean, std

X_raw = np.column_stack([size, bedrooms, age])   # shape (100, 3)
X_norm, X_mean, X_std = normalise(X_raw)

# ── Gradient descent ──
def train(X, y, lr=0.05, epochs=500):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)  # start weights at zero
    b = 0.0
    loss_history = []

    for epoch in range(epochs):
        # Forward pass: make predictions
        y_pred = X @ w + b

        # Compute loss
        residuals = y_pred - y
        loss = np.mean(residuals**2)
        loss_history.append(loss)

        # Compute gradients
        dw = (2 / n_samples) * (X.T @ residuals)   # shape (n_features,)
        db = (2 / n_samples) * residuals.sum()

        # Update parameters
        w = w - lr * dw
        b = b - lr * db

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1:4d}:  loss = {loss:.4e}")

    return w, b, loss_history

print("Training linear regression with gradient descent:")
print()
w_final, b_final, losses = train(X_norm, price, lr=0.1, epochs=500)

print()
print("=== Results ===")
print(f"Final RMSE: ${np.sqrt(losses[-1]):,.0f}")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# (Re-run setup from previous cell first!)
np.random.seed(42)
n = 100
size     = np.random.uniform(500,  3000, n)
bedrooms = np.random.randint(1, 5, n).astype(float)
age      = np.random.uniform(0, 40, n)
price    = 100*size + 12000*bedrooms - 800*age + 40000 + np.random.randn(n)*20000

X_raw  = np.column_stack([size, bedrooms, age])
X_mean = X_raw.mean(axis=0)
X_std  = X_raw.std(axis=0)
X_norm = (X_raw - X_mean) / X_std

w_final = np.zeros(3)
b_final = 0.0
losses  = []
for epoch in range(500):
    y_pred = X_norm @ w_final + b_final
    residuals = y_pred - price
    losses.append(np.mean(residuals**2))
    dw = (2/n) * (X_norm.T @ residuals)
    db = (2/n) * residuals.sum()
    w_final -= 0.1 * dw
    b_final -= 0.1 * db

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss curve
axes[0].plot(losses, 'steelblue', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('MSE Loss', fontsize=12)
axes[0].set_title('Training loss over time\n(should decrease smoothly)', fontsize=12)
axes[0].set_yscale('log')
axes[0].grid(True, alpha=0.3)

# Predicted vs actual
y_pred_final = X_norm @ w_final + b_final
axes[1].scatter(price, y_pred_final, color='steelblue', alpha=0.6, s=50)
axes[1].plot([price.min(), price.max()],
             [price.min(), price.max()], 'r--', linewidth=2, label='perfect prediction')
axes[1].set_xlabel('Actual price ($)', fontsize=12)
axes[1].set_ylabel('Predicted price ($)', fontsize=12)
axes[1].set_title('Actual vs predicted\n(dots close to diagonal line = good)', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

rmse = np.sqrt(losses[-1])
print(f"Final RMSE: ${rmse:,.0f}")
print(f"R²: {1 - np.sum((price - y_pred_final)**2)/np.sum((price - price.mean())**2):.4f}")
"""),

        # ── Part 7: Mini-batch SGD ───────────────────────────────────────────
        md("""\
---
## Part 7: Stochastic and Mini-Batch Gradient Descent

**Full batch gradient descent** (what we've been doing):
- Compute gradients using ALL n samples
- Very stable, but slow for large datasets (one update per full pass)

**Stochastic gradient descent (SGD)**:
- Compute gradients using just ONE random sample
- Very fast per update, but noisy — the gradient estimate is rough

**Mini-batch gradient descent** (the standard in practice):
- Compute gradients using a small batch (e.g., 32 or 64 samples)
- Best of both worlds: fast AND stable enough
- This is what all real deep learning training uses

The math is identical — just use a subset of your data to compute each gradient.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 200
x_data = np.random.uniform(0, 5, n)
y_true = 2.0 * x_data + 1.0 + np.random.randn(n) * 0.5

X = x_data.reshape(-1, 1)  # shape (200, 1)

def run_gradient_descent(X, y, lr, epochs, batch_size=None):
    '''
    batch_size=None → full batch
    batch_size=1    → stochastic
    batch_size=k    → mini-batch
    '''
    n_samples = len(y)
    w = np.array([0.0])
    b = 0.0
    losses = []

    for epoch in range(epochs):
        # Shuffle data each epoch
        idx = np.random.permutation(n_samples)
        X_shuffled = X[idx]
        y_shuffled = y[idx]

        # Decide batch size
        bs = n_samples if batch_size is None else batch_size

        for start in range(0, n_samples, bs):
            X_batch = X_shuffled[start:start+bs]
            y_batch = y_shuffled[start:start+bs]

            y_pred = X_batch @ w + b
            error  = y_pred - y_batch

            dw = (2 / len(y_batch)) * (X_batch.T @ error)
            db = (2 / len(y_batch)) * error.sum()
            w -= lr * dw
            b -= lr * db

        # Record full-dataset loss
        full_pred = X @ w + b
        losses.append(np.mean((full_pred - y)**2))

    return w[0], b, losses

epochs = 50
configs = [
    ('Full batch (n=200)',  None, 0.02,  'royalblue'),
    ('Mini-batch (bs=32)',    32, 0.05,  'seagreen'),
    ('Stochastic (bs=1)',      1, 0.005, 'crimson'),
]

plt.figure(figsize=(10, 5))
for label, bs, lr, color in configs:
    _, _, losses = run_gradient_descent(X, y_true, lr=lr, epochs=epochs, batch_size=bs)
    plt.plot(losses, color=color, linewidth=2, label=label)

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('MSE Loss', fontsize=12)
plt.title('Comparing batch strategies\n(all converge, but with different noise levels)', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print()
print("In practice: use mini-batch with batch_size=32 or 64.")
print("It converges faster than full batch and is more stable than stochastic.")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Derive the gradient of MSE yourself

The MSE loss is:  `L = (1/n) × Σ (ŷᵢ - yᵢ)²`

where `ŷᵢ = w × xᵢ + b`

Derive `∂L/∂w` step by step using the chain rule:
1. `∂L/∂ŷᵢ = ?`
2. `∂ŷᵢ/∂w  = ?`
3. `∂L/∂w   = ∂L/∂ŷᵢ × ∂ŷᵢ/∂w` (chain rule)

Write the derivation as comments in the code cell, then implement the gradient function.

Hint: `from helpers.hints import hint; hint("03_ex1")`
"""),

        code("""\
import numpy as np

# Write your derivation as comments here:
# Step 1: ∂L/∂ŷᵢ = ...
# Step 2: ∂ŷᵢ/∂w = ...
# Step 3: ∂L/∂w  = ...

def compute_gradients(X, y_true, w, b):
    '''
    X:      shape (n,) — single feature
    y_true: shape (n,)
    w, b:   scalars

    Returns: (dw, db) — gradients of MSE w.r.t. w and b
    '''
    # YOUR CODE HERE
    pass

# Test:
np.random.seed(42)
x = np.random.uniform(0, 5, 20)
y = 2.0 * x + 1.0 + np.random.randn(20) * 0.3

# With w=0, b=0, loss is high and gradient should be large:
# dw, db = compute_gradients(x, y, w=0.0, b=0.0)
# print(f"dw = {dw:.4f}  (should be a large negative number)")
# print(f"db = {db:.4f}  (should also be negative)")

# With w=2, b=1, loss is low and gradient should be near zero:
# dw, db = compute_gradients(x, y, w=2.0, b=1.0)
# print(f"dw = {dw:.4f}  (should be near 0 — we're at the minimum)")
# print(f"db = {db:.4f}  (should be near 0)")
"""),

        md("""\
### Exercise 2: Implement gradient descent from scratch

Using the `compute_gradients` function from Exercise 1,
implement a full gradient descent training loop.

Hint: `hint("03_ex2")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)
x_data = np.random.uniform(0, 5, 50)
y_data = 2.0 * x_data + 1.0 + np.random.randn(50) * 0.5

def my_gradient_descent(x, y, lr=0.01, epochs=300):
    '''
    Train a linear model using gradient descent.

    Returns: (w, b, loss_history)
    '''
    # Step 1: initialise parameters
    w = 0.0
    b = 0.0
    loss_history = []

    for epoch in range(epochs):
        # Step 2: compute predictions
        # y_pred = ...

        # Step 3: compute loss
        # loss = ...
        # loss_history.append(loss)

        # Step 4: compute gradients
        # dw = ...
        # db = ...

        # Step 5: update parameters
        # w = w - lr * dw
        # b = b - lr * db
        pass

    return w, b, loss_history

# Run your gradient descent:
# w_final, b_final, losses = my_gradient_descent(x_data, y_data, lr=0.01, epochs=300)

# Plot the loss curve:
# plt.plot(losses)
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.title('Your gradient descent training')
# plt.grid(True)
# plt.show()

# print(f"Learned w: {w_final:.4f}  (true: 2.0)")
# print(f"Learned b: {b_final:.4f}  (true: 1.0)")
"""),

        md("""\
### Exercise 3: Compare learning rates

Using your `my_gradient_descent` function, run it with 4 different learning rates:
`[0.0001, 0.01, 0.1, 1.0]`

Plot all 4 loss curves on the same graph. Label each curve.
Identify which diverges, which is painfully slow, and which is good.

Hint: `hint("03_ex3")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42)
x_data = np.random.uniform(0, 5, 50)
y_data = 2.0 * x_data + 1.0 + np.random.randn(50) * 0.5

learning_rates = [0.0001, 0.01, 0.1, 1.0]
colors = ['crimson', 'royalblue', 'seagreen', 'orange']

# plt.figure(figsize=(10, 5))
# for lr, color in zip(learning_rates, colors):
#     w, b, losses = my_gradient_descent(x_data, y_data, lr=lr, epochs=300)
#     plt.plot(losses, color=color, linewidth=2, label=f'α = {lr}')
#
# plt.xlabel('Epoch')
# plt.ylabel('Loss (capped at 50 for readability)')
# plt.ylim(0, 50)
# plt.legend()
# plt.grid(True)
# plt.show()

# Write your observations here:
# α = 0.0001: ...
# α = 0.01:   ...
# α = 0.1:    ...
# α = 1.0:    ...
"""),

        md("""\
### Exercise 4: Mini-batch gradient descent

Extend your `my_gradient_descent` function to support mini-batch training.
Add a `batch_size` parameter. When `batch_size=None`, use full-batch.

Compare full-batch vs mini-batch (size=16) on 200 samples — do they converge
to the same answer?

Hint: `hint("03_ex4")`
"""),

        code("""\
import numpy as np

np.random.seed(42)
n = 200
x_data = np.random.uniform(0, 5, n)
y_data = 2.0 * x_data + 1.0 + np.random.randn(n) * 0.5

def mini_batch_gd(x, y, lr=0.01, epochs=100, batch_size=None):
    '''
    Gradient descent with optional mini-batching.
    batch_size=None → use all data (full batch)
    batch_size=k    → use random batches of size k
    '''
    w = 0.0
    b = 0.0
    loss_history = []
    n_samples = len(y)
    bs = n_samples if batch_size is None else batch_size

    for epoch in range(epochs):
        # Shuffle data
        idx = np.random.permutation(n_samples)
        x_shuf = x[idx]
        y_shuf = y[idx]

        # Process each batch
        for start in range(0, n_samples, bs):
            x_batch = x_shuf[start:start+bs]
            y_batch = y_shuf[start:start+bs]

            # YOUR CODE HERE:
            # 1. Compute predictions for this batch
            # 2. Compute gradients for this batch
            # 3. Update w and b
            pass

        # Record full-dataset loss
        loss = np.mean((w * x + b - y)**2)
        loss_history.append(loss)

    return w, b, loss_history

# Compare:
# w_full, b_full, losses_full = mini_batch_gd(x_data, y_data, lr=0.01, batch_size=None)
# w_mini, b_mini, losses_mini = mini_batch_gd(x_data, y_data, lr=0.05, batch_size=16)
# print(f"Full batch final w={w_full:.4f}, b={b_full:.4f}")
# print(f"Mini-batch final w={w_mini:.4f}, b={b_mini:.4f}")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 03 Complete!

You now understand the algorithm that powers all of modern machine learning.

| Concept | Summary |
|---|---|
| **Derivative** | Slope of a function at a point; tells us which way is uphill |
| **Gradient** | Vector of derivatives for all parameters; points steepest uphill |
| **Update rule** | `θ ← θ − α∇L` — go downhill by one step of size α |
| **Learning rate α** | Too small = slow; too big = diverges; just right = smooth convergence |
| **Full batch** | Use all data per update; stable but slow for large datasets |
| **Mini-batch** | Use small random subsets; fast and stable; the standard in practice |

**The critical point you should carry forward:**
Gradient descent does NOT need to know the shape of the loss landscape in advance.
It just computes "which direction is downhill here?" and takes one step.
That's it. This one idea scales from a 2-parameter linear model to a 175-billion-parameter language model.

**Next:** Open `04_classification.ipynb` to learn what to do when the output is a category.
"""),

    ])
