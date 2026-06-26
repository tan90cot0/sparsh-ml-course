from .utils import md, code, make_notebook


def notebook_07():
    return make_notebook([

        md("""\
# Notebook 07: Neural Networks from Scratch

This is the most important notebook in the course after Notebook 03.

Everything in modern AI — image recognition, language models, voice assistants —
is built on **neural networks**. In this notebook, we build one from nothing:
no PyTorch, no TensorFlow, just NumPy.

Building it from scratch forces you to understand every single operation.
After this notebook, PyTorch will feel like a convenience, not magic.

**What you will learn:**
1. The artificial neuron — one weighted sum + one nonlinearity
2. Layers — stacking neurons into a matrix multiplication
3. Activation functions — why they matter
4. Forward pass — flowing data through the network
5. Loss and backpropagation — computing gradients layer by layer
6. Writing a complete MLP class
7. Training on XOR (the classic test)
8. Training on the sklearn digits dataset

**Estimated time:** 2–3 hours (take your time — this is the hardest notebook)
"""),

        # ── Part 1: The artificial neuron ─────────────────────────────────────
        md("""\
---
## Part 1: The Artificial Neuron

A biological neuron receives many input signals, combines them,
and fires if the combination exceeds a threshold.

An **artificial neuron** does the same with numbers:

```
output = activation( w₁x₁ + w₂x₂ + ... + wₙxₙ + b )
       = activation( wᵀx + b )
```

Where:
- `x₁, x₂, ..., xₙ` are the inputs (features or outputs from previous layer)
- `w₁, w₂, ..., wₙ` are the **weights** — how much each input matters
- `b` is the **bias** — shifts the activation point
- `activation(·)` is a nonlinear function (more on this soon)

This is EXACTLY what logistic regression does — one neuron!
A neural network is just many neurons stacked in layers.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

# ── Visualise a single neuron ──
fig, ax = plt.subplots(figsize=(10, 5))
ax.axis('off')

# Inputs
inputs = [('x₁', 0.5), ('x₂', -0.3), ('x₃', 0.8)]
weights = [0.7, -1.2, 0.5]
bias = 0.2

# Draw inputs
for i, (name, val) in enumerate(inputs):
    y_pos = 0.2 + i * 0.3
    ax.text(0.05, y_pos, f'{name} = {val}', fontsize=13,
            va='center', ha='left', fontweight='bold')
    ax.annotate('', xy=(0.38, 0.4), xytext=(0.17, y_pos),
                arrowprops=dict(arrowstyle='->', color='steelblue', lw=2))
    ax.text(0.23, (y_pos + 0.4)/2 + 0.02, f'w={weights[i]}',
            fontsize=10, color='steelblue', ha='center')

# Neuron body
circle = plt.Circle((0.5, 0.4), 0.1, color='lightcoral', zorder=5)
ax.add_patch(circle)

# Compute the weighted sum
weighted_sum = sum(w*x for (_, x), w in zip(inputs, weights)) + bias
activated    = max(0, weighted_sum)  # ReLU

ax.text(0.5, 0.4, 'Σ\n+b', ha='center', va='center', fontsize=12, fontweight='bold')
ax.annotate('', xy=(0.72, 0.4), xytext=(0.61, 0.4),
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# Activation box
rect = plt.Rectangle((0.72, 0.33), 0.12, 0.14,
                      linewidth=2, edgecolor='seagreen', facecolor='lightgreen')
ax.add_patch(rect)
ax.text(0.78, 0.4, 'ReLU', ha='center', va='center', fontsize=11, fontweight='bold')
ax.annotate('', xy=(0.95, 0.4), xytext=(0.84, 0.4),
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

ax.text(0.96, 0.4, f'output\n= {activated:.3f}', ha='left', va='center', fontsize=11)
ax.set_xlim(0, 1.1); ax.set_ylim(0, 0.85)
ax.set_title(f'One neuron: weighted sum = {weighted_sum:.3f},  ReLU output = {activated:.3f}',
             fontsize=12)
plt.tight_layout()
plt.show()

print(f"Weighted sum: w₁x₁ + w₂x₂ + w₃x₃ + b")
print(f"           = {weights[0]}×{inputs[0][1]} + {weights[1]}×{inputs[1][1]} + {weights[2]}×{inputs[2][1]} + {bias}")
print(f"           = {weighted_sum:.4f}")
print(f"ReLU({weighted_sum:.4f}) = {activated:.4f}")
"""),

        # ── Part 2: Activation functions ─────────────────────────────────────
        md("""\
---
## Part 2: Activation Functions — Why We Need Nonlinearity

Without an activation function, a neural network is just a big linear model.
No matter how many layers you stack, the result is still `y = Wx + b`.

**Proof:**
```
Layer 2: W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂) = W_eff × x + b_eff
```
Two linear layers collapse into one. Stacking doesn't add expressiveness!

**Activation functions add nonlinearity**, allowing the network to represent
curves, corners, and complex shapes. The most common ones:

- **ReLU (Rectified Linear Unit):** `max(0, z)` — simple, fast, works great
- **Sigmoid:** `1/(1+e⁻ᶻ)` — outputs (0,1), good for the final layer in binary classification
- **Tanh:** `(eᶻ-e⁻ᶻ)/(eᶻ+e⁻ᶻ)` — outputs (-1,1), often better than sigmoid in hidden layers
- **Softmax:** converts K logits to K probabilities summing to 1 (final layer, multi-class)
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

def relu(z):    return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def tanh(z):    return np.tanh(z)

# Derivatives (needed for backprop)
def relu_grad(z):    return (z > 0).astype(float)
def sigmoid_grad(z): s = sigmoid(z); return s * (1 - s)
def tanh_grad(z):    return 1 - np.tanh(z)**2

z = np.linspace(-4, 4, 400)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

acts = [('ReLU', relu, relu_grad, 'steelblue'),
        ('Sigmoid', sigmoid, sigmoid_grad, 'crimson'),
        ('Tanh', tanh, tanh_grad, 'seagreen')]

for col, (name, fn, grad_fn, color) in enumerate(acts):
    ax = axes[0, col]
    ax.plot(z, fn(z), color=color, linewidth=3)
    ax.axhline(0, color='grey', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.5)
    ax.set_title(f'{name}', fontsize=13)
    ax.set_xlabel('z'); ax.set_ylabel('activation(z)')
    ax.grid(True, alpha=0.3)

    ax2 = axes[1, col]
    ax2.plot(z, grad_fn(z), color=color, linewidth=3, linestyle='--')
    ax2.axhline(0, color='grey', linewidth=0.5)
    ax2.set_title(f"{name} gradient (used in backprop)", fontsize=11)
    ax2.set_xlabel('z'); ax2.set_ylabel("d/dz activation(z)")
    ax2.grid(True, alpha=0.3)

plt.suptitle('Activation functions and their gradients', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()

print("KEY INSIGHT for backprop:")
print("  ReLU gradient: 1 if z>0, 0 if z<0  (simple, fast)")
print("  Sigmoid gradient: s(1-s)  (small near 0 and 1 → vanishing gradient problem)")
print("  Tanh gradient: 1-tanh²   (similar problem to sigmoid, but centred at 0)")
print()
print("Modern neural networks almost always use ReLU in hidden layers.")
"""),

        # ── Part 3: Forward pass ──────────────────────────────────────────────
        md("""\
---
## Part 3: Forward Pass — Data Flowing Through the Network

A **layer** is a set of neurons that all receive the same input.
If a layer has 4 neurons and receives a 3-dimensional input:
- 4 × 3 = 12 weights (the weight MATRIX W, shape 3×4)
- 4 biases (bias vector b, shape 4)

The full forward pass for a 2-layer network:

```
# Layer 1 (hidden):
z1 = X  @ W1 + b1    (linear: [n, 3] @ [3, 4] = [n, 4])
a1 = relu(z1)         (activation: [n, 4])

# Layer 2 (output):
z2 = a1 @ W2 + b2    (linear: [n, 4] @ [4, 1] = [n, 1])
output = sigmoid(z2)  (for binary classification)
```

Note how matrix multiplication naturally handles a BATCH of samples at once.
`n` is the number of samples — we process all of them simultaneously!
"""),

        code("""\
import numpy as np

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):    return np.maximum(0, z)

# ── A tiny manually-built network ──
np.random.seed(42)
n_input   = 2
n_hidden  = 4
n_output  = 1

# Weights and biases (randomly initialised)
W1 = np.random.randn(n_input,  n_hidden) * 0.5
b1 = np.zeros(n_hidden)
W2 = np.random.randn(n_hidden, n_output) * 0.5
b2 = np.zeros(n_output)

def forward(X, W1, b1, W2, b2):
    '''
    Forward pass through a 2-layer network.
    Returns output AND intermediate values (needed for backprop).
    '''
    z1 = X @ W1 + b1     # (n, n_hidden)
    a1 = relu(z1)          # (n, n_hidden)
    z2 = a1 @ W2 + b2    # (n, n_output)
    a2 = sigmoid(z2)       # (n, n_output)
    return a2, (z1, a1, z2, a2)

# Test with a batch of 5 samples:
X_batch = np.random.randn(5, 2)
output, cache = forward(X_batch, W1, b1, W2, b2)

print("Forward pass:")
print(f"  Input X shape:    {X_batch.shape}")
print(f"  W1 shape:         {W1.shape}")
print(f"  After layer 1 (ReLU): shape {cache[1].shape}")
print(f"  W2 shape:         {W2.shape}")
print(f"  Output shape:     {output.shape}")
print()
print(f"  Predictions (probabilities):")
for i, pred in enumerate(output):
    print(f"    Sample {i}: {pred[0]:.4f}")
"""),

        # ── Part 4: Backpropagation ───────────────────────────────────────────
        md("""\
---
## Part 4: Backpropagation — The Chain Rule in Action

Training requires gradients: how does the loss change with respect to each weight?

For a 2-layer network, we need:
- `∂L/∂W2` and `∂L/∂b2` (output layer gradients)
- `∂L/∂W1` and `∂L/∂b1` (hidden layer gradients)

We can't compute the hidden layer gradients directly — the loss doesn't mention W1.
We need the **chain rule:**

```
∂L/∂W1 = ∂L/∂a2 × ∂a2/∂z2 × ∂z2/∂a1 × ∂a1/∂z1 × ∂z1/∂W1
```

This "chain" of derivatives flowing backward through the network is called
**backpropagation** (backprop). It's just the chain rule, applied systematically.

**The steps (for our 2-layer binary classifier with BCE loss):**

```python
# Given: y_pred (a2), y_true, and cached values (z1, a1, z2)

# Step 1: gradient of loss w.r.t. output (BCE + sigmoid combined)
dL_dz2 = (a2 - y_true) / n          # shape: (n, 1)

# Step 2: output layer weight gradients
dL_dW2 = a1.T @ dL_dz2              # shape: (n_hidden, 1)
dL_db2 = dL_dz2.sum(axis=0)         # shape: (1,)

# Step 3: pass gradient back through layer 2
dL_da1 = dL_dz2 @ W2.T              # shape: (n, n_hidden)

# Step 4: pass gradient through ReLU
dL_dz1 = dL_da1 * (z1 > 0)         # shape: (n, n_hidden)

# Step 5: hidden layer weight gradients
dL_dW1 = X.T @ dL_dz1               # shape: (n_input, n_hidden)
dL_db1 = dL_dz1.sum(axis=0)         # shape: (n_hidden,)
```

This is the complete backprop for a 2-layer network. Let's implement it.
"""),

        code("""\
import numpy as np

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):    return np.maximum(0, z)

def forward(X, params):
    W1, b1, W2, b2 = params
    z1 = X  @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    cache = {'X': X, 'z1': z1, 'a1': a1, 'z2': z2, 'a2': a2}
    return a2, cache

def bce_loss(y_true, y_pred, eps=1e-15):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def backward(y_true, cache, params):
    W1, b1, W2, b2 = params
    X, z1, a1, z2, a2 = cache['X'], cache['z1'], cache['a1'], cache['z2'], cache['a2']
    n = len(y_true)

    # Step 1: gradient at output (BCE + sigmoid derivative simplify nicely)
    dz2 = (a2 - y_true.reshape(-1, 1)) / n    # (n, 1)

    # Step 2: output layer gradients
    dW2 = a1.T @ dz2                           # (n_hidden, 1)
    db2 = dz2.sum(axis=0)                      # (1,)

    # Step 3: propagate back through W2
    da1 = dz2 @ W2.T                           # (n, n_hidden)

    # Step 4: propagate through ReLU
    dz1 = da1 * (z1 > 0).astype(float)        # (n, n_hidden)

    # Step 5: hidden layer gradients
    dW1 = X.T @ dz1                            # (n_input, n_hidden)
    db1 = dz1.sum(axis=0)                      # (n_hidden,)

    return dW1, db1, dW2, db2

# ── Verify with a simple test ──
np.random.seed(42)
n, n_in, n_hid, n_out = 8, 2, 4, 1
X_test  = np.random.randn(n, n_in)
y_test  = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=float)

W1 = np.random.randn(n_in,  n_hid) * 0.1
b1 = np.zeros(n_hid)
W2 = np.random.randn(n_hid, n_out) * 0.1
b2 = np.zeros(n_out)
params = [W1, b1, W2, b2]

y_pred, cache = forward(X_test, params)
loss = bce_loss(y_test, y_pred)
grads = backward(y_test, cache, params)

print("Backprop sanity check:")
print(f"  Loss: {loss:.6f}")
print(f"  dW1 shape: {grads[0].shape}  (matches W1: {W1.shape})")
print(f"  db1 shape: {grads[1].shape}  (matches b1: {b1.shape})")
print(f"  dW2 shape: {grads[2].shape}  (matches W2: {W2.shape})")
print(f"  db2 shape: {grads[3].shape}  (matches b2: {b2.shape})")
print()
print("All shapes match! Gradients flow all the way back to the first layer.")
"""),

        # ── Part 5: Complete MLP class ────────────────────────────────────────
        md("""\
---
## Part 5: A Complete MLP Class

Now let's wrap everything into a clean MLP (Multi-Layer Perceptron) class
that supports arbitrary depth and hidden size.
"""),

        code("""\
import numpy as np

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):    return np.maximum(0, z)

class MLP:
    '''
    A simple multi-layer perceptron for binary classification.
    Architecture: input → [hidden_size] × n_layers → sigmoid output
    '''

    def __init__(self, input_size, hidden_size, n_hidden_layers, lr=0.01, seed=42):
        np.random.seed(seed)
        self.lr = lr
        self.weights = []
        self.biases  = []

        # Build layers
        layer_sizes = [input_size] + [hidden_size] * n_hidden_layers + [1]
        for i in range(len(layer_sizes) - 1):
            n_in, n_out = layer_sizes[i], layer_sizes[i+1]
            # He initialisation: good default for ReLU layers
            W = np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)
            b = np.zeros(n_out)
            self.weights.append(W)
            self.biases.append(b)

        self.n_layers = len(self.weights)

    def forward(self, X):
        self._cache = [X]
        a = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            if i < self.n_layers - 1:   # hidden layers: ReLU
                a = relu(z)
            else:                         # output layer: sigmoid
                a = sigmoid(z)
            self._cache.append((z, a))
        return a

    def backward(self, y_true):
        n = len(y_true)
        y_true = y_true.reshape(-1, 1)
        dW_list, db_list = [], []

        # Gradient at output
        z_out, a_out = self._cache[-1]
        da = (a_out - y_true) / n       # combined BCE + sigmoid gradient

        # Backpropagate through each layer (reverse)
        for i in reversed(range(self.n_layers)):
            z, a = self._cache[i+1]
            a_prev = self._cache[i] if i == 0 else self._cache[i][1]

            # dz from da through activation derivative
            if i < self.n_layers - 1:   # hidden: ReLU grad
                dz = da * (z > 0).astype(float)
            else:                         # output: already combined
                dz = da

            dW = a_prev.T @ dz
            db = dz.sum(axis=0)
            da = dz @ self.weights[i].T   # propagate further back

            dW_list.insert(0, dW)
            db_list.insert(0, db)

        # Update weights
        for i in range(self.n_layers):
            self.weights[i] -= self.lr * dW_list[i]
            self.biases[i]  -= self.lr * db_list[i]

    def train_step(self, X, y):
        y_pred = self.forward(X)
        y_pred_c = np.clip(y_pred, 1e-15, 1-1e-15)
        loss = -np.mean(y.reshape(-1,1)*np.log(y_pred_c) + (1-y.reshape(-1,1))*np.log(1-y_pred_c))
        self.backward(y)
        return loss

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int).ravel()

    def score(self, X, y):
        return (self.predict(X) == y).mean()

print("MLP class defined. Next: train it on XOR!")
"""),

        # ── Part 6: XOR ──────────────────────────────────────────────────────
        md("""\
---
## Part 6: Training on XOR — The Classic Test

**XOR** (exclusive OR) is the simplest classification problem that a linear
classifier CANNOT solve:

| x₁ | x₂ | XOR label |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

You cannot draw a single straight line to separate the 0s from the 1s.
But a neural network with even one hidden layer can learn XOR perfectly.

This was a famous result in the 1980s — showing that multi-layer networks
can solve problems that single-layer networks fundamentally cannot.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):    return np.maximum(0, z)

class MLP:
    def __init__(self, input_size, hidden_size, n_hidden_layers, lr=0.01, seed=42):
        np.random.seed(seed)
        self.lr = lr
        self.weights = []; self.biases = []
        layer_sizes = [input_size] + [hidden_size]*n_hidden_layers + [1]
        for i in range(len(layer_sizes)-1):
            n_in, n_out = layer_sizes[i], layer_sizes[i+1]
            self.weights.append(np.random.randn(n_in,n_out)*np.sqrt(2.0/n_in))
            self.biases.append(np.zeros(n_out))
        self.n_layers = len(self.weights)
    def forward(self, X):
        self._cache = [X]; a = X
        for i,(W,b) in enumerate(zip(self.weights, self.biases)):
            z = a@W+b
            a = relu(z) if i<self.n_layers-1 else sigmoid(z)
            self._cache.append((z, a))
        return a
    def backward(self, y):
        n = len(y); y = y.reshape(-1,1)
        dW_list=[]; db_list=[]; da=(self._cache[-1][1]-y)/n
        for i in reversed(range(self.n_layers)):
            z,_ = self._cache[i+1]
            a_prev = self._cache[i] if i==0 else self._cache[i][1]
            dz = da*(z>0).astype(float) if i<self.n_layers-1 else da
            dW_list.insert(0, a_prev.T@dz); db_list.insert(0, dz.sum(0))
            da = dz@self.weights[i].T
        for i in range(self.n_layers):
            self.weights[i]-=self.lr*dW_list[i]; self.biases[i]-=self.lr*db_list[i]
    def train_step(self, X, y):
        yp=self.forward(X); yc=np.clip(yp,1e-15,1-1e-15)
        loss=-np.mean(y.reshape(-1,1)*np.log(yc)+(1-y.reshape(-1,1))*np.log(1-yc))
        self.backward(y); return loss
    def predict(self, X): return (self.forward(X)>=0.5).astype(int).ravel()
    def score(self, X, y): return (self.predict(X)==y).mean()

# ── XOR dataset ──
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor = np.array([0, 1, 1, 0], dtype=float)

# ── Linear classifier FAILS ──
from sklearn.linear_model import LogisticRegression
lr_model = LogisticRegression().fit(X_xor, y_xor)
print(f"Logistic regression (linear) XOR accuracy: {lr_model.score(X_xor, y_xor)*100:.0f}%")
print("(50% = same as random guessing — it truly can't separate XOR with a straight line)")
print()

# ── Neural network SUCCEEDS ──
# We need many epochs on this tiny dataset
mlp = MLP(input_size=2, hidden_size=8, n_hidden_layers=1, lr=0.5, seed=42)
losses = []
for epoch in range(5000):
    loss = mlp.train_step(X_xor, y_xor)
    losses.append(loss)

print(f"MLP XOR accuracy:  {mlp.score(X_xor, y_xor)*100:.0f}%")
print()
print("Predictions:")
for x, y_t in zip(X_xor, y_xor):
    prob = mlp.forward(x.reshape(1,-1))[0,0]
    pred = int(prob >= 0.5)
    print(f"  x={x}  true={int(y_t)}  prob={prob:.4f}  pred={pred}  {'✓' if pred==y_t else '✗'}")

plt.figure(figsize=(8, 4))
plt.plot(losses, 'steelblue', linewidth=2)
plt.xlabel('Epoch'); plt.ylabel('BCE Loss')
plt.title('MLP training on XOR\n(5000 epochs, starts high, converges to near 0)')
plt.yscale('log'); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Part 7: Train on a real dataset ──────────────────────────────────
        md("""\
---
## Part 7: Training on the Digits Dataset

XOR is a toy problem. Let's train on real data: the sklearn digits dataset
(8×8 pixel images of handwritten digits 0–9).
This is a 10-class classification problem with 64 input features.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):    return np.maximum(0, z)

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# ── Load and inspect the dataset ──
digits = load_digits()
X, y = digits.data, digits.target

print(f"Dataset: {X.shape[0]} images, each {X.shape[1]} pixels (8×8 flattened)")
print(f"Classes: {np.unique(y)}")

# Visualise a few examples
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(digits.images[i], cmap='grey_r')
    ax.set_title(f'Label: {y[i]}', fontsize=11)
    ax.axis('off')
plt.suptitle('Sample images from the digits dataset (8×8 pixels)', fontsize=12)
plt.tight_layout(); plt.show()
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):    return np.maximum(0, z)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

digits = load_digits()
X, y = digits.data, digits.target

# Normalise
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# One-hot encode y for softmax output
def one_hot(y, n_classes=10):
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1
    return Y

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
Y_train = one_hot(y_train)

# ── A simple MLP with softmax output ──
np.random.seed(42)
n_input, n_hidden, n_output = 64, 128, 10
W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2.0/n_input)
b1 = np.zeros(n_hidden)
W2 = np.random.randn(n_hidden, n_output) * np.sqrt(2.0/n_hidden)
b2 = np.zeros(n_output)

lr = 0.05
loss_history = []
acc_history  = []

for epoch in range(300):
    # Forward
    z1 = X_train @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2)            # shape (n, 10)

    # Cross-entropy loss
    eps = 1e-15
    loss = -np.mean(np.sum(Y_train * np.log(np.clip(probs, eps, 1)), axis=1))
    loss_history.append(loss)

    # Accuracy on train
    preds = probs.argmax(axis=1)
    acc_history.append((preds == y_train).mean())

    # Backward
    n = len(y_train)
    dz2 = (probs - Y_train) / n         # (n, 10) — softmax + CE combined gradient
    dW2 = a1.T @ dz2                    # (128, 10)
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T                    # (n, 128)
    dz1 = da1 * (z1 > 0)               # ReLU gradient
    dW1 = X_train.T @ dz1
    db1 = dz1.sum(axis=0)

    # Update
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2

    if (epoch+1) % 50 == 0:
        test_probs = softmax(relu(X_test @ W1 + b1) @ W2 + b2)
        test_acc = (test_probs.argmax(axis=1) == y_test).mean()
        print(f"  Epoch {epoch+1:3d}: loss={loss:.4f}  train_acc={acc_history[-1]:.3f}  test_acc={test_acc:.3f}")

# Final evaluation
test_probs = softmax(relu(X_test @ W1 + b1) @ W2 + b2)
test_acc = (test_probs.argmax(axis=1) == y_test).mean()
print(f"\\nFinal test accuracy: {test_acc*100:.1f}%")
print("(A logistic regression baseline gets ~95% — our scratch network matches it!)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(loss_history, 'steelblue', linewidth=2)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].set_title('Training loss'); axes[0].grid(True, alpha=0.3)
axes[1].plot(acc_history, 'seagreen', linewidth=2)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].set_title('Training accuracy'); axes[1].set_ylim(0, 1.05); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Implement ReLU and its gradient

Implement ReLU and its derivative. Verify numerically that your derivative
implementation matches the numerical gradient.

Hint: `from helpers.hints import hint; hint("07_ex1")`
"""),

        code("""\
import numpy as np

def my_relu(z):
    '''ReLU: max(0, z)'''
    # YOUR CODE HERE
    pass

def my_relu_grad(z):
    '''
    Gradient of ReLU w.r.t. z.
    Returns 1 where z > 0, else 0.
    '''
    # YOUR CODE HERE
    pass

# Numerical gradient check:
# For a function f, numerical gradient ≈ (f(z+ε) - f(z-ε)) / (2ε)
def numerical_grad(f, z, eps=1e-5):
    return (f(z + eps) - f(z - eps)) / (2 * eps)

# Test at several points:
# test_z = np.array([-3, -1, 0.0001, 1, 3])
# for z_val in test_z:
#     analytical = my_relu_grad(z_val)
#     numerical  = numerical_grad(my_relu, z_val)
#     print(f"z={z_val:7.4f}  analytical={analytical:.4f}  numerical={numerical:.4f}  match={abs(analytical-numerical)<0.001}")
"""),

        md("""\
### Exercise 2: One complete forward + backward pass by hand

Given a 2-layer network with these EXACT weights:
```python
W1 = [[0.5, -0.3],
      [0.2,  0.8]]
b1 = [0.0, 0.0]

W2 = [[0.9],
      [-0.4]]
b2 = [0.0]
```
And input `X = [[1.0, 2.0]]`, label `y = [1]`:

1. Compute the forward pass step by step (on paper AND in code), printing every intermediate value
2. Compute the loss
3. Compute the backward pass step by step

Hint: `hint("07_ex2")`
"""),

        code("""\
import numpy as np

W1 = np.array([[0.5, -0.3],
               [0.2,  0.8]])
b1 = np.array([0.0, 0.0])
W2 = np.array([[0.9],
               [-0.4]])
b2 = np.array([0.0])

X = np.array([[1.0, 2.0]])
y = np.array([1.0])

def relu(z):    return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-z))

# YOUR CODE HERE:
# Print every intermediate value:
# z1 = X @ W1 + b1
# print(f"z1 = {z1}")
# a1 = relu(z1)
# print(f"a1 = {a1}")
# ... etc

# Then compute gradients and print them:
# dz2, dW2, db2, da1, dz1, dW1, db1 = ...

print("Work through this step by step!")
"""),

        md("""\
### Exercise 3: Add a third hidden layer to the MLP

Extend the forward pass and backward pass code from Part 5 to handle
3 hidden layers instead of 2. Train it on the XOR problem.

Does a deeper network learn XOR faster or slower?

Hint: `hint("07_ex3")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor = np.array([0, 1, 1, 0], dtype=float)

# Use the MLP class from Part 5 (it supports arbitrary depth via n_hidden_layers):
# mlp_1layer = MLP(input_size=2, hidden_size=8, n_hidden_layers=1, lr=0.5)
# mlp_3layer = MLP(input_size=2, hidden_size=8, n_hidden_layers=3, lr=0.5)

# Train both for 5000 epochs, collect loss histories, plot and compare:
# YOUR CODE HERE

print("Compare 1-hidden-layer vs 3-hidden-layer on XOR!")
"""),

        md("""\
### Exercise 4: Visualise what neurons learn

After training an MLP on the digits dataset, look at the rows of W1.
Each row is the weights that one hidden neuron applies to the input.
For image inputs, we can reshape these as 8×8 images.

Visualise the first 16 neurons' weight patterns. What do they look like?

Hint: `hint("07_ex4")`
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Train the digits MLP first (copy the training code from Part 7 above),
# then visualise W1:

# fig, axes = plt.subplots(4, 4, figsize=(8, 8))
# for i, ax in enumerate(axes.ravel()):
#     # W1 has shape (64, n_hidden)
#     # Each column = one hidden neuron's weights = 64 values = 8×8 image
#     neuron_weights = W1[:, i].reshape(8, 8)
#     ax.imshow(neuron_weights, cmap='RdBu_r')
#     ax.axis('off')
#     ax.set_title(f'Neuron {i}', fontsize=8)
# plt.suptitle('What each hidden neuron looks for', fontsize=12)
# plt.tight_layout()
# plt.show()

print("Train the model first (from Part 7), then run the visualisation!")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 07 Complete!

You have just built a neural network entirely from scratch.
Every single operation — the forward pass, the loss, backpropagation, the weight update —
you wrote in NumPy.

| Concept | What you implemented |
|---|---|
| **Neuron** | Weighted sum + nonlinear activation |
| **Layer** | Matrix multiplication (handles batches naturally) |
| **Activation** | ReLU for hidden layers, sigmoid/softmax for output |
| **Forward pass** | Chained matrix multiplications + activations |
| **Backprop** | Chain rule applied backward through each layer |
| **Weight update** | `W -= lr * dW` after each backward pass |

**What's next:** In Notebook 08, you'll do the same thing but with PyTorch.
PyTorch handles the gradient computation automatically — you'll see how much
simpler your training loops become when the framework tracks gradients for you.

The key insight: PyTorch doesn't do anything mysterious. It does exactly what
you just did — but faster, on a GPU, and without manual gradient formulas.
"""),
    ])
