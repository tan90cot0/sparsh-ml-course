from .utils import md, code, make_notebook


def notebook_08():
    return make_notebook([

        md("""\
# Notebook 08: Neural Networks with PyTorch

In Notebook 07 we built every piece of a neural network from scratch.
Now we switch to **PyTorch** — the standard tool in research and industry.

PyTorch does the same math, but:
- Computes gradients automatically (no manual backprop formulas)
- Can run on GPUs (1000× faster than NumPy for large models)
- Has a clean API for building complex architectures
- Is used in virtually all modern AI research

After building from scratch, PyTorch will feel like cheating.
That's the point — once you understand what's happening, you can move fast.

**What you will learn:**
1. PyTorch tensors — the NumPy arrays of deep learning
2. Autograd — automatic gradient computation
3. `nn.Module` — defining model architectures
4. The training loop pattern (the same 4 steps, every time)
5. Optimisers and loss functions
6. DataLoader — efficient batching
7. Training an MLP on MNIST

**Estimated time:** 90 minutes
"""),

        # ── Part 1: Tensors ───────────────────────────────────────────────────
        md("""\
---
## Part 1: PyTorch Tensors

A **tensor** is PyTorch's equivalent of a NumPy array.
Same concept, but tensors can live on a GPU and track gradients.
"""),

        code("""\
import torch
import numpy as np

print("=== Creating tensors ===")
print()

# From Python lists
t1 = torch.tensor([1.0, 2.0, 3.0])
print(f"From list:       {t1}")
print(f"  dtype:  {t1.dtype}")
print(f"  shape:  {t1.shape}")
print()

# From NumPy (shares memory)
arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
t2  = torch.from_numpy(arr)
print(f"From NumPy:\\n{t2}")
print()

# Zeros, ones, randn
t3 = torch.zeros(3, 4)
t4 = torch.ones(2, 2)
t5 = torch.randn(3, 3)
print(f"torch.zeros(3,4):\\n{t3}")
print(f"torch.randn(3,3):\\n{t5.round(decimals=3)}")
print()

# ── Tensor operations ──
print("=== Operations ===")
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])
print(f"a + b     = {a + b}")
print(f"a * b     = {a * b}")
print(f"a.dot(b)  = {a.dot(b)}")

# Matrix multiplication
A = torch.randn(3, 4)
B = torch.randn(4, 2)
C = A @ B
print(f"(3,4) @ (4,2) = shape {C.shape}")
print()

# NumPy-like indexing
print("=== Indexing ===")
X = torch.randn(5, 3)
print(f"X shape: {X.shape}")
print(f"X[0]:    {X[0]}")
print(f"X[:, 1]: {X[:, 1]}")
print(f"X[1:3]:  shape {X[1:3].shape}")
"""),

        # ── Part 2: Autograd ──────────────────────────────────────────────────
        md("""\
---
## Part 2: Autograd — Automatic Gradient Computation

This is the magic of PyTorch. Any computation involving tensors with
`requires_grad=True` is tracked. Call `.backward()` and gradients
are computed automatically.

No more deriving ∂L/∂W by hand!
"""),

        code("""\
import torch

print("=== Basic autograd ===")
# Create a tensor that tracks gradients
x = torch.tensor(3.0, requires_grad=True)

# Define f(x) = x² + 2x + 1
y = x**2 + 2*x + 1

print(f"x = {x.item()}")
print(f"y = x² + 2x + 1 = {y.item()}")
print()

# Compute gradient: dy/dx should be 2x + 2 = 2(3) + 2 = 8
y.backward()
print(f"dy/dx = {x.grad.item()}  (expected: {2*3.0 + 2})")
print()

print("=== Gradient in matrix form ===")
# This is exactly what happens during neural network training
torch.manual_seed(42)

W = torch.randn(3, 2, requires_grad=True)  # weight matrix
b = torch.zeros(2, requires_grad=True)     # bias
X = torch.randn(5, 3)                      # input (5 samples, 3 features)
y = torch.randint(0, 2, (5,)).float()      # labels (0 or 1)

# Forward pass (logistic regression)
logits = X @ W + b             # (5, 2)
probs  = torch.sigmoid(logits[:, 0])  # take first output (binary)
loss   = torch.nn.functional.binary_cross_entropy(probs, y)

print(f"Loss: {loss.item():.4f}")

# Backward pass (automatic!)
loss.backward()

print(f"W.grad shape: {W.grad.shape}  (gradients for all 6 weights)")
print(f"b.grad shape: {b.grad.shape}")
print()
print("PyTorch computed dL/dW and dL/db automatically.")
print("In Notebook 07, we had to derive those formulas by hand.")
print("PyTorch does it for ANY computation graph, no matter how complex.")
"""),

        code("""\
import torch
import matplotlib.pyplot as plt
%matplotlib inline

print("=== Gradient descent with autograd ===")
torch.manual_seed(42)

# Simple linear regression: y = 2x + 1 + noise
n = 50
x_data = torch.linspace(0, 5, n)
y_data = 2.0 * x_data + 1.0 + torch.randn(n) * 0.5

# Single trainable weight and bias
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

lr = 0.01
losses = []

for epoch in range(200):
    # Forward
    y_pred = w * x_data + b
    loss   = ((y_pred - y_data)**2).mean()
    losses.append(loss.item())

    # Backward (PyTorch computes gradients)
    loss.backward()

    # Update (manually, using .data to avoid tracking this operation)
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # Clear gradients for next step
    w.grad.zero_()
    b.grad.zero_()

print(f"Learned w: {w.item():.4f}  (true: 2.0)")
print(f"Learned b: {b.item():.4f}  (true: 1.0)")

plt.figure(figsize=(10, 4))
plt.subplot(1,2,1)
plt.plot(losses, 'steelblue', linewidth=2)
plt.xlabel('Epoch'); plt.ylabel('MSE Loss'); plt.title('Loss over time'); plt.grid(True, alpha=0.3)
plt.subplot(1,2,2)
plt.scatter(x_data.numpy(), y_data.numpy(), alpha=0.5, s=30, label='data')
x_plot = torch.linspace(0, 5, 100)
with torch.no_grad():
    plt.plot(x_plot.numpy(), (w*x_plot+b).numpy(), 'crimson', linewidth=2.5, label='learned line')
plt.xlabel('x'); plt.ylabel('y'); plt.title('Learned fit'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Part 3: nn.Module ─────────────────────────────────────────────────
        md("""\
---
## Part 3: `nn.Module` — Defining Model Architectures

Instead of managing weight matrices manually, PyTorch provides `nn.Module` —
a base class for all neural network models.

The standard pattern:
1. Subclass `nn.Module`
2. Define layers in `__init__`
3. Define the forward computation in `forward()`
4. PyTorch handles weight registration and gradient tracking automatically
"""),

        code("""\
import torch
import torch.nn as nn

# ── The simplest possible nn.Module: logistic regression ──
class LogisticRegression(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        # nn.Linear(in, out) creates W (in×out) + b (out,)
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))

model = LogisticRegression(input_size=5)
print("LogisticRegression model:")
print(model)
print()
# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}  (5 weights + 1 bias = 6)")

# ── An MLP ──
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, n_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        return self.network(x)

mlp = MLP(input_size=784, hidden_size=256, n_classes=10)
print()
print("MLP model (for MNIST):")
print(mlp)
print()
total = sum(p.numel() for p in mlp.parameters())
print(f"Total parameters: {total:,}")

# ── Test a forward pass ──
x_sample = torch.randn(32, 784)   # batch of 32 images
logits = mlp(x_sample)
print(f"\\nInput shape:  {x_sample.shape}")
print(f"Output shape: {logits.shape}  (32 samples, 10 class logits each)")
"""),

        # ── Part 4: The training loop pattern ─────────────────────────────────
        md("""\
---
## Part 4: The Training Loop — 4 Steps, Every Time

PyTorch training loops always follow this exact 4-step pattern:

```python
for X_batch, y_batch in dataloader:
    # Step 1: zero gradients
    optimizer.zero_grad()

    # Step 2: forward pass
    y_pred = model(X_batch)

    # Step 3: compute loss
    loss = criterion(y_pred, y_batch)

    # Step 4: backward pass and parameter update
    loss.backward()
    optimizer.step()
```

That's it. These 4 steps are universal — logistic regression, MLP, CNN,
transformer — they all use this same loop.
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
%matplotlib inline
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Data ──
data = load_breast_cancer()
X, y = data.data.astype('float32'), data.target.astype('float32')
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = torch.tensor(X_train)
y_train = torch.tensor(y_train)
X_test  = torch.tensor(X_test)
y_test  = torch.tensor(y_test)

# ── Model ──
class BinaryMLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        return self.net(x).squeeze(1)

model    = BinaryMLP(input_size=X_train.shape[1])
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ── Training loop ──
losses_train, accs_test = [], []

for epoch in range(200):
    model.train()                                    # set model to train mode

    optimizer.zero_grad()                            # Step 1: clear gradients
    y_pred = model(X_train)                          # Step 2: forward pass
    loss   = criterion(y_pred, y_train)              # Step 3: compute loss
    loss.backward()                                  # Step 4a: backprop
    optimizer.step()                                 # Step 4b: update weights

    losses_train.append(loss.item())

    # Evaluate on test set
    model.eval()
    with torch.no_grad():                            # no gradient tracking needed
        y_test_pred = model(X_test)
        test_preds  = (y_test_pred >= 0.5).float()
        test_acc    = (test_preds == y_test).float().mean().item()
        accs_test.append(test_acc)

print(f"Final test accuracy: {accs_test[-1]*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(losses_train, 'steelblue', linewidth=2)
axes[0].set_title('Training loss'); axes[0].set_xlabel('Epoch'); axes[0].grid(True, alpha=0.3)
axes[1].plot([a*100 for a in accs_test], 'seagreen', linewidth=2)
axes[1].set_title('Test accuracy (%)'); axes[1].set_xlabel('Epoch')
axes[1].set_ylim(85, 100); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Part 5: DataLoader ────────────────────────────────────────────────
        md("""\
---
## Part 5: DataLoader — Efficient Batching

For large datasets, we can't load everything into memory at once.
PyTorch's `DataLoader` handles:
- Splitting data into mini-batches automatically
- Shuffling the data each epoch
- Parallel data loading (with `num_workers`)
"""),

        code("""\
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

# ── The simplest Dataset: TensorDataset ──
# TensorDataset wraps tensors and provides (X, y) pairs
X_tensor = torch.randn(1000, 20)
y_tensor = torch.randint(0, 2, (1000,)).float()

dataset = TensorDataset(X_tensor, y_tensor)
print(f"Dataset size: {len(dataset)} samples")
print(f"First sample: X shape={dataset[0][0].shape}, y={dataset[0][1]}")
print()

# ── DataLoader ──
loader = DataLoader(dataset, batch_size=64, shuffle=True)
print(f"Batches per epoch: {len(loader)}")
print()

# Look at one batch
X_batch, y_batch = next(iter(loader))
print(f"One batch: X={X_batch.shape}, y={y_batch.shape}")
print()

# ── Iterating through an epoch ──
print("Iterating through the full dataset:")
total_samples = 0
for batch_idx, (X_b, y_b) in enumerate(loader):
    total_samples += len(y_b)

print(f"Total samples seen: {total_samples} (should equal {len(dataset)})")
"""),

        # ── Part 6: MNIST ─────────────────────────────────────────────────────
        md("""\
---
## Part 6: Training on MNIST

MNIST is the classic benchmark: 70,000 grayscale images of handwritten digits (28×28 pixels).
It is the "Hello World" of deep learning.

We'll train an MLP (no convolutions yet — that's Notebook 10).
The input is 784 pixels (28×28 flattened). The output is 10 classes.
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
%matplotlib inline

# ── Download MNIST ──
transform = transforms.Compose([
    transforms.ToTensor(),            # PIL Image → tensor [0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # mean/std of MNIST
])

train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True,  download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=256, shuffle=False)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples:     {len(test_dataset)}")
print(f"Train batches:    {len(train_loader)}")

# ── Visualise some examples ──
X_sample, y_sample = next(iter(train_loader))
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_sample[i, 0].numpy(), cmap='grey_r')
    ax.set_title(f'Label: {y_sample[i].item()}', fontsize=11)
    ax.axis('off')
plt.suptitle('MNIST sample images (28×28 pixels)', fontsize=12)
plt.tight_layout()
plt.show()
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
%matplotlib inline

# ── Setup (re-run if needed) ──
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_dataset = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader  = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=256, shuffle=False)

# ── Model ──
class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),               # (batch, 1, 28, 28) → (batch, 784)
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),         # 10 class logits (no softmax — CrossEntropyLoss handles it)
        )
    def forward(self, x):
        return self.net(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model     = MNISTClassifier().to(device)
criterion = nn.CrossEntropyLoss()          # includes softmax
optimizer = optim.Adam(model.parameters(), lr=0.001)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# ── Training ──
def evaluate(loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            preds = model(X).argmax(dim=1)
            correct += (preds == y).sum().item()
            total   += len(y)
    return correct / total

train_losses = []
train_accs   = []
test_accs    = []

n_epochs = 5
for epoch in range(1, n_epochs+1):
    model.train()
    epoch_loss = 0.0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    train_loss = epoch_loss / len(train_loader)
    train_acc  = evaluate(train_loader)
    test_acc   = evaluate(test_loader)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)
    print(f"Epoch {epoch}/{n_epochs}:  loss={train_loss:.4f}  train_acc={train_acc:.4f}  test_acc={test_acc:.4f}")

print(f"\\nFinal test accuracy: {test_accs[-1]*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_losses, 'steelblue', marker='o', linewidth=2)
axes[0].set_title('Training loss per epoch'); axes[0].set_xlabel('Epoch'); axes[0].grid(True, alpha=0.3)
axes[1].plot([a*100 for a in train_accs], 'steelblue', marker='o', label='Train', linewidth=2)
axes[1].plot([a*100 for a in test_accs], 'crimson', marker='s', label='Test', linewidth=2)
axes[1].set_title('Accuracy (%)'); axes[1].set_xlabel('Epoch')
axes[1].legend(); axes[1].set_ylim(90, 100); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Autograd from scratch

Create a PyTorch tensor `x = 3.0` with `requires_grad=True`.
Compute `y = x³ - 2x² + x`. Call `y.backward()`.
Verify that `x.grad` matches the analytical derivative `3x² - 4x + 1` at x=3.

Hint: `from helpers.hints import hint; hint("08_ex1")`
"""),

        code("""\
import torch

# YOUR CODE HERE:
# x = ...
# y = ...
# y.backward()
# print(f"x.grad (autograd): {x.grad.item()}")
# print(f"Analytical:        {3*3**2 - 4*3 + 1}")

print("Implement the autograd example!")
"""),

        md("""\
### Exercise 2: Build a PyTorch logistic regression from scratch

Use `nn.Module` to build a logistic regression model.
Train it on the Iris dataset (classes 0 vs 1).
Use Adam optimizer, BCELoss, and 100 epochs.

Report final accuracy.

Hint: `hint("08_ex2")`
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = load_iris()
mask = iris.target < 2
X = iris.data[mask].astype('float32')
y = iris.target[mask].astype('float32')

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert to tensors:
X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_test_t  = torch.tensor(X_test)
y_test_t  = torch.tensor(y_test)

# YOUR CODE HERE:
# 1. Define class IrisLR(nn.Module): ...
# 2. model = IrisLR(...)
# 3. optimizer = optim.Adam(...)
# 4. criterion = nn.BCELoss()
# 5. Training loop (100 epochs)
# 6. Print final test accuracy

print("Implement the PyTorch logistic regression!")
"""),

        md("""\
### Exercise 3: Experiment with the MNIST model

Try changing the MNIST model in Part 6:
- Add a third hidden layer (256 → 128 → 64 → 10)
- Add `nn.Dropout(0.3)` after each ReLU
- Try SGD optimizer with momentum instead of Adam

Does the model train differently? Do any changes improve test accuracy?

Hint: `hint("08_ex3")`
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_dataset = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader  = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=256, shuffle=False)

class ImprovedMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            # YOUR CODE HERE: add more layers, dropout, etc.
        )
    def forward(self, x):
        return self.net(x)

# model     = ImprovedMNIST()
# optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)  # try SGD
# criterion = nn.CrossEntropyLoss()
# ... training loop ...

print("Experiment with different architectures!")
"""),

        md("""\
### Exercise 4: Custom Dataset class

Create a custom `Dataset` class for a CSV-style dataset.
Your dataset should:
1. Accept arrays X and y
2. Implement `__len__` (returns number of samples)
3. Implement `__getitem__` (returns one sample)

Then use it with a DataLoader and verify that batches are correct.

Hint: `hint("08_ex4")`
"""),

        code("""\
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class MyDataset(Dataset):
    '''A simple Dataset wrapper for numpy arrays.'''

    def __init__(self, X, y):
        # YOUR CODE HERE
        pass

    def __len__(self):
        # YOUR CODE HERE
        pass

    def __getitem__(self, idx):
        # YOUR CODE HERE — return (X[idx], y[idx]) as tensors
        pass

# Test it:
np.random.seed(42)
X = np.random.randn(200, 10).astype('float32')
y = np.random.randint(0, 3, 200)   # 3 classes

# dataset = MyDataset(X, y)
# loader  = DataLoader(dataset, batch_size=32, shuffle=True)
# X_b, y_b = next(iter(loader))
# print(f"Batch X shape: {X_b.shape}  (should be [32, 10])")
# print(f"Batch y shape: {y_b.shape}  (should be [32])")

print("Implement the Dataset class!")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 08 Complete!

You can now use PyTorch to build and train neural networks.

| Concept | PyTorch equivalent |
|---|---|
| NumPy array | `torch.Tensor` |
| Manual gradient derivation | `loss.backward()` |
| Manual weight update loop | `optimizer.step()` |
| Weight matrix | `nn.Linear(in, out)` |
| Network architecture | `nn.Module` + `nn.Sequential` |
| Mini-batch iteration | `DataLoader` |
| MSE loss | `nn.MSELoss()` |
| BCE loss | `nn.BCELoss()` |
| Cross-entropy (multi-class) | `nn.CrossEntropyLoss()` |

**The 4-step training loop is universal:**
```python
optimizer.zero_grad()   # 1. clear old gradients
output = model(X)       # 2. forward pass
loss   = criterion(output, y)  # 3. compute loss
loss.backward()         # 4a. backprop
optimizer.step()        # 4b. update weights
```

**Next:** Open `09_training_tricks.ipynb` — the practical techniques that
separate models that converge reliably from models that don't.
"""),
    ])
