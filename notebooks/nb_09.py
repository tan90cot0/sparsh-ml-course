from .utils import md, code, make_notebook


def notebook_09():
    return make_notebook([

        md("""\
# Notebook 09: Training Tricks

You now know how to build and train neural networks.
But there is a gap between a network that *technically trains* and one
that trains *well, reliably, and efficiently*.

This notebook covers the practical techniques that experienced ML engineers
use every day — and that make the difference between a model that stagnates
at 85% accuracy and one that reaches 98%.

**What you will learn:**
1. Weight initialisation — why starting point matters enormously
2. Batch normalisation — stabilising activations inside the network
3. Dropout — regularisation by randomly silencing neurons
4. Learning rate schedules — reducing the learning rate over time
5. Early stopping — automatically stopping before overfitting
6. Gradient clipping — taming exploding gradients

**Estimated time:** 60 minutes
"""),

        # ── Part 1: Weight initialisation ─────────────────────────────────────
        md("""\
---
## Part 1: Weight Initialisation

**The problem:** if all weights start at zero, all neurons compute the same thing
during the forward pass and receive the same gradient during backprop.
The network never breaks symmetry — all neurons in a layer will always be identical.

**The other problem:** if weights are too large, activations can explode
(all neurons saturate at ±1 for tanh or produce huge gradients for ReLU).
If weights are too small, gradients vanish (become essentially zero) as they
backpropagate through many layers.

**The solutions:**

| Activation | Initialisation | Formula |
|---|---|---|
| ReLU | **He (Kaiming)** | `N(0, √(2/n_in))` |
| Tanh / Sigmoid | **Glorot (Xavier)** | `N(0, √(2/(n_in + n_out)))` |
| Any | **Zero** | `0.0` — NEVER do this for weights |

`n_in` = number of inputs to the layer. The idea: scale weights so that
the variance of activations stays roughly constant through all layers.
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

def relu(z): return np.maximum(0, z)

np.random.seed(42)
n_layers = 10
n_neurons = 256

def simulate_activations(init_std, n_layers=10):
    x = np.random.randn(1000, n_neurons)   # 1000 samples
    activations = [x]
    for _ in range(n_layers):
        W = np.random.randn(n_neurons, n_neurons) * init_std
        x = relu(x @ W)
        activations.append(x)
    return activations

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
configs = [
    (0.01,  'royalblue', 'std=0.01 (too small)\n→ vanishing activations'),
    (1.0,   'crimson',   'std=1.0  (too large)\n→ exploding activations'),
    (np.sqrt(2.0/n_neurons), 'seagreen', 'std=√(2/n_in) He init\n→ stable activations'),
]

for ax, (std, color, title) in zip(axes, configs):
    acts = simulate_activations(std)
    means = [a.mean() for a in acts]
    stds  = [a.std()  for a in acts]
    layer_ids = range(len(acts))

    ax.plot(layer_ids, stds, color=color, linewidth=2.5, marker='o', label='std')
    ax.fill_between(layer_ids,
                    [m - s for m,s in zip(means, stds)],
                    [m + s for m,s in zip(means, stds)],
                    color=color, alpha=0.2)
    ax.set_xlabel('Layer depth')
    ax.set_ylabel('Activation std')
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, max(2, max(stds)*1.1))

plt.suptitle('Effect of weight initialisation on activation variance through layers',
             fontsize=12, y=1.02)
plt.tight_layout()
plt.show()

print("KEY INSIGHT: He initialisation keeps activation variance stable.")
print("Vanishing → gradients can't backpropagate to early layers (early layers don't learn)")
print("Exploding → gradients blow up, NaN loss, training crashes")
"""),

        code("""\
import torch
import torch.nn as nn

# ── How PyTorch initialises weights ──
print("PyTorch default initialisations:")
print()

layer_relu    = nn.Linear(256, 128)
layer_sigmoid = nn.Linear(256, 128)

# Check default init (PyTorch uses Kaiming uniform for Linear by default)
print(f"nn.Linear weight std: {layer_relu.weight.data.std().item():.4f}")
print()

# Manual He (Kaiming) init
nn.init.kaiming_normal_(layer_relu.weight, mode='fan_in', nonlinearity='relu')
print(f"After kaiming_normal_: std = {layer_relu.weight.data.std().item():.4f}")
print(f"Expected He std:       {(2.0/256)**0.5:.4f}")
print()

# Manual Glorot init
nn.init.xavier_normal_(layer_sigmoid.weight)
print(f"After xavier_normal_:  std = {layer_sigmoid.weight.data.std().item():.4f}")
print(f"Expected Glorot std:   {(2.0/(256+128))**0.5:.4f}")
print()
print("In practice: PyTorch's defaults are usually fine.")
print("You only need to worry about this for very deep networks or unusual architectures.")
"""),

        # ── Part 2: Batch normalisation ───────────────────────────────────────
        md("""\
---
## Part 2: Batch Normalisation

**The problem:** as training progresses, the distribution of each layer's
inputs keeps shifting — a phenomenon called **internal covariate shift**.
Later layers need to constantly re-adapt to a moving target.

**Batch normalisation** fixes this by normalising each layer's activations
to have mean=0 and std=1 before the next layer sees them.
Then it applies learnable scale (γ) and shift (β) parameters.

```
z_norm = (z - mean(z)) / (std(z) + ε)   # normalise over the batch
output = γ × z_norm + β                  # learnable scale and shift
```

**Benefits:**
- Allows much higher learning rates
- Makes training less sensitive to initialisation
- Acts as a mild regulariser
- Usually eliminates the need for dropout in CNNs

**Where to put it:** between the linear layer and the activation:
```
Linear → BatchNorm → ReLU
```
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

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,),(0.3081,))])
train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_ds  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

class MLPWithBN(nn.Module):
    def __init__(self, use_bn=True):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(784, 256)]
        if use_bn: layers.append(nn.BatchNorm1d(256))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(256, 128))
        if use_bn: layers.append(nn.BatchNorm1d(128))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(128, 10))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

def train_model(use_bn, n_epochs=5, lr=0.01):
    model = MLPWithBN(use_bn=use_bn)
    opt   = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    crit  = nn.CrossEntropyLoss()
    train_accs, test_accs = [], []

    for epoch in range(n_epochs):
        model.train()
        for X, y in train_loader:
            opt.zero_grad()
            loss = crit(model(X), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tr_acc = sum((model(X).argmax(1)==y).sum().item() for X,y in train_loader) / len(train_ds)
            te_acc = sum((model(X).argmax(1)==y).sum().item() for X,y in test_loader)  / len(test_ds)
        train_accs.append(tr_acc); test_accs.append(te_acc)
    return train_accs, test_accs

print("Training with BatchNorm (SGD lr=0.01)...")
tr_bn, te_bn = train_model(use_bn=True)
print("Training without BatchNorm (same lr=0.01)...")
tr_no, te_no = train_model(use_bn=False)

epochs = range(1, 6)
plt.figure(figsize=(10, 5))
plt.plot(epochs, [a*100 for a in te_bn], 'steelblue', linewidth=2.5, marker='o', label='With BatchNorm')
plt.plot(epochs, [a*100 for a in te_no], 'crimson',   linewidth=2.5, marker='s', label='Without BatchNorm')
plt.xlabel('Epoch'); plt.ylabel('Test Accuracy (%)'); plt.title('BatchNorm vs no BatchNorm\n(same lr=0.01, SGD)')
plt.legend(fontsize=11); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()
"""),

        # ── Part 3: Dropout ───────────────────────────────────────────────────
        md("""\
---
## Part 3: Dropout — Regularisation by Noise

**The intuition:** a neural network that has memorised the training data
will have neurons that work together in very specific patterns to recall examples.

Dropout randomly **silences** neurons during training (sets their output to 0).
- At training time: each neuron is independently dropped with probability `p`
- At test time: all neurons are active, but outputs are scaled by `(1-p)` to compensate

**Why does this work?**
When neurons can't rely on specific partners being there, they're forced to
learn more robust, distributed representations. This is similar to training
many different architectures and averaging their predictions.

Typical dropout rates:
- `p=0.5` for fully-connected layers
- `p=0.2` or `p=0.3` for early layers or after convolutions

**Critical:** call `model.train()` before training (enables dropout) and
`model.eval()` before evaluation (disables dropout). Forgetting this is a
very common bug.
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42); torch.manual_seed(42)

# ── Create a dataset where overfitting is obvious ──
n = 150
x = torch.linspace(-3, 3, n).unsqueeze(1)
y = torch.sin(x * 2) + torch.randn(n, 1) * 0.3

X_train, y_train = x[:100], y[:100]
X_val,   y_val   = x[100:], y[100:]

class MLP(nn.Module):
    def __init__(self, use_dropout=False, p=0.4):
        super().__init__()
        layers = [nn.Linear(1, 64), nn.ReLU()]
        if use_dropout: layers.append(nn.Dropout(p))
        layers += [nn.Linear(64, 64), nn.ReLU()]
        if use_dropout: layers.append(nn.Dropout(p))
        layers.append(nn.Linear(64, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

def train(use_dropout, n_epochs=500, lr=0.01):
    model = MLP(use_dropout=use_dropout)
    opt   = optim.Adam(model.parameters(), lr=lr)
    crit  = nn.MSELoss()
    train_losses, val_losses = [], []
    for epoch in range(n_epochs):
        model.train()       # ← critical: enables dropout during training
        opt.zero_grad()
        loss = crit(model(X_train), y_train)
        loss.backward(); opt.step()
        train_losses.append(loss.item())
        model.eval()        # ← critical: disables dropout during evaluation
        with torch.no_grad():
            val_losses.append(crit(model(X_val), y_val).item())
    return model, train_losses, val_losses

model_no,  tl_no,  vl_no  = train(use_dropout=False)
model_yes, tl_yes, vl_yes = train(use_dropout=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, tl, vl, title in zip(axes,
    [tl_no, tl_yes], [vl_no, vl_yes],
    ['No Dropout', 'With Dropout (p=0.4)']):
    ax.plot(tl, 'steelblue', linewidth=1.5, alpha=0.7, label='Train')
    ax.plot(vl, 'crimson',   linewidth=2,   label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 0.5)
plt.tight_layout(); plt.show()

x_plot = torch.linspace(-3, 3, 200).unsqueeze(1)
plt.figure(figsize=(10, 4))
plt.scatter(X_train, y_train, s=20, color='grey', alpha=0.5, label='Train data')
plt.scatter(X_val,   y_val,   s=20, color='black', alpha=0.8, label='Val data')
for model, label, color in [(model_no,'No dropout','crimson'), (model_yes,'With dropout','steelblue')]:
    model.eval()
    with torch.no_grad():
        plt.plot(x_plot, model(x_plot), color=color, linewidth=2.5, label=label)
plt.xlabel('x'); plt.ylabel('y')
plt.title('Fitted curves with and without dropout')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()
"""),

        # ── Part 4: Learning rate schedules ───────────────────────────────────
        md("""\
---
## Part 4: Learning Rate Schedules

Starting with a high learning rate allows fast initial progress.
But a high learning rate near the end of training causes the loss to oscillate
— the model keeps stepping past the minimum.

**Learning rate schedules** automatically reduce `lr` over time:

| Schedule | Behaviour |
|---|---|
| **StepLR** | Multiply lr by γ every k epochs |
| **CosineAnnealingLR** | Smoothly reduce lr along a cosine curve |
| **ReduceLROnPlateau** | Reduce lr when val loss stops improving |
| **OneCycleLR** | Warm up then cool down — often fastest convergence |

The most practical one: **ReduceLROnPlateau**.
You don't need to guess a schedule — it adapts automatically.
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
%matplotlib inline

# Visualise different schedules
model = nn.Linear(10, 1)   # dummy model just to get parameters

schedules = {
    'StepLR (step=10, γ=0.5)':   optim.lr_scheduler.StepLR(
        optim.Adam(model.parameters(), lr=0.1), step_size=10, gamma=0.5),
    'CosineAnnealing (T=50)':    optim.lr_scheduler.CosineAnnealingLR(
        optim.Adam(model.parameters(), lr=0.1), T_max=50),
    'ExponentialLR (γ=0.95)':   optim.lr_scheduler.ExponentialLR(
        optim.Adam(model.parameters(), lr=0.1), gamma=0.95),
}

plt.figure(figsize=(10, 4))
epochs = 60
for name, sched in schedules.items():
    lrs = []
    for _ in range(epochs):
        lrs.append(sched.optimizer.param_groups[0]['lr'])
        sched.step()
    plt.plot(lrs, linewidth=2.5, label=name)

plt.xlabel('Epoch')
plt.ylabel('Learning rate')
plt.title('Different learning rate schedules')
plt.legend(fontsize=9)
plt.grid(True, alpha=0.3)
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

# ── ReduceLROnPlateau: the most practical schedule ──
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,),(0.3081,))])
train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_ds  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

model = nn.Sequential(
    nn.Flatten(), nn.Linear(784, 256), nn.BatchNorm1d(256), nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)
opt   = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2, verbose=True)
crit  = nn.CrossEntropyLoss()

test_accs, lrs = [], []

for epoch in range(10):
    model.train()
    for X, y in train_loader:
        opt.zero_grad()
        loss = crit(model(X), y)
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        val_loss = sum(crit(model(X), y).item() for X,y in test_loader) / len(test_loader)
        test_acc  = sum((model(X).argmax(1)==y).sum().item() for X,y in test_loader) / len(test_ds)

    sched.step(val_loss)   # ← pass validation loss to the scheduler
    test_accs.append(test_acc)
    lrs.append(opt.param_groups[0]['lr'])
    print(f"Epoch {epoch+1:2d}: val_loss={val_loss:.4f}  test_acc={test_acc*100:.2f}%  lr={lrs[-1]:.5f}")
"""),

        # ── Part 5: Early stopping ────────────────────────────────────────────
        md("""\
---
## Part 5: Early Stopping

Training for more epochs doesn't always help — after a while, the model
starts overfitting and validation loss begins rising even though training loss
continues falling.

**Early stopping** monitors validation loss and stops training when it
stops improving for `patience` consecutive epochs. It also saves the best
model weights seen so far.

```python
best_val_loss = float('inf')
patience_counter = 0
patience = 10   # stop after 10 epochs with no improvement

for epoch in ...:
    val_loss = evaluate(model, val_loader)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pt')  # save best weights
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

# After training: restore best weights
model.load_state_dict(torch.load('best_model.pt'))
```
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

np.random.seed(42); torch.manual_seed(42)

# ── Setup where overfitting is visible ──
n_train = 100
x = torch.randn(n_train + 50, 20)
w_true = torch.randn(20)
y = x @ w_true + torch.randn(n_train + 50) * 2.0

X_train, y_train = x[:n_train],    y[:n_train]
X_val,   y_val   = x[n_train:],    y[n_train:]

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
opt   = optim.Adam(model.parameters(), lr=0.01)
crit  = nn.MSELoss()

train_losses, val_losses = [], []
best_val_loss = float('inf')
patience_counter = 0
patience = 15
best_epoch = 0

for epoch in range(300):
    model.train()
    for X_b, y_b in train_loader:
        opt.zero_grad()
        loss = crit(model(X_b), y_b.unsqueeze(1))
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        tr_loss = crit(model(X_train), y_train.unsqueeze(1)).item()
        vl_loss = crit(model(X_val),   y_val.unsqueeze(1)).item()
    train_losses.append(tr_loss)
    val_losses.append(vl_loss)

    # Early stopping check
    if vl_loss < best_val_loss:
        best_val_loss = vl_loss
        best_weights  = {k: v.clone() for k, v in model.state_dict().items()}
        patience_counter = 0
        best_epoch = epoch
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            print(f"Best epoch was {best_epoch+1} with val loss = {best_val_loss:.4f}")
            break

# Restore best weights
model.load_state_dict(best_weights)

plt.figure(figsize=(10, 4))
plt.plot(train_losses, 'steelblue', linewidth=2, label='Train loss')
plt.plot(val_losses,   'crimson',   linewidth=2, label='Val loss')
plt.axvline(best_epoch, color='seagreen', linewidth=2.5, linestyle='--',
            label=f'Best model (epoch {best_epoch+1})')
plt.xlabel('Epoch'); plt.ylabel('MSE Loss')
plt.title('Early stopping: training halted when val loss stops improving')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()
"""),

        # ── Part 6: Gradient clipping ─────────────────────────────────────────
        md("""\
---
## Part 6: Gradient Clipping

In some networks (especially RNNs), gradients can become extremely large
during backprop (exploding gradients). This sends the model far from the minimum.

**Gradient clipping** caps the gradient norm before the weight update:
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

This is used in virtually all modern language model training.
In the standard 4-step loop, add it between `loss.backward()` and `optimizer.step()`:

```python
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  ← add this
optimizer.step()
```
"""),

        code("""\
import torch
import torch.nn as nn

# ── Demonstrate gradient clipping ──
torch.manual_seed(42)
model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 1))
X = torch.randn(32, 10) * 10   # large inputs → potentially large gradients
y = torch.randn(32, 1)

# Compute gradients WITHOUT clipping
opt = torch.optim.SGD(model.parameters(), lr=0.01)
opt.zero_grad()
loss = nn.MSELoss()(model(X), y)
loss.backward()

grad_norms_before = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
print("Gradient norms BEFORE clipping:")
for i, gn in enumerate(grad_norms_before):
    print(f"  Layer {i+1}: {gn:.4f}")

# Clip gradients
total_norm_before = sum(gn**2 for gn in grad_norms_before)**0.5
print(f"  Total gradient norm: {total_norm_before:.4f}")

nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

grad_norms_after = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
total_norm_after = sum(gn**2 for gn in grad_norms_after)**0.5
print()
print("Gradient norms AFTER clipping (max_norm=1.0):")
for i, gn in enumerate(grad_norms_after):
    print(f"  Layer {i+1}: {gn:.4f}")
print(f"  Total gradient norm: {total_norm_after:.4f}  (clipped to ≤ 1.0)")
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Compare initialisations empirically

Train the same MLP architecture on MNIST 3 times with different weight initialisations:
1. All zeros (watch it fail completely)
2. `torch.nn.init.normal_` with std=1.0 (too large)
3. `torch.nn.init.kaiming_normal_` (correct He init)

Plot all 3 training loss curves. What do you observe?

Hint: `from helpers.hints import hint; hint("09_ex1")`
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

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,),(0.3081,))])
train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
loader   = DataLoader(train_ds, batch_size=256, shuffle=True)

def make_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(784,256), nn.ReLU(),
                         nn.Linear(256,128), nn.ReLU(), nn.Linear(128,10))

def apply_init(model, init_fn):
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            init_fn(layer.weight)
            nn.init.zeros_(layer.bias)
    return model

# YOUR CODE HERE:
# 1. Create 3 models with different initialisations
# 2. Train each for 5 epochs
# 3. Plot training loss curves

# init_configs = [
#     ('All zeros',       lambda w: nn.init.constant_(w, 0.0)),
#     ('Normal std=1.0',  lambda w: nn.init.normal_(w, std=1.0)),
#     ('Kaiming (He)',    lambda w: nn.init.kaiming_normal_(w, nonlinearity='relu')),
# ]

print("Implement the comparison!")
"""),

        md("""\
### Exercise 2: Train with all tricks combined

Take the MNIST model from Notebook 08 and upgrade it with:
- `nn.BatchNorm1d` after each hidden layer
- `nn.Dropout(0.3)` after each BatchNorm
- `ReduceLROnPlateau` scheduler
- Early stopping (patience=5)

How many epochs does it take to reach 98% test accuracy?

Hint: `hint("09_ex2")`
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,),(0.3081,))])
train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_ds  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

class BestMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            # YOUR CODE HERE:
            # Layer 1: Linear(784, 512) → BatchNorm → ReLU → Dropout
            # Layer 2: Linear(512, 256) → BatchNorm → ReLU → Dropout
            # Layer 3: Linear(256, 128) → BatchNorm → ReLU → Dropout
            # Output:  Linear(128, 10)
        )
    def forward(self, x): return self.net(x)

# model     = BestMNIST()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
# criterion = nn.CrossEntropyLoss()
# ... training loop with early stopping ...

print("Build the best MNIST model!")
"""),

        md("""\
### Exercise 3: Implement early stopping as a class

Wrap early stopping into a reusable Python class `EarlyStopper` with:
- `__init__(patience, min_delta)` — how long to wait, min improvement threshold
- `__call__(val_loss) → bool` — returns True when training should stop
- Saves best model state internally

Hint: `hint("09_ex3")`
"""),

        code("""\
import torch

class EarlyStopper:
    def __init__(self, patience=10, min_delta=0.001):
        '''
        patience:  how many epochs to wait after val loss stops improving
        min_delta: minimum change to be considered an improvement
        '''
        self.patience     = patience
        self.min_delta    = min_delta
        # YOUR CODE HERE: initialise tracking variables
        pass

    def __call__(self, val_loss, model):
        '''
        Check if training should stop.
        Save best model state if val_loss improved.
        Returns True if training should stop.
        '''
        # YOUR CODE HERE
        pass

    def restore_best(self, model):
        '''Restore saved best weights to the model.'''
        # YOUR CODE HERE
        pass

# Test:
# stopper = EarlyStopper(patience=5)
# for epoch in range(100):
#     val_loss = ... # some fake loss that increases after epoch 20
#     if stopper(val_loss, model):
#         print(f"Stopped at epoch {epoch+1}")
#         stopper.restore_best(model)
#         break

print("Implement the EarlyStopper class!")
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 09 Complete!

You now have a complete toolkit of training techniques.

| Trick | When to use |
|---|---|
| **He init** | Default for ReLU networks (usually automatic in PyTorch) |
| **BatchNorm** | Almost always — between Linear and ReLU |
| **Dropout** | When overfitting is visible (train acc >> val acc) |
| **ReduceLROnPlateau** | Default schedule choice — adapts automatically |
| **Early stopping** | Always — saves the best checkpoint automatically |
| **Gradient clipping** | RNNs always; transformers often; MLPs rarely |

**The standard recipe for a well-trained MLP:**
```
Linear → BatchNorm → ReLU → Dropout → Linear → ...
```
With Adam optimizer, ReduceLROnPlateau, early stopping, and He initialisation.

**Next:** Open `10_convolutional_networks.ipynb` — the architecture that
revolutionised computer vision and is still the backbone of image models.
"""),
    ])
