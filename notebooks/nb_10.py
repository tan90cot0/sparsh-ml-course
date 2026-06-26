from .utils import md, code, make_notebook


def notebook_10():
    return make_notebook([

        md("""\
# Notebook 10: Convolutional Neural Networks

An MLP treating a 28×28 image as 784 independent numbers ignores the most
important property of images: **nearby pixels are related**.

The digit "7" looks like a "7" whether it's in the top-left corner or the
centre of the image. An MLP must learn this separately for every position —
an enormous waste.

**Convolutional Neural Networks (CNNs)** exploit spatial structure:
a small filter slides across the image, detecting the same feature everywhere.
This is how every modern image model works — from face recognition on your phone
to medical imaging AI.

**What you will learn:**
1. Why MLPs struggle with images
2. The convolution operation — a sliding dot product
3. Filters, feature maps, stride, and padding
4. Pooling — reducing spatial dimensions
5. Building a complete CNN
6. Training on MNIST with >99% accuracy
7. Visualising what filters learn

**Estimated time:** 90 minutes
"""),

        # ── Part 1: Why MLPs struggle with images ─────────────────────────────
        md("""\
---
## Part 1: Why MLPs Struggle with Images

Consider an MLP on 32×32 colour images:
- Input size: 32 × 32 × 3 = **3,072** numbers
- First hidden layer with 512 neurons: **1.57 million** weights

For 224×224 images (standard ImageNet):
- Input: 150,528 numbers
- 512 neurons: **77 million** weights — just for the first layer!

**Problems:**
1. Too many parameters — overfitting, slow training
2. **No translation invariance** — the same edge in the top-left and bottom-right
   are seen as completely unrelated. The model must relearn every pattern at every position.
3. **No spatial structure** — shuffling all the pixels doesn't affect an MLP at all

CNNs solve all three problems with a single idea: weight sharing.
"""),

        code("""\
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

# ── Count parameters: MLP vs CNN on MNIST ──
class MLP_MNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
    def forward(self, x): return self.net(x)

class CNN_MNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64*7*7, 128), nn.ReLU(), nn.Linear(128, 10))
    def forward(self, x): return self.classifier(self.features(x))

mlp = MLP_MNIST()
cnn = CNN_MNIST()

mlp_params = sum(p.numel() for p in mlp.parameters())
cnn_params = sum(p.numel() for p in cnn.parameters())

print("Parameters comparison (MNIST: 28×28 images, 10 classes)")
print()
print(f"MLP: {mlp_params:>8,} parameters")
print(f"CNN: {cnn_params:>8,} parameters")
print(f"CNN uses {mlp_params/cnn_params:.1f}× fewer parameters yet achieves HIGHER accuracy!")
print()
print("Why? CNN reuses the same filter weights at every spatial position.")
print("A filter that detects 'horizontal edges' detects them EVERYWHERE in the image,")
print("not just at one fixed location.")
"""),

        # ── Part 2: The convolution operation ─────────────────────────────────
        md("""\
---
## Part 2: The Convolution Operation

A **convolutional filter** (or kernel) is a small grid of weights, e.g., 3×3.
It slides across the input image, computing a dot product at each position.

```
At position (i, j):
output[i, j] = Σ  filter[m, n] × input[i+m, j+n]
              m, n
```

The output is called a **feature map** — it shows how strongly the filter
response activates at each location in the input.

**Different filters detect different features:**
- Edge-detecting filter → feature map highlights edges
- Blob-detecting filter → feature map highlights blobs
- During training, the network LEARNS the filter weights to detect whatever
  is most useful for the task
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

# ── Visualise convolution with hand-crafted filters ──

# Create a simple test image
image = np.zeros((28, 28))
image[5:10, 5:20] = 1.0    # horizontal bar
image[5:20, 5:10] = 1.0    # vertical bar
image[15:25, 15:25] = 0.7  # square blob

# Three classic hand-crafted filters
filters = {
    'Vertical edge\n(detects vertical lines)':
        np.array([[-1, 0, 1],
                  [-1, 0, 1],
                  [-1, 0, 1]], dtype=float),
    'Horizontal edge\n(detects horizontal lines)':
        np.array([[-1, -1, -1],
                  [ 0,  0,  0],
                  [ 1,  1,  1]], dtype=float),
    'Sharpening\n(enhances detail)':
        np.array([[ 0, -1,  0],
                  [-1,  5, -1],
                  [ 0, -1,  0]], dtype=float),
}

fig, axes = plt.subplots(2, len(filters)+1, figsize=(16, 8))

# Show original image
axes[0, 0].imshow(image, cmap='grey_r'); axes[0, 0].set_title('Original image', fontsize=11)
axes[1, 0].set_visible(False)

for col, (name, filt) in enumerate(filters.items(), start=1):
    feature_map = convolve(image, filt)

    axes[0, col].imshow(filt, cmap='RdBu_r', vmin=-2, vmax=2)
    axes[0, col].set_title(f'Filter:\n{name}', fontsize=10)
    for i in range(3):
        for j in range(3):
            axes[0, col].text(j, i, f'{filt[i,j]:.0f}',
                              ha='center', va='center', fontsize=14, fontweight='bold')

    axes[1, col].imshow(feature_map, cmap='RdBu_r')
    axes[1, col].set_title('Feature map (output)', fontsize=10)

for ax in axes.ravel():
    ax.axis('off')

plt.suptitle('Convolution: a filter slides over the image and produces a feature map\n'
             'Top row: the filter weights. Bottom row: the filtered image.', fontsize=12, y=1.01)
plt.tight_layout()
plt.show()

print()
print("In a neural network, these filters are NOT hand-crafted.")
print("They start random and LEARN during training to detect whatever helps classification.")
"""),

        code("""\
import numpy as np
import matplotlib.pyplot as plt

# ── Manual convolution to show exactly what's happening ──
def manual_conv2d(image, kernel, stride=1, padding=0):
    '''
    Apply a 2D convolution manually.
    image:   (H, W) array
    kernel:  (kH, kW) array
    Returns: (out_H, out_W) feature map
    '''
    if padding > 0:
        image = np.pad(image, pad_width=padding, mode='constant')

    H, W    = image.shape
    kH, kW  = kernel.shape
    out_H   = (H - kH) // stride + 1
    out_W   = (W - kW) // stride + 1
    output  = np.zeros((out_H, out_W))

    for i in range(out_H):
        for j in range(out_W):
            patch = image[i*stride:i*stride+kH, j*stride:j*stride+kW]
            output[i, j] = np.sum(patch * kernel)

    return output

# Small demo: 5×5 image, 3×3 kernel
image_small = np.array([
    [0, 1, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0],
    [0, 1, 0, 1, 1]], dtype=float)

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]], dtype=float)  # vertical edge detector

output = manual_conv2d(image_small, kernel)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image_small, cmap='Blues', vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        axes[0].text(j, i, f'{image_small[i,j]:.0f}', ha='center', va='center', fontsize=14)
axes[0].set_title('Input image (5×5)')

axes[1].imshow(kernel, cmap='RdBu_r', vmin=-2, vmax=2)
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, f'{kernel[i,j]:.0f}', ha='center', va='center', fontsize=16)
axes[1].set_title('Filter (3×3)')

im = axes[2].imshow(output, cmap='RdBu_r')
for i in range(3):
    for j in range(3):
        axes[2].text(j, i, f'{output[i,j]:.0f}', ha='center', va='center', fontsize=14)
axes[2].set_title('Feature map (3×3 output)')
plt.colorbar(im, ax=axes[2])

for ax in axes: ax.axis('on')
plt.suptitle('Manual convolution: stride=1, no padding', fontsize=12)
plt.tight_layout()
plt.show()

print()
print(f"Input:  5×5 = 25 pixels")
print(f"Filter: 3×3 = 9 weights")
print(f"Output: 3×3 = 9 values  (= (5-3)/1 + 1 = 3)")
"""),

        # ── Part 3: Stride and padding ────────────────────────────────────────
        md("""\
---
## Part 3: Stride and Padding

**Output size formula:**
```
out_H = floor((H + 2×padding - kH) / stride) + 1
```

**Stride** (`s`): how many pixels to shift the filter between applications.
- Stride 1: dense output (every position)
- Stride 2: output is half the size of input (used for downsampling)

**Padding**: add zeros around the border of the input.
- `padding=0` (valid): output is smaller than input
- `padding=(k-1)/2` (same): output is the SAME size as input

In PyTorch: `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)`
"""),

        code("""\
import torch
import torch.nn as nn

print("Output size formula: floor((H + 2*padding - kernel_size) / stride) + 1")
print()

# Demonstrate with actual PyTorch convolutions
X = torch.randn(1, 1, 28, 28)   # batch=1, channels=1, H=28, W=28

configs = [
    dict(kernel_size=3, stride=1, padding=0),   # shrinks
    dict(kernel_size=3, stride=1, padding=1),   # same size
    dict(kernel_size=3, stride=2, padding=0),   # downsamples
    dict(kernel_size=3, stride=2, padding=1),   # downsamples less
    dict(kernel_size=5, stride=1, padding=2),   # larger kernel, same size
]

print(f"Input shape: {tuple(X.shape)}  (batch=1, C=1, H=28, W=28)")
print()
for cfg in configs:
    conv = nn.Conv2d(1, 8, **cfg)
    out  = conv(X)
    print(f"  kernel={cfg['kernel_size']}, stride={cfg['stride']}, padding={cfg['padding']}  "
          f"→ output shape: {tuple(out.shape)}")

print()
print("KEY: use padding='same' (or padding=kernel_size//2) to preserve spatial dimensions.")
print("Use stride=2 or MaxPool2d(2) to downsample (halve height and width).")
"""),

        # ── Part 4: Pooling ───────────────────────────────────────────────────
        md("""\
---
## Part 4: Pooling — Reducing Spatial Dimensions

After convolution, we often have large feature maps with small differences.
**Pooling** reduces the spatial size:

- **MaxPool**: take the maximum value in each patch → keeps the strongest activation
- **AvgPool**: take the average → smoother, less common
- **Global Average Pooling**: take the average of the ENTIRE feature map → 1 value per channel

MaxPool2d(2) with stride=2 halves both height and width (e.g., 28×28 → 14×14).

Pooling provides:
- **Translation invariance**: if a feature moves slightly, the pool can still capture it
- **Dimensionality reduction**: fewer parameters in subsequent layers
"""),

        code("""\
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ── Visualise what MaxPool does ──
feature_map = torch.tensor([[
    [1, 3, 2, 4],
    [5, 6, 7, 8],
    [3, 2, 1, 0],
    [1, 2, 3, 4],
]], dtype=float)  # shape: (1, 4, 4)

pool = nn.MaxPool2d(kernel_size=2, stride=2)
pooled = pool(feature_map.float())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

ax = axes[0]
im = ax.imshow(feature_map[0].numpy(), cmap='Blues')
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{feature_map[0,i,j]:.0f}',
                ha='center', va='center', fontsize=16, fontweight='bold')
# Draw pool boundaries
for i in [2]:
    ax.axhline(i - 0.5, color='crimson', linewidth=3)
for j in [2]:
    ax.axvline(j - 0.5, color='crimson', linewidth=3)
ax.set_title('Input feature map (4×4)\nRed lines = pool boundaries (2×2 regions)', fontsize=10)

ax2 = axes[1]
im2 = ax2.imshow(pooled[0].numpy(), cmap='Blues')
for i in range(2):
    for j in range(2):
        ax2.text(j, i, f'{pooled[0,i,j]:.0f}',
                ha='center', va='center', fontsize=20, fontweight='bold')
ax2.set_title('After MaxPool2d(2)\n(2×2 output — takes max of each region)', fontsize=10)

for ax in axes: ax.axis('off')
plt.tight_layout(); plt.show()

print()
print("MaxPool takes the maximum from each 2×2 region:")
print(f"  Top-left  region [[1,3],[5,6]] → max = 6")
print(f"  Top-right region [[2,4],[7,8]] → max = 8")
print(f"  Bot-left  region [[3,2],[1,2]] → max = 3")
print(f"  Bot-right region [[1,0],[3,4]] → max = 4")
print()
print("This halves both H and W: 4×4 → 2×2")
"""),

        # ── Part 5: Complete CNN ──────────────────────────────────────────────
        md("""\
---
## Part 5: A Complete CNN Architecture

The classic pattern for a CNN:

```
Input (28×28×1)
    ↓
Conv2d(1→32, 3×3, padding=1)  → ReLU  →  28×28×32
    ↓ MaxPool2d(2)
14×14×32
    ↓
Conv2d(32→64, 3×3, padding=1)  → ReLU  →  14×14×64
    ↓ MaxPool2d(2)
7×7×64
    ↓ Flatten
3136
    ↓ Linear(3136→128) → ReLU
    ↓ Linear(128→10)
    ↓ 10 class logits
```

The convolutional layers learn spatial features.
The linear layers at the end combine those features into class predictions.
"""),

        code("""\
import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Feature extraction: convolutional layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # (1,28,28) → (32,28,28)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # (32,28,28) → (32,14,14)

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # (32,14,14) → (64,14,14)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # (64,14,14) → (64,7,7)
        )

        # Classification: fully-connected layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CNN()
print(model)
print()
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")

# Trace the shapes through the network
x = torch.randn(1, 1, 28, 28)
print(f"\\nShape trace:")
print(f"  Input:              {tuple(x.shape)}")
for i, layer in enumerate(model.features):
    x = layer(x)
    print(f"  features[{i}]:        {tuple(x.shape)}   ({type(layer).__name__})")
x = model.classifier[0](x)   # flatten
print(f"  Flatten:            {tuple(x.shape)}")
"""),

        # ── Part 6: Training on MNIST ─────────────────────────────────────────
        md("""\
---
## Part 6: Training the CNN on MNIST

Let's train our CNN. We should comfortably exceed 99% test accuracy —
much better than the ~97% we achieved with the MLP.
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

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_ds  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64*7*7, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10))
    def forward(self, x): return self.classifier(self.features(x))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)
opt   = optim.Adam(model.parameters(), lr=0.001)
sched = optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
crit  = nn.CrossEntropyLoss()

train_losses, test_accs = [], []
n_epochs = 10

for epoch in range(1, n_epochs+1):
    model.train()
    epoch_loss = 0.0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        opt.zero_grad()
        loss = crit(model(X), y)
        loss.backward(); opt.step()
        epoch_loss += loss.item()
    sched.step()

    model.eval()
    with torch.no_grad():
        correct = sum((model(X.to(device)).argmax(1)==y.to(device)).sum().item()
                      for X,y in test_loader)
        test_acc = correct / len(test_ds)

    train_losses.append(epoch_loss / len(train_loader))
    test_accs.append(test_acc)
    print(f"Epoch {epoch:2d}: loss={train_losses[-1]:.4f}  test_acc={test_acc*100:.2f}%")

print(f"\\nFinal test accuracy: {test_accs[-1]*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_losses, 'steelblue', marker='o', linewidth=2)
axes[0].set_title('Training loss'); axes[0].set_xlabel('Epoch'); axes[0].grid(True, alpha=0.3)
axes[1].plot([a*100 for a in test_accs], 'seagreen', marker='s', linewidth=2)
axes[1].set_title('Test accuracy (%)'); axes[1].set_xlabel('Epoch')
axes[1].set_ylim(96, 100.5); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
"""),

        # ── Part 7: Visualise filters ─────────────────────────────────────────
        md("""\
---
## Part 7: Visualising What the Filters Learn

We can look directly at what the first-layer convolutional filters have learned.
For MNIST, they typically learn to detect oriented edges and blobs —
primitive features that the deeper layers combine into digit shapes.

This is very similar to what we know about the human visual cortex:
simple edge detectors in the early layers, complex shape detectors deeper.
"""),

        code("""\
import matplotlib.pyplot as plt
import torch

# Visualise first-layer filters
first_layer_weights = model.features[0].weight.data.cpu()  # shape: (32, 1, 3, 3)
n_filters = first_layer_weights.shape[0]

fig, axes = plt.subplots(4, 8, figsize=(14, 7))
for i, ax in enumerate(axes.ravel()):
    if i < n_filters:
        filt = first_layer_weights[i, 0].numpy()  # (3, 3)
        ax.imshow(filt, cmap='RdBu_r', vmin=-filt.abs().max(), vmax=filt.abs().max())
        ax.set_title(f'Filter {i}', fontsize=7)
    ax.axis('off')

plt.suptitle('Learned first-layer filters (3×3 each)\n'
             'Red=positive weight, Blue=negative weight', fontsize=12)
plt.tight_layout()
plt.show()
"""),

        code("""\
import matplotlib.pyplot as plt
import torchvision
import torch
import torch.nn as nn

# Visualise feature maps for one input image
model.eval()
test_image, test_label = torchvision.datasets.MNIST(
    './data', train=False, download=True,
    transform=torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,),(0.3081,))
    ]))[0]

x_in = test_image.unsqueeze(0)  # (1, 1, 28, 28)

with torch.no_grad():
    # Get feature maps after first conv block
    conv1_out = model.features[0](x_in)          # Conv
    bn1_out   = model.features[1](conv1_out)      # BN
    relu1_out = model.features[2](bn1_out)        # ReLU
    pool1_out = model.features[3](relu1_out)      # MaxPool → (1, 32, 14, 14)

fig, axes = plt.subplots(5, 8, figsize=(16, 10))

# Row 0: the original image
for ax in axes[0]:
    ax.axis('off')
axes[0, 3].imshow(test_image[0].numpy(), cmap='grey_r')
axes[0, 3].set_title(f'Input digit: {test_label}', fontsize=11)
axes[0, 3].axis('on'); axes[0, 3].set_xticks([]); axes[0, 3].set_yticks([])

# Rows 1–4: 32 feature maps
for i in range(32):
    row = i // 8 + 1
    col = i % 8
    fm  = pool1_out[0, i].numpy()
    axes[row, col].imshow(fm, cmap='viridis')
    axes[row, col].set_title(f'FM {i}', fontsize=7)
    axes[row, col].axis('off')

plt.suptitle('Feature maps after first Conv+BN+ReLU+MaxPool block (32 maps, 14×14 each)\n'
             'Each map shows what one filter detected in the input image', fontsize=12, y=1.01)
plt.tight_layout()
plt.show()
"""),

        # ── Exercises ─────────────────────────────────────────────────────────
        md("""\
---
## [ YOUR TURN ] Exercises
"""),

        md("""\
### Exercise 1: Implement manual 2D convolution

Implement `my_conv2d(image, kernel, stride=1, padding=0)` from scratch using NumPy.
Verify it matches PyTorch's `nn.Conv2d` output on a test case.

Hint: `from helpers.hints import hint; hint("10_ex1")`
"""),

        code("""\
import numpy as np
import torch
import torch.nn as nn

def my_conv2d(image, kernel, stride=1, padding=0):
    '''
    2D convolution from scratch.
    image:   (H, W) numpy array
    kernel:  (kH, kW) numpy array
    Returns: (out_H, out_W) numpy array

    out_H = floor((H + 2*padding - kH) / stride) + 1
    '''
    # YOUR CODE HERE
    pass

# Test case:
np.random.seed(42)
image  = np.random.randn(7, 7)
kernel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])  # Sobel filter

# Your output:
# my_out = my_conv2d(image, kernel, stride=1, padding=0)

# PyTorch reference:
img_t = torch.tensor(image, dtype=torch.float).unsqueeze(0).unsqueeze(0)  # (1,1,7,7)
ker_t = torch.tensor(kernel, dtype=torch.float).unsqueeze(0).unsqueeze(0) # (1,1,3,3)
torch_out = torch.nn.functional.conv2d(img_t, ker_t).squeeze().numpy()

# print(f"My output shape:     {my_out.shape}")
# print(f"PyTorch output shape:{torch_out.shape}")
# print(f"Max difference:      {np.abs(my_out - torch_out).max():.8f}  (should be ~0)")
print("Implement the convolution!")
"""),

        md("""\
### Exercise 2: Add a third convolutional block

Extend the CNN from Part 5 with a third convolutional block:
```
Conv2d(64→128, 3×3, padding=1) → BatchNorm → ReLU → MaxPool(2)
```

But wait — after three MaxPool(2) operations on a 28×28 image, what is the spatial size?
Compute it manually, then verify with PyTorch's forward pass.

Update the classifier input size accordingly and train the model.
Does the additional block improve accuracy?

Hint: `hint("10_ex2")`
"""),

        code("""\
import torch
import torch.nn as nn

class CNN3Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (1,28,28) → (32,14,14)
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            # Block 2: (32,14,14) → (64,7,7)
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            # Block 3: YOUR CODE HERE
            # What is the output spatial size after this block?
            # Hint: 28 → 14 → 7 → ???
        )
        # YOUR CODE HERE: update the Linear input size
        flat_size = ???
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(flat_size, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x): return self.classifier(self.features(x))

# Verify shapes:
# model = CNN3Block()
# x = torch.randn(1, 1, 28, 28)
# with torch.no_grad():
#     for layer in model.features:
#         x = layer(x)
#         print(f"After {type(layer).__name__:20s}: {tuple(x.shape)}")

print("Fill in the ??? placeholders!")
"""),

        md("""\
### Exercise 3: Apply the CNN to CIFAR-10

CIFAR-10 is a harder dataset: 32×32 **colour** (RGB) images in 10 categories
(plane, car, bird, cat, deer, dog, frog, horse, ship, truck).

Key differences from MNIST:
- Input channels: 3 (RGB) instead of 1 (greyscale)
- Image size: 32×32 instead of 28×28
- Task is much harder (baseline ~50%, good CNN ~80%)

Download and train your CNN. Report test accuracy.

Hint: `hint("10_ex3")`
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),   # data augmentation
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

train_ds = torchvision.datasets.CIFAR10('./data', train=True,  download=True, transform=transform_train)
test_ds  = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

class CIFAR10_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # YOUR CODE HERE:
        # Input: (3, 32, 32)  ← 3 channels (RGB)!
        # Add convolutional blocks, then a classifier head
        # Aim for >70% test accuracy with enough epochs
        pass

    def forward(self, x):
        pass

# model = CIFAR10_CNN()
# ... training loop ...

print("Build a CNN for CIFAR-10! The main change: in_channels=3 (not 1)")
print("Classes:", ['plane','car','bird','cat','deer','dog','frog','horse','ship','truck'])
"""),

        # ── Wrap-up ───────────────────────────────────────────────────────────
        md("""\
---
## Notebook 10 Complete!

You now understand the architecture that powered the deep learning revolution.

| Concept | What it does |
|---|---|
| **Conv2d** | Slides a small filter over the input; one filter = one feature detector |
| **Weight sharing** | Same filter weights used at every position → far fewer parameters |
| **Feature map** | Output of one filter applied to the entire input |
| **MaxPool2d(2)** | Halves spatial size; provides translation invariance |
| **Stride** | Controls how many pixels to shift between filter applications |
| **Padding** | Controls whether spatial size shrinks or stays the same |
| **Flatten → Linear** | After feature extraction, classify based on learned features |

**CNNs vs MLPs on images:**
- MNIST MLP: ~97%, 669K parameters
- MNIST CNN: ~99.5%, 93K parameters (7× fewer, higher accuracy)

**What comes after CNNs:**
- ResNets (skip connections — allow training 100+ layer networks)
- Transformers (self-attention — now dominating in vision AND language)
- But CNNs remain the best choice for many practical vision tasks

**Next:** Open `11_assignment.ipynb` — your final project to demonstrate mastery.
"""),
    ])
