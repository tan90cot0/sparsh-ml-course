from .utils import md, code, make_notebook


def notebook_11():
    return make_notebook([

        md("""\
# Notebook 11: Final Assignment

This is the capstone. No guided walkthroughs, no scaffolded hints for the main problems —
just you, the tools you've built over 10 notebooks, and a set of challenges.

This is how real ML work looks: read the problem, decide what to try,
implement it, evaluate, iterate.

**The assignment has three parts:**

- **Part A (Required):** MNIST CNN — push to ≥99% test accuracy
- **Part B (Required, choose ONE):**
  - Option 1: Tabular ML — full pipeline on real-world data
  - Option 2: Beyond MNIST — train on CIFAR-10 from scratch
  - Option 3: Autoencoder — learn compressed representations

- **Part C (Optional challenge):** Pick any extension from the list at the bottom

**Estimated time:** 3–6 hours depending on how deep you go.
Take your time. There is no deadline. Go back to earlier notebooks if you need.

**Grading yourself:** compare your results to the targets in each section.
The targets are achievable with the tools from this course.
"""),

        # ── Part A ────────────────────────────────────────────────────────────
        md("""\
---
# Part A: MNIST CNN — Reach ≥99% Test Accuracy

You've already trained an MNIST CNN in Notebook 10. Now improve it.

**Your mission:**
- Achieve ≥99.0% test accuracy
- Document every choice you made and why (add markdown cells)
- Plot: training loss, train accuracy, test accuracy vs epoch

**Things to try (not all needed — pick what makes sense):**
- Add more conv blocks
- Increase filter counts (32 → 64 → 128)
- Add BatchNorm and Dropout
- Use OneCycleLR or CosineAnnealingLR schedule
- Add data augmentation: `transforms.RandomRotation(10)`, `transforms.RandomAffine(0, shear=10)`
- Try a larger batch size (256 or 512)

**Target:** ≥99.0% test accuracy. Stretch goal: ≥99.5%.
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

# ── YOUR MODEL HERE ──
# Design a CNN that reaches ≥99% test accuracy on MNIST.
# Document your architecture choices with comments.

class YourBestMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        # YOUR ARCHITECTURE HERE
        pass

    def forward(self, x):
        # YOUR FORWARD PASS HERE
        pass

# ── YOUR DATA AUGMENTATION ──
transform_train = transforms.Compose([
    # Add augmentation here
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform_train)
test_ds  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform_test)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,  num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── YOUR TRAINING LOOP ──
# Include: optimizer, scheduler, early stopping, and evaluation
# Print epoch results and plot learning curves

print("Build your best MNIST model! Target: ≥99.0% test accuracy")
"""),

        code("""\
# ── Evaluation cell (run after training) ──

# 1. Report final test accuracy
# 2. Plot training curves (loss, train acc, test acc)
# 3. Show a confusion matrix
# 4. Show the 10 examples the model got WRONG (look at them — what did it confuse?)

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

# Example structure (fill in with your model):
# model.eval()
# all_preds, all_labels = [], []
# with torch.no_grad():
#     for X, y in test_loader:
#         X = X.to(device)
#         preds = model(X).argmax(dim=1).cpu()
#         all_preds.extend(preds.tolist())
#         all_labels.extend(y.tolist())
#
# all_preds  = np.array(all_preds)
# all_labels = np.array(all_labels)
# acc = (all_preds == all_labels).mean()
# print(f"Test accuracy: {acc*100:.2f}%")

# ── Confusion matrix ──
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# cm = confusion_matrix(all_labels, all_preds)
# ConfusionMatrixDisplay(cm, display_labels=list(range(10))).plot(cmap='Blues')
# plt.title('Confusion matrix'); plt.show()

print("Run your trained model on the test set and report results here!")
"""),

        # ── Part B: Options ───────────────────────────────────────────────────
        md("""\
---
# Part B: Choose One

Pick ONE of the three options below. Read all three first.
"""),

        # ── Option 1: Tabular ML ─────────────────────────────────────────────
        md("""\
---
## Option 1: Tabular ML — Full Pipeline on Real Data

**Dataset:** California Housing (or any dataset you find interesting)

You'll build the COMPLETE ML pipeline from raw data to final evaluation.

**Requirements:**

**1. Exploratory Data Analysis (EDA)**
- Distribution of each feature (histogram)
- Correlation matrix (heatmap)
- Target variable distribution
- At least 3 observations about the data

**2. Preprocessing**
- Handle missing values (if any)
- Encode categorical variables (if any)
- Normalise / standardise features
- Proper train/val/test split (no leakage!)

**3. Baseline**
- What does a "predict the mean" baseline achieve?

**4. Multiple Models**
Train and compare at least 3 models:
- Linear regression (or logistic regression for classification)
- Random forest
- One more of your choice

**5. Evaluation**
- RMSE and R² (regression) or accuracy/F1 (classification)
- Proper evaluation on the held-out test set
- Feature importance from the random forest

**6. Error Analysis**
- Where does the best model fail?
- What types of examples are hardest?

**Target:** beat the baseline by a significant margin; compare 3+ models.
"""),

        code("""\
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ── 1. Load data ──
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print("Dataset shape:", df.shape)
print()
print(df.describe())

# ── 2. EDA ──
# YOUR CODE HERE:
# - Histograms of all features
# - Correlation heatmap
# - Target distribution
# - Write 3+ observations about the data

# ── 3. Preprocessing ──
# YOUR CODE HERE:
# - Train/val/test split (70/15/15)
# - Normalise features (fit on train only!)

# ── 4. Baseline ──
# YOUR CODE HERE:
# - Predict mean of training y for all test samples
# - Compute RMSE and R²

# ── 5. Models ──
# YOUR CODE HERE:
# - Ridge regression
# - Random forest
# - At least one more model
# - Compare all on validation set, then evaluate best on test set

# ── 6. Analysis ──
# YOUR CODE HERE:
# - Feature importance plot
# - Scatter of actual vs predicted
# - Where does the model make the largest errors?

print("Complete the full ML pipeline!")
"""),

        # ── Option 2: CIFAR-10 ────────────────────────────────────────────────
        md("""\
---
## Option 2: CIFAR-10 — Beyond Greyscale Digits

**Dataset:** CIFAR-10 (60,000 32×32 colour images, 10 classes)

CIFAR-10 is a genuine challenge. Random chance = 10%. A naive MLP plateaus ~55%.
A good CNN can reach 80–90%.

**Requirements:**

**1. Explore the data**
- Show sample images from each class
- Visualise class distribution

**2. Baseline: MLP (no convolutions)**
- Flatten the 32×32×3 image to 3072 features
- Train an MLP
- Expected accuracy: 50–55%

**3. CNN (required)**
- At least 3 convolutional blocks
- BatchNorm and Dropout
- Data augmentation (random flips, random crop)
- Expected accuracy: 70–80% with 20+ epochs

**4. Analysis**
- Confusion matrix: which classes are confused with which?
- Show 16 examples the model got wrong

**Target:** MLP ≥ 55%; CNN ≥ 70% test accuracy.
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
%matplotlib inline

CIFAR10_CLASSES = ['plane','car','bird','cat','deer',
                   'dog','frog','horse','ship','truck']

# ── 1. Data ──
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
])

train_ds = torchvision.datasets.CIFAR10('./data', train=True,  download=True, transform=transform_train)
test_ds  = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

# ── 2. Explore ──
X_sample, y_sample = next(iter(DataLoader(train_ds, batch_size=20, shuffle=True)))
fig, axes = plt.subplots(2, 10, figsize=(18, 4))
for i, (ax, img, label) in enumerate(zip(axes.ravel(), X_sample, y_sample)):
    # Un-normalise for display
    img = img * torch.tensor([0.2023,0.1994,0.2010]).view(3,1,1) + torch.tensor([0.4914,0.4822,0.4465]).view(3,1,1)
    ax.imshow(img.permute(1,2,0).clamp(0,1))
    ax.set_title(CIFAR10_CLASSES[label], fontsize=8)
    ax.axis('off')
plt.suptitle('CIFAR-10 sample images (32×32 RGB)'); plt.tight_layout(); plt.show()

# ── 3. YOUR MLP BASELINE ──
# Train an MLP on flattened images (3072 features)

# ── 4. YOUR CNN ──
# At least 3 conv blocks, BatchNorm, Dropout, data augmentation

# ── 5. YOUR ANALYSIS ──
# Confusion matrix, wrong predictions, class-level accuracy

print("Build your CIFAR-10 models! MLP target: ≥55%. CNN target: ≥70%")
"""),

        # ── Option 3: Autoencoder ─────────────────────────────────────────────
        md("""\
---
## Option 3: Autoencoder — Learning Compressed Representations

An **autoencoder** learns to compress data into a small representation
(the latent space) and then reconstruct it from that representation.

```
Input → Encoder → Latent (bottleneck) → Decoder → Reconstruction
```

It's trained to minimise reconstruction error — no labels needed.
This makes it a form of **unsupervised learning**.

Uses:
- Dimensionality reduction (like PCA but nonlinear)
- Anomaly detection (high reconstruction error = unusual)
- Generative models (sample from the latent space)

**Requirements:**

**1. Build the autoencoder**
- Encoder: 784 → 256 → 64 → **16** (the bottleneck)
- Decoder: 16 → 64 → 256 → 784
- Use MSE reconstruction loss (no labels)
- Train on all 60,000 MNIST training images

**2. Visualise reconstructions**
- Show original vs reconstructed for 10 test images
- How much information is preserved in only 16 numbers?

**3. Explore the latent space**
- Encode all test images into their 16-d representations
- Use t-SNE or PCA to visualise them in 2D
- Colour by true digit class — do digits cluster in latent space?

**4. Interpolation**
- Pick two images of different digits (say, a 3 and a 7)
- Linearly interpolate between their latent vectors
- Decode each interpolation step — does the image morph smoothly?

**Target:** reconstruction loss ≤ 0.02 MSE; clear clustering in latent space visualisation.
"""),

        code("""\
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
%matplotlib inline

# ── Data (MNIST, no labels needed) ──
transform = transforms.Compose([
    transforms.ToTensor(),                # pixels to [0,1]
])
train_ds = torchvision.datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_ds  = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

# ── 1. Build the Autoencoder ──
class Autoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()

        # Encoder: compress 784 → latent_dim
        self.encoder = nn.Sequential(
            nn.Flatten(),
            # YOUR CODE HERE:
            # Linear(784, 256) → ReLU
            # Linear(256, 64)  → ReLU
            # Linear(64, latent_dim)
        )

        # Decoder: decompress latent_dim → 784
        self.decoder = nn.Sequential(
            # YOUR CODE HERE:
            # Linear(latent_dim, 64)  → ReLU
            # Linear(64, 256)         → ReLU
            # Linear(256, 784)        → Sigmoid (output in [0,1] for pixel values)
            # Unflatten to (1, 28, 28)
        )

    def forward(self, x):
        latent = self.encoder(x)
        recon  = self.decoder(latent)
        return recon

    def encode(self, x):
        return self.encoder(x)

# ── Training ──
# Loss: MSE between original and reconstructed image (no labels!)
# model = Autoencoder(latent_dim=16)
# opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
# crit  = nn.MSELoss()
#
# for epoch in range(20):
#     model.train()
#     epoch_loss = 0
#     for X, _ in train_loader:    # ← notice we IGNORE the labels (_)
#         opt.zero_grad()
#         recon = model(X)
#         loss  = crit(recon, X.view(X.size(0), -1))
#         loss.backward(); opt.step()
#         epoch_loss += loss.item()
#     print(f"Epoch {epoch+1}: loss = {epoch_loss/len(train_loader):.5f}")

print("Build your autoencoder!")
"""),

        code("""\
# ── 2. Visualise reconstructions ──
# model.eval()
# with torch.no_grad():
#     X_test_sample, _ = next(iter(DataLoader(test_ds, batch_size=10)))
#     recon = model(X_test_sample).view(10, 1, 28, 28)
#
# fig, axes = plt.subplots(2, 10, figsize=(16, 4))
# for i in range(10):
#     axes[0, i].imshow(X_test_sample[i, 0], cmap='grey_r')
#     axes[1, i].imshow(recon[i, 0].numpy(),   cmap='grey_r')
#     axes[0, i].set_title(f'Original', fontsize=8)
#     axes[1, i].set_title(f'Recon',    fontsize=8)
#     axes[0, i].axis('off'); axes[1, i].axis('off')
# plt.suptitle('Autoencoder: original (top) vs reconstruction (bottom)')
# plt.tight_layout(); plt.show()

print("Visualise reconstructions after training!")
"""),

        code("""\
# ── 3. Latent space visualisation ──
# Encode ALL test images into latent vectors
# Then use t-SNE to project to 2D and colour by digit label

# from sklearn.manifold import TSNE
#
# model.eval()
# latents, labels_all = [], []
# with torch.no_grad():
#     for X, y in test_loader:
#         z = model.encode(X)
#         latents.append(z.numpy())
#         labels_all.append(y.numpy())
#
# latents = np.vstack(latents)
# labels_all = np.concatenate(labels_all)
#
# # t-SNE on first 2000 points (faster)
# tsne = TSNE(n_components=2, random_state=42)
# z2d = tsne.fit_transform(latents[:2000])
# labels_sub = labels_all[:2000]
#
# plt.figure(figsize=(10, 8))
# scatter = plt.scatter(z2d[:, 0], z2d[:, 1],
#                       c=labels_sub, cmap='tab10', s=15, alpha=0.7)
# plt.colorbar(scatter, ticks=range(10), label='Digit class')
# plt.title('t-SNE of autoencoder latent space\n(coloured by true digit class)')
# plt.tight_layout(); plt.show()

print("Explore the latent space!")
"""),

        code("""\
# ── 4. Interpolation between two digits ──
# Find one example of digit 3 and one of digit 7
# Linearly interpolate between their latent vectors
# Decode each interpolated latent and display the images

# test_data_raw = [(X, y) for X, y in DataLoader(test_ds, batch_size=1)]
# x3 = [x for x, y in test_data_raw if y.item() == 3][0]
# x7 = [x for x, y in test_data_raw if y.item() == 7][0]
#
# model.eval()
# with torch.no_grad():
#     z3 = model.encode(x3)
#     z7 = model.encode(x7)
#
# steps = 10
# fig, axes = plt.subplots(1, steps, figsize=(18, 2))
# for i, t in enumerate(np.linspace(0, 1, steps)):
#     z_interp = (1-t)*z3 + t*z7           # linear interpolation
#     recon = model.decoder(z_interp).view(28, 28).numpy()
#     axes[i].imshow(recon, cmap='grey_r')
#     axes[i].set_title(f't={t:.1f}', fontsize=8)
#     axes[i].axis('off')
# plt.suptitle('Interpolating from digit 3 to digit 7 through latent space')
# plt.tight_layout(); plt.show()

print("Show the smooth interpolation between digits!")
"""),

        # ── Part C: Optional Extensions ───────────────────────────────────────
        md("""\
---
# Part C: Optional Extensions (Challenge)

If you finish Part A and Part B, pick any of these extensions:

---

**C1: Residual connections (ResNet-style)**
Add a skip connection to your CNN:
```python
class ResBlock(nn.Module):
    def forward(self, x):
        return x + self.conv(x)   # identity shortcut
```
Train a 6-layer ResNet on CIFAR-10. Do skip connections help training?

---

**C2: Learning rate finder**
Implement the learning rate range test:
- Start with lr=1e-7 and increase it exponentially over 100 steps
- Plot loss vs learning rate
- The best learning rate is just before the loss starts exploding
- This technique is from the paper "Cyclical Learning Rates" by Leslie Smith

---

**C3: Class Activation Maps (CAM)**
After training your CIFAR-10 CNN, use the final convolutional feature maps
to produce a heatmap of "where the model looked" to make its prediction.
This is a basic version of gradient-weighted CAM (Grad-CAM).

---

**C4: Variational Autoencoder (VAE)**
Upgrade your autoencoder to a VAE:
- The encoder outputs a mean μ and log-variance log(σ²), not a fixed vector
- Sample z ~ N(μ, σ²) using the reparameterisation trick: z = μ + σ × ε, ε ~ N(0,1)
- Add KL divergence to the loss: L = reconstruction + KL(q(z|x) || N(0,1))
- After training, generate NEW digits by sampling z ~ N(0,1) and decoding it

---

Pick whatever excites you most. These are genuinely challenging — they require
reading documentation, possibly looking at papers, and debugging difficult code.
That's real ML engineering.
"""),

        code("""\
# ── Part C: Your chosen extension ──

# Write your extension here. Document your approach with markdown cells above each code cell.
# For each extension, include:
# 1. A brief explanation of why this works
# 2. Your implementation
# 3. Results / visualisations
# 4. What you observed / learned

print("Choose your extension and implement it here!")
"""),

        # ── Final reflection ──────────────────────────────────────────────────
        md("""\
---
# Course Complete!

You've made it through the entire course.

**What you can do now:**

- Implement linear and logistic regression from scratch with gradient descent
- Understand the bias-variance tradeoff and how to diagnose overfitting
- Build decision trees and random forests
- Train neural networks from scratch using only NumPy
- Use PyTorch to build MLPs and CNNs, apply BatchNorm, Dropout, LR scheduling
- Run a complete ML pipeline from raw data to final evaluation
- Interpret what your models have learned (feature importance, filter visualisation, latent space)

**Where to go next:**

| Topic | Resource |
|---|---|
| **Transformers / Attention** | "Attention Is All You Need" (paper) + Andrej Karpathy's nanoGPT |
| **Reinforcement learning** | Spinning Up in Deep RL (OpenAI) |
| **NLP** | Hugging Face course (free) |
| **Production ML** | Made With ML (MLOps) |
| **Math depth** | "Mathematics for Machine Learning" (Deisenroth et al., free PDF) |
| **Research papers** | Papers with Code (paperswithcode.com) |

**One final thought:**
The most important thing you've learned is not any specific technique.
It's the ability to read a problem, decide what the right tool is,
implement it from scratch, and evaluate it honestly.

That ability transfers to every new model and every new dataset you'll encounter.
"""),
    ])
