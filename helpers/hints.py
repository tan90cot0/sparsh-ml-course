"""
Hints for the ML course exercises.
These are NUDGES, not full solutions. Struggle with the exercise first!

Usage:
    from helpers.hints import hint
    hint("02_ex1")   # prints the hint for notebook 02, exercise 1
"""

HINTS = {

    # ── Notebook 00: Math Warmup ──────────────────────────────────────────────

    "00_ex1": """
    HINT for 00 Ex1 (dot product):
    - Break it into steps: multiply each pair, then add them all up
    - Step 1:  w[0] * x[0] = 4.5 * 10 = 45.0
    - Step 2:  w[1] * x[1] = 3.2 *  8 = 25.6
    - Step 3:  w[2] * x[2] = -0.5 * 0 =  0.0
    - Total = 45.0 + 25.6 + 0.0 = 70.6
    - A NEGATIVE weight means: more of that feature → LOWER prediction
    - Here, more coffee → slightly lower predicted score
    """,

    "00_ex2": """
    HINT for 00 Ex2 (matrix shapes):
    - Rule: (m, n) @ (n, k) = (m, k).  Inner dimensions MUST match.
    - A (3,4) @ B (4,5):  4==4 ✓  → result is (3,5)
    - C (2,3) @ D (4,5):  3≠4  ✗  → ERROR
    - E (5,1) @ F (1,10): 1==1 ✓  → result is (5,10)
    - G (10,10) @ H (10,): 10==10 ✓ → result is (10,)
    Try them with np.random.randn() to verify.
    """,

    "00_ex3": """
    HINT for 00 Ex3 (data statistics):
    - Shape:  students.shape gives (rows, cols)
    - Mean of each column: students.mean(axis=0)  ← axis=0 means collapse rows
    - Who studied most: np.argmax(students[:, 0])  ← column 0 is hours studied
    - Normalize: (x - x.mean()) / x.std()
    - Correlation: np.corrcoef(students[:,0], students[:,2])[0,1]
      A value close to 1.0 means strong positive correlation.
    """,

    "00_ex4": """
    HINT for 00 Ex4 (shapes intuition):
    - (1000, 784) @ (784, 10) = (1000, 10)
    - Each ROW in the result is the scores for ONE image across 10 classes
    - Each COLUMN is the score for ONE class across all 1000 images
    - argmax(axis=1) on the result gives the predicted digit for each image
    """,

    # ── Notebook 01: What is ML ───────────────────────────────────────────────

    "01_ex1": """
    HINT for 01 Ex1 (dataset exploration):
    - Load with: from sklearn.datasets import load_iris; data = load_iris()
    - data.data is the feature matrix X, shape (150, 4)
    - data.target is the label vector y, shape (150,)
    - data.feature_names gives the column names
    - data.target_names gives the class names
    """,

    "01_ex2": """
    HINT for 01 Ex2 (trying different lines):
    - A line through a scatter plot is: y_pred = w * x + b
    - MSE = mean of (y_true - y_pred)^2
    - Try w values like 100, 200, 300, 400 and compute MSE for each
    - Plot y_pred as a line and the data as dots — see which line fits best
    """,

    "01_ex3": """
    HINT for 01 Ex3 (loss as a function of w):
    - Create an array of w values: w_values = np.linspace(0, 500, 100)
    - For each w, compute MSE and store it in a list
    - Plot: plt.plot(w_values, losses)
    - The minimum of this curve is where the best w is
    """,

    # ── Notebook 02: Linear Regression ───────────────────────────────────────

    "02_ex1": """
    HINT for 02 Ex1 (implement MSE):
    - MSE = (1/n) * sum((y_true - y_pred)^2)
    - In numpy: np.mean((y_true - y_pred)**2)
    - The **2 squares each element; .mean() divides by n
    """,

    "02_ex2": """
    HINT for 02 Ex2 (implement predict):
    - predict(X, w, b) should return X @ w + b
    - For 1D input: X is (n,), w is a scalar → result is (n,)
    - For multi-D: X is (n, p), w is (p,) → X @ w gives (n,) → add b
    """,

    "02_ex3": """
    HINT for 02 Ex3 (Normal Equation):
    - Formula: w = (X^T X)^(-1) X^T y
    - In numpy: w = np.linalg.inv(X.T @ X) @ X.T @ y
    - BUT: you need to add a bias column first!
    - Add a column of 1s to X: X_b = np.column_stack([np.ones(len(X)), X])
    - Then the first element of w is the bias b, rest are the weights
    """,

    "02_ex4": """
    HINT for 02 Ex4 (R² score):
    - R² = 1 - (SS_res / SS_tot)
    - SS_res = sum((y_true - y_pred)^2)    ← residual sum of squares
    - SS_tot = sum((y_true - y_mean)^2)    ← total variance in y
    - R²=1.0 means perfect fit, R²=0.0 means as good as just predicting the mean
    """,

    # ── Notebook 03: Gradient Descent ────────────────────────────────────────

    "03_ex1": """
    HINT for 03 Ex1 (derivative of MSE):
    - MSE(w) = (1/n) * sum((y - Xw)^2)
    - Derivative with respect to w:
      dMSE/dw = (-2/n) * X^T (y - Xw)
    - Or equivalently: (2/n) * X^T (Xw - y)
    - In numpy: (2/n) * X.T @ (X @ w - y)
    """,

    "03_ex2": """
    HINT for 03 Ex2 (gradient descent loop):
    - Initialize: w = np.zeros(n_features)
    - For each epoch:
        1. Compute predictions: y_pred = X @ w
        2. Compute gradient: grad = (2/n) * X.T @ (y_pred - y)
        3. Update weights: w = w - learning_rate * grad
        4. Compute and store loss: loss = MSE(y, y_pred)
    - Return w and the list of losses
    """,

    "03_ex3": """
    HINT for 03 Ex3 (learning rate comparison):
    - Too small (e.g. 0.00001): loss decreases VERY slowly, needs many epochs
    - Just right (e.g. 0.01): loss decreases smoothly and converges
    - Too large (e.g. 1.0): loss oscillates or INCREASES (diverges)
    - Plot all loss curves on the same graph with plt.plot()
    - Use different colors and a legend to distinguish them
    """,

    "03_ex4": """
    HINT for 03 Ex4 (mini-batch SGD):
    - Each epoch, shuffle the data: idx = np.random.permutation(n)
    - Split into batches of size batch_size: np.array_split(idx, n//batch_size)
    - For each batch: compute gradient ONLY on those samples, update weights
    - This is noisier than full gradient descent but much faster for large datasets
    """,

    # ── Notebook 04: Classification ───────────────────────────────────────────

    "04_ex1": """
    HINT for 04 Ex1 (sigmoid function):
    - sigmoid(z) = 1 / (1 + exp(-z))
    - In numpy: 1 / (1 + np.exp(-z))
    - sigmoid(0) = 0.5 (the boundary between 0 and 1)
    - sigmoid(very large number) → 1.0
    - sigmoid(very negative number) → 0.0
    """,

    "04_ex2": """
    HINT for 04 Ex2 (binary cross-entropy):
    - BCE = -mean(y * log(p) + (1-y) * log(1-p))
    - where y is true label (0 or 1), p is predicted probability
    - In numpy: -np.mean(y * np.log(p + 1e-8) + (1-y) * np.log(1 - p + 1e-8))
    - The 1e-8 prevents log(0) which is undefined
    """,

    "04_ex3": """
    HINT for 04 Ex3 (gradient of BCE for logistic regression):
    - The gradient of BCE w.r.t. w is surprisingly clean:
      dL/dw = (1/n) * X^T * (p - y)
    - where p = sigmoid(X @ w) are the predicted probabilities
    - This is almost the SAME as linear regression's gradient!
    - Update: w = w - learning_rate * gradient
    """,

    "04_ex4": """
    HINT for 04 Ex4 (evaluation metrics):
    - accuracy  = (TP + TN) / total
    - precision = TP / (TP + FP)  ← of things I said were positive, how many were?
    - recall    = TP / (TP + FN)  ← of all actual positives, how many did I catch?
    - confusion matrix: rows=actual, cols=predicted
    - sklearn: from sklearn.metrics import classification_report, confusion_matrix
    """,

    # ── Notebook 05: ML Workflow ──────────────────────────────────────────────

    "05_ex1": """
    HINT for 05 Ex1 (train/val/test split):
    - sklearn: from sklearn.model_selection import train_test_split
    - First split off the test set (keep it locked away):
        X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.15)
    - Then split the remainder into train and val:
        X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.176)
    - Always set random_state for reproducibility
    """,

    "05_ex2": """
    HINT for 05 Ex2 (overfitting demo):
    - Train a model with different complexities (e.g., polynomial degree or tree depth)
    - For each complexity level, record train loss AND val loss
    - Plot both on the same graph vs complexity
    - Overfitting = train loss keeps decreasing, val loss starts increasing
    - The "sweet spot" is where val loss is lowest
    """,

    "05_ex3": """
    HINT for 05 Ex3 (L2 regularization):
    - Add a penalty to the loss: L_reg = L + lambda * sum(w^2)
    - The gradient also gets a penalty: grad_reg = grad + 2 * lambda * w
    - Try lambda values: [0, 0.001, 0.01, 0.1, 1.0]
    - Plot val loss vs lambda — there will be a sweet spot
    """,

    # ── Notebook 06: Decision Trees ───────────────────────────────────────────

    "06_ex1": """
    HINT for 06 Ex1 (Gini impurity):
    - Gini(node) = 1 - sum(p_k^2) for each class k
    - p_k = fraction of samples in node that belong to class k
    - Pure node (all same class): Gini = 1 - 1^2 = 0
    - 50/50 split (2 classes): Gini = 1 - (0.5^2 + 0.5^2) = 0.5
    - In numpy: 1 - np.sum((counts/total)**2)
    """,

    "06_ex2": """
    HINT for 06 Ex2 (find best split):
    - For each feature:
        For each unique threshold value:
            Split data into left (≤ threshold) and right (> threshold)
            Compute weighted Gini of the split
    - Best split = the (feature, threshold) pair with LOWEST weighted Gini
    - Weighted Gini = (n_left/n_total)*Gini_left + (n_right/n_total)*Gini_right
    """,

    "06_ex3": """
    HINT for 06 Ex3 (decision boundary):
    - Create a meshgrid: xx, yy = np.meshgrid(np.linspace(...), np.linspace(...))
    - Predict for every point in the grid: Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    - Reshape: Z = Z.reshape(xx.shape)
    - Plot: plt.contourf(xx, yy, Z, alpha=0.4)  ← fills regions with colors
    - Then plot the actual data points on top
    """,

    "06_ex4": """
    HINT for 06 Ex4 (random forest):
    - from sklearn.ensemble import RandomForestClassifier
    - rf = RandomForestClassifier(n_estimators=100, random_state=42)
    - rf.fit(X_train, y_train)
    - Feature importance: rf.feature_importances_  ← one value per feature
    - Plot as bar chart: plt.barh(feature_names, rf.feature_importances_)
    """,

    # ── Notebook 07: Neural Networks from Scratch ─────────────────────────────

    "07_ex1": """
    HINT for 07 Ex1 (ReLU):
    - relu(z) = max(0, z)  — zero out all negatives
    - In numpy: np.maximum(0, z)
    - relu_derivative(z) = 1 if z > 0, else 0
    - In numpy: (z > 0).astype(float)
    - Plot: for z in np.linspace(-3, 3, 100), plot relu(z) and its derivative
    """,

    "07_ex2": """
    HINT for 07 Ex2 (forward pass):
    - Layer 1: Z1 = X @ W1 + b1   (linear combination)
               A1 = relu(Z1)       (activation)
    - Layer 2: Z2 = A1 @ W2 + b2  (linear combination)
               A2 = sigmoid(Z2)    (activation for binary, or softmax for multi)
    - Store intermediate values (Z1, A1, Z2, A2) — you'll need them in backward pass!
    - Return A2 as the prediction
    """,

    "07_ex3": """
    HINT for 07 Ex3 (backward pass — the hard one):
    - Work BACKWARDS from the loss to the first layer.
    - Output layer (layer 2):
        dL/dZ2 = A2 - y           (for binary cross-entropy + sigmoid, this simplifies!)
        dL/dW2 = A1.T @ dL/dZ2 / n
        dL/db2 = dL/dZ2.mean(axis=0)
        dL/dA1 = dL/dZ2 @ W2.T   (pass gradient backward through W2)
    - Hidden layer (layer 1):
        dL/dZ1 = dL/dA1 * relu_derivative(Z1)   (chain rule through activation)
        dL/dW1 = X.T @ dL/dZ1 / n
        dL/db1 = dL/dZ1.mean(axis=0)
    - Update: W = W - lr * dL/dW
    """,

    "07_ex4": """
    HINT for 07 Ex4 (XOR network):
    - XOR is [0,0]→0, [0,1]→1, [1,0]→1, [1,1]→0
    - A 1-layer network CANNOT solve XOR (not linearly separable)
    - You need at least 1 hidden layer with ≥2 neurons
    - Try: input(2) → hidden(4, relu) → output(1, sigmoid)
    - Train for ~1000 epochs with learning rate ~0.1
    - Expected: loss should drop to near 0, all 4 outputs correct
    """,

    "07_ex5": """
    HINT for 07 Ex5 (MNIST with MLP):
    - Load: from sklearn.datasets import load_digits; digits = load_digits()
    - X = digits.data / 16.0  (normalize pixel values to [0, 1])
    - y = digits.target
    - Network shape: input(64) → hidden(128, relu) → output(10, softmax)
    - Use cross-entropy loss (multi-class version)
    - Train for ~200 epochs, lr=0.01
    - Expect ~96% accuracy on the test set
    """,

    # ── Notebook 08: PyTorch ──────────────────────────────────────────────────

    "08_ex1": """
    HINT for 08 Ex1 (tensor autograd):
    - x = torch.tensor(3.0, requires_grad=True)
    - y = x**2 + 2*x + 1
    - y.backward()         ← computes dy/dx automatically
    - x.grad               ← holds the gradient (should be 2*3+2 = 8)
    """,

    "08_ex2": """
    HINT for 08 Ex2 (nn.Module MLP):
    - class MLP(nn.Module):
          def __init__(self):
              super().__init__()
              self.fc1 = nn.Linear(64, 128)
              self.fc2 = nn.Linear(128, 10)
          def forward(self, x):
              x = F.relu(self.fc1(x))
              x = self.fc2(x)
              return x
    - Loss: nn.CrossEntropyLoss() (includes softmax!)
    - Optimizer: torch.optim.Adam(model.parameters(), lr=0.001)
    """,

    "08_ex3": """
    HINT for 08 Ex3 (training loop):
    - for epoch in range(n_epochs):
          optimizer.zero_grad()  ← clear old gradients (VERY IMPORTANT)
          outputs = model(X_train)
          loss = criterion(outputs, y_train)
          loss.backward()        ← compute new gradients
          optimizer.step()       ← update weights
    - Record train loss AND val loss each epoch for plotting
    - Every 10 epochs: model.eval(); with torch.no_grad(): val_loss = ...
    """,

    "08_ex4": """
    HINT for 08 Ex4 (DataLoader):
    - from torch.utils.data import TensorDataset, DataLoader
    - dataset = TensorDataset(X_tensor, y_tensor)
    - loader = DataLoader(dataset, batch_size=64, shuffle=True)
    - for X_batch, y_batch in loader:
          # train on this batch
    - DataLoader handles shuffling and batching automatically
    """,

    # ── Notebook 09: Training Tricks ──────────────────────────────────────────

    "09_ex1": """
    HINT for 09 Ex1 (batch normalization):
    - Add nn.BatchNorm1d(n_features) AFTER the linear layer, BEFORE the activation
    - class BetterMLP(nn.Module):
          def __init__(self):
              ...
              self.bn1 = nn.BatchNorm1d(128)
          def forward(self, x):
              x = F.relu(self.bn1(self.fc1(x)))
              ...
    - With batch norm, you can often use a higher learning rate
    """,

    "09_ex2": """
    HINT for 09 Ex2 (dropout):
    - Add nn.Dropout(p=0.5) after an activation function
    - p=0.5 means 50% of neurons are randomly zeroed during training
    - IMPORTANT: call model.train() before training, model.eval() before evaluation
    - During eval, dropout is automatically disabled
    """,

    "09_ex3": """
    HINT for 09 Ex3 (early stopping):
    - Track the BEST validation loss seen so far
    - Each epoch: if val_loss < best_val_loss:
          best_val_loss = val_loss
          best_weights = copy.deepcopy(model.state_dict())
          patience_counter = 0
      else:
          patience_counter += 1
          if patience_counter >= patience: break
    - After training: model.load_state_dict(best_weights)
    """,

    # ── Notebook 10: Convolutional Nets ──────────────────────────────────────

    "10_ex1": """
    HINT for 10 Ex1 (manual convolution):
    - For each position (i,j) in the output:
        output[i,j] = sum(image[i:i+kH, j:j+kW] * kernel)
    - Use nested for loops first (slow but clear)
    - Then try to do it with np.as_strided or scipy.signal.convolve2d
    - Edge detection kernels: [[1,0,-1],[2,0,-2],[1,0,-1]] (Sobel vertical)
    """,

    "10_ex2": """
    HINT for 10 Ex2 (CNN in PyTorch):
    - class CNN(nn.Module):
          def __init__(self):
              self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
              self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
              self.pool = nn.MaxPool2d(2, 2)
              self.fc1 = nn.Linear(64*7*7, 128)
              self.fc2 = nn.Linear(128, 10)
          def forward(self, x):  # x: (batch, 1, 28, 28)
              x = self.pool(F.relu(self.conv1(x)))   # → (batch, 32, 14, 14)
              x = self.pool(F.relu(self.conv2(x)))   # → (batch, 64, 7, 7)
              x = x.view(-1, 64*7*7)                 # flatten
              x = F.relu(self.fc1(x))
              return self.fc2(x)
    """,

    "10_ex3": """
    HINT for 10 Ex3 (visualize filters):
    - weights = model.conv1.weight.data.cpu().numpy()  ← shape (32, 1, 3, 3)
    - Plot each filter as a small image:
        fig, axes = plt.subplots(4, 8)
        for i, ax in enumerate(axes.flat):
            ax.imshow(weights[i, 0], cmap='gray')
            ax.axis('off')
    - First-layer filters often look like edge detectors at different angles
    """,

    # ── Notebook 11: Assignment ───────────────────────────────────────────────

    "11_partA": """
    HINT for 11 Part A (MNIST 99%+):
    - Architecture: Conv(1→32, 3x3) → ReLU → MaxPool → Conv(32→64, 3x3) → ReLU → MaxPool
                    → Flatten → Linear(64*7*7 → 128) → ReLU → Dropout(0.5) → Linear(128→10)
    - Optimizer: Adam, lr=0.001
    - Batch size: 64
    - Epochs: 10–15 (that's all you need!)
    - Data augmentation: RandomRotation(10), RandomAffine(0, translate=(0.1,0.1))
    - With this setup you should see 99%+ on the test set
    """,

    "11_partB_tabular": """
    HINT for 11 Part B (Titanic):
    - Key features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
    - Fill missing Age with median, fill missing Embarked with mode
    - Encode Sex as 0/1, Embarked as one-hot
    - Try: RandomForestClassifier(n_estimators=200, max_depth=6)
    - 80% accuracy is very achievable with good feature engineering
    """,
}


def hint(exercise_id):
    """Print a hint for the given exercise ID."""
    h = HINTS.get(exercise_id)
    if h:
        print(h)
    else:
        available = sorted(HINTS.keys())
        print(f"No hint found for '{exercise_id}'.")
        print(f"Available hints: {available}")


if __name__ == "__main__":
    print("Available hints:")
    for key in sorted(HINTS.keys()):
        print(f"  hint('{key}')")
