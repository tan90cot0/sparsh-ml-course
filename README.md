# Machine Learning from Scratch

A hands-on course that takes you from zero math/ML knowledge to building
a handwritten digit classifier that achieves 99%+ accuracy — understanding
every single step along the way.

No shortcuts. No black boxes. Everything from scratch first, then with libraries.

---

## What You Will Build

By the end of this course, you will have built a neural network that:
- Takes a 28×28 pixel image of a handwritten digit
- Classifies it as one of 10 digits (0–9)
- Achieves over 99% accuracy on images it has never seen
- Was built by YOU, from the ground up

Along the way, you will understand *why* every technique works — not just how to use it.

---

## Course Structure

| Notebook | Topic | Time |
|---|---|---|
| 00_math_warmup | Vectors, matrices, NumPy — the language of ML | ~60–90 min |
| 01_what_is_ml | The big picture: data, models, loss, training | ~45 min |
| 02_linear_regression | Your first model, built from scratch | ~90 min |
| 03_gradient_descent | How models actually learn | ~90 min |
| 04_classification | When the answer is a category, not a number | ~90 min |
| 05_the_ml_workflow | How to build ML systems that actually work | ~60 min |
| 06_decision_trees | A completely different kind of model | ~75 min |
| 07_neural_networks_scratch | Deep learning from raw numpy | ~2 hours |
| 08_neural_networks_pytorch | The same network, 10× less code | ~90 min |
| 09_training_tricks | The techniques that make networks actually train | ~60 min |
| 10_convolutional_nets | Why images need their own special architecture | ~90 min |
| 11_assignment | Build it yourself, end to end | ~3–4 hours |

**Total: ~15–20 hours** — take it at your own pace. There is no rush.

---

## Setup Instructions

### Step 1: Make sure Python is installed

```
python --version
```

You need Python 3.9 or higher.

### Step 2: Create a virtual environment (recommended)

```
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.venv\Scripts\activate         # Windows
```

### Step 3: Install dependencies

```
pip install -r requirements.txt
```

### Step 4: Verify your setup

```
python helpers/setup_check.py
```

Everything green = you are ready.

### Step 5: Generate the notebooks

```
python create_course.py
```

This creates all 12 notebook files in the current directory.

### Step 6: Launch Jupyter

```
jupyter notebook
```

A browser window will open. Start with `00_math_warmup.ipynb`.

---

## How to Use the Notebooks

- **Read** every explanation cell — they are not filler, they are the course
- **Run** code cells with `Shift + Enter` — always run them in order
- **Never skip** a cell — each one builds on the last
- **Do** the `[ YOUR TURN ]` exercises — that's where the learning happens
- **Get stuck?** Run `from helpers.hints import hint; hint("NB_EX")` for a nudge

---

## A Note on Libraries

This course intentionally builds things from scratch BEFORE introducing libraries.
You will implement linear regression before using sklearn.
You will implement backpropagation before using PyTorch.

This is deliberate. If you understand how it works from scratch,
the library is just a convenience — not a mystery.
