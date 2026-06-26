#!/usr/bin/env python3
"""
Course Generator: "Machine Learning from Scratch"

Run this once to create all notebooks:
    python create_course.py

Then launch Jupyter:
    jupyter notebook
"""

import os
import nbformat

# Import each notebook definition
from notebooks.nb_00 import notebook_00
from notebooks.nb_01 import notebook_01
from notebooks.nb_02 import notebook_02
from notebooks.nb_03 import notebook_03
from notebooks.nb_04 import notebook_04
from notebooks.nb_05 import notebook_05
from notebooks.nb_06 import notebook_06
from notebooks.nb_07 import notebook_07
from notebooks.nb_08 import notebook_08
from notebooks.nb_09 import notebook_09
from notebooks.nb_10 import notebook_10
from notebooks.nb_11 import notebook_11


def main():
    notebooks = {
        "00_math_warmup.ipynb":              notebook_00(),
        "01_what_is_ml.ipynb":               notebook_01(),
        "02_linear_regression.ipynb":        notebook_02(),
        "03_gradient_descent.ipynb":         notebook_03(),
        "04_classification.ipynb":           notebook_04(),
        "05_the_ml_workflow.ipynb":          notebook_05(),
        "06_decision_trees.ipynb":           notebook_06(),
        "07_neural_networks_scratch.ipynb":  notebook_07(),
        "08_neural_networks_pytorch.ipynb":  notebook_08(),
        "09_training_tricks.ipynb":          notebook_09(),
        "10_convolutional_nets.ipynb":       notebook_10(),
        "11_assignment.ipynb":               notebook_11(),
    }

    output_dir = os.path.dirname(os.path.abspath(__file__))
    print("Generating course notebooks...")
    print()

    for filename, nb in notebooks.items():
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"  Created: {filename}")

    print()
    print("All 12 notebooks created!")
    print()
    print("Next steps:")
    print("  1. Run:  python helpers/setup_check.py")
    print("  2. Run:  jupyter notebook")
    print("  3. Open: 00_math_warmup.ipynb")


if __name__ == "__main__":
    main()
