import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell


def md(source):
    return new_markdown_cell(source)


def code(source):
    return new_code_cell(source)


def make_notebook(cells):
    nb = new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "version": "3.9.0",
        },
    }
    return nb
