"""Loads the definitions of a notebook as a module (cells tagged "run" are skipped)."""
import json
import sys
import types
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parent.parent / "Notebooks"


def load_notebook(name):
    module = types.ModuleType("notebook_" + name)
    sys.modules[module.__name__] = module
    cells = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] == "code" and "run" not in cell["metadata"].get("tags", []):
            exec(compile("".join(cell["source"]), name, "exec"), module.__dict__)
    return module
