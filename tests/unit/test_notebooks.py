"""The shipped notebooks: valid, and calling an API that exists."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[2] / "notebooks").glob("*.ipynb"))


def test_there_is_at_least_one_notebook():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_json_with_cells(path):
    document = json.loads(path.read_text())
    assert document["nbformat"] == 4
    assert document["cells"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_code_cell_parses(path):
    document = json.loads(path.read_text())
    for position, cell in enumerate(document["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            ast.parse(source)
        except SyntaxError as exc:
            pytest.fail(f"cell {position} of {path.name} does not parse: {exc}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_names_imported_from_mobato_exist(path):
    """A notebook referring to a function that was renamed is dead on arrival."""
    import importlib

    document = json.loads(path.read_text())
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith("mobato"):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    assert hasattr(module, "__all__"), node.module
                    continue
                if hasattr(module, alias.name):
                    continue
                # `from mobato import viz` is a submodule import: legal, but
                # not an attribute until something imports it.
                try:
                    importlib.import_module(f"{node.module}.{alias.name}")
                except ImportError:
                    pytest.fail(
                        f"{node.module} has no {alias.name!r}, referenced by "
                        f"{path.name}")
