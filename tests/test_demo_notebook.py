import ast
import json
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

_NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def test_demo_notebook_has_clean_outputs_and_available_hwil_imports():
    notebook = json.loads((_NOTEBOOKS / "demo_colab.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell["outputs"] == []
        assert cell["execution_count"] is None

    sources = ["".join(cell["source"]) for cell in code_cells]
    sources.append((_NOTEBOOKS / "demo_colab.py").read_text(encoding="utf-8"))
    for source in sources:
        for statement in ast.walk(ast.parse(source)):
            if isinstance(statement, ast.Import):
                for name in statement.names:
                    if name.name == "hwil" or name.name.startswith("hwil."):
                        import_module(name.name)
            elif isinstance(statement, ast.ImportFrom):
                module = statement.module or ""
                if module != "hwil" and not module.startswith("hwil."):
                    continue
                if module == "hwil.language" and find_spec(module) is None:
                    continue
                loaded = import_module(module)
                for name in statement.names:
                    assert hasattr(loaded, name.name), f"{module}.{name.name} does not exist"
