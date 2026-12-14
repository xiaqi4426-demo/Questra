"""Guard the direction of imports between the four engineering packages."""
import ast
from pathlib import Path


def test_engineering_packages_import_only_lower_layers():
    src = Path(__file__).resolve().parents[1] / "src"
    layers = ("questra_core", "questra_sampling", "questra_training", "questra_evaluation")
    violations = []
    for level, package in enumerate(layers):
        higher_layers = layers[level + 1:]
        for path in sorted((src / package).rglob("*.py")):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    if module.split(".", 1)[0] in higher_layers:
                        violations.append(f"{path.relative_to(src)}:{node.lineno} imports {module}")
    assert not violations, "\n".join(violations)
