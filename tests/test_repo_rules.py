"""Repository rules that used to be prose in AGENTS.md, checked statically.

Each test names the rule it enforces. Ratchets (`*_ALLOWED`) list the code that
broke a rule before the rule was checked: the count may only go down, and an
entry must be removed once its file is fixed.
"""

import ast
import json
import re
import subprocess
import tomllib
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ANALYSES = SRC / "thesis/ephys/analyses"
TOOLS = SRC / "thesis/ephys/tools"

# Prose beyond these belongs in Notion, not in the repository.
MARKDOWN_ALLOWED = {"README.md", "AGENTS.md", "CLAUDE.md"}
README_MAX_BYTES = 600
AGENTS_MAX_BYTES = 400
# The labeled fields of a runnable analysis docstring (unit selection = Units).
DESIGN_FIELDS = (
    "Comparison",
    "Units",
    "Baseline",
    "Alignment",
    "Exclusions",
    "Sampling unit",
)

# Figures go through `thesis.plotting.save_figure` (SVG, figure checks).
SAVEFIG_ALLOWED = {
    "thesis/plotting.py": 1,
    "thesis/ephys/analyses/tracked_movement.py": 1,
    "thesis/ephys/analyses/glm/history_ablation_summary.py": 1,
    "thesis/ephys/analyses/glm/raw_video_kernels.py": 1,
    "thesis/ephys/analyses/glm/side_preference.py": 1,
    "thesis/ephys/analyses/glm/lean_checks.py": 1,
    "thesis/ephys/analyses/glm/cap_sensitivity.py": 1,
    "thesis/ephys/analyses/glm/residual_timing.py": 2,
    "thesis/ephys/analyses/glm/dynamics.py": 1,
    "thesis/ephys/analyses/glm/raw_video_full.py": 1,
    "thesis/ephys/analyses/glm/short_history_summary.py": 1,
    "thesis/ephys/analyses/glm/raw_video_trust.py": 1,
    "thesis/ephys/analyses/glm/raw_video_test.py": 2,
    "thesis/ephys/analyses/glm/conditional_dispersion.py": 2,
    "thesis/ephys/analyses/glm/history_sensitivity.py": 1,
    "thesis/ephys/analyses/glm/poisson_gof.py": 2,
    "thesis/ephys/analyses/glm/calibration_dynamics.py": 1,
    "thesis/ephys/analyses/glm/fano.py": 2,
    "thesis/ephys/analyses/double_peaks.py": 1,
    "thesis/ephys/analyses/double_peak_candidates.py": 1,
    "thesis/ephys/analyses/unit_tracking.py": 2,
    "thesis/ephys/tools/survey_imro.py": 1,
}
# Label series directly in their color instead of a legend.
LEGEND_ALLOWED = {
    "thesis/ephys/analyses/glm/lean_collinearity.py": 1,
    "thesis/ephys/analyses/glm/recovery_term.py": 1,
}
GUI_MODULES = ("pyqtgraph", "PySide6", "PyQt5", "PyQt6")
LOCAL_PATH = re.compile(
    r"(/Users/\w|/home/\w|/mnt/\w|/Volumes/\w|\b[A-Za-z]:\\\\|[\"']~/|\.\./\w)"
)
TEXT_SUFFIXES = {".py", ".pyi", ".ipynb", ".toml", ".yml", ".yaml", ".md", ".cfg"}


def tracked_files() -> list[Path]:
    names = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [ROOT / name for name in names if (ROOT / name).exists()]


def source_modules() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def method_calls(name: str) -> Counter:
    """Count the calls `<anything>.<name>(...)` in each source module."""
    counts = Counter()
    for path in source_modules():
        for node in ast.walk(parse(path)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == name
            ):
                counts[path.relative_to(SRC).as_posix()] += 1
    return counts


def top_level_functions(path: Path) -> set[str]:
    return {n.name for n in parse(path).body if isinstance(n, ast.FunctionDef)}


class RepositoryRulesTest(unittest.TestCase):
    def assertRatchet(self, counts: Counter, allowed: dict, rule: str):
        for name, count in counts.items():
            self.assertLessEqual(
                count, allowed.get(name, 0), f"{name}: {rule} ({count} calls)"
            )
        for name, count in allowed.items():
            self.assertEqual(
                counts.get(name, 0),
                count,
                f"{name} has fewer calls now: lower its entry in the ratchet",
            )

    def test_prose_lives_in_notion(self):
        """Keep code and a minimal README here; procedures and results go to Notion."""
        markdown = {
            p.relative_to(ROOT).as_posix() for p in tracked_files() if p.suffix == ".md"
        }
        self.assertLessEqual(markdown, MARKDOWN_ALLOWED)
        self.assertLessEqual((ROOT / "README.md").stat().st_size, README_MAX_BYTES)
        self.assertLessEqual((ROOT / "AGENTS.md").stat().st_size, AGENTS_MAX_BYTES)
        self.assertEqual(
            (ROOT / "CLAUDE.md").read_text().strip().splitlines()[-1], "@AGENTS.md"
        )

    def test_no_empty_domain_folders(self):
        """Every package under src/ has a module with code, not only __init__.py."""
        for folder in [SRC / "thesis", *SRC.glob("thesis/**/")]:
            if not folder.is_dir() or folder.name == "__pycache__":
                continue
            modules = [p for p in folder.rglob("*.py") if p.name != "__init__.py"]
            self.assertTrue(modules, f"{folder.relative_to(ROOT)} has no module")

    def test_scripts_resolve(self):
        """Every `[project.scripts]` entry names a function that exists."""
        scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
            "scripts"
        ]
        for name, target in scripts.items():
            module, function = target.split(":")
            path = SRC / (module.replace(".", "/") + ".py")
            self.assertTrue(path.exists(), f"script {name}: no {path}")
            self.assertIn(function, top_level_functions(path), f"script {name}")

    def test_interactive_entry_points_live_in_tools(self):
        """GUI code is in ephys/tools/, and every tool has a `main`."""
        for path in source_modules():
            imports = {
                alias.name.split(".")[0]
                for node in ast.walk(parse(path))
                if isinstance(node, ast.Import | ast.ImportFrom)
                for alias in (
                    node.names
                    if isinstance(node, ast.Import)
                    else [ast.alias(node.module or "")]
                )
            }
            if imports & set(GUI_MODULES):
                self.assertTrue(path.is_relative_to(TOOLS), f"GUI import in {path}")
        for path in TOOLS.glob("*.py"):
            if path.name != "__init__.py":
                self.assertIn("main", top_level_functions(path), f"{path} has no main")

    def test_no_machine_local_paths(self):
        """No absolute or sibling-checkout paths in tracked text files."""
        for path in tracked_files():
            if path.suffix not in TEXT_SUFFIXES:
                continue
            text = path.read_text()
            if path.suffix == ".ipynb":  # the code, not the stored outputs
                cells = json.loads(text)["cells"]
                text = "\n".join("".join(cell["source"]) for cell in cells)
            for number, line in enumerate(text.splitlines(), 1):
                self.assertIsNone(
                    LOCAL_PATH.search(line),
                    f"{path.relative_to(ROOT)}:{number}: machine-local path",
                )

    def test_no_sibling_checkout_dependencies(self):
        """Dependencies come from indexes or pinned git revisions, not local paths."""
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        for name, source in project["tool"]["uv"].get("sources", {}).items():
            self.assertNotIn("path", source, f"{name} is a local checkout")
            self.assertIn("rev", source, f"{name} is not pinned to a revision")
        for path in source_modules():
            self.assertNotIn("sys.path", path.read_text(), f"{path} edits sys.path")

    def test_runnable_analyses_state_their_design(self):
        """A runnable analysis states its design in labeled docstring fields.

        Each field is a line `<Label>: ...` (optionally a `- ` bullet); write
        `Baseline: none` when there is none. Older modules are listed in
        `legacy_analysis_docstrings.txt` until their docstrings are updated.
        """
        legacy = {
            line
            for line in (ROOT / "tests/legacy_analysis_docstrings.txt")
            .read_text()
            .splitlines()
            if line and not line.startswith("#")
        }
        runnable = set()
        for path in ANALYSES.rglob("*.py"):
            if "__main__" not in path.read_text():
                continue
            name = path.relative_to(SRC).as_posix()
            runnable.add(name)
            docstring = ast.get_docstring(parse(path)) or ""
            self.assertGreaterEqual(len(docstring), 200, f"{name} docstring")
            missing = [
                label
                for label in DESIGN_FIELDS
                if not re.search(rf"^\s*(-\s*)?{label}\s*:", docstring, re.M | re.I)
            ]
            if name in legacy:
                self.assertTrue(
                    missing, f"{name} has every field: remove it from the legacy list"
                )
            else:
                self.assertFalse(missing, f"{name} docstring lacks fields {missing}")
        self.assertLessEqual(legacy, runnable, "legacy list names missing modules")

    def test_no_overall_figure_title(self):
        self.assertEqual(method_calls("suptitle"), Counter())

    def test_spines_stay_at_default_positions(self):
        for path in source_modules():
            self.assertNotRegex(
                path.read_text(), r"spines\[.*\]\.set_position", str(path)
            )

    def test_series_are_labeled_directly(self):
        self.assertRatchet(
            method_calls("legend"), LEGEND_ALLOWED, "label series directly"
        )

    def test_figures_are_saved_with_save_figure(self):
        self.assertRatchet(
            method_calls("savefig"), SAVEFIG_ALLOWED, "use plotting.save_figure"
        )


if __name__ == "__main__":
    unittest.main()
