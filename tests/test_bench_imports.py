import subprocess
import sys
import unittest
from pathlib import Path


class BenchmarkImportsTest(unittest.TestCase):
    def test_layer_selection_does_not_import_study_benchmark_or_downloads(self):
        self._check_imports(
            ["movebench.layers.selection"],
            ["movebench.study", "movebench.bench.config", "movebench.layers.download",
             "movebench.layers.download_zip", "torch", "ee"],
        )

    def test_study_and_cli_import_without_earth_engine(self):
        modules = ["movebench.study", "movebench.download_reports", "movebench.cli.main"]
        for order in (modules, list(reversed(modules))):
            with self.subTest(first=order[0]):
                code = (
                    "import importlib, sys\n"
                    "sys.modules['ee'] = None\n"
                    f"for name in {order!r}:\n"
                    "    importlib.import_module(name)\n"
                    "assert 'movebench.layers.download' not in sys.modules\n"
                )
                result = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_method_modules_do_not_import_execution(self):
        self._check_imports(
            ["movebench.models.baselines", "movebench.models.ssf",
             "movebench.models.deepssf", "movebench.models.moveformer"],
            forbidden=["movebench.bench.run"],
        )

    def test_issf_import_does_not_change_multiprocessing_sharing(self):
        code = """
from unittest.mock import patch
import torch
with patch.object(torch.multiprocessing, 'set_sharing_strategy') as sharing:
    import movebench.models.ssf
sharing.assert_not_called()
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _check_imports(self, modules, forbidden=()):
        code = (
            "import importlib, sys\n"
            f"for name in {modules!r}:\n"
            "    importlib.import_module(name)\n"
            f"assert not set({forbidden!r}).intersection(sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_input_records_do_not_import_dataset_implementations(self):
        self._check_imports(
            ["movebench.datasets.types"],
            ["torch", "movebench.datasets.step_candidates", "movebench.datasets.deepssf_gpu"],
        )

    def test_read_only_modules_do_not_import_execution(self):
        for name in ("run_state", "artifacts", "planning", "results", "report", "summary"):
            with self.subTest(module=name):
                forbidden = ["movebench.bench.run"]
                if name in {"run_state", "artifacts"}:
                    forbidden.append("movebench.bench.planning")
                self._check_imports([f"movebench.bench.{name}"], forbidden)

    def test_generic_datasets_do_not_import_deepssf_setup(self):
        self._check_imports(
            ["movebench.datasets.steps", "movebench.datasets.rasters", "movebench.datasets.step_candidates"],
            ["movebench.models.deepssf", "movebench.datasets.deepssf_gpu",
             "movebench.datasets.deepssf_wds_cache", "ee"],
        )

    def test_grid_math_does_not_import_dataset_implementations(self):
        self._check_imports(
            ["movebench.ssf_grid"],
            ["movebench.datasets.steps", "movebench.datasets.rasters", "movebench.datasets.step_candidates"],
        )

    def test_public_evaluation_does_not_import_study_or_benchmark_execution(self):
        self._check_imports(
            ["movebench.evaluation"],
            ["movebench.study", "movebench.bench.config", "movebench.bench.run",
             "movebench.bench.evaluation.runner", "movebench.features.points"],
        )

    def test_execution_and_reporting_import_in_either_order(self):
        modules = [
            "movebench.bench.results",
            "movebench.bench.run",
            "movebench.bench.report",
            "movebench.bench.summary",
            "movebench.bench.evaluation.runner",
            "movebench.evaluation",
            "movebench.datasets.steps",
            "movebench.datasets.rasters",
            "movebench.datasets.step_candidates",
            "movebench.datasets.moveformer",
            "movebench.datasets.deepssf",
            "movebench.datasets.deepssf_gpu",
            "movebench.datasets.points",
            "movebench.models.ssf",
            "movebench.models.moveformer",
            "movebench.models.deepssf",
            "movebench.ssf_grid",
            "movebench.training",
            "movebench.cli.slurm.bench",
            "movebench.cli.main",
        ]
        execution_first = [modules[1], modules[0], *modules[2:]]
        for order in (modules, execution_first, list(reversed(modules))):
            with self.subTest(first=order[0]):
                self._check_imports(order)


if __name__ == "__main__":
    unittest.main()
