"""Dependency-free tests: python -m unittest discover -s tests -v."""
import ast
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from code_paths import automatic_code_path, run_with_code_path


def branching(value):
    return 1 if value > 0 else 1


def looping(count):
    for _ in range(count):
        pass
    return 1


def raises():
    raise ValueError("original failure")


class CodePathTests(unittest.TestCase):
    def test_same_path_different_values(self):
        self.assertEqual(run_with_code_path(branching, 1), run_with_code_path(branching, 2))

    def test_distinct_branches_same_result(self):
        positive, left = run_with_code_path(branching, 1)
        negative, right = run_with_code_path(branching, -1)
        self.assertEqual(positive, negative)
        self.assertNotEqual(left, right)

    def test_loop_order_and_count_are_recorded(self):
        self.assertNotEqual(run_with_code_path(looping, 2)[1], run_with_code_path(looping, 3)[1])

    def test_exception_propagates_and_restores_trace(self):
        with self.assertRaisesRegex(ValueError, "original failure"):
            run_with_code_path(raises)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(run_with_code_path(branching, 1)[0], 1)

    def test_existing_instrumentation_is_preserved(self):
        def existing(frame, event, arg):
            return existing
        sys.settrace(existing)
        try:
            with self.assertRaisesRegex(RuntimeError, "active trace"):
                run_with_code_path(branching, 1)
            self.assertIs(sys.gettrace(), existing)
        finally:
            sys.settrace(None)

    def test_decorator_preserves_fields_and_original_dict(self):
        original = {"heuristic_value": 3, "code_path_num": "legacy"}
        @automatic_code_path
        def heuristic():
            return original
        result = heuristic()
        self.assertEqual(result["heuristic_value"], 3)
        self.assertEqual(original["code_path_num"], "legacy")
        self.assertTrue(result["code_path_num"].startswith("python-path-v1:"))
        self.assertEqual(heuristic.__name__, "heuristic")

    def test_rejects_deferred_and_native_functions(self):
        async def deferred():
            return 1
        def generator():
            yield 1
        for function in (deferred, generator, len):
            with self.assertRaises(TypeError):
                run_with_code_path(function)

    def test_threads_are_independent(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda v: run_with_code_path(branching, v), [1, -1, 2]))
        self.assertEqual(results[0], results[2])
        self.assertNotEqual(results[0][1], results[1][1])

    def test_hash_seed_does_not_change_identity(self):
        import os
        script = "from code_paths import run_with_code_path; exec('def f(x):\\n return 1 if x else 1'); print(run_with_code_path(f, True)[1])"
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        outputs = [subprocess.check_output([sys.executable, "-c", script], env={**env, "PYTHONHASHSEED": seed}, text=True).strip() for seed in ("1", "2")]
        self.assertEqual(*outputs)

    def test_paths_do_not_depend_on_checkout_location(self):
        results = []
        for folder in ("first", "second"):
            with tempfile.TemporaryDirectory(prefix=folder) as directory:
                file = Path(directory) / "heuristic.py"
                file.write_text("def f(x):\n return 1 if x else 1\n", encoding="utf-8")
                spec = importlib.util.spec_from_file_location("fixture", file)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                results.append(run_with_code_path(module.f, True))
        self.assertEqual(*results)

    def test_knapsack_integration_without_optional_solvers(self):
        # Execute real upstream heuristic and adapter ASTs without importing
        # unrelated solver/ML dependencies; no replacement heuristic is used.
        path = ROOT / "src/problems/programs_knapsack.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        greedy = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "greedy_knapsack")
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KnapsackProblem")
        adapter = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "compute_heuristic_value")
        namespace = {"SCALE_FACTOR": 100000, "run_with_code_path": run_with_code_path}
        exec(compile(ast.Module(body=[greedy, adapter], type_ignores=[]), str(path), "exec"), namespace)
        class Context:
            problem_config = {}
            num_compute_heuristic_value_called = 0
        context = Context()
        args = {"values": [6, 4, 2], "weights": [3, 4, 2], "capacity": 5}
        old = namespace["compute_heuristic_value"](context, args)
        context.problem_config = {"automatic_code_paths": True}
        new = namespace["compute_heuristic_value"](context, args)
        self.assertTrue(new["code_path_num"].startswith("python-path-v1:"))
        self.assertEqual({k:v for k,v in old.items() if k != "code_path_num"}, {k:v for k,v in new.items() if k != "code_path_num"})
        self.assertEqual(json.loads(json.dumps(new)), new)


if __name__ == "__main__":
    unittest.main()
