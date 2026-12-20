"""共享接口 v1、CLI 与命令预览测试。"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import offload_rows, repo_data_root, write_offload_csv

from optimizer import cli, commands
from optimizer.api import recommend


class ApiValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_offload_csv(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_success_shape_and_json_serializable(self):
        result = recommend(
            {"version": 1, "objective": "decode", "budget_mib": 610},
            data_root=self.root,
        )
        self.assertEqual(result["version"], 1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["config"]["ngl"], 24)
        self.assertEqual(result["config"]["backend"], "cuda")
        self.assertEqual(result["source"], "offload-20261220-200939/runs.csv")
        self.assertIn("24 层", result["reason"])
        self.assertEqual(json.loads(json.dumps(result, ensure_ascii=False)), result)

    def test_budget_zero_returns_cpu(self):
        result = recommend(
            {"version": 1, "objective": "prompt", "budget_mib": 0},
            data_root=self.root,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(
            (result["config"]["backend"], result["config"]["ngl"], result["metrics"]["gpu_delta_mib"]),
            ("cpu", 0, 0),
        )

    def test_rejects_invalid_types_and_values(self):
        base = {"version": 1, "objective": "decode", "budget_mib": 1400}
        bad_requests = [
            None,
            [],
            {**base, "budget_mib": -1},
            {**base, "budget_mib": True},
            {**base, "budget_mib": False},
            {**base, "budget_mib": 1400.0},
            {**base, "budget_mib": 1400.5},
            {**base, "budget_mib": "1400"},
            {**base, "version": 2},
            {**base, "version": True},
            {**base, "version": "1"},
            {**base, "objective": "speed"},
            {**base, "objective": 1},
            {k: v for k, v in base.items() if k != "objective"},
            {**base, "extra": 1},
        ]
        for request in bad_requests:
            with self.subTest(request=request):
                result = recommend(request, data_root=self.root)
                self.assertFalse(result["ok"])
                self.assertEqual(result["version"], 1)
                self.assertEqual(result["error"]["code"], "INVALID_REQUEST")
                self.assertTrue(result["error"]["message"])
                self.assertNotIn("config", result)
                json.dumps(result, ensure_ascii=False)

    def test_data_missing_and_invalid(self):
        result = recommend(
            {"version": 1, "objective": "decode", "budget_mib": 0},
            data_root=self.root / "nope",
        )
        self.assertEqual(result["error"]["code"], "DATA_MISSING")

        rows = offload_rows()
        rows.pop()
        write_offload_csv(self.root, rows)
        result = recommend(
            {"version": 1, "objective": "decode", "budget_mib": 0},
            data_root=self.root,
        )
        self.assertEqual(result["error"]["code"], "DATA_INVALID")

    def test_accepts_string_data_root(self):
        result = recommend(
            {"version": 1, "objective": "decode", "budget_mib": 105},
            data_root=str(self.root),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["config"]["ngl"], 4)


class CommandPreviewTests(unittest.TestCase):
    def test_24_layer_exact_command(self):
        self.assertEqual(
            commands.build_bench_command(24),
            [
                "cuda124/llama-bench.exe", "-m", "gguf17/Q4_K_M.gguf",
                "-dev", "CUDA0", "-ngl", "24", "-t", "8", "-p", "256",
                "-n", "64", "-r", "3", "-o", "json",
            ],
        )

    def test_zero_layer_uses_cpu_device(self):
        cmd = commands.build_bench_command(0)
        self.assertEqual(cmd[cmd.index("-dev") + 1], "none")
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "0")

    def test_invalid_command_arguments(self):
        for bad in (-1, 30, True, 1.0, "24"):
            with self.subTest(ngl=bad):
                with self.assertRaises(ValueError):
                    commands.build_bench_command(bad)
        with self.assertRaises(ValueError):
            commands.build_bench_command(24, threads=0)


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_offload_csv(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_stdout_is_pure_json_and_table_on_stderr(self):
        code, out, err = self._run(
            ["--data-root", str(self.root), "--objective", "decode", "--budget-mib", "610", "--table"]
        )
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["config"]["ngl"], 24)
        self.assertIn("被排除", err)
        self.assertIn("超出预算", err)
        self.assertIn('"-ngl", "24"', err)
        self.assertNotIn("被排除", out)

    def test_error_exit_code_and_json(self):
        code, out, _ = self._run(
            ["--data-root", str(self.root), "--objective", "decode", "--budget-mib", "-1"]
        )
        self.assertEqual(code, 1)
        parsed = json.loads(out)
        self.assertEqual(parsed["error"]["code"], "INVALID_REQUEST")


class RealApiAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = repo_data_root()
        if cls.root is None:
            raise unittest.SkipTest("未找到资料仓库 data/，跳过真实数据验收测试")

    def test_all_acceptance_inputs(self):
        expected = [
            ({"version": 1, "objective": "decode", "budget_mib": 0}, "cpu", 0),
            ({"version": 1, "objective": "decode", "budget_mib": 1024}, "cuda", 8),
            ({"version": 1, "objective": "decode", "budget_mib": 1380}, "cuda", 20),
            ({"version": 1, "objective": "decode", "budget_mib": 1381}, "cuda", 24),
            ({"version": 1, "objective": "decode", "budget_mib": 1400}, "cuda", 24),
            ({"version": 1, "objective": "prompt", "budget_mib": 1536}, "cuda", 29),
        ]
        for request, backend, ngl in expected:
            with self.subTest(request=request):
                result = recommend(request, data_root=self.root)
                self.assertTrue(result["ok"])
                self.assertEqual(result["config"]["backend"], backend)
                self.assertEqual(result["config"]["ngl"], ngl)

    def test_shared_example(self):
        result = recommend(
            {"version": 1, "objective": "decode", "budget_mib": 1400},
            data_root=self.root,
        )
        self.assertEqual(result["config"], {
            "model": "Qwen3-1.7B", "weight": "Q4_K_M", "backend": "cuda", "threads": 8, "ngl": 24,
        })
        self.assertAlmostEqual(result["metrics"]["pp256"], 2097.550, delta=0.01)
        self.assertAlmostEqual(result["metrics"]["tg64"], 60.246, delta=0.01)
        self.assertEqual(result["metrics"]["gpu_delta_mib"], 1381)
        self.assertEqual(result["source"], "offload-20261220-200939/runs.csv")
        self.assertTrue(result["reason"].startswith("在 1400 MiB 预算内"))

    def test_invalid_budget_matches_documented_error(self):
        for budget in (-1, True):
            result = recommend(
                {"version": 1, "objective": "decode", "budget_mib": budget},
                data_root=self.root,
            )
            self.assertEqual(result, {
                "version": 1,
                "ok": False,
                "error": {"code": "INVALID_REQUEST", "message": "显存预算应为非负整数"},
            })


if __name__ == "__main__":
    unittest.main()
