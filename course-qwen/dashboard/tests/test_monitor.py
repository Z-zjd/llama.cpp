"""本机监控：psutil 系统指标与 nvidia-smi GPU 成功/失败/超时/异常输出降级。"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from services import monitor  # noqa: E402


class TestMonitor(unittest.TestCase):
    def test_collect_system_real_values(self):
        data = monitor.collect_system()
        for key in (
            "cpu_percent", "cpu_count_logical", "cpu_count_physical",
            "memory_total_mib", "memory_used_mib", "memory_available_mib", "memory_percent",
        ):
            self.assertIn(key, data)
            self.assertIsInstance(data[key], (int, float))
        self.assertGreater(data["memory_total_mib"], 0)
        self.assertGreaterEqual(data["cpu_count_logical"], 1)
        self.assertGreaterEqual(data["memory_percent"], 0)

    def test_collect_gpu_success(self):
        stdout = "NVIDIA GeForce RTX 4060 Laptop GPU, 35, 1500, 8188, 62\n"
        runner = lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        gpu = monitor.collect_gpu(timeout=3.0, runner=runner)
        self.assertTrue(gpu["available"])
        self.assertEqual(len(gpu["gpus"]), 1)
        item = gpu["gpus"][0]
        self.assertEqual(item["name"], "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(item["utilization_gpu_pct"], 35.0)
        self.assertEqual(item["memory_used_mib"], 1500.0)
        self.assertEqual(item["memory_total_mib"], 8188.0)
        self.assertEqual(item["temperature_c"], 62.0)

    def test_temperature_na_is_none_not_zero(self):
        stdout = "NVIDIA GeForce RTX 4060 Laptop GPU, 0, 100, 8188, N/A\n"
        runner = lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        gpu = monitor.collect_gpu(timeout=3.0, runner=runner)
        self.assertTrue(gpu["available"])
        self.assertIsNone(gpu["gpus"][0]["temperature_c"])

    def test_missing_nvidia_smi_degrades(self):
        def runner(*a, **k):
            raise FileNotFoundError("nvidia-smi")

        gpu = monitor.collect_gpu(timeout=3.0, runner=runner)
        self.assertFalse(gpu["available"])
        self.assertEqual(gpu["gpus"], [])
        self.assertTrue(gpu["message"].startswith(monitor.GPU_UNAVAILABLE_PREFIX))

    def test_timeout_degrades(self):
        def runner(*a, **k):
            raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=3.0)

        gpu = monitor.collect_gpu(timeout=3.0, runner=runner)
        self.assertFalse(gpu["available"])
        self.assertEqual(gpu["gpus"], [])
        self.assertIn("未返回", gpu["message"])

    def test_nonzero_exit_degrades(self):
        runner = lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="NVIDIA-SMI has failed")
        gpu = monitor.collect_gpu(timeout=3.0, runner=runner)
        self.assertFalse(gpu["available"])
        self.assertEqual(gpu["gpus"], [])
        self.assertIn("NVIDIA-SMI has failed", gpu["message"])

    def test_empty_or_malformed_output_degrades(self):
        for stdout in ("", "\n\n", "garbage line", "GPU, 1, 2, 3"):
            with self.subTest(stdout=stdout):
                runner = lambda *a, _out=stdout, **k: SimpleNamespace(returncode=0, stdout=_out, stderr="")
                gpu = monitor.collect_gpu(timeout=3.0, runner=runner)
                self.assertFalse(gpu["available"])
                self.assertEqual(gpu["gpus"], [])
                self.assertTrue(gpu["message"].startswith(monitor.GPU_UNAVAILABLE_PREFIX))

    def test_collect_snapshot_structure(self):
        def runner(*a, **k):
            raise FileNotFoundError("no driver")

        snapshot = monitor.collect_snapshot(timeout=3.0, runner=runner)
        self.assertIn("timestamp", snapshot)
        self.assertIn("system", snapshot)
        self.assertFalse(snapshot["gpu"]["available"])
        self.assertIn("cpu_percent", snapshot["system"])


if __name__ == "__main__":
    unittest.main()