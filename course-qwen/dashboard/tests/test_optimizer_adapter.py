"""共享接口适配层：真实调用边界、错误码与模拟预览隔离。"""

from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support  # noqa: E402
from services import optimizer_adapter as adapter  # noqa: E402


class TestSharedContract(unittest.TestCase):
    def test_shared_sample_and_availability(self):
        payload = adapter.simulation_payload()
        self.assertEqual(payload["mode"], "simulated")
        self.assertIn("模拟预览", payload["label"])
        self.assertEqual(payload["request"], {"version": 1, "objective": "decode", "budget_mib": 1400})
        self.assertEqual(payload["result"], adapter.SHARED_SAMPLE_RESPONSE)
        self.assertEqual(payload["result"]["config"]["ngl"], 24)
        payload["request"]["budget_mib"] = 0
        self.assertEqual(adapter.SHARED_SAMPLE_REQUEST["budget_mib"], 1400)  # 返回副本，不污染常量
        avail = adapter.availability()
        self.assertTrue(avail["available"], avail["message"])

    def test_real_boundary_requests(self):
        root = _support.data_root()
        cases = [
            ({"version": 1, "objective": "decode", "budget_mib": 0}, "cpu", 0),
            ({"version": 1, "objective": "decode", "budget_mib": 1024}, "cuda", 8),
            ({"version": 1, "objective": "decode", "budget_mib": 1380}, "cuda", 20),
            ({"version": 1, "objective": "decode", "budget_mib": 1381}, "cuda", 24),
            ({"version": 1, "objective": "decode", "budget_mib": 1400}, "cuda", 24),
            ({"version": 1, "objective": "prompt", "budget_mib": 1536}, "cuda", 29),
            ({"version": 1, "objective": "balanced", "budget_mib": 1400}, "cuda", 24),
        ]
        for request, backend, ngl in cases:
            with self.subTest(request=request):
                envelope = adapter.call_recommend(request, root)
                self.assertEqual(envelope["mode"], "real")
                self.assertTrue(envelope["ok"], envelope)
                result = envelope["result"]
                self.assertIsNone(envelope["error"])
                self.assertEqual(result["version"], 1)
                self.assertEqual(result["config"]["model"], "Qwen3-1.7B")
                self.assertEqual(result["config"]["backend"], backend)
                self.assertEqual(result["config"]["ngl"], ngl)
                self.assertEqual(result["source"], "offload-20261220-200939/runs.csv")
                self.assertTrue(result["reason"])
        envelope = adapter.call_recommend({"version": 1, "objective": "decode", "budget_mib": 1400}, root)
        metrics = envelope["result"]["metrics"]
        self.assertAlmostEqual(metrics["pp256"], 2097.55, delta=0.01)
        self.assertAlmostEqual(metrics["tg64"], 60.246, delta=0.01)
        self.assertEqual(metrics["gpu_delta_mib"], 1381)

    def test_invalid_requests_return_invalid_request(self):
        root = _support.data_root()
        bad_requests = [
            {"version": 1, "objective": "decode", "budget_mib": -1},
            {"version": 1, "objective": "decode", "budget_mib": True},
            {"version": 1, "objective": "decode", "budget_mib": 1400.0},
            {"version": 1, "objective": "decode", "budget_mib": "1400"},
            {"version": 1, "objective": "decode"},
            {"version": 1, "objective": "decode", "budget_mib": 1400, "extra": 1},
            {"version": 1, "objective": "speed", "budget_mib": 1400},
            {"version": 2, "objective": "decode", "budget_mib": 1400},
            {"version": True, "objective": "decode", "budget_mib": 1400},
        ]
        for request in bad_requests:
            with self.subTest(request=request):
                envelope = adapter.call_recommend(request, root)
                self.assertEqual(envelope["mode"], "real")
                self.assertFalse(envelope["ok"])
                self.assertEqual(envelope["error"]["code"], "INVALID_REQUEST")
                self.assertTrue(envelope["error"]["message"])
                self.assertTrue(envelope["suggestion"])

    def test_missing_data_returns_data_missing_not_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            envelope = adapter.call_recommend({"version": 1, "objective": "decode", "budget_mib": 1400}, Path(tmp))
            self.assertEqual(envelope["mode"], "real")
            self.assertFalse(envelope["ok"])
            self.assertEqual(envelope["error"]["code"], "DATA_MISSING")
            self.assertIn("data/", envelope["suggestion"])
            self.assertTrue(envelope["suggestion"])
            self.assertNotEqual(envelope.get("label"), "模拟预览（共享样例，非实时推荐）")

    def test_invalid_data_returns_data_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "offload-20261220-200939"
            shutil.copytree(_support.data_root() / "offload-20261220-200939", target)
            lines = (target / "runs.csv").read_text(encoding="utf-8").splitlines()
            (target / "runs.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            envelope = adapter.call_recommend({"version": 1, "objective": "decode", "budget_mib": 1400}, root)
            self.assertEqual(envelope["mode"], "real")
            self.assertFalse(envelope["ok"])
            self.assertEqual(envelope["error"]["code"], "DATA_INVALID")
            self.assertTrue(envelope["suggestion"])

    def test_unavailable_optimizer_reports_error_and_never_simulates(self):
        with mock.patch.object(adapter, "load_recommend", side_effect=ImportError("missing optimizer")):
            avail = adapter.availability()
            self.assertFalse(avail["available"])
            self.assertIn("optimizer", avail["message"])
            envelope = adapter.call_recommend(
                {"version": 1, "objective": "decode", "budget_mib": 1400}, _support.data_root()
            )
            self.assertEqual(envelope["mode"], "unavailable")
            self.assertFalse(envelope["ok"])
            self.assertEqual(envelope["error"]["code"], "OPTIMIZER_UNAVAILABLE")
            self.assertTrue(envelope["suggestion"])
            self.assertNotIn("simulated", str(envelope.get("mode")))

    def test_suggestions_for_all_error_codes(self):
        for code in ("INVALID_REQUEST", "DATA_MISSING", "DATA_INVALID", "OPTIMIZER_UNAVAILABLE", "OPTIMIZER_ERROR"):
            self.assertTrue(adapter.suggestion_for(code))
        self.assertTrue(adapter.suggestion_for("SOMETHING_ELSE"))


if __name__ == "__main__":
    unittest.main()