"""跨轮外部验证与预算超限检测测试。"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import repo_data_root, write_offload_csv

from optimizer.crossval import FIELDS, cross_round_validation, write_validation_artifacts


class CrossRoundValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_offload_csv(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_over_budget_case_detected(self):
        # 合成数据：20 层第一轮 505 MiB、第二轮 510 MiB；预算 505 → 第一轮选 20，第二轮超限。
        results, failures = cross_round_validation(self.root, budgets=(505, 0), code_commit="abc1234")
        row = next(r for r in results if r["budget_mib"] == 505 and r["objective"] == "decode")
        self.assertEqual(row["selection_ngl"], 20)
        self.assertEqual(row["round1_delta_mib"], 505)
        self.assertEqual(row["round2_delta_mib"], 510)
        self.assertEqual(row["over_budget"], 1)
        self.assertEqual(row["round2_oracle_ngl"], 16)
        self.assertEqual(row["selection_stage"], "round1")
        self.assertEqual(row["evaluation_stage"], "round2")
        self.assertEqual(row["code_commit"], "abc1234")
        self.assertTrue(any(f["over_budget"] == 1 and f["budget_mib"] == 505 for f in failures))

        zero = next(r for r in results if r["budget_mib"] == 0 and r["objective"] == "balanced")
        self.assertGreaterEqual(row["selection_ms"], 0)
        self.assertEqual(row["fixed_ngl"], 0)
        self.assertEqual(row["gain_vs_fixed_pct"], "")
        self.assertEqual(zero["fixed_metric"], zero["actual_metric"])
        self.assertEqual(zero["gain_vs_fixed_pct"], 0)
        self.assertEqual(zero["selection_ngl"], 0)
        self.assertEqual(zero["round1_delta_mib"], 0)
        self.assertEqual(zero["over_budget"], 0)

    def test_writes_csv_markdown_and_metadata(self):
        out = self.root / "analysis_out"
        meta = write_validation_artifacts(self.root, out, code_commit="deadbee")
        self.assertTrue((out / "cross_round_validation.csv").is_file())
        self.assertTrue((out / "failure_cases.csv").is_file())
        self.assertTrue((out / "summary.md").is_file())
        self.assertEqual(meta["code_commit"], "deadbee")
        with (out / "cross_round_validation.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3 * 15)
        self.assertEqual(set(rows[0]), set(FIELDS))
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("deadbee", summary)
        self.assertIn("预算超限", summary)

    def test_real_data_1280_case_preserved(self):
        root = repo_data_root()
        if root is None:
            self.skipTest("未找到资料仓库 data/")
        results, failures = cross_round_validation(root, code_commit="real")
        row = next(r for r in results if r["budget_mib"] == 1280 and r["objective"] == "decode")
        self.assertEqual(row["selection_ngl"], 20)
        self.assertEqual(row["round1_delta_mib"], 1279)
        self.assertEqual(row["round2_delta_mib"], 1284)
        self.assertEqual(row["over_budget"], 1)
        fail = next(f for f in failures if f["budget_mib"] == 1280 and f["objective"] == "decode")
        self.assertIn("1279", fail["note"])
        self.assertIn("1284", fail["note"])
        self.assertIn("保留", fail["note"])
        row1400 = next(r for r in results if r["budget_mib"] == 1400 and r["objective"] == "decode")
        self.assertEqual(row1400["selection_ngl"], 24)
        self.assertEqual(row1400["over_budget"], 0)
        self.assertEqual(row1400["round2_oracle_ngl"], 24)
        self.assertEqual(row1400["gap_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
