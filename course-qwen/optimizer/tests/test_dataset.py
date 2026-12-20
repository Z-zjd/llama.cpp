"""数据集校验与两轮聚合单元测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import offload_rows, repo_data_root, write_offload_csv

from optimizer.dataset import (
    EXPECTED_TIERS,
    DataInvalid,
    DataMissing,
    load_offload_tiers,
)


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_aggregates_18_rows_to_9_tiers(self):
        write_offload_csv(self.root)
        tiers = load_offload_tiers(self.root)
        self.assertEqual([t.ngl for t in tiers], list(EXPECTED_TIERS))
        t0 = tiers[0]
        self.assertEqual((t0.backend, t0.gpu_delta_mib, t0.raw_delta_mib), ("cpu", 0.0, 5.0))
        self.assertAlmostEqual(t0.pp256, 102.0)
        self.assertAlmostEqual(t0.tg64, 11.0)
        t24 = next(t for t in tiers if t.ngl == 24)
        self.assertEqual(t24.backend, "cuda")
        self.assertAlmostEqual(t24.pp256, 342.0)
        self.assertAlmostEqual(t24.tg64, 22.0)
        self.assertEqual(t24.gpu_delta_mib, 610.0)

    def test_missing_file(self):
        with self.assertRaises(DataMissing):
            load_offload_tiers(self.root)

    def test_missing_round(self):
        rows = offload_rows()
        rows = [r for r in rows if not (r[0] == 2 and r[1] == 24)]
        write_offload_csv(self.root, rows)
        with self.assertRaisesRegex(DataInvalid, "记录数|缺少|未凑齐"):
            load_offload_tiers(self.root)

    def test_duplicate_record(self):
        rows = offload_rows()
        rows[-1] = list(rows[0])  # 用 (1,0) 覆盖 (2,29) 并制造重复
        write_offload_csv(self.root, rows)
        with self.assertRaisesRegex(DataInvalid, "重复"):
            load_offload_tiers(self.root)

    def test_rejects_nan_and_inf(self):
        for bad in ("NaN", "inf", "-Infinity"):
            rows = offload_rows()
            rows[3][5] = bad
            write_offload_csv(self.root, rows)
            with self.assertRaises(DataInvalid):
                load_offload_tiers(self.root)

    def test_rejects_nonpositive_throughput_and_negative_delta(self):
        rows = offload_rows()
        rows[2][6] = 0
        write_offload_csv(self.root, rows)
        with self.assertRaises(DataInvalid):
            load_offload_tiers(self.root)

        rows = offload_rows()
        rows[4][8] = -1
        write_offload_csv(self.root, rows)
        with self.assertRaises(DataInvalid):
            load_offload_tiers(self.root)

    def test_rejects_wrong_header(self):
        write_offload_csv(self.root, header=["round", "ngl", "pp256"])
        with self.assertRaisesRegex(DataInvalid, "列名"):
            load_offload_tiers(self.root)

    def test_rejects_unknown_tier(self):
        rows = offload_rows()
        for row in rows:
            if row[1] == 29:
                row[1] = 30
        write_offload_csv(self.root, rows)
        with self.assertRaises(DataInvalid):
            load_offload_tiers(self.root)

    def test_real_data_aggregation(self):
        root = repo_data_root()
        if root is None:
            self.skipTest("未找到资料仓库 data/")
        tiers = {t.ngl: t for t in load_offload_tiers(root)}
        self.assertEqual(len(tiers), 9)
        self.assertAlmostEqual(tiers[24].pp256, 2097.550, places=3)
        self.assertAlmostEqual(tiers[24].tg64, 60.246, places=3)
        self.assertEqual(tiers[24].gpu_delta_mib, 1381.0)
        self.assertEqual(tiers[0].gpu_delta_mib, 0.0)
        self.assertEqual(tiers[0].raw_delta_mib, 11.5)
        self.assertEqual(tiers[12].gpu_delta_mib, 1058.5)


if __name__ == "__main__":
    unittest.main()
