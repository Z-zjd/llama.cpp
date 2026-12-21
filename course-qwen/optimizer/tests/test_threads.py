"""实验二 CPU 分阶段线程建议测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import repo_data_root, write_threads_csv

from optimizer.dataset import DataMissing
from optimizer.threads import advise_cpu_threads


class ThreadsAdviceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_excludes_run13_and_selects_16_and_4(self):
        write_threads_csv(self.root)
        result = advise_cpu_threads(self.root)
        self.assertTrue(result["ok"])
        self.assertEqual(result["excluded_runs"], [13])
        self.assertEqual(result["suggestion"], {"prompt_threads": 16, "decode_threads": 4})
        self.assertEqual(result["fixed_threads_for_gpu_experiment"], 8)
        by_threads = {row["threads"]: row for row in result["means"]}
        # run13 的 1.0/1.0 不得污染 8 线程均值。
        self.assertGreater(by_threads[8]["pp256"], 300)
        self.assertGreater(by_threads[8]["tg64"], 30)
        self.assertIn("不可混用", result["note"])
        json.dumps(result, ensure_ascii=False)

    def test_real_data_advice(self):
        root = repo_data_root()
        if root is None:
            self.skipTest("未找到资料仓库 data/")
        result = advise_cpu_threads(root)
        self.assertEqual(result["suggestion"], {"prompt_threads": 16, "decode_threads": 4})
        by_threads = {row["threads"]: row for row in result["means"]}
        self.assertAlmostEqual(by_threads[16]["pp256"], 409.476, places=2)
        self.assertAlmostEqual(by_threads[4]["tg64"], 39.048, places=2)
        self.assertAlmostEqual(by_threads[8]["pp256"], 342.92, places=2)

    def test_missing_file(self):
        with self.assertRaises(DataMissing):
            advise_cpu_threads(self.root)


if __name__ == "__main__":
    unittest.main()
