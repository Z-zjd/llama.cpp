"""推荐目标、排序与平局规则单元测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import repo_data_root, write_offload_csv

from optimizer.dataset import load_offload_tiers
from optimizer.search import rank_candidates, recommend_from_tiers


class SearchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_offload_csv(self.root)
        self.tiers = load_offload_tiers(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_budget_boundaries_and_objectives(self):
        # 0 层显存按约定记 0；105 MiB 才允许 4 层。
        r0 = recommend_from_tiers(self.tiers, "decode", 0)
        self.assertEqual((r0["config"]["backend"], r0["config"]["ngl"], r0["metrics"]["gpu_delta_mib"]), ("cpu", 0, 0))
        r104 = recommend_from_tiers(self.tiers, "decode", 104)
        self.assertEqual(r104["config"]["ngl"], 0)
        r105 = recommend_from_tiers(self.tiers, "decode", 105)
        self.assertEqual(r105["config"]["ngl"], 4)
        self.assertEqual(r105["metrics"]["gpu_delta_mib"], 105)
        r305 = recommend_from_tiers(self.tiers, "prompt", 305)
        self.assertEqual(r305["config"]["ngl"], 12)
        r304 = recommend_from_tiers(self.tiers, "prompt", 304)
        self.assertEqual(r304["config"]["ngl"], 8)
        r810 = recommend_from_tiers(self.tiers, "balanced", 810)
        self.assertEqual(r810["config"]["ngl"], 29)

    def test_balanced_normalizes_by_full_set_maxima(self):
        ranked = rank_candidates(self.tiers, "balanced", 305)
        feasible = [item for item in ranked if item.eligible]
        # 全集 max pp=392, max tg=24.5；12 层得分 = 0.5*(222/392 + 16/24.5)
        expected12 = 0.5 * (222.0 / 392.0 + 16.0 / 24.5)
        score12 = next(item.score for item in feasible if item.tier.ngl == 12)
        self.assertAlmostEqual(score12, expected12)

    def test_tie_break_smaller_memory_then_fewer_layers(self):
        base = self.tiers[0]
        # 同分：显存 0/100/200 → 先取 0（CPU）；再同显存 100 的 4 层与 8 层 → 取 4 层。
        candidates = [
            base.__class__(8, "cuda", 500.0, 50.0, 100.0, 100.0, 1.0, 2),
            base.__class__(4, "cuda", 500.0, 50.0, 100.0, 100.0, 1.0, 2),
            base.__class__(12, "cuda", 500.0, 50.0, 200.0, 200.0, 1.0, 2),
            base.__class__(0, "cpu", 500.0, 50.0, 0.0, 0.0, 0.0, 2),
        ]
        ranked = rank_candidates(candidates, "decode", 500)
        order = [item.tier.ngl for item in ranked]
        self.assertEqual(order, [0, 4, 8, 12])
        # 预算只允许 0 与 100 MiB 时，12 层被排除并给出原因。
        ranked100 = rank_candidates(candidates, "decode", 100)
        last = ranked100[-1]
        self.assertFalse(last.eligible)
        self.assertIn("超出预算", last.excluded_reason)
        self.assertEqual(last.tier.ngl, 12)

    def test_excluded_reason_and_budget_filter(self):
        ranked = rank_candidates(self.tiers, "decode", 610)
        excluded = [item for item in ranked if not item.eligible]
        self.assertEqual({item.tier.ngl for item in excluded}, {28, 29})
        self.assertTrue(all("超出预算" in item.excluded_reason for item in excluded))


class RealSearchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = repo_data_root()
        if cls.root is None:
            raise unittest.SkipTest("未找到资料仓库 data/，跳过真实数据集成测试")

    def test_accepted_values_from_task(self):
        tiers = load_offload_tiers(self.root)
        cases = [
            ("decode", 0, "cpu", 0),
            ("decode", 1024, "cuda", 8),
            ("decode", 1380, "cuda", 20),
            ("decode", 1381, "cuda", 24),
            ("decode", 1400, "cuda", 24),
            ("prompt", 1536, "cuda", 29),
        ]
        for objective, budget, backend, ngl in cases:
            with self.subTest(objective=objective, budget=budget):
                result = recommend_from_tiers(tiers, objective, budget)
                self.assertEqual(result["config"]["backend"], backend)
                self.assertEqual(result["config"]["ngl"], ngl)

    def test_shared_example_values(self):
        tiers = load_offload_tiers(self.root)
        result = recommend_from_tiers(tiers, "decode", 1400)
        self.assertEqual(result["config"]["model"], "Qwen3-1.7B")
        self.assertEqual(result["config"]["weight"], "Q4_K_M")
        self.assertEqual(result["config"]["threads"], 8)
        self.assertEqual(result["metrics"]["pp256"], 2097.55)
        self.assertEqual(result["metrics"]["tg64"], 60.246)
        self.assertEqual(result["metrics"]["gpu_delta_mib"], 1381)
        self.assertEqual(result["source"], "offload-20261220-200939/runs.csv")

    def test_balanced_full_denominator(self):
        tiers = load_offload_tiers(self.root)
        ranked = rank_candidates(tiers, "balanced", 1400)
        best = next(item for item in ranked if item.eligible)
        self.assertEqual(best.tier.ngl, 24)
        max_pp = max(t.pp256 for t in tiers)
        max_tg = max(t.tg64 for t in tiers)
        expected = 0.5 * (best.tier.pp256 / max_pp + best.tier.tg64 / max_tg)
        self.assertAlmostEqual(best.score, expected)


if __name__ == "__main__":
    unittest.main()
