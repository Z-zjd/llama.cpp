"""六组解析与任务书验收数值测试（真实归档数据，只读）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support  # noqa: E402
from services import backends, kv, offload, paths, preexperiment, quant, scale, threads  # noqa: E402


class TestQuant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = quant.load(_support.data_root())
        cls.by_key = {(r["precision"], r["backend"]): r for r in cls.data["rows"]}

    def test_cpu_q4_tg64_and_speedup(self):
        q4 = self.by_key[("Q4_K_M", "cpu")]
        self.assertAlmostEqual(q4["tg64"], 36.51, delta=0.01)
        self.assertAlmostEqual(q4["tg_speedup_vs_f16"], 3.03, delta=0.01)
        self.assertAlmostEqual(q4["bytes_saved_pct"], 68.5, delta=0.1)

    def test_gpu_backend_is_vulkan(self):
        gpu_rows = [r for r in self.data["rows"] if r["backend"] == "gpu"]
        self.assertEqual(len(gpu_rows), 5)
        self.assertTrue(all(r["raw_backends"] == "Vulkan" for r in gpu_rows))
        self.assertTrue(all("Vulkan" in r["backend_label"] or "GPU" in r["backend_label"] for r in gpu_rows))

    def test_stage_distinguished_by_n_prompt_n_gen(self):
        rows = self.data["rows"]
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertGreater(row["pp256"], 0)
            self.assertGreater(row["tg64"], 0)

    def test_quiz_separate_and_counts(self):
        counts = self.data["quiz_counts"]
        self.assertEqual(counts["Q4_K_M"], {"correct": 8, "total": 16})
        self.assertEqual(counts["F16"], {"correct": 4, "total": 16})
        self.assertEqual(len(self.data["quiz"]["Q4_K_M"]), 16)
        self.assertTrue(all(isinstance(item["correct"], bool) for item in self.data["quiz"]["Q4_K_M"]))


class TestThreads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = threads.load(_support.data_root())

    def test_six_levels_exclude_run_13(self):
        self.assertEqual(len(self.data["rows"]), 6)
        self.assertEqual([r["threads"] for r in self.data["rows"]], [1, 2, 4, 8, 12, 16])
        for row in self.data["rows"]:
            self.assertEqual(row["n"], 2)
            self.assertNotIn(13, row["runs"])
        self.assertEqual(len(self.data["raw_rows"]), 13)
        self.assertEqual(len(self.data["excluded_rows"]), 1)
        self.assertEqual(self.data["excluded_rows"][0]["run"], 13)

    def test_fastest_threads_and_validation_reduction(self):
        self.assertEqual(self.data["fastest_prompt"]["threads"], 16)
        self.assertEqual(self.data["fastest_decode"]["threads"], 4)
        self.assertAlmostEqual(self.data["validation"]["sum_reduction_pct"], 5.97, delta=0.01)
        self.assertAlmostEqual(self.data["validation"]["configs"]["A"]["sum_ms_mean"], 2967.23, delta=0.05)
        self.assertAlmostEqual(self.data["validation"]["configs"]["B"]["sum_ms_mean"], 2790.13, delta=0.05)
        self.assertTrue(self.data["validation"]["stdout_sha_consistent"])


class TestBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = backends.load(_support.data_root())
        cls.by = {r["backend"]: r for r in cls.data["rows"]}

    def test_rounds_means_and_median(self):
        self.assertEqual(len(self.data["rows"]), 3)
        self.assertTrue(all(r["n"] == 3 for r in self.data["rows"]))
        cuda = self.by["cuda"]
        self.assertAlmostEqual(cuda["pp256_mean"], 2532.71, delta=0.01)
        self.assertAlmostEqual(cuda["tg64_mean"], 61.10, delta=0.01)
        self.assertAlmostEqual(cuda["gpu_delta_median"], 1514.0, delta=0.01)
        self.assertAlmostEqual(self.by["vulkan"]["gpu_delta_median"], 1255.0, delta=0.01)
        self.assertIsNone(self.by["cpu"]["gpu_delta_median"])
        self.assertAlmostEqual(self.by["cpu"]["pp256_mean"], 322.75, delta=0.01)


class TestOffload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = offload.load(_support.data_root())
        cls.by = {r["ngl"]: r for r in cls.data["tiers"]}

    def test_nine_tiers_and_18_rows(self):
        self.assertEqual(len(self.data["tiers"]), 9)
        self.assertEqual(len(self.data["raw_rows"]), 18)
        self.assertEqual([r["ngl"] for r in self.data["tiers"]], [0, 4, 8, 12, 16, 20, 24, 28, 29])
        self.assertEqual([r["rounds"] for r in self.data["tiers"]], [2] * 9)

    def test_24_layer_metrics_and_memory(self):
        t24 = self.by[24]
        self.assertAlmostEqual(t24["pp256_mean"], 2097.55, delta=0.01)
        self.assertAlmostEqual(t24["tg64_mean"], 60.246, delta=0.01)
        self.assertAlmostEqual(t24["gpu_delta_max"], 1381.0, delta=0.01)
        self.assertAlmostEqual(t24["budget_delta_mib"], 1381.0, delta=0.01)

    def test_zero_layer_cpu_convention(self):
        t0 = self.by[0]
        self.assertEqual(t0["backend"], "cpu")
        self.assertEqual(t0["budget_delta_mib"], 0.0)
        self.assertAlmostEqual(t0["gpu_delta_max"], 11.5, delta=0.01)
        self.assertEqual(self.by[4]["backend"], "cuda")

    def test_layer_check_and_placement(self):
        for tier in self.data["tiers"]:
            self.assertEqual(tier["mapped_repeating"] + tier["output"], tier["ngl"])
            self.assertTrue(tier["placement_consistent"], f"ngl={tier['ngl']} placement mismatch")
            self.assertEqual(tier["placement"]["cuda_count"], tier["ngl"])
        self.assertEqual(self.by[24]["placement"]["cpu_count"], 5)
        self.assertEqual(self.by[29]["mapped_repeating"], 28)
        self.assertEqual(self.by[29]["output"], 1)


class TestKv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = kv.load(_support.data_root())

    def test_7x3_combinations(self):
        self.assertEqual(len(self.data["summary_rows"]), 21)
        self.assertEqual(len(self.data["capacity_rows"]), 21)
        self.assertEqual({r["tokens"] for r in self.data["summary_rows"]}, {128, 256, 512, 1024, 2048, 4096, 8192})
        self.assertEqual({r["kv"] for r in self.data["summary_rows"]}, {"f16", "q8_0", "q4_0"})

    def test_8448_slot_capacity(self):
        slot = self.data["slot_summary"]
        self.assertEqual(slot["allocated_cells"], 8448)
        self.assertAlmostEqual(slot["kv_mib"]["f16"], 924.0, delta=0.01)
        self.assertAlmostEqual(slot["kv_mib"]["q4_0"], 259.88, delta=0.01)
        self.assertAlmostEqual(slot["kv_mib"]["q8_0"], 490.88, delta=0.01)
        self.assertAlmostEqual(slot["savings_pct_vs_f16"]["q4_0"], 71.88, delta=0.01)
        slot_rows = [r for r in self.data["capacity_rows"] if r["allocated_cells"] == 8448]
        self.assertEqual({r["format"] for r in slot_rows}, {"f16", "q8_0", "q4_0"})
        self.assertTrue(all(r["input_budget"] == 8192 for r in slot_rows))


class TestScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = scale.load(_support.data_root())
        cls.summary = {(r["size"], r["tokens"]): r for r in cls.data["summary_rows"]}
        cls.memory = {r["size"]: r for r in cls.data["memory_rows"]}

    def test_size_labels_are_strings(self):
        self.assertEqual(scale.SIZES, ("0.6B", "1.7B", "4B"))
        self.assertIn("0.6B", {r["size"] for r in self.data["summary_rows"]})
        self.assertNotIn(0.6, [r["size"] for r in self.data["summary_rows"]])

    def test_1024_decode_throughput(self):
        expected = {"0.6B": 115.29, "1.7B": 55.47, "4B": 25.83}
        for size, value in expected.items():
            self.assertAlmostEqual(self.summary[(size, 1024)]["decode_ts_mean"], value, delta=0.01)

    def test_memory_counted_once_per_size_round(self):
        self.assertEqual(self.memory["0.6B"]["rounds_counted"], 3)
        self.assertEqual(self.memory["0.6B"]["memory_median_mib"], 953.0)
        self.assertEqual(self.memory["1.7B"]["memory_median_mib"], 1611.0)
        self.assertEqual(self.memory["4B"]["memory_median_mib"], 3043.0)
        for row in self.data["raw_rows"]:
            self.assertEqual(len(row), 8)  # 逐轮原始表保留 session_gpu_delta_MiB

    def test_quiz_original_vs_no_example(self):
        for size, original, no_example in (("0.6B", 2, 0), ("1.7B", 4, 4), ("4B", 10, 6)):
            self.assertEqual(sum(1 for item in self.data["quiz"][size]["original"] if item["correct"]), original)
            self.assertEqual(sum(1 for item in self.data["quiz"][size]["no_example"] if item["correct"]), no_example)


class TestPreExperimentAndPaths(unittest.TestCase):
    def test_preexperiment_separate_values(self):
        data = preexperiment.load(_support.data_root())
        self.assertAlmostEqual(data["rows"][0]["pp256"], 413.55, delta=0.01)
        self.assertAlmostEqual(data["rows"][0]["tg64"], 63.51, delta=0.01)
        self.assertAlmostEqual(data["rows"][1]["pp256"], 2490.80, delta=0.01)
        self.assertAlmostEqual(data["rows"][1]["tg64"], 109.80, delta=0.01)
        self.assertNotIn(paths.PRE_EXPERIMENT_DIR, [spec.dir_name for spec in paths.EXPERIMENTS])

    def test_scan_six_experiments(self):
        entries = paths.scan_experiments(_support.data_root())
        self.assertEqual(len(entries), 6)
        self.assertTrue(all(entry["exists"] for entry in entries))
        self.assertEqual([e["spec"].key for e in entries], ["quant", "threads", "backends", "offload", "kv", "scale"])


if __name__ == "__main__":
    unittest.main()