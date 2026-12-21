"""带宽测量程序与 Roofline 建模输出测试。"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import repo_data_root

from optimizer.bandwidth import measure_cpu_memory
from optimizer.roofline import (
    MODEL,
    PROMPT_TOKENS,
    GEN_TOKENS,
    build_roofline_outputs,
    load_backend_throughput,
    load_weight_bytes,
    phase_models,
)


class PhaseModelTests(unittest.TestCase):
    def test_exact_model_arithmetic(self):
        weight_bytes = 1_282_445_408
        phases = phase_models(weight_bytes)
        pp = phases["pp256"]
        tg = phases["tg64"]
        self.assertEqual(pp["weight_reads"], 1)
        self.assertEqual(tg["weight_reads"], GEN_TOKENS)
        self.assertEqual(pp["params_per_layer"], 50_331_648)
        self.assertEqual(pp["linear_flops_per_token"], 3_440_902_144)
        self.assertEqual(pp["total_flops"], 895_903_334_400)
        self.assertEqual(pp["total_bytes"], 5_143_302_240)
        self.assertEqual(pp["kv_bytes_per_token_all_layers"], 114_688)
        self.assertEqual(tg["total_flops"], 220_680_159_232)
        self.assertEqual(tg["total_bytes"], 82_329_737_216)
        self.assertAlmostEqual(pp["arithmetic_intensity"], 174.188, places=2)
        self.assertAlmostEqual(tg["arithmetic_intensity"], 2.680, places=2)
        # 批量复用：pp256 每 token 权重字节仅为 tg64 的 1/256；总权重读取相同口径为 1 次 vs 64 次。
        self.assertEqual(pp["weights_bytes"], weight_bytes)
        self.assertEqual(tg["weights_bytes"], weight_bytes * GEN_TOKENS)

    def test_token_counts(self):
        self.assertEqual(MODEL["layers"], 28)
        self.assertEqual(PROMPT_TOKENS, 256)
        self.assertEqual(GEN_TOKENS, 64)


class BandwidthTests(unittest.TestCase):
    def test_cpu_memory_measurement_contract(self):
        result = measure_cpu_memory(working_set_mib=8, repeats=1, warmup=0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["device"], "cpu_main_memory")
        self.assertEqual(len(result["results"]), 3)
        n = 8 * 1024 * 1024
        by_pattern = {r["pattern"].split()[0]: r for r in result["results"]}
        self.assertEqual(by_pattern["copy"]["bytes_moved"], 2 * n)
        self.assertEqual(by_pattern["write"]["bytes_moved"], n)
        self.assertEqual(by_pattern["read"]["bytes_moved"], 2 * n)
        for row in result["results"]:
            self.assertGreater(row["bandwidth_gbps"], 0)
            self.assertEqual(len(row["timings_s"]), 1)
        self.assertIn("GB/s", result["units"])
        json.dumps(result, ensure_ascii=False)

    def test_invalid_arguments(self):
        for kwargs in ({"working_set_mib": 0}, {"repeats": 0}, {"warmup": -1}):
            with self.assertRaises(ValueError):
                measure_cpu_memory(**kwargs) if "working_set_mib" in kwargs else measure_cpu_memory(working_set_mib=8, **kwargs)


class RooflineOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = repo_data_root()
        if cls.root is None:
            raise unittest.SkipTest("未找到资料仓库 data/，跳过 Roofline 集成测试")

    def test_reads_real_sources(self):
        self.assertEqual(load_weight_bytes(self.root), 1_282_445_408)
        observed = load_backend_throughput(self.root)
        self.assertEqual(set(observed), {"cpu", "vulkan", "cuda"})
        self.assertAlmostEqual(observed["cuda"]["pp256"], 2532.714, places=2)
        self.assertAlmostEqual(observed["cuda"]["tg64"], 61.103, places=2)
        self.assertAlmostEqual(observed["cpu"]["tg64"], 36.247, places=2)

    def test_generates_inputs_tables_json_svg_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_roofline_outputs(self.root, tmp, code_commit="abc1234")
            out = Path(tmp)
            for name in (
                "model_inputs.csv", "peak_inputs.csv", "phase_model.csv", "roofline_results.csv",
                "roofline_model.json", "roofline_gpu.svg", "bandwidth_boundary.svg", "summary.md",
                "metadata.json",
            ):
                self.assertTrue((out / name).is_file(), name)
            self.assertEqual(meta["peaks_status"], "nominal_or_assumed_not_measured")
            with (out / "roofline_results.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            cuda_pp = next(r for r in rows if r["backend"] == "cuda" and r["phase"] == "pp256")
            cuda_tg = next(r for r in rows if r["backend"] == "cuda" and r["phase"] == "tg64")
            cpu_pp = next(r for r in rows if r["backend"] == "cpu" and r["phase"] == "pp256")
            self.assertIn("算力上界", cuda_pp["limiting_bound"])
            self.assertIn("带宽上界", cuda_tg["limiting_bound"])
            self.assertAlmostEqual(float(cuda_pp["percent_of_ceiling"]), 60.88, places=1)
            self.assertAlmostEqual(float(cuda_tg["percent_of_ceiling"]), 30.70, places=1)
            self.assertEqual(cpu_pp["compute_bound_tokens_s"], "")
            self.assertIn("算力峰值缺口", cpu_pp["limiting_bound"])
            # SVG 必须是格式正确的 XML。
            ET.parse(out / "roofline_gpu.svg")
            ET.parse(out / "bandwidth_boundary.svg")
            summary = (out / "summary.md").read_text(encoding="utf-8")
            for phrase in ("标称值，非实测", "不能把某个原因写成已确认瓶颈", "CPU 算力峰值缺口", "复算命令", "abc1234"):
                self.assertIn(phrase, summary)
            model = json.loads((out / "roofline_model.json").read_text(encoding="utf-8"))
            self.assertEqual(model["weight_bytes"], 1_282_445_408)
            self.assertEqual(model["code_commit"], "abc1234")

    def test_machine_samples(self):
        raw = self.root.parent / "analysis/optimizer/roofline/bandwidth_raw.json"
        if not raw.exists():
            self.skipTest("需要同机带宽记录")
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_roofline_outputs(self.root, tmp, measurements=raw)
            self.assertEqual(meta["peaks_status"], "measured_read_bandwidth_model_compute")
            with (Path(tmp) / "bandwidth_measurements.csv").open(encoding="utf8") as stream:
                rates = {r["pattern"]: float(r["measured_bandwidth_gbps"]) for r in csv.DictReader(stream)}
            self.assertEqual(len(rates), 8)
            self.assertAlmostEqual(meta["gpu_ridge"], 14560 / rates["vram_read"], places=3)
            data = json.loads(raw.read_text(encoding="utf8"))
            data["gpu"]["results"][0]["timings_s"][0] = -1
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                build_roofline_outputs(self.root, tmp, measurements=bad)

    def test_custom_peaks_can_be_supplied_for_remeasurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_roofline_outputs(
                self.root, tmp, gpu_flops_tflops=10, gpu_bw_gbps=200.0,
                cpu_bw_gbps=60.0, cpu_flops_tflops=1.0, code_commit="custom",
            )
            self.assertEqual(meta["gpu_ridge"], 50)
            svg = (Path(tmp) / "roofline_gpu.svg").read_text(encoding="utf8")
            self.assertIn("200 GB/s", svg)
            self.assertIn("10 TFLOP/s", svg)
            for name in ("summary.md", "peak_inputs.csv", "roofline_gpu.svg"):
                text = (Path(tmp) / name).read_text(encoding="utf8")
                for stale in ("256 GB/s", "14.56 TFLOP/s", "83.2 GB/s", "CPU 算力峰值缺口"):
                    self.assertNotIn(stale, text, name)
            with (Path(tmp) / "roofline_results.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            cpu_pp = next(r for r in rows if r["backend"] == "cpu" and r["phase"] == "pp256")
            self.assertNotEqual(cpu_pp["compute_bound_tokens_s"], "")
            self.assertEqual(cpu_pp["peak_bandwidth_gbps_nominal"], "60.0")


if __name__ == "__main__":
    unittest.main()
