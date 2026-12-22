"""缺失、损坏与部分归档数据：必须抛出带位置与恢复提示的异常，不把缺失显示为 0。"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support  # noqa: E402
from services import backends, kv, offload, paths, preexperiment, quant, scale, threads  # noqa: E402
from services.errors import DataInvalid, DataMissing  # noqa: E402

LOADERS = (
    ("quant", quant.load),
    ("threads", threads.load),
    ("backends", backends.load),
    ("offload", offload.load),
    ("kv", kv.load),
    ("scale", scale.load),
    ("preexperiment", preexperiment.load),
)


class TestMissingData(unittest.TestCase):
    def test_empty_root_raises_data_missing_with_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, loader in LOADERS:
                with self.subTest(loader=name):
                    with self.assertRaises(DataMissing) as ctx:
                        loader(root)
                    self.assertTrue(ctx.exception.message)
                    self.assertIsNotNone(ctx.exception.path)
                    self.assertTrue(ctx.exception.hint)
            scanned = paths.scan_experiments(root)
            self.assertEqual(len(scanned), 6)
            self.assertFalse(any(item["exists"] for item in scanned))

    def test_partial_data_root_only_loads_present_experiment(self):
        source = _support.data_root()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(source / "quant-20261220-194812", root / "quant-20261220-194812")
            data = quant.load(root)
            self.assertEqual(len(data["rows"]), 10)
            scanned = {item["spec"].key: item["exists"] for item in paths.scan_experiments(root)}
            self.assertEqual(scanned, {"quant": True, "threads": False, "backends": False, "offload": False, "kv": False, "scale": False})
            for name, loader in LOADERS:
                if name == "quant":
                    continue
                with self.subTest(loader=name):
                    with self.assertRaises(DataMissing):
                        loader(root)


class TestInvalidData(unittest.TestCase):
    def _copy_experiment(self, name: str, tmp: str) -> Path:
        source = _support.data_root() / name
        target = Path(tmp) / name
        shutil.copytree(source, target)
        return target

    def test_offload_missing_row_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("offload-20261220-200939", tmp)
            runs = target / "runs.csv"
            lines = runs.read_text(encoding="utf-8").splitlines()
            runs.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaises(DataInvalid) as ctx:
                offload.load(Path(tmp))
            self.assertIn("18 行", ctx.exception.message)
            self.assertTrue(ctx.exception.hint)

    def test_offload_duplicate_round_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("offload-20261220-200939", tmp)
            runs = target / "runs.csv"
            lines = runs.read_text(encoding="utf-8").splitlines()
            lines[2] = lines[1]
            runs.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(DataInvalid) as ctx:
                offload.load(Path(tmp))
            self.assertIn("重复", ctx.exception.message)

    def test_offload_mapped_plus_output_mismatch_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("offload-20261220-200939", tmp)
            runs = target / "runs.csv"
            lines = runs.read_text(encoding="utf-8").splitlines()
            cells = lines[1].split(",")
            cells[4] = "1"  # ngl=0 但 output=1，mapped+output != ngl
            lines[1] = ",".join(cells)
            runs.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(DataInvalid) as ctx:
                offload.load(Path(tmp))
            self.assertIn("mapped_repeating", ctx.exception.message)

    def test_threads_missing_drift_check_row_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("threads-20261220-195526", tmp)
            runs = target / "runs.csv"
            lines = runs.read_text(encoding="utf-8").splitlines()
            kept = [line for line in lines[1:] if not line.startswith("13,")]
            runs.write_text("\n".join([lines[0], *kept]) + "\n", encoding="utf-8")
            with self.assertRaises(DataInvalid) as ctx:
                threads.load(Path(tmp))
            self.assertIn("13 行", ctx.exception.message)

    def test_quant_corrupt_json_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("quant-20261220-194812", tmp)
            (target / "manifest.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(DataInvalid) as ctx:
                quant.load(Path(tmp))
            self.assertIn("JSON 解析失败", ctx.exception.message)

    def test_scale_missing_no_example_dir_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("scale-20261220-204428", tmp)
            shutil.rmtree(target / "no-example")
            with self.assertRaises(DataMissing) as ctx:
                scale.load(Path(tmp))
            self.assertIn("no-example", ctx.exception.message)

    def test_kv_unexpected_column_value_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._copy_experiment("kv-20261220-201622", tmp)
            summary = target / "summary.csv"
            lines = summary.read_text(encoding="utf-8").splitlines()
            cells = lines[1].split(",")
            cells[1] = "fp8"
            lines[1] = ",".join(cells)
            summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(DataInvalid) as ctx:
                kv.load(Path(tmp))
            self.assertIn("kv=", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()