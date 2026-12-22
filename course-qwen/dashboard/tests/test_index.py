"""本地 SQLite 索引：幂等导入、来源更新替换、陈旧来源移除、筛选与 UTF-8 CSV 导出。"""

from __future__ import annotations

import csv
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support  # noqa: E402
from services import index  # noqa: E402


class TestIndexSingleExperiment(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "data"
        self.root.mkdir()
        self.cache = self.tmp / "cache"
        shutil.copytree(
            _support.data_root() / "offload-20261220-200939",
            self.root / "offload-20261220-200939",
        )
        self.runs = self.root / "offload-20261220-200939" / "runs.csv"

    def tearDown(self):
        self._tmp.cleanup()

    def test_sync_idempotent_update_and_remove(self):
        first = index.sync_index(self.root, cache_dir=self.cache)
        self.assertTrue(first["ok"])
        self.assertEqual(first["total"], 18)
        self.assertEqual(first["inserted"], 18)
        self.assertEqual(first["replaced_sources"], 0)
        self.assertEqual(first["unchanged_sources"], 0)
        self.assertEqual(first["removed"], 0)
        self.assertEqual(
            set(first["missing_experiments"]),
            {"quant", "threads", "backends", "kv", "scale"},
        )
        self.assertEqual(first["errors"], [])
        self.assertEqual(Path(first["db_path"]), self.cache / "index.sqlite3")

        second = index.sync_index(self.root, cache_dir=self.cache)
        self.assertEqual(second["total"], 18)
        self.assertEqual(second["inserted"], 0)
        self.assertEqual(second["unchanged_sources"], 1)
        self.assertEqual(second["replaced_sources"], 0)

        conn = index.connect(self.cache)
        try:
            before = index.query_records(conn, experiment="offload")
            old_keys = {row["unique_key"] for row in before}
        finally:
            conn.close()
        self.assertEqual(len(old_keys), 18)

        # 修改一个数值：哈希变化后替换该来源，不出现重复行
        text = self.runs.read_text(encoding="utf-8")
        self.assertIn("320.817", text)
        self.runs.write_text(text.replace("320.817", "330.817", 1), encoding="utf-8")
        updated = index.sync_index(self.root, cache_dir=self.cache)
        self.assertEqual(updated["total"], 18)
        self.assertEqual(updated["inserted"], 18)
        self.assertEqual(updated["replaced_sources"], 1)
        self.assertEqual(updated["unchanged_sources"], 0)
        conn = index.connect(self.cache)
        try:
            after = index.query_records(conn, experiment="offload")
            self.assertEqual(len(after), 18)
            new_keys = {row["unique_key"] for row in after}
            self.assertTrue(old_keys.isdisjoint(new_keys))
            hits = index.query_records(conn, text="330.817")
            self.assertEqual(len(hits), 1)
            self.assertIn("330.817", hits[0]["metrics_json"])
        finally:
            conn.close()

        # 删除源文件：陈旧来源记录被移除
        self.runs.unlink()
        removed = index.sync_index(self.root, cache_dir=self.cache)
        self.assertEqual(removed["total"], 0)
        self.assertEqual(removed["removed"], 18)
        self.assertIn("offload", removed["missing_experiments"])


class TestIndexFullData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.root = _support.data_root()
        cls.cache = cls.tmp / "cache"
        cls.before_files = sorted(str(p.relative_to(cls.root)) for p in cls.root.rglob("*") if p.is_file())
        cls.first = index.sync_index(cls.root, cache_dir=cls.cache)
        cls.second = index.sync_index(cls.root, cache_dir=cls.cache)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_120_records_and_idempotent(self):
        self.assertEqual(self.first["total"], 120)
        self.assertEqual(self.first["inserted"], 120)
        self.assertEqual(self.second["total"], 120)
        self.assertEqual(self.second["inserted"], 0)
        self.assertEqual(self.second["replaced_sources"], 0)
        self.assertEqual(self.second["removed"], 0)
        self.assertEqual(self.second["unchanged_sources"], 16)
        self.assertEqual(self.second["missing_experiments"], [])
        self.assertEqual(self.second["errors"], [])

    def test_query_compare_export_and_no_writes_to_data_root(self):
        after_files = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())
        self.assertEqual(self.before_files, after_files)
        self.assertFalse((self.root / "index.sqlite3").exists())

        conn = index.connect(self.cache)
        try:
            self.assertEqual(index.distinct_values(conn, "experiment"), ["backends", "kv", "offload", "quant", "scale", "threads"])
            self.assertIn("cuda", index.distinct_values(conn, "backend"))
            offload_rows = index.query_records(conn, experiment="offload", backend="cuda")
            self.assertEqual(len(offload_rows), 16)  # 除 ngl=0 的 CPU 两轮外均为 CUDA
            self.assertEqual(len(index.query_records(conn, experiment="quant", model="Qwen3-1.7B")), 20)
            hits = index.query_records(conn, text="Qwen3-0.6B")
            self.ok: list[dict] = hits
            self.assertTrue(any(row["experiment"] == "scale" for row in hits))
            selected = index.records_by_ids(conn, [offload_rows[0]["id"], offload_rows[1]["id"]])
            self.assertEqual([row["id"] for row in selected], [offload_rows[0]["id"], offload_rows[1]["id"]])

            exported = index.export_csv(offload_rows)
            self.assertTrue(exported.startswith(b"\xef\xbb\xbf"))
            reader = csv.DictReader(io.StringIO(exported.decode("utf-8-sig")))
            self.assertEqual(tuple(reader.fieldnames or []), index.EXPORT_COLUMNS)
            exported_rows = list(reader)
            self.assertEqual(len(exported_rows), len(offload_rows))
            parsed = index.parse_json_fields(exported_rows[0])
            self.assertIsInstance(parsed["config"], dict)
            self.assertIsInstance(parsed["metrics"], dict)
        finally:
            conn.close()

    def test_reset_index_removes_db_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            index.reset_index(cache)  # 不存在时也不报错
            conn = index.connect(cache)
            conn.close()
            self.assertTrue((cache / "index.sqlite3").is_file())
            index.reset_index(cache)
            self.assertFalse((cache / "index.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()