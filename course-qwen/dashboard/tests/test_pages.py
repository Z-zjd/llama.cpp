"""页面级测试（Streamlit AppTest）：全部页面无异常、推荐真实/模拟流程、缺失数据与执行页预检。"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402
from views.common import NAV_ITEMS  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class TestPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cache = tempfile.TemporaryDirectory()
        cls._old_env = {key: os.environ.get(key) for key in ("QWEN_DATA_ROOT", "QWEN_DASHBOARD_CACHE_DIR")}
        os.environ["QWEN_DATA_ROOT"] = str(_support.data_root())
        os.environ["QWEN_DASHBOARD_CACHE_DIR"] = cls._cache.name

    @classmethod
    def tearDownClass(cls):
        for key, value in cls._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls._cache.cleanup()

    def _app(self, page_label: str | None = None) -> AppTest:
        at = AppTest.from_file(str(APP_PATH), default_timeout=60)
        if page_label is not None:
            at.session_state["nav_label"] = page_label
        at.run()
        return at

    def test_switch_source_clears_recommendation(self):
        at = self._app(dict(NAV_ITEMS)["recommend"])
        at.button(key="recommend_run").click().run()
        self.assertTrue(at.success)
        with tempfile.TemporaryDirectory() as empty:
            at.text_input(key="data_root_input").set_value(empty)
            at.button(key="apply_data_root_btn").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.success)
            self.assertNotIn("recommend_to_runner", [b.key for b in at.button])
            at.button(key="recommend_run").click().run()
            self.assertTrue(any("DATA_MISSING" in e.value for e in at.error))

    @unittest.skipUnless(os.getenv("QWEN_RUN_BENCH") == "1", "需显式启用本机测速")
    def test_hardware_round_trip(self):
        import json
        import time
        from views.runner import _get_manager
        for backend in ("cpu", "cuda"):
            if backend == "cpu":
                at = self._app(dict(NAV_ITEMS)["runner"])
            else:
                at = self._app(dict(NAV_ITEMS)["recommend"])
                at.button(key="recommend_run").click().run()
                at.button(key="recommend_to_runner").click().run()
            self.assertEqual(at.selectbox(key="run_backend").value, backend)
            at.button(key="runner_start").click().run()
            manager = _get_manager()
            deadline = time.monotonic() + 120
            while manager.running_job():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.25)
            at.run()
            self.assertFalse(at.exception)
            job = next(j for j in manager.list_jobs() if j["spec"]["backend"] == backend)
            self.assertEqual(job["status"], "completed", job)
            self.assertEqual(job["spec"]["ngl"], 24 if backend == "cuda" else 0)
            rows = json.loads((Path(job["output_dir"]) / "result.json").read_text(encoding="utf8"))
            self.assertEqual(len(rows), 2)
            self.assertTrue(Path(job["log_path"]).exists())
            self.assertGreaterEqual(len(at.get("plotly_chart")), 2)
            for row in rows:
                self.assertIn(format(row["avg_ts"], ".3f"), [m.value for m in at.metric])
                print(backend, row["n_prompt"], row["n_gen"], row["avg_ts"], row["samples_ts"])

    def test_roofline_and_unpaired_archive(self):
        at = self._app(dict(NAV_ITEMS)["roofline"])
        self.assertEqual([m.value for m in at.metric], ["47.972", "241.454", "60.30"])
        at.radio[0].set_value("tg64").run()
        self.assertEqual(len(at.get("plotly_chart")), 3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            at.text_input(key="data_root_input").set_value(str(root))
            at.button(key="apply_data_root_btn").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.warning)
            self.assertFalse(at.metric)

    def test_recommend_handoff(self):
        at = self._app(dict(NAV_ITEMS)["recommend"])
        at.button(key="recommend_run").click().run()
        at.button(key="recommend_to_runner").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox(key="run_backend").value, "cuda")
        self.assertEqual(at.selectbox(key="run_ngl").value, 24)

    def test_runner_with_registered_files(self):
        from services.runner import JobManager, DEFAULT_REGISTRY
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in [s.exe_rel for s in DEFAULT_REGISTRY.scripts.values()] + list(DEFAULT_REGISTRY.models.values()):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).touch()
            manager = JobManager(cache_dir=root / "cache", workspace_root=root)
            with mock.patch("views.runner._get_manager", return_value=manager):
                at = self._app(dict(NAV_ITEMS)["runner"])
                self.assertFalse(at.exception)
                self.assertFalse(next(b for b in at.button if b.label.startswith("启动测速")).proto.disabled)
                self.assertEqual(manager.list_jobs(), [])

    def test_all_pages_no_exception(self):
        labels = dict(NAV_ITEMS)
        for page_id, label in NAV_ITEMS:
            with self.subTest(page=page_id):
                if page_id == "runner":
                    from services.runner import JobManager
                    with tempfile.TemporaryDirectory() as tmp:
                        manager = JobManager(cache_dir=tmp, workspace_root=tmp)
                        with mock.patch("views.runner._get_manager", return_value=manager):
                            at = self._app(label)
                else:
                    at = self._app(label)
                exceptions = [str(e.value) for e in at.exception]
                self.assertEqual(exceptions, [], f"{page_id} 抛出异常：{exceptions}")
                self.assertGreaterEqual(len(at.title), 1)
                if page_id == "runner":
                    # 本机无运行包/权重：应出现两条可读预检错误而不是崩溃
                    messages = [e.value for e in at.error]
                    self.assertTrue(any("预检未通过" in m for m in messages), messages)
                else:
                    self.assertEqual([e.value for e in at.error], [], f"{page_id} 出现错误提示")
                if page_id == "archive":
                    captions = " ".join(c.value for c in at.caption)
                    self.assertIn("筛选命中 120 条", captions)
                    self.assertTrue(Path(self._cache.name, "index.sqlite3").is_file())
                if page_id == "runner":
                    start_buttons = [b for b in at.button if b.label.startswith("启动测速")]
                    self.assertEqual(len(start_buttons), 1)
                    self.assertTrue(start_buttons[0].proto.disabled)

    def test_recommend_real_flow_stale_guard_and_simulation(self):
        at = self._app(dict(NAV_ITEMS)["recommend"])
        mode_radio = next(r for r in at.radio if r.label == "选择模式")
        self.assertEqual(mode_radio.value, "真实接口")
        run_button = next(b for b in at.button if b.label == "获取真实推荐")
        run_button.click()
        at.run()
        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(any("真实推荐成功" in s.value for s in at.success))
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics.get("推荐层数 ngl"), "24")
        self.assertEqual(metrics.get("观测显存增量（MiB）"), "1381")

        # 输入变更后不显示旧成功结果
        self.assertEqual(len(at.number_input), 1)
        at.number_input[0].set_value(0)
        at.run()
        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertEqual(len(at.success), 0)
        self.assertTrue(any("输入已变更" in i.value for i in at.info))

        # 再次点击：预算 0 → CPU 0 层
        next(b for b in at.button if b.label == "获取真实推荐").click()
        at.run()
        self.assertTrue(any("真实推荐成功" in s.value for s in at.success))
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics.get("推荐层数 ngl"), "0")

        # 模拟预览必须显式标注且禁用启动
        next(r for r in at.radio if r.label == "选择模式").set_value("模拟预览（共享样例）")
        at.run()
        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(any("模拟预览" in w.value for w in at.warning))
        sim_btn = next(b for b in at.button if b.label == "启动推理（模拟预览已禁用）")
        self.assertTrue(sim_btn.proto.disabled)

    def test_recommend_unavailable_requires_explicit_simulation_choice(self):
        with mock.patch("services.optimizer_adapter.load_recommend", side_effect=ImportError("missing optimizer")):
            at = self._app(dict(NAV_ITEMS)["recommend"])
            self.assertEqual([str(e.value) for e in at.exception], [])
            errors = " ".join(e.value for e in at.error)
            self.assertIn("真实接口不可用", errors)
            self.assertIn("optimizer", errors)
            warnings = [w.value for w in at.warning]
            self.assertTrue(any("不会静默改用模拟数据" in w for w in warnings))
            self.assertFalse(any("以下为任务书给出的共享样例" in w for w in warnings))
            disabled_btn = next(b for b in at.button if b.label == "启动推理（真实接口不可用已禁用）")
            self.assertTrue(disabled_btn.proto.disabled)
            self.assertEqual(len(at.success), 0)

            next(r for r in at.radio if r.label == "选择模式").set_value("模拟预览（共享样例）").run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertTrue(any("以下为任务书给出的共享样例" in w.value for w in at.warning))
            sim_btn = next(b for b in at.button if b.label == "启动推理（模拟预览已禁用）")
            self.assertTrue(sim_btn.proto.disabled)

    def test_missing_data_page_shows_location_and_recovery(self):
        with tempfile.TemporaryDirectory() as empty:
            at = AppTest.from_file(str(APP_PATH), default_timeout=60)
            at.session_state["nav_label"] = dict(NAV_ITEMS)["quant"]
            at.session_state["data_root_override"] = empty
            at.run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            errors = " ".join(e.value for e in at.error)
            self.assertIn("未找到", errors)
            infos = " ".join(i.value for i in at.info)
            self.assertIn("恢复方法", infos)
            self.assertIn("只读", infos)


if __name__ == "__main__":
    unittest.main()