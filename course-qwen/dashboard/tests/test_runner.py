"""受控测速执行器：登记参数校验、预览预检、启动/阻止重复/取消/owner 隔离。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from services import runner  # noqa: E402

VALID_SPEC = {"backend": "cuda", "model": "Qwen3-1.7B Q4_K_M", "threads": 8, "ngl": 24}
# Windows 虚拟环境里的 python.exe 是启动器，会再派生解释器子进程；测试直接用基础解释器，
# 使 terminate() 能真正结束进程并释放日志文件句柄（真实 llama-bench.exe 无此启动器行为）。
_BASE_PYTHON = getattr(sys, "_base_executable", sys.executable)


def _wait_status(manager: runner.JobManager, owner: str, job_id: str, target: str, timeout: float = 8.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        jobs = {job["job_id"]: job for job in manager.list_jobs(owner)}
        last = jobs.get(job_id)
        if last is not None and last["status"] == target:
            return last
        time.sleep(0.05)
    raise AssertionError(f"任务 {job_id} 未在 {timeout}s 内进入 {target}，最后状态：{last}")


class TestSpecValidationAndPreview(unittest.TestCase):
    def test_validate_valid_specs(self):
        self.assertEqual(runner.validate_spec(VALID_SPEC), VALID_SPEC)
        cpu = {"backend": "cpu", "model": "Qwen3-0.6B Q8_0", "threads": 4, "ngl": 0}
        self.assertEqual(runner.validate_spec(cpu), cpu)

    def test_validate_rejects_unregistered_inputs(self):
        bad_cases = [
            "not-a-dict",
            {**VALID_SPEC, "extra": 1},
            {k: v for k, v in VALID_SPEC.items() if k != "ngl"},
            {**VALID_SPEC, "backend": "vulkan"},
            {**VALID_SPEC, "model": "Qwen3-4B Q4_K_M"},
            {**VALID_SPEC, "threads": 3},
            {**VALID_SPEC, "threads": True},
            {**VALID_SPEC, "ngl": 12.0},
            {**VALID_SPEC, "ngl": True},
            {**VALID_SPEC, "ngl": 0},
            {**VALID_SPEC, "ngl": 10},
            {"backend": "cpu", "model": "Qwen3-1.7B Q4_K_M", "threads": 8, "ngl": 24},
            {"backend": "cpu", "model": "Qwen3-1.7B Q4_K_M", "threads": 8, "ngl": 4},
        ]
        for spec in bad_cases:
            with self.subTest(spec=spec):
                with self.assertRaises(runner.JobError):
                    runner.validate_spec(spec)

    def test_preview_uses_argv_list_and_reports_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            cache = Path(tmp) / "cache"
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws)
            preview = manager.preview(VALID_SPEC)
            self.assertFalse(preview["ok"])
            self.assertEqual(len(preview["problems"]), 2)
            self.assertIn("未找到可执行文件", preview["problems"][0])
            self.assertIn("未找到模型文件", preview["problems"][1])
            self.assertIsInstance(preview["command"], list)
            self.assertEqual(preview["command"][0], str((ws / "cuda124" / "llama-bench.exe").resolve()))
            self.assertEqual(
                preview["command"][1:],
                ["-m", "gguf17/Q4_K_M.gguf", "-dev", "CUDA0", "-ngl", "24", "-t", "8",
                 "-p", "256", "-n", "64", "-r", "3", "-o", "json"],
            )
            self.assertEqual(preview["cwd"], str(ws.resolve()))
            self.assertEqual(preview["output_base"], str((cache / "runs").resolve()))
            self.assertFalse((cache / "runs").exists())  # 仅预览不创建任何目录或进程

            cpu_preview = manager.preview({"backend": "cpu", "model": "Qwen3-1.7B Q4_K_M", "threads": 8, "ngl": 0})
            self.assertIn("none", cpu_preview["command"])
            self.assertTrue(cpu_preview["command"][0].endswith("runtime\\llama-bench.exe") or cpu_preview["command"][0].endswith("runtime/llama-bench.exe"))

            with self.assertRaises(runner.JobError):
                manager.start(VALID_SPEC, owner="alice")
            self.assertFalse((cache / "runs").exists())

    def test_default_workspace_root_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"QWEN_WORKSPACE_ROOT": tmp}):
                self.assertEqual(runner.default_workspace_root(), Path(tmp).resolve())
        expected = Path(runner.__file__).resolve().parents[4]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN_WORKSPACE_ROOT", None)
            self.assertEqual(runner.default_workspace_root(), expected)


class TestJobManager(unittest.TestCase):
    def _make_workspace(self, tmp: str, kind: str) -> tuple[Path, Path, runner.RunnerRegistry]:
        root = Path(tmp)
        ws = root / "ws"
        (ws / "fake").mkdir(parents=True)
        (ws / "models").mkdir(parents=True)
        (ws / "models" / "fake.gguf").write_bytes(b"fake-weights")
        if kind == "fast":
            script = (
                "import sys\n"
                "print('ARGS=' + ' '.join(sys.argv[1:]), file=sys.stderr, flush=True)\n"
                "import json\n"
                "print(json.dumps([dict(n_prompt=p,n_gen=g,avg_ts=12,samples_ts=[11,12,13]) "
                "for p,g in [(256,0),(0,64)]]))\n"
                "print('DONE', file=sys.stderr, flush=True)\n"
            )
        else:
            script = (
                "import sys, time\n"
                "print('STARTED ' + ' '.join(sys.argv[1:]), file=sys.stderr, flush=True)\n"
                "time.sleep(30)\n"
            )
        worker = ws / "fake" / f"worker_{kind}.py"
        worker.write_text(script, encoding="utf-8")
        registry = runner.RunnerRegistry(
            scripts={
                "cpu": runner.ScriptSpec(
                    id="cpu",
                    title=f"测试 {kind} 脚本",
                    backend="cpu",
                    exe_rel=f"fake/worker_{kind}.py",
                    device="none",
                    argv_prefix=(_BASE_PYTHON, str(worker)),
                )
            },
            models={"Fake Q8": "models/fake.gguf"},
        )
        cache = root / f"cache-{kind}"
        return ws, cache, registry

    def test_start_complete_isolated_output_and_owner_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "fast")
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            self.assertEqual(manager.list_jobs("alice"), [])
            self.assertFalse((cache / "runs").exists())  # 构造管理器不会自动启动

            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 8, "ngl": 0}
            preview = manager.preview(spec)
            self.assertTrue(preview["ok"], preview["problems"])

            started = manager.start(spec, owner="alice")
            job_id = started["job_id"]
            self.assertRegex(job_id, r"^job-\d{8}-\d{6}-[0-9a-f]{8}$")
            out_dir = Path(started["output_dir"])
            self.assertEqual(out_dir.parent, (cache / "runs").resolve())
            self.assertTrue(out_dir.is_dir())
            self.assertFalse((ws / "runs").exists())

            done = _wait_status(manager, "alice", job_id, "completed")
            self.assertEqual(done["returncode"], 0)
            self.assertTrue(done["ended_at"])
            self.assertIn("ARGS=-m models/fake.gguf -dev none -ngl 0 -t 8 -p 256 -n 64 -r 3 -o json", done["log_tail"])
            self.assertIn("DONE", done["log_tail"])
            self.assertEqual(runner.parse_result(out_dir)["tg64"]["avg"], 12)
            self.assertTrue((out_dir / "run.log").is_file())
            meta = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["owner"], "alice")
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(meta["spec"]["threads"], 8)
            self.assertEqual(manager.list_jobs("bob"), [])
            self.assertIsNone(manager.running_job())

    def test_duplicate_start_blocked_and_cancel_owner_and_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "slow")
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0}
            try:
                started = manager.start(spec, owner="alice")
                job_id = started["job_id"]
                self.assertEqual(started["status"], "running")
                self.assertIsNotNone(manager.running_job())
                # 等日志出现 STARTED，避免进程尚未写出日志就取消
                deadline = time.time() + 5
                while time.time() < deadline:
                    jobs = {job["job_id"]: job for job in manager.list_jobs("alice")}
                    if "STARTED" in (jobs[job_id]["log_tail"] or ""):
                        break
                    time.sleep(0.05)
                self.assertIn("STARTED", {job["job_id"]: job for job in manager.list_jobs("alice")}[job_id]["log_tail"])

                with self.assertRaises(runner.JobError) as ctx:
                    manager.start(spec, owner="bob")
                self.assertIn("阻止重复启动", str(ctx.exception))

                with self.assertRaises(runner.JobError) as ctx:
                    manager.cancel(job_id, "bob")
                self.assertIn("只能取消本人", str(ctx.exception))
                self.assertEqual(manager.running_job()["job_id"], job_id)

                cancelled = manager.cancel(job_id, "alice")
                self.assertEqual(cancelled["status"], "cancelled")
                self.assertIsNotNone(cancelled["returncode"])
                self.assertIsNone(manager.running_job())
                final = _wait_status(manager, "alice", job_id, "cancelled")
                self.assertEqual(final["status"], "cancelled")
                meta = json.loads((Path(cancelled["output_dir"]) / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["status"], "cancelled")
            finally:
                manager.stop_all()

    def test_empty_owner_and_cancel_unknown_job_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "fast")
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0}
            with self.assertRaises(runner.JobError):
                manager.start(spec, owner="  ")
            with self.assertRaises(runner.JobError):
                manager.cancel("job-does-not-exist", "alice")

    def test_cross_session_manager_sees_same_job_blocks_and_can_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "slow")
            manager_a = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            manager_b = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0}
            try:
                started = manager_a.start(spec, owner="alice")
                job_id = started["job_id"]
                # 模拟另一个浏览器会话/标签页：使用独立 JobManager 读取同一缓存目录
                self.assertEqual(manager_b.running_job()["job_id"], job_id)
                self.assertEqual([job["job_id"] for job in manager_b.list_jobs("alice")], [job_id])
                self.assertEqual(manager_b.list_jobs("bob"), [])
                with self.assertRaises(runner.JobError) as ctx:
                    manager_b.start(spec, owner="alice")
                self.assertIn("阻止重复启动", str(ctx.exception))
                with self.assertRaises(runner.JobError) as ctx:
                    manager_b.cancel(job_id, "bob")
                self.assertIn("只能取消本人", str(ctx.exception))

                # 另一个会话以同一本人标识取消：无 Popen 句柄时通过 PID 终止
                deadline = time.time() + 5
                while time.time() < deadline:
                    jobs = {job["job_id"]: job for job in manager_b.list_jobs("alice")}
                    if "STARTED" in (jobs[job_id]["log_tail"] or ""):
                        break
                    time.sleep(0.05)
                cancelled = manager_b.cancel(job_id, "alice")
                self.assertEqual(cancelled["status"], "cancelled")
                self.assertIsNone(manager_b.running_job())
                # 原会话管理器不得把跨会话取消覆盖成失败
                after_a = {job["job_id"]: job for job in manager_a.list_jobs("alice")}[job_id]
                self.assertEqual(after_a["status"], "cancelled")
                meta = json.loads((Path(cancelled["output_dir"]) / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["status"], "cancelled")
                self.assertEqual(meta["owner"], "alice")
            finally:
                manager_a.stop_all()
                manager_b.stop_all()

    def test_task_history_restored_after_new_manager(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "fast")
            manager_a = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 8, "ngl": 0}
            started = manager_a.start(spec, owner="alice")
            done = _wait_status(manager_a, "alice", started["job_id"], "completed")
            self.assertEqual(done["returncode"], 0)
            # 模拟 Streamlit 重启/新会话：全新管理器仅从缓存目录恢复历史
            manager_b = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            jobs = manager_b.list_jobs("alice")
            self.assertEqual(len(jobs), 1)
            restored = jobs[0]
            self.assertEqual(restored["job_id"], started["job_id"])
            self.assertEqual(restored["status"], "completed")
            self.assertEqual(restored["returncode"], 0)
            self.assertIn("DONE", restored["log_tail"])
            self.assertIsNone(manager_b.running_job())
            manager_a.stop_all()
            manager_b.stop_all()

    def test_concurrent_start_across_managers_only_one_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "slow")
            managers = [
                runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry),
                runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry),
            ]
            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0}
            barrier = threading.Barrier(2)
            started: list[dict] = []
            errors: list[str] = []
            lock = threading.Lock()

            def attempt(manager: runner.JobManager) -> None:
                barrier.wait(timeout=5)
                try:
                    job = manager.start(spec, owner="alice")
                except runner.JobError as exc:
                    with lock:
                        errors.append(str(exc))
                else:
                    with lock:
                        started.append(job)

            threads = [threading.Thread(target=attempt, args=(m,)) for m in managers]
            try:
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=15)
                self.assertEqual(len(started), 1, errors)
                self.assertEqual(len(errors), 1, errors)
                self.assertIn("阻止重复启动", errors[0])
                job_id = started[0]["job_id"]
                self.assertEqual(managers[0].running_job()["job_id"], job_id)
                self.assertEqual(managers[1].running_job()["job_id"], job_id)
            finally:
                for manager in managers:
                    manager.stop_all()

    def test_orphaned_running_record_marked_failed_with_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "fast")
            job_id = "job-20260101-000000-deadbeef"
            out_dir = cache / "runs" / job_id
            out_dir.mkdir(parents=True)
            log_path = out_dir / "run.log"
            log_path.write_text("partial log\n", encoding="utf-8")
            meta = {
                "job_id": job_id,
                "owner": "alice",
                "spec": {"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0},
                "command": ["fake"],
                "cwd": str(ws),
                "workspace_root": str(ws),
                "output_dir": str(out_dir.resolve()),
                "log_path": str(log_path.resolve()),
                "status": "running",
                "returncode": None,
                "started_at": "2026-01-01T00:00:00+08:00",
                "ended_at": None,
                "pid": 99999999,
                "pid_create_time": 1.0,
                "server_pid": 99999998,
                "server_create_time": 1.0,
            }
            (out_dir / "job.json").write_text(json.dumps(meta), encoding="utf-8")
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            jobs = manager.list_jobs("alice")
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["status"], "failed")
            self.assertIsNone(jobs[0]["returncode"])
            self.assertIn("未捕获到退出码", jobs[0].get("status_note", ""))
            persisted = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["status"], "failed")
            self.assertIsNone(manager.running_job())

    def test_cross_process_manager_lock_and_cancel(self):
        """另一个 Python 进程启动任务时，本进程仍能识别运行状态、阻止重复并取消。"""
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "slow")
            dashboard_dir = Path(__file__).resolve().parents[1]
            worker = ws / "fake" / "worker_slow.py"
            script = Path(tmp) / "child_start.py"
            info_file = Path(tmp) / "started.json"
            script.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "dashboard, ws, cache, base_py, worker, info = sys.argv[1:7]\n"
                "sys.path.insert(0, dashboard)\n"
                "from services import runner\n"
                "registry = runner.RunnerRegistry(\n"
                "    scripts={'cpu': runner.ScriptSpec(id='cpu', title='跨进程替身', backend='cpu',\n"
                "        exe_rel='fake/worker_slow.py', device='none', argv_prefix=(base_py, worker))},\n"
                "    models={'Fake Q8': 'models/fake.gguf'},\n"
                ")\n"
                "manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)\n"
                "spec = {'backend': 'cpu', 'model': 'Fake Q8', 'threads': 4, 'ngl': 0}\n"
                "job = manager.start(spec, owner='alice')\n"
                "Path(info).write_text(json.dumps({'job_id': job['job_id']}), encoding='utf-8')\n"
                "sys.stdin.readline()\n",
                encoding="utf-8",
            )
            child = subprocess.Popen(
                [sys.executable, str(script), str(dashboard_dir), str(ws), str(cache),
                 _BASE_PYTHON, str(worker), str(info_file)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            try:
                deadline = time.time() + 8
                while time.time() < deadline and not info_file.is_file():
                    if child.poll() is not None:
                        break
                    time.sleep(0.05)
                if not info_file.is_file():
                    output = child.stdout.read() if child.stdout else ""
                    self.fail(f"子进程未能启动任务：rc={child.poll()} output={output}")
                job_id = json.loads(info_file.read_text(encoding="utf-8"))["job_id"]
                running = manager.running_job()
                self.assertIsNotNone(running)
                self.assertEqual(running["job_id"], job_id)
                with self.assertRaises(runner.JobError) as ctx:
                    manager.start({"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0}, owner="bob")
                self.assertIn("阻止重复启动", str(ctx.exception))
                cancelled = manager.cancel(job_id, "alice")
                self.assertEqual(cancelled["status"], "cancelled")
                self.assertIsNone(manager.running_job())
                self.assertEqual(manager.list_jobs("alice")[0]["status"], "cancelled")
            finally:
                try:
                    if child.poll() is None and child.stdin is not None:
                        child.stdin.write("\n")
                        child.stdin.flush()
                        child.stdin.close()
                    child.wait(timeout=5)
                except Exception:
                    child.kill()
                    try:
                        child.wait(timeout=3)
                    except Exception:
                        pass
                if child.stdout is not None:
                    child.stdout.close()
                manager.stop_all()

    def test_local_owner_stable_and_anonymous(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            owner_a = runner.load_or_create_local_owner(cache)
            owner_b = runner.load_or_create_local_owner(cache)
            self.assertEqual(owner_a, owner_b)
            self.assertRegex(owner_a, r"^local-[0-9a-f]{32}$")
            self.assertTrue((cache / "runner_owner").is_file())
            other = runner.load_or_create_local_owner(Path(tmp) / "cache2")
            self.assertNotEqual(owner_a, other)

    def test_malformed_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            for payload in ("diagnostic\n[]", "[]", "[{}, {}]"):
                (Path(tmp) / "result.json").write_text(payload, encoding="utf8")
                with self.assertRaises(ValueError):
                    runner.parse_result(tmp)

    def test_popen_failure_cleans_job_directory_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, cache, registry = self._make_workspace(tmp, "fast")
            manager = runner.JobManager(cache_dir=cache, workspace_root=ws, registry=registry)
            spec = {"backend": "cpu", "model": "Fake Q8", "threads": 4, "ngl": 0}
            with mock.patch.object(runner.subprocess, "Popen", side_effect=OSError("模拟启动失败")):
                with self.assertRaises(runner.JobError):
                    manager.start(spec, owner="alice")
            leftover = list((cache / "runs").glob("job-*")) if (cache / "runs").is_dir() else []
            self.assertEqual(leftover, [])
            self.assertEqual(manager.list_jobs("alice"), [])
            self.assertIsNone(manager.running_job())
            started = manager.start(spec, owner="alice")
            try:
                done = _wait_status(manager, "alice", started["job_id"], "completed")
                self.assertEqual(done["returncode"], 0)
            finally:
                manager.stop_all()


if __name__ == "__main__":
    unittest.main()