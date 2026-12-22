"""受控单次测速执行器：登记脚本/模型/枚举、参数列表、shell=False、隔离输出目录。

默认不启动任何进程；只有显式调用 JobManager.start 才会启动。
任务登记、单任务锁与历史记录保存在本地缓存目录（``<cache>/runs/``），因此跨浏览器
会话/标签页以及 Streamlit 重启后仍能识别运行中任务、阻止重复启动并恢复历史列表；
原始归档目录始终只读，不写入任何文件。
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import psutil

from services.results import parse_result

from .storage import default_cache_dir

try:  # Windows 文件锁
    import msvcrt
except ImportError:  # pragma: no cover - 非 Windows
    msvcrt = None  # type: ignore[assignment]

try:  # POSIX 文件锁
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

ALLOWED_THREADS = (1, 2, 4, 8, 12, 16)
ALLOWED_NGL = (0, 4, 8, 12, 16, 20, 24, 28, 29)
ALLOWED_CUDA_NGL = (4, 8, 12, 16, 20, 24, 28, 29)
ALLOWED_BACKENDS = ("cpu", "cuda")
ALLOWED_MODELS = {
    "Qwen3-1.7B Q4_K_M": "gguf17/Q4_K_M.gguf",
    "Qwen3-0.6B Q8_0": "Qwen3-0.6B-Q8_0.gguf",
}


class JobError(Exception):
    """参数校验、预检、并发锁或任务状态错误。"""


@dataclass(frozen=True)
class ScriptSpec:
    id: str
    title: str
    backend: str
    exe_rel: str
    device: str
    argv_prefix: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunnerRegistry:
    scripts: dict[str, ScriptSpec]
    models: dict[str, str]
    allowed_threads: tuple[int, ...] = ALLOWED_THREADS
    allowed_ngl_cpu: tuple[int, ...] = (0,)
    allowed_ngl_cuda: tuple[int, ...] = ALLOWED_CUDA_NGL
    fixed_tokens_prompt: int = 256
    fixed_tokens_gen: int = 64
    fixed_repeats: int = 3


DEFAULT_REGISTRY = RunnerRegistry(
    scripts={
        "cpu": ScriptSpec(
            id="cpu",
            title="CPU 单次测速（llama-bench）",
            backend="cpu",
            exe_rel="runtime/llama-bench.exe",
            device="none",
        ),
        "cuda": ScriptSpec(
            id="cuda",
            title="CUDA 单次测速（llama-bench）",
            backend="cuda",
            exe_rel="cuda124/llama-bench.exe",
            device="CUDA0",
        ),
    },
    models=dict(ALLOWED_MODELS),
)

# 同进程内不同线程（例如多个 Streamlit 会话同时请求）共用的互斥锁；
# 跨进程由缓存目录旁的 OS 文件锁保证，进程异常退出时 OS 会自动释放文件锁。
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()

try:
    _SERVER_CREATE_TIME: float | None = psutil.Process(os.getpid()).create_time()
except Exception:  # pragma: no cover - 极端环境下仅退回无校验的进程存活判断
    _SERVER_CREATE_TIME = None


def default_workspace_root() -> Path:
    override = os.environ.get("QWEN_WORKSPACE_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    # dashboard/services/runner.py -> dashboard -> course-qwen -> llama.cpp -> 父工作目录
    return Path(__file__).resolve().parents[4]


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _state_lock(runs_dir: Path, timeout: float = 10.0) -> Iterator[None]:
    """对 ``<cache>/runs`` 的任务状态做跨线程、跨进程互斥。

    锁只在启动/刷新/取消等短临界区持有，进程崩溃时由操作系统释放；任务是否仍在运行
    通过 ``job.json`` 中的 PID 与进程创建时间校验，不依赖易残留的“活动锁文件”。
    """
    try:
        runs_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise JobError(f"无法创建测速缓存目录：{exc}") from exc
    lock_path = runs_dir / ".state.lock"
    tlock = _thread_lock_for(lock_path)
    deadline = time.monotonic() + timeout
    if not tlock.acquire(timeout=timeout):
        raise JobError("其他会话正在更新受控测速任务，请稍后重试。")
    handle = None
    try:
        try:
            handle = lock_path.open("a+b")
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
        except OSError as exc:
            raise JobError(f"无法打开测速状态锁文件：{exc}") from exc
        while True:
            try:
                handle.seek(0)
                if msvcrt is not None:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise JobError("其他进程正在更新受控测速任务，请稍后重试。")
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                handle.seek(0)
                if msvcrt is not None:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        tlock.release()


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _process_alive(pid: Any, create_time: Any) -> bool:
    """PID 存活判断；若记录了进程创建时间则同时校验，避免 PID 复用误判。"""
    if type(pid) is not int or pid <= 0:
        return False
    expected: float | None = None
    if isinstance(create_time, (int, float)) and not isinstance(create_time, bool):
        expected = float(create_time)
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if expected is not None and abs(proc.create_time() - expected) > 1.0:
            return False
        return proc.is_running()
    except psutil.NoSuchProcess:
        return False
    except psutil.ZombieProcess:
        return False
    except psutil.AccessDenied:
        return psutil.pid_exists(pid)
    except (psutil.Error, OSError):
        return psutil.pid_exists(pid)


def _wait_process_gone(pid: int, create_time: Any, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_alive(pid, create_time):
            return True
        time.sleep(0.05)
    return not _process_alive(pid, create_time)


def _terminate_popen(proc: subprocess.Popen) -> int | None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
    return proc.poll()


def load_or_create_local_owner(cache_dir: Path | str | None = None) -> str:
    """返回本机缓存目录对应的稳定所有者标识（随机 UUID，不含任何个人信息）。

    首次调用时原子创建 ``<cache>/runner_owner``，后续所有浏览器会话、新标签页和
    Streamlit 重启都读取同一标识，因此“本人启动的任务”在跨会话后仍可查看与取消。
    """
    cache = Path(cache_dir).expanduser().resolve() if cache_dir else default_cache_dir()
    owner_path = cache / "runner_owner"
    for _ in range(8):
        try:
            existing = owner_path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        except OSError:
            pass
        try:
            cache.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(owner_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            time.sleep(0.02)
            continue
        except OSError as exc:
            raise JobError(f"无法写入本地任务所有者标识：{exc}") from exc
        owner = f"local-{uuid.uuid4().hex}"
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(owner + "\n")
        return owner
    try:
        existing = owner_path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    raise JobError("无法读取或创建本地任务所有者标识。")


def validate_spec(spec: Any, registry: RunnerRegistry | None = None) -> dict:
    """只接受登记过的字段与枚举值；拒绝未知字段与任意输入。"""
    reg = registry or DEFAULT_REGISTRY
    if not isinstance(spec, dict):
        raise JobError("测速参数应为对象")
    allowed_keys = {"backend", "model", "threads", "ngl"}
    unknown = set(spec) - allowed_keys
    missing = allowed_keys - set(spec)
    if unknown:
        raise JobError("存在未登记的参数字段：" + "、".join(sorted(map(str, unknown))))
    if missing:
        raise JobError("缺少参数字段：" + "、".join(sorted(map(str, missing))))
    backend = spec["backend"]
    if not isinstance(backend, str) or backend not in reg.scripts:
        raise JobError(f"未登记的测速脚本/后端：{backend!r}")
    model = spec["model"]
    if not isinstance(model, str) or model not in reg.models:
        raise JobError(f"未登记的模型：{model!r}")
    threads = spec["threads"]
    if type(threads) is not int or threads not in reg.allowed_threads:
        raise JobError(f"线程数必须为登记枚举之一：{reg.allowed_threads}")
    ngl = spec["ngl"]
    if type(ngl) is not int:
        raise JobError("ngl 必须为整数")
    if backend == "cpu":
        if ngl != 0:
            raise JobError("CPU 测速的 ngl 只能为 0")
    else:
        if ngl not in reg.allowed_ngl_cuda:
            raise JobError(f"CUDA 测速的 ngl 必须为登记枚举之一：{reg.allowed_ngl_cuda}")
    return {"backend": backend, "model": model, "threads": threads, "ngl": ngl}


def build_preview(
    spec: Any,
    workspace_root: Path | str | None = None,
    registry: RunnerRegistry | None = None,
    runs_base: Path | str | None = None,
) -> dict:
    """生成命令预览与预检问题；不执行任何进程、不创建任何目录。"""
    reg = registry or DEFAULT_REGISTRY
    workspace = Path(workspace_root).resolve() if workspace_root else default_workspace_root()
    try:
        normalized = validate_spec(spec, reg)
    except JobError as exc:
        return {
            "ok": False,
            "spec": None,
            "command": [],
            "cwd": str(workspace),
            "problems": [str(exc)],
            "output_base": str(Path(runs_base).resolve()) if runs_base else "",
            "script_title": "",
        }
    script = reg.scripts[normalized["backend"]]
    exe_path = workspace / script.exe_rel
    model_rel = reg.models[normalized["model"]]
    model_path = workspace / model_rel
    if script.argv_prefix:
        head = [str(part) for part in script.argv_prefix]
    else:
        head = [str(exe_path)]
    command = head + [
        "-m", model_rel,
        "-dev", script.device,
        "-ngl", str(normalized["ngl"]),
        "-t", str(normalized["threads"]),
        "-p", str(reg.fixed_tokens_prompt),
        "-n", str(reg.fixed_tokens_gen),
        "-r", str(reg.fixed_repeats),
        "-o", "json",
    ]
    problems: list[str] = []
    if not exe_path.is_file():
        problems.append(
            f"未找到可执行文件：{exe_path}。请按课程 README 将 llama.cpp 运行包放到与 llama.cpp 同级的 "
            f"{exe_path.parent.name}/ 目录，或设置 QWEN_WORKSPACE_ROOT。"
        )
    if not model_path.is_file():
        problems.append(
            f"未找到模型文件：{model_path}。课程仓库不提交权重，请按 README 准备对应量化模型并核对哈希。"
        )
    return {
        "ok": not problems,
        "spec": normalized,
        "command": command,
        "cwd": str(workspace),
        "problems": problems,
        "output_base": str((Path(runs_base) if runs_base else default_cache_dir() / "runs").resolve()),
        "script_title": script.title,
        "exe_path": str(exe_path),
        "model_path": str(model_path),
    }


class JobManager:
    """受控测速任务管理：锁与历史落在缓存目录，跨会话/进程共享。

    - 同一缓存目录同一时间只允许一个 ``running`` 任务（跨线程、跨进程文件锁 + 存活校验）。
    - 每个任务的元数据写入 ``runs/job-.../job.json``，新会话或重启后可恢复任务列表。
    - 只有任务记录中的 owner 可以取消对应任务；本机页面使用缓存目录中的稳定随机 owner。
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        workspace_root: Path | str | None = None,
        registry: RunnerRegistry | None = None,
    ):
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else default_cache_dir()
        self.runs_dir = self.cache_dir / "runs"
        self.workspace_root = Path(workspace_root).expanduser().resolve() if workspace_root else default_workspace_root()
        self.registry = registry or DEFAULT_REGISTRY
        self._procs: dict[str, subprocess.Popen] = {}
        self._log_handles: dict[str, Any] = {}

    # ------------------------------------------------------------------ preview
    def preview(self, spec: Any) -> dict:
        return build_preview(spec, self.workspace_root, self.registry, self.runs_dir)

    # --------------------------------------------------------------- persistence
    def _meta_from_job(self, job: dict) -> dict:
        meta = {
            "job_id": job["job_id"],
            "owner": job["owner"],
            "spec": job["spec"],
            "command": job["command"],
            "cwd": job["cwd"],
            "workspace_root": job["workspace_root"],
            "output_dir": job["output_dir"],
            "log_path": job["log_path"],
            "status": job["status"],
            "returncode": job["returncode"],
            "started_at": job["started_at"],
            "ended_at": job["ended_at"],
            "pid": job.get("pid"),
            "pid_create_time": job.get("pid_create_time"),
            "server_pid": job.get("server_pid"),
            "server_create_time": job.get("server_create_time"),
        }
        if job.get("status_note"):
            meta["status_note"] = job["status_note"]
        return meta

    def _write_job(self, job: dict) -> None:
        meta_path = Path(job["output_dir"]) / "job.json"
        _atomic_write_json(meta_path, self._meta_from_job(job))

    def _validated_path(self, raw: Any, fallback: Path | None = None) -> Path | None:
        try:
            candidate = Path(str(raw)) if raw is not None else fallback
            if candidate is None:
                return None
            resolved = candidate.resolve()
            resolved.relative_to(self.runs_dir.resolve())
            return resolved
        except (OSError, ValueError):
            return None

    def _load_disk_jobs(self) -> dict[str, dict]:
        jobs: dict[str, dict] = {}
        if not self.runs_dir.is_dir():
            return jobs
        for meta_path in sorted(self.runs_dir.glob("job-*/job.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict) or not isinstance(meta.get("job_id"), str):
                continue
            out_dir = self._validated_path(meta.get("output_dir"), meta_path.parent)
            log_path = self._validated_path(meta.get("log_path"), meta_path.parent / "run.log")
            if out_dir is None or log_path is None:
                continue
            meta["output_dir"] = str(out_dir)
            meta["log_path"] = str(log_path)
            meta.setdefault("status_note", "")
            jobs[meta["job_id"]] = meta
        return jobs

    def _close_handle(self, job_id: str) -> None:
        handle = self._log_handles.pop(job_id, None)
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass

    # ------------------------------------------------------------- reconciliation
    def _reconcile_locked(self, jobs: dict[str, dict]) -> dict[str, dict]:
        """在持有状态锁时根据内存句柄与 PID 存活情况更新任务状态并写回。"""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        current_pid = os.getpid()
        for job_id, job in list(jobs.items()):
            status = job.get("status", "running")
            proc = self._procs.get(job_id)
            if proc is not None:
                code = proc.poll()
                if status == "cancelled":
                    if code is None:
                        code = _terminate_popen(proc)
                    self._close_handle(job_id)
                    self._procs.pop(job_id, None)
                    if code is not None and job.get("returncode") is None:
                        job["returncode"] = int(code)
                        try:
                            self._write_job(job)
                        except OSError:
                            pass
                    continue
                if code is not None:
                    self._close_handle(job_id)
                    self._procs.pop(job_id, None)
                    # 只有仍在运行，或此前被其他进程标记为“未捕获退出码的失败”时才更新。
                    if status == "running" or (status == "failed" and job.get("returncode") is None):
                        job["status"] = "completed" if code == 0 else "failed"
                        job["returncode"] = int(code)
                        job["ended_at"] = now
                        job.pop("status_note", None)
                        if code == 0:
                            try:
                                parse_result(job["output_dir"])
                            except (OSError, ValueError, TypeError) as exc:
                                job["status"] = "failed"
                                job["status_note"] = f"测速结果无效：{exc}"
                        try:
                            self._write_job(job)
                        except OSError:
                            pass
                    continue
                # 自己的子进程仍存活，但磁盘状态被外部写成非 running：终止并保留外部状态（如已取消）。
                if status != "running":
                    _terminate_popen(proc)
                    self._close_handle(job_id)
                    self._procs.pop(job_id, None)
                    continue
                continue

            if status != "running":
                continue
            pid = job.get("pid")
            if _process_alive(pid, job.get("pid_create_time")):
                continue
            server_pid = job.get("server_pid")
            if (
                isinstance(server_pid, int)
                and server_pid != current_pid
                and _process_alive(server_pid, job.get("server_create_time"))
            ):
                # 另一个仍存活的 Streamlit 进程持有该子进程的 Popen 句柄，由其负责回收退出码，
                # 当前进程只报告运行中，避免把正常完成误判为失败。
                continue
            job["status"] = "failed"
            job["returncode"] = None
            job["ended_at"] = now
            job["status_note"] = "测速进程已结束，但当前进程未捕获到退出码（可能由其他会话或服务重启后回收）。"
            try:
                self._write_job(job)
            except OSError:
                pass
        return jobs

    def _refresh_locked(self) -> dict[str, dict]:
        jobs = self._load_disk_jobs()
        return self._reconcile_locked(jobs)

    def _refresh(self) -> dict[str, dict]:
        if not self.runs_dir.is_dir():
            return {}
        with _state_lock(self.runs_dir):
            return self._refresh_locked()

    # ---------------------------------------------------------------- snapshots
    @staticmethod
    def _tail(path: str, limit: int = 4000) -> str:
        try:
            data = Path(path).read_bytes()
        except OSError:
            return ""
        return data[-limit:].decode("utf-8", "replace")

    def snapshot(self, job: dict) -> dict:
        snap = {
            "job_id": job["job_id"],
            "spec": job["spec"],
            "command": job["command"],
            "cwd": job["cwd"],
            "output_dir": job["output_dir"],
            "log_path": job["log_path"],
            "status": job["status"],
            "returncode": job["returncode"],
            "started_at": job["started_at"],
            "ended_at": job["ended_at"],
            "log_tail": self._tail(job["log_path"]),
        }
        if job.get("status_note"):
            snap["status_note"] = job["status_note"]
        return snap

    # ------------------------------------------------------------------ queries
    def running_job(self) -> dict | None:
        jobs = self._refresh()
        running = [job for job in jobs.values() if job.get("status") == "running"]
        if not running:
            return None
        running.sort(key=lambda item: (str(item.get("started_at") or ""), str(item.get("job_id") or "")))
        return self.snapshot(running[0])

    def list_jobs(self, owner: str | None = None) -> list[dict]:
        jobs = self._refresh()
        result = [
            self.snapshot(job)
            for job in jobs.values()
            if owner is None or job.get("owner") == owner
        ]
        result.sort(key=lambda item: (str(item.get("started_at") or ""), str(item.get("job_id") or "")), reverse=True)
        return result

    # ------------------------------------------------------------------- start
    def start(self, spec: Any, owner: str) -> dict:
        if not isinstance(owner, str) or not owner.strip():
            raise JobError("缺少任务所有者标识，无法登记任务")
        preview = self.preview(spec)
        if not preview["ok"]:
            raise JobError("；".join(preview["problems"]))

        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise JobError(f"无法创建测速缓存目录：{exc}") from exc

        with _state_lock(self.runs_dir):
            jobs = self._refresh_locked()
            running = [job for job in jobs.values() if job.get("status") == "running"]
            if running:
                running.sort(key=lambda item: (str(item.get("started_at") or ""), str(item.get("job_id") or "")))
                current = running[0]
                raise JobError(
                    f"已有任务正在运行（job_id={current['job_id']}），已阻止重复启动；"
                    "请等待完成或先取消本人启动的任务，避免测速互相干扰。"
                )

            out_dir: Path | None = None
            job_id = ""
            for _ in range(5):
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                candidate_id = f"job-{stamp}-{uuid.uuid4().hex[:8]}"
                candidate_dir = self.runs_dir / candidate_id
                try:
                    candidate_dir.mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    continue
                except OSError as exc:
                    raise JobError(f"无法创建任务输出目录：{exc}") from exc
                job_id = candidate_id
                out_dir = candidate_dir
                break
            if out_dir is None:
                raise JobError("无法创建唯一任务输出目录，请重试。")

            log_path = out_dir / "run.log"
            log_handle = None
            proc: subprocess.Popen | None = None
            try:
                log_handle = log_path.open("wb")
                with (out_dir / "result.json").open("wb") as result_file:
                    proc = subprocess.Popen(
                        preview["command"], cwd=preview["cwd"], shell=False,
                        stdin=subprocess.DEVNULL, stdout=result_file, stderr=log_handle,
                    )
            except OSError as exc:
                if log_handle is not None:
                    try:
                        log_handle.close()
                    except OSError:
                        pass
                if proc is not None:
                    _terminate_popen(proc)
                try:
                    (out_dir / "run.log").unlink(missing_ok=True)
                    (out_dir / "result.json").unlink(missing_ok=True)
                    out_dir.rmdir()
                except OSError:
                    pass
                raise JobError(f"无法启动测速进程：{exc}") from exc

            try:
                pid_create_time: float | None = psutil.Process(proc.pid).create_time()
            except Exception:
                pid_create_time = None
            job = {
                "job_id": job_id,
                "owner": owner,
                "spec": preview["spec"],
                "command": preview["command"],
                "cwd": preview["cwd"],
                "workspace_root": str(self.workspace_root),
                "output_dir": str(out_dir),
                "log_path": str(log_path),
                "status": "running",
                "returncode": None,
                "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "ended_at": None,
                "pid": proc.pid,
                "pid_create_time": pid_create_time,
                "server_pid": os.getpid(),
                "server_create_time": _SERVER_CREATE_TIME,
            }
            try:
                self._write_job(job)
            except OSError as exc:
                _terminate_popen(proc)
                try:
                    log_handle.close()
                except OSError:
                    pass
                try:
                    (out_dir / "run.log").unlink(missing_ok=True)
                    (out_dir / "result.json").unlink(missing_ok=True)
                    out_dir.rmdir()
                except OSError:
                    pass
                raise JobError(f"无法写入任务元数据：{exc}") from exc
            self._procs[job_id] = proc
            self._log_handles[job_id] = log_handle
            return self.snapshot(job)

    # ------------------------------------------------------------------ cancel
    def cancel(self, job_id: str, owner: str) -> dict:
        if not self.runs_dir.is_dir():
            raise JobError("任务不存在，或已不在当前服务进程中")
        with _state_lock(self.runs_dir):
            jobs = self._refresh_locked()
            job = jobs.get(job_id)
            if job is None:
                raise JobError("任务不存在，或已不在当前服务进程中")
            if job.get("owner") != owner:
                raise JobError("只能取消本人启动的任务")
            if job.get("status") != "running":
                return self.snapshot(job)

            proc = self._procs.get(job_id)
            returncode: int | None = None
            if proc is not None:
                returncode = _terminate_popen(proc)
                self._close_handle(job_id)
                self._procs.pop(job_id, None)
            else:
                pid = job.get("pid")
                pid_create_time = job.get("pid_create_time")
                if _process_alive(pid, pid_create_time):
                    try:
                        target = psutil.Process(pid)
                        target.terminate()
                        if not _wait_process_gone(pid, pid_create_time, 3.0):
                            target.kill()
                            _wait_process_gone(pid, pid_create_time, 3.0)
                        try:
                            code = target.returncode()
                            if isinstance(code, int):
                                returncode = code
                        except Exception:
                            returncode = None
                    except psutil.NoSuchProcess:
                        returncode = None
                    except psutil.AccessDenied as exc:
                        raise JobError(f"无法终止测速进程：{exc}") from exc

            job["status"] = "cancelled"
            job["returncode"] = returncode
            job["ended_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            job.pop("status_note", None)
            try:
                self._write_job(job)
            except OSError as exc:
                raise JobError(f"任务已终止，但写入取消状态失败：{exc}") from exc
            return self.snapshot(job)

    # ----------------------------------------------------------------- cleanup
    def stop_all(self) -> None:
        """仅用于测试清理：终止本管理器持有句柄的后台进程并结束其任务。"""
        if not self.runs_dir.is_dir():
            return
        with _state_lock(self.runs_dir):
            jobs = self._refresh_locked()
            for job_id, proc in list(self._procs.items()):
                code = proc.poll()
                if code is None:
                    code = _terminate_popen(proc)
                self._close_handle(job_id)
                self._procs.pop(job_id, None)
                job = jobs.get(job_id)
                if job is not None and job.get("status") == "running":
                    job["status"] = "cancelled"
                    job["returncode"] = code
                    job["ended_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                    try:
                        self._write_job(job)
                    except OSError:
                        pass
            for job_id in list(self._log_handles):
                self._close_handle(job_id)