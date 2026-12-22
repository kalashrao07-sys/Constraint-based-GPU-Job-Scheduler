"""Local job runner (single-machine mode): runs committed jobs, enforces durations, records GPU stats.

    python -m e3_runtime.gpu_runner
Only the whitelisted scripts in e3_runtime/jobs can run, and they only get numbers from the database record.
"""
import contextlib
import os
import subprocess
import sys
import time

import psutil

import config
from e2_persistence import Repository

from . import recovery
from .agent import summarise as _summarise

JOBS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs")
JOB_SCRIPTS = {  # whitelist
    "matmul": os.path.join(JOBS_DIR, "matmul_benchmark.py"),
    "train": os.path.join(JOBS_DIR, "mlp_training.py"),
}


def _smi(query):
    """Rows of `nvidia-smi --query-gpu=<query>` as lists of strings."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError("nvidia-smi not available - is the NVIDIA driver installed? "
                           "(use GPUSCHED_MODE=dev only on a machine without an NVIDIA GPU)") from e
    return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def probe_gpus():
    """Return [{'index','name','type','memory_gb'}] for the pool."""
    if config.GPU_MODE == "dev":
        return [{"index": 0, "name": "DEV (no real GPU)", "type": "DEV",
                 "memory_gb": float(os.environ.get("GPUSCHED_DEV_MEM_GB", "4"))}]
    gpus = []
    for idx, name, mem_mib in _smi("index,name,memory.total"):
        gpus.append({"index": int(idx), "name": name,
                     "type": name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip(),
                     "memory_gb": round(float(mem_mib) / 1024.0, 2)})
    return gpus


def register_gpus(repo):
    """Put the discovered GPU(s) in the pool (E2). Safe to call repeatedly."""
    return [repo.upsert_real_gpu(g["index"], g["name"], g["type"], g["memory_gb"]) for g in probe_gpus()]


def read_stats():
    """{device_index: (mem_used_mb, util_pct)}"""
    if config.GPU_MODE == "dev":
        return {0: (0.0, 0.0)}
    try:
        return {int(i): (float(m), float(u)) for i, m, u in _smi("index,memory.used,utilization.gpu")}
    except (RuntimeError, ValueError):
        return {}


def build_command(a):
    """Command for an assignment. Whitelisted script + numbers only."""
    script = JOB_SCRIPTS[a["template"]]
    return [sys.executable, "-u", script,
            "--memory-gb", f"{float(a['memory_gb']):.3f}",
            "--deadline-epoch", f"{float(a['end_time']):.3f}",
            "--overhead-gb", str(config.CUDA_OVERHEAD_GB),
            "--device", "cpu" if config.GPU_MODE == "dev" else "cuda"]


class Runner:
    """Starts and watches the jobs of this machine."""
    def __init__(self, repo):
        self.repo = repo
        self.live = {}  # assignment_id -> dict(proc, popen, job_id, end, log)

    def launch(self, a):
        config.ensure_dirs()
        log_path = os.path.join(config.LOG_DIR, f"job_{a['job_id']}.log")
        env = os.environ.copy()
        if config.GPU_MODE != "dev" and a.get("device_index") is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(a["device_index"])
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            with open(log_path, "w", encoding="utf-8") as logf:
                p = subprocess.Popen(build_command(a), stdout=logf, stderr=subprocess.STDOUT,
                                     cwd=config.BASE_DIR, env=env, creationflags=flags)
        except Exception as e:  # could not even start: release the GPU
            self.repo.complete_job(a["job_id"], f"failed to start: {e}")
            print(f"[E3] job {a['job_id']} failed to start: {e}", flush=True)
            return
        self.repo.mark_launched(a["assignment_id"], p.pid)
        self.live[a["assignment_id"]] = {"proc": psutil.Process(p.pid), "popen": p, "job_id": a["job_id"],
                                         "end": a["end_time"], "log": log_path}
        print(f"[E3] job {a['job_id']} started (pid {p.pid})", flush=True)

    def adopt(self, assignment, proc):
        """Take over a job process found running after a restart (we have no Popen handle for it)."""
        self.live[assignment["assignment_id"]] = {
            "proc": proc, "popen": None, "job_id": assignment["job_id"], "end": assignment["end_time"],
            "log": os.path.join(config.LOG_DIR, f"job_{assignment['job_id']}.log")}
        print(f"[E3] adopted running job {assignment['job_id']} (pid {proc.pid}) after restart", flush=True)

    def poll(self, now=None):
        """Finish jobs that ended and kill the ones that ran past their end time plus grace."""
        now = time.time() if now is None else now
        for aid in list(self.live):
            e = self.live[aid]
            rc = e["popen"].poll() if e["popen"] is not None else (None if e["proc"].is_running() else 0)
            if rc is None and now > e["end"] + config.KILL_GRACE_S:
                recovery.kill_tree(e["proc"])
                if e["popen"] is not None:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        e["popen"].wait(timeout=5)  # reap the killed process
                note, rc = "stopped: exceeded the declared duration", "killed"
            elif rc is None:
                continue
            else:
                if e["popen"] is not None:
                    note = _summarise(e["log"], rc)
                else:
                    note = "finished (adopted after restart)"
            self.repo.complete_job(e["job_id"], note)
            print(f"[E3] job {e['job_id']} {note}", flush=True)
            del self.live[aid]

    def step(self):
        """Launch what E1 committed, then check the running jobs."""
        for a in self.repo.unlaunched_assignments():
            self.launch(a)
        self.poll()


def main():
    repo = Repository()
    repo.init()
    runner = Runner(repo)
    rep = recovery.reconcile(repo)
    for a, proc in rep["adopted"]:
        runner.adopt(a, proc)
    if rep["requeued"]:
        print(f"[E3] recovery re-queued jobs {rep['requeued']}", flush=True)
    print("[E3] runner started", flush=True)
    last_stats = 0.0
    gpu_by_index = {}
    while True:
        try:
            runner.step()
            if time.time() - last_stats >= 2.0:  # GPU stats every 2 s are enough for the pool page
                last_stats = time.time()
                gpu_by_index = {g["device_index"]: g["gpu_id"] for g in repo.list_all_gpus()
                                if not g["is_simulated"]}
                for idx, (mem, util) in read_stats().items():
                    if idx in gpu_by_index:
                        repo.update_gpu_stats(gpu_by_index[idx], mem, util)
        except Exception as e:
            print(f"[E3] runner step failed: {e}", file=sys.stderr, flush=True)
        time.sleep(config.RUNNER_POLL_S)


if __name__ == "__main__":
    main()
