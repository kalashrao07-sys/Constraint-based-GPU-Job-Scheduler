"""E3 supervisor: runs web, scheduler, monitor and autoscaler as separate processes and restarts them.

    python run.py          (calls main() below)
Each restart is preceded by a database consistency check. Jobs run on the provider laptops, so restarting
the server never touches them.
"""
import contextlib
import os
import signal
import subprocess
import sys
import time

import psutil

import config
from e2_persistence import Repository

from . import recovery

# (name, module) of each child, started with 'python -m module'
CHILDREN = [("web", "e4_web.app"), ("scheduler", "e1_scheduling.scheduler"),
            ("monitor", "e3_runtime.provider_monitor"), ("autoscaler", "e3_runtime.autoscaler")]


class Supervisor:
    def __init__(self, repo):
        self.repo = repo
        self.procs = {}
        self.restarts = {name: [] for name, _ in CHILDREN}  # recent restart times, to spot a crash loop
        self._logs = {}

    def spawn(self, name, module):
        """Start one child as its own OS process, with its output going to <name>.log."""
        config.ensure_dirs()
        old = self._logs.pop(name, None)
        if old is not None:
            old.close()  # the previous child is gone; don't leak its log handle on every restart
        # This handle has to outlive the function (it is the child's stdout), so no `with` here.
        # It is closed on the next spawn of the same child and in stop_all().
        logf = open(os.path.join(config.LOG_DIR, f"{name}.log"), "a", encoding="utf-8")  # noqa: SIM115
        self._logs[name] = logf
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # -u so log lines show up immediately; cwd lets the child find the config module
        p = subprocess.Popen([sys.executable, "-u", "-m", module], cwd=config.BASE_DIR,
                             stdout=logf, stderr=subprocess.STDOUT, creationflags=flags)
        self.procs[name] = p
        print(f"[E3] started {name} (pid {p.pid})", flush=True)

    def start_all(self):
        """Start every child once."""
        for name, module in CHILDREN:
            self.spawn(name, module)

    def check_children(self):
        """Restart any child that has exited. Returns the names restarted."""
        restarted = []
        now = time.time()
        for name, module in CHILDREN:
            p = self.procs.get(name)
            if p is not None and p.poll() is None:
                continue
            code = None if p is None else p.returncode
            # only restarts from the last minute count towards a crash loop
            hist = [t for t in self.restarts[name] if now - t < 60]
            self.restarts[name] = hist + [now]
            print(f"[E3] {name} exited (code {code}); restarting", flush=True)
            problems = recovery.verify(self.repo)
            print("[E3] stored state is consistent" if not problems else f"[E3] INCONSISTENT: {problems}",
                  flush=True)
            if len(hist) >= 5:
                time.sleep(5)  # crash loop: wait so a broken child doesn't spin the CPU
            self.spawn(name, module)
            restarted.append(name)
        return restarted

    def stop_all(self):
        """Terminate the children, wait 5 s in total, then force-kill the rest. Provider jobs keep running."""
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        deadline = time.time() + 5
        for p in self.procs.values():
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                # the child may exit between the timeout and here
                with contextlib.suppress(psutil.Error):
                    recovery.kill_tree(psutil.Process(p.pid))
        for logf in self._logs.values():
            logf.close()
        self._logs.clear()


def main():
    """Entry point of run.py: set up the database and demo users, then supervise until Ctrl+C."""
    config.ensure_dirs()
    repo = Repository()
    repo.init()
    for username, password, role in config.SEED_USERS:
        if config.BEHIND_PROXY and role != "admin" and not config.SEED_ON_HOST:
            continue  # public host: no default-password demo accounts
        try:
            uid = repo.create_user(username, password, role)
            if config.CREDITS_ENABLED and config.PORTAL == "exchange" and role == "submitter":
                repo.credit(uid, config.SIGNUP_CREDITS, "Welcome credits")
            print(f"[E3] created {role} account: {username}")
        except Exception:
            pass  # most likely the account exists already from an earlier run
    print(f"[E3] portal: {config.PORTAL}; data folder: {config.DATA_DIR}")
    providers = [p["name"] for p in repo.list_providers()]
    print(f"[E3] server starting; providers: {providers or 'none registered yet'}")
    problems = recovery.verify(repo)
    print("[E3] stored state is consistent" if not problems else f"[E3] INCONSISTENT at start: {problems}")
    sup = Supervisor(repo)

    def on_sigterm(signum, frame):
        raise KeyboardInterrupt  # so 'terminate' goes through the same clean shutdown as Ctrl+C

    signal.signal(signal.SIGTERM, on_sigterm)
    sup.start_all()
    print(f"[E3] open http://localhost:{config.PORT}  (Ctrl+C to stop)", flush=True)
    try:
        while True:
            sup.check_children()
            time.sleep(1)
    except KeyboardInterrupt:
        print("[E3] stopping ...", flush=True)
    finally:
        sup.stop_all()


if __name__ == "__main__":
    main()
