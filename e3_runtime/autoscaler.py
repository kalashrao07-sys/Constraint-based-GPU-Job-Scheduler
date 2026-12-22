"""Autoscaler: adds simulated ELASTIC-n GPU nodes when jobs pile up and removes them again when idle.

    python -m e3_runtime.autoscaler        (started by the supervisor)

Thresholds come from the GPUSCHED_SCALE_* environment variables below. Real GPUs are never touched, and
all changes go through the E2 Repository (nodes are soft-deleted so job history stays valid).
"""
import os
import time

from e2_persistence import Repository

PREFIX = "ELASTIC-"
UP_WAITING = int(os.environ.get("GPUSCHED_SCALE_UP_WAITING", "3"))   # queued + held jobs that trigger +1
MAX_NODES = int(os.environ.get("GPUSCHED_SCALE_MAX", "4"))
IDLE_S = float(os.environ.get("GPUSCHED_SCALE_IDLE_S", "30"))
COOLDOWN_S = float(os.environ.get("GPUSCHED_SCALE_COOLDOWN_S", "4"))   # lets the scheduler place jobs first
NODE_MEM_GB = float(os.environ.get("GPUSCHED_SCALE_MEM_GB", "8"))
POLL_S = 2.0


def step(repo, state, now=None):
    """One scaling decision. `state` is a dict the caller keeps between calls; returns a message or None."""
    now = time.time() if now is None else now
    waiting = len(repo.list_open_jobs())
    nodes = [g for g in repo.list_all_gpus() if str(g["name"]).startswith(PREFIX)]
    on = [g for g in nodes if g["status"] == "active"]
    off = [g for g in nodes if g["status"] != "active"]
    busy = [g for g in on if g["current_job_id"] is not None]
    if waiting or busy:
        state["idle_since"] = None
    elif state.get("idle_since") is None:
        state["idle_since"] = now
    if now - state.get("last_change", 0) < COOLDOWN_S:
        return None
    if waiting >= UP_WAITING and len(on) < MAX_NODES:
        if off:
            repo.restore_gpu(off[0]["gpu_id"], now=now)
        else:
            repo.add_gpu(f"{PREFIX}{len(nodes) + 1}", "SIM-ELASTIC", NODE_MEM_GB, is_simulated=1, now=now)
        state["last_change"] = now
        return f"[autoscale] +1 node (waiting {waiting}); elastic nodes on: {len(on) + 1}"
    if on and state.get("idle_since") is not None and now - state["idle_since"] >= IDLE_S:
        victim = next((g for g in reversed(on) if g["current_job_id"] is None), None)
        if victim:
            repo.remove_gpu(victim["gpu_id"])
            state["last_change"] = now
            state["idle_since"] = now
            return f"[autoscale] -1 node (idle {int(IDLE_S)} s); elastic nodes on: {len(on) - 1}"
    return None


def main():
    repo = Repository()
    repo.init()
    state = {}
    print(f"[autoscale] up at {UP_WAITING}+ waiting jobs (max {MAX_NODES} nodes), "
          f"down after {int(IDLE_S)} s idle", flush=True)
    while True:
        try:
            msg = step(repo, state)
            if msg:
                print(msg, flush=True)
        except Exception as e:  # one bad pass must not stop the loop
            print(f"[autoscale] pass failed: {e}", flush=True)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
