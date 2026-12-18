"""E3 autoscaler: grows the GPU pool when jobs are waiting and shrinks it again when the pool is idle.

    python -m e3_runtime.autoscaler        (the supervisor starts this as a fourth child process)

Rules (all can be changed with environment variables):
  scale UP   : jobs waiting (queued + held) >= GPUSCHED_SCALE_UP_WAITING (default 3)  ->  switch on one
               elastic node, up to GPUSCHED_SCALE_MAX (default 4). It waits GPUSCHED_SCALE_COOLDOWN_S
               (default 4 s) after each change so the scheduler can place jobs before the next decision.
  scale DOWN : nothing waiting and no elastic node busy for GPUSCHED_SCALE_IDLE_S (default 30 s)  ->  switch
               off one elastic node at a time. Real GPUs (Omkar's laptop) and the admin's own GPUs are never touched.
Elastic nodes are SIMULATED GPU records named ELASTIC-n: switching on = restore_gpu / add_gpu, switching off
= remove_gpu (soft delete, so history stays valid). All changes go through the E2 Repository only."""
import os
import time

import config
from e2_persistence import Repository

PREFIX = "ELASTIC-"
UP_WAITING = int(os.environ.get("GPUSCHED_SCALE_UP_WAITING", "3"))
MAX_NODES = int(os.environ.get("GPUSCHED_SCALE_MAX", "4"))
IDLE_S = float(os.environ.get("GPUSCHED_SCALE_IDLE_S", "30"))
COOLDOWN_S = float(os.environ.get("GPUSCHED_SCALE_COOLDOWN_S", "4"))
NODE_MEM_GB = float(os.environ.get("GPUSCHED_SCALE_MEM_GB", "8"))
POLL_S = 2.0


def step(repo, state, now=None):
    """One autoscaling decision. state is a dict kept between calls. Returns a message or None."""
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
    print(f"[autoscale] up at {UP_WAITING}+ waiting jobs (max {MAX_NODES} nodes), down after {int(IDLE_S)} s idle", flush=True)
    while True:
        try:
            msg = step(repo, state)
            if msg:
                print(msg, flush=True)
        except Exception as e:                      # never crash the loop on one bad pass
            print(f"[autoscale] pass failed: {e}", flush=True)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
