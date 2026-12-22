"""Server side of the provider protocol: heartbeat handling and the watchdog.

handle_heartbeat() is called by E4's /agent/heartbeat route after it authenticated the provider. The watchdog
runs as its own process (python -m e3_runtime.provider_monitor), so it keeps working if the web server or the
scheduler crashes. A provider silent for PROVIDER_OFFLINE_S counts as offline and its jobs are re-queued.
"""
import sys
import time

import config
from e2_persistence import Repository


def handle_heartbeat(repo, provider, payload, now=None):
    """Record a provider's report and answer with the jobs it should start, stop and show terminals for.

    payload: {gpus:[...], running:[{assignment_id,pid}], accepts_scripts:bool (sandbox available)}"""
    now = time.time() if now is None else now
    pid = provider["provider_id"]
    repo.touch_provider(pid, now)
    if "accepts_scripts" in payload:
        repo.set_provider_scripts(pid, bool(payload["accepts_scripts"]), payload.get("workspace_root"))
    # The payload comes from the network, so strings are clipped and numbers cast.
    gpus = [g for g in payload.get("gpus", []) if isinstance(g, dict)]
    ids = []
    if gpus:
        ids = repo.sync_provider_gpus(pid, [{"device_index": int(g["device_index"]), "name": str(g["name"])[:80],
                                             "gpu_type": str(g["gpu_type"])[:40],
                                             "memory_gb": float(g["memory_gb"])} for g in gpus], now)
    by_index = {int(g["device_index"]): gid for g, gid in zip(gpus, ids, strict=True)}
    for g in gpus:
        if "mem_used_mb" in g and int(g["device_index"]) in by_index:
            repo.update_gpu_stats(by_index[int(g["device_index"])], float(g["mem_used_mb"]),
                                  float(g.get("util_pct", 0)), now)
    # assignment_id -> pid of every job the agent says it is running right now
    reported = {int(r["assignment_id"]): r.get("pid") for r in payload.get("running", []) if isinstance(r, dict)}
    # The server thinks it runs but the agent does not report it: the agent restarted and lost it.
    for a in repo.provider_active(pid):
        if a["assignment_id"] not in reported:
            repo.requeue_job(a["job_id"], "provider restarted and lost the job; re-queued", now=now)
    # First report of a job means it has really started.
    for a in repo.running_assignments(pid):
        if not a["launched"] and a["assignment_id"] in reported:
            repo.mark_launched(a["assignment_id"], reported[a["assignment_id"]], now)
    # Assigned but not started yet; the same launch is repeated until the agent reports it.
    launches = [{"assignment_id": a["assignment_id"], "job_id": a["job_id"], "kind": a["kind"],
                 "template": a["template"], "script_path": a["script_path"], "username": a["username"],
                 "memory_gb": a["memory_gb"], "end_time": a["end_time"], "device_index": a["device_index"]}
                for a in repo.provider_launches(pid) if a["assignment_id"] not in reported]
    stops = repo.provider_stop_requests(pid)
    return {"launches": launches, "server_time": now,
            "stop_jobs": list(stops), "stop_reasons": {str(k): v for k, v in stops.items()},
            "term_jobs": repo.provider_terminal_jobs(pid, now)}


def watchdog_pass(repo, now=None):
    """Re-queue jobs of providers that stopped reporting; stop jobs far past their planned end."""
    now = time.time() if now is None else now
    done = []
    # Providers whose last heartbeat is older than PROVIDER_OFFLINE_S.
    for prov_id in repo.offline_provider_ids(now):
        for a in repo.running_assignments(prov_id):
            if repo.requeue_job(a["job_id"], "provider went offline; re-queued", now=now):
                done.append((a["job_id"], "requeued: provider offline"))
    # Safety net: the agent never stopped a job that is far past its end time, so close it here.
    for a in repo.overdue_assignments(now):
        if repo.complete_job(a["job_id"], "stopped: exceeded the declared duration", now=now):
            done.append((a["job_id"], "completed: overdue"))
    return done


def main():
    """Run watchdog_pass() every AGENT_POLL_S; a failed pass is logged and the loop carries on."""
    repo = Repository()
    repo.init()
    print("[E3] provider monitor started", flush=True)
    while True:
        try:
            for job_id, what in watchdog_pass(repo):
                print(f"[E3] job {job_id} {what}", flush=True)
        except Exception as e:
            print(f"[E3] monitor pass failed: {e}", file=sys.stderr, flush=True)
        time.sleep(config.AGENT_POLL_S)


if __name__ == "__main__":
    main()
