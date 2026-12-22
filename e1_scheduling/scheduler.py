"""E1: one scheduling pass and the loop that repeats it.

Run as its own process (E3 starts it):  python -m e1_scheduling.scheduler
"""
import sys
import time

import config
from e2_persistence import AssignmentRejected, BadState, NotFound, Repository

from .heap_queue import JobQueue
from .selection import select_gpu


def run_pass(repo, now=None):
    """Go through every queued and held job once, best first. Returns a list of (job_id, outcome).

    Held jobs are looked at again on every pass, so they start as soon as a GPU frees up (FR13).
    """
    now = time.time() if now is None else now      # tests pass a fixed clock
    results = []
    queue = JobQueue(repo.list_open_jobs())
    while len(queue):
        job = queue.pop()
        # Re-read the GPUs each time: an earlier commit in this pass may have taken one.
        gpus = repo.list_active_gpus(now)
        decision = select_gpu(job, gpus, now)
        if decision.kind == "assign":
            end_time = now + job["duration_min"] * 60.0
            try:
                # E2 re-checks the hard constraints inside its transaction, so a stale decision
                # (data changed since we read it) is rejected there instead of double-booking.
                repo.commit_assignment(job["job_id"], decision.gpu_id, now, end_time, decision.rule, now=now)
                results.append((job["job_id"], f"assigned to GPU {decision.gpu_id} ({decision.rule})"))
            except (AssignmentRejected, BadState, NotFound) as err:
                # The job stays queued and is retried on the next pass.
                results.append((job["job_id"], f"commit rejected: {err}"))
        else:
            repo.set_held(job["job_id"], decision.reason)
            results.append((job["job_id"], f"held: {decision.reason}"))
    return results


def main():
    """Run a pass, sleep SCHEDULER_POLL_S, repeat forever."""
    repo = Repository()
    repo.init()
    print("[E1] scheduler started", flush=True)
    while True:
        try:
            for job_id, outcome in run_pass(repo):
                if not outcome.startswith("held"):
                    print(f"[E1] job {job_id}: {outcome}", flush=True)
        except Exception as err:
            # Keep the loop alive; E3 only restarts us if the whole process dies.
            print(f"[E1] pass failed: {err}", file=sys.stderr, flush=True)
        time.sleep(config.SCHEDULER_POLL_S)


if __name__ == "__main__":
    main()
