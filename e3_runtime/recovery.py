"""Process helpers and the post-restart consistency check for E3.

Crash handling is split by who died: after a server restart nothing is done for running jobs (agents keep
going), after an agent restart the agent kills its leftovers (agent.kill_orphans) and the server re-queues
them, and a lost provider is handled by the watchdog after PROVIDER_OFFLINE_S.
"""
import contextlib

import psutil


def kill_tree(proc):
    """Force-kill a process and all its children."""
    # Collect the children first; once the parent is dead we can no longer find them.
    try:
        kids = proc.children(recursive=True)
    except psutil.Error:
        kids = []
    for p in kids + [proc]:
        # Already-exited processes raise psutil.Error, which is fine here.
        with contextlib.suppress(psutil.Error):
            p.kill()


def verify(repo):
    """Consistency check run after any restart (NFR2-NFR4). An empty list means all is well."""
    return repo.check_consistency()
