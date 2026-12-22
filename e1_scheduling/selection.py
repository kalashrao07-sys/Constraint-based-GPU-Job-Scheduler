"""E1: hard-constraint filters (HC1, HC2, HC4-HC7) and the ranked preferences (SP2, SP3, tie-break).

Everything here works on plain dicts and does no database, clock or I/O access, which keeps it easy to test.
select_gpu() first drops GPUs that can never serve the job (a hold with a readable reason), then GPUs that
are busy right now, and finally ranks whatever is left. Constraints are never traded off against preferences.
"""
from dataclasses import dataclass

import config
import rules

REASON_NO_MEMORY = "no GPU with sufficient memory capacity"                    # FR11
REASON_NONE_FREE = "a suitable GPU exists but none is currently free"           # FR12
REASON_NO_PROVIDER = "no provider GPU is online right now"
REASON_NO_SCRIPTS = "no online provider accepts your own scripts"               # HC4
REASON_PRIVATE = "the GPUs that fit are private to their owners"                # HC7
REASON_HOURS = "the lenders' available hours do not cover your whole booking"   # HC5
REASON_PRICE = "every available GPU costs more than your maximum price"         # HC6
REASON_CREDITS = "not enough credits for the booked time"                       # HC6

# Tolerance for float rounding in price/credit comparisons (e.g. 0.1 + 0.2).
_EPSILON = 1e-9


def hc1_ok(gpu, job):
    """HC1: the GPU's memory must cover what the job needs (FR5)."""
    return gpu["memory_gb"] >= job["memory_gb"]


def hc2_ok(gpu):
    """HC2: one job per GPU, so it has to be free now (FR6). Only the current job matters, not history (NFR7)."""
    return gpu["current_job_id"] is None


def hc4_ok(gpu, job):
    """HC4: user code (script/session) only runs where the provider switched sandbox mode on."""
    return job.get("kind", "template") == "template" or bool(gpu.get("accepts_scripts"))


def hc7_ok(gpu, job):
    """HC7: a private GPU is only for its owner and the users the owner trusts."""
    return rules.may_use(gpu, job)


def hc5_ok(gpu, job, now):
    """HC5: the whole booking, from now until now + duration, must lie inside the lender's hours."""
    end = now + job.get("duration_min", 0) * 60
    return rules.fits_window(gpu.get("avail_from"), gpu.get("avail_to"), now, end)


def rate_of(gpu, job):
    """Price per hour this renter would pay on this GPU (0 on their own or a trusting lender's GPU)."""
    return rules.effective_rate(gpu, job)


def hc6_price_ok(gpu, job):
    """HC6 (price): the hourly rate must not exceed the renter's maximum. None means no limit."""
    max_price = job.get("max_price_per_hour")
    return max_price is None or rate_of(gpu, job) <= max_price + _EPSILON


def hc6_credits_ok(gpu, job):
    """HC6 (credits): spendable credits must cover rate x booked time. Skipped when wallets are off."""
    if not config.CREDITS_ENABLED:
        return True
    cost = rules.estimate_cost(rate_of(gpu, job), job.get("duration_min", 0))
    return cost <= job.get("available_credits", float("inf")) + _EPSILON


def filter_gpus(job, gpus):
    """Check every GPU against HC1 and HC2 (FR7). Returns (passed_hc1, passed_hc1_and_hc2)."""
    passed_hc1 = [g for g in gpus if hc1_ok(g, job)]
    candidates = [g for g in passed_hc1 if hc2_ok(g)]
    return passed_hc1, candidates


def rank_key(gpu, job, now):
    """Sort key where the lowest tuple wins. The fields are compared in order, never blended (FR8):

    price (cheapest first; college GPUs all cost 0 so it changes nothing there),
    SP2 idle gap (the GPU that has been free for the shortest time),
    SP3 type continuity (same GPU type as the user's previous job), then gpu_id to make it deterministic.
    """
    idle_gap = max(0.0, now - gpu["free_since"])
    wanted_type = job.get("pref_gpu_type")
    same_type = 0 if (wanted_type and gpu["gpu_type"] == wanted_type) else 1
    return (rate_of(gpu, job), idle_gap, same_type, gpu["gpu_id"])


def deciding_rule(best, candidates, job, now):
    """Name the first ranking field that separates the winner from the other candidates (FR10)."""
    if len(candidates) == 1:
        return "only valid GPU"
    others = [c for c in candidates if c is not best]
    best_key = rank_key(best, job, now)
    other_keys = [rank_key(o, job, now) for o in others]
    # These names are shown in the UI and checked by the tests.
    for pos, name in ((0, "lowest price"), (1, "SP2 idle time"), (2, "SP3 GPU-type continuity")):
        if any(key[pos] != best_key[pos] for key in other_keys):
            return name
    return "tie-break (lowest GPU id)"


@dataclass
class Decision:
    """Outcome of select_gpu: assign to gpu_id (rule says why that one) or hold (reason says why not yet)."""
    kind: str                       # "assign" or "hold"
    gpu_id: int | None = None
    rule: str | None = None
    reason: str | None = None


def select_gpu(job, gpus, now):
    """Pick a GPU for one job from the online, approved, sharing GPUs. Returns a Decision."""
    if not gpus:
        return Decision("hold", reason=REASON_NO_PROVIDER)

    remaining = [g for g in gpus if hc1_ok(g, job)]
    if not remaining:
        return Decision("hold", reason=REASON_NO_MEMORY)

    remaining = [g for g in remaining if hc4_ok(g, job)]
    if not remaining:
        return Decision("hold", reason=REASON_NO_SCRIPTS)

    # The first filter that empties the list decides which reason the user sees.
    later_checks = (
        (lambda g: hc7_ok(g, job), REASON_PRIVATE),
        (lambda g: hc5_ok(g, job, now), REASON_HOURS),
        (lambda g: hc6_price_ok(g, job), REASON_PRICE),
        (lambda g: hc6_credits_ok(g, job), REASON_CREDITS),
    )
    for passes, reason in later_checks:
        remaining = [g for g in remaining if passes(g)]
        if not remaining:
            return Decision("hold", reason=reason)

    # HC2 comes last so "none free right now" is only reported when a GPU would otherwise be allowed.
    candidates = [g for g in remaining if hc2_ok(g)]
    if not candidates:
        return Decision("hold", reason=REASON_NONE_FREE)

    best = min(candidates, key=lambda g: rank_key(g, job, now))
    return Decision("assign", gpu_id=best["gpu_id"], rule=deciding_rule(best, candidates, job, now))
