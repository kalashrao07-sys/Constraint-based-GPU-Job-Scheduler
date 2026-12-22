"""Rules shared by E1 (scheduler) and E2 (commit re-check): availability hours, pricing, private GPUs.

On the college portal there are no hours, the price is 0 and nothing is private, so none of this rejects a job.
"""
import time


def minutes_of_day(ts):
    """Minutes after midnight (0..1439) of a Unix timestamp in the server's local zone (see GPUSCHED_TZ)."""
    local = time.localtime(ts)
    return local.tm_hour * 60 + local.tm_min


def fits_window(avail_from, avail_to, start_ts, end_ts):
    """True if [start_ts, end_ts] lies inside the daily window avail_from..avail_to.

    The window is in minutes after midnight, server local time; None means always open. It may cross
    midnight (22:00-07:00). The booking has to fit inside a single opening, so a 10-hour job cannot
    start in a 9-hour window.
    """
    if avail_from is None or avail_to is None or avail_from == avail_to:
        return True
    start_day = time.localtime(start_ts)
    midnight = time.mktime((start_day.tm_year, start_day.tm_mon, start_day.tm_mday, 0, 0, 0, 0, 0, -1))
    open_s = avail_from * 60
    close_s = avail_to * 60
    # Concrete (open, close) intervals around the start day that could contain the booking.
    if avail_from < avail_to:
        openings = [(midnight + open_s, midnight + close_s)]
    else:
        # Crosses midnight: last night's opening and the one that starts this evening.
        openings = [(midnight - 86400 + open_s, midnight + close_s),
                    (midnight + open_s, midnight + 86400 + close_s)]
    return any(opens <= start_ts and end_ts <= closes for opens, closes in openings)


def effective_rate(gpu, job):
    """Credits per hour this renter pays on this GPU: 0 on their own laptop or if the owner trusts them."""
    provider_id = gpu.get("provider_id")
    if provider_id is None:
        return 0.0      # local/college GPU: no lender, so nothing to charge
    if job.get("user_id") is not None and job.get("user_id") == gpu.get("owner_user_id"):
        return 0.0
    if provider_id in (job.get("trusted_providers") or ()):
        return 0.0
    return float(gpu.get("price_per_hour") or 0.0)


def may_use(gpu, job):
    """HC7: a private laptop is for its owner and the users the owner trusts."""
    if not gpu.get("private_only"):
        return True
    is_owner = job.get("user_id") is not None and job.get("user_id") == gpu.get("owner_user_id")
    return is_owner or gpu.get("provider_id") in (job.get("trusted_providers") or ())


def estimate_cost(rate, duration_min):
    """Worst-case cost of a booking: hourly rate x booked minutes / 60, rounded to 4 decimals."""
    return round(float(rate) * float(duration_min) / 60.0, 4)
