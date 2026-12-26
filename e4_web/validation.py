"""Server-side input checks. Each validate_* returns (clean values, {field: message}).

The browser can be bypassed, so routes only act on the input when the error dict is empty.
"""
import math
from datetime import datetime

import config
from e2_persistence import valid_script_path


def _num(v):
    """Form or JSON value -> finite float, else ValueError.

    bool is refused (True would become 1.0), and so are NaN/inf, which break range checks.
    """
    if isinstance(v, bool):
        raise ValueError
    x = float(v)
    if not math.isfinite(x):
        raise ValueError
    return x


def validate_job(data):
    """Check a job submission (FR1, FR3). The cleaned values become the scheduler's constraints."""
    clean, err = {}, {}
    name = str(data.get("project_name") or "").strip()
    if not 1 <= len(name) <= 80:
        err["project_name"] = "give the project a name (1 to 80 characters)"
    clean["project_name"] = name
    desc = str(data.get("description") or "").strip()
    if len(desc) > 500:
        err["description"] = "at most 500 characters"
    clean["description"] = desc or None
    # template = prepared workload, script = a workspace file, session = interactive shell
    kind = data.get("kind") or "template"
    if kind not in ("template", "script", "session"):
        err["kind"] = "choose a prepared workload, a script or an interactive session"
        kind = "template"
    clean["kind"] = kind
    clean["template"] = clean["script_path"] = None
    if kind == "template":
        t = data.get("template")
        # only known workload names, so users cannot make up a command
        t = t.strip() if isinstance(t, str) else t
        if t not in config.WORKLOADS:
            err["template"] = "choose one of: " + ", ".join(config.WORKLOADS)
        else:
            clean["template"] = t
    elif kind == "session":
        pass                                   # nothing else to give
    else:
        # valid_script_path blocks '..' and absolute paths, so nobody escapes their own workspace
        sp = str(data.get("script_path") or "").strip().replace("\\", "/")
        if not valid_script_path(sp):
            err["script_path"] = ("a path like myproject/train.py inside your workspace "
                                  "(letters, digits, _ - . /; no '..')")
        else:
            clean["script_path"] = sp
    fw = str(data.get("framework") or "").strip()
    if fw and fw not in config.FRAMEWORKS:
        err["framework"] = "choose one of: " + ", ".join(config.FRAMEWORKS)
    clean["framework"] = fw or None
    # optional; empty means no preference
    raw_ram = data.get("cpu_ram_gb")
    if raw_ram in (None, ""):
        clean["cpu_ram_gb"] = None
    else:
        try:
            r = _num(raw_ram)
            if r <= 0 or r > 256:
                raise ValueError
            clean["cpu_ram_gb"] = r
        except (TypeError, ValueError):
            err["cpu_ram_gb"] = "a number above 0 and at most 256 (or leave empty)"
    try:
        m = _num(data.get("memory_gb"))
        if m <= 0 or m > config.MAX_MEMORY_GB:
            raise ValueError
        clean["memory_gb"] = m
    except (TypeError, ValueError):
        err["memory_gb"] = f"must be a number above 0 and at most {config.MAX_MEMORY_GB}"
    try:
        d = _num(data.get("duration_min"))
        if d <= 0 or d > config.MAX_DURATION_MIN:
            raise ValueError
        clean["duration_min"] = d
    except (TypeError, ValueError):
        err["duration_min"] = f"must be a number above 0 and at most {config.MAX_DURATION_MIN} (minutes)"
    try:
        # whole numbers only: '3' and 3.0 are fine, 2.5 and True are not
        raw = data.get("priority")
        if isinstance(raw, bool) or (isinstance(raw, float) and raw != int(raw)):
            raise ValueError
        p = int(str(raw).strip()) if not isinstance(raw, int) else raw
        if not 1 <= p <= 5:
            raise ValueError
        clean["priority"] = p
    except (TypeError, ValueError):
        err["priority"] = "must be a whole number between 1 and 5"
    # optional budget per GPU hour; empty = no limit
    raw_mp = data.get("max_price_per_hour")
    if raw_mp in (None, ""):
        clean["max_price_per_hour"] = None
    else:
        try:
            mp = _num(raw_mp)
            if mp < 0 or mp > 100000:
                raise ValueError
            clean["max_price_per_hour"] = mp
        except (TypeError, ValueError):
            err["max_price_per_hour"] = "a number 0 or more (or leave empty for no limit)"
    # optional, a date or date+time, stored as YYYY-MM-DDTHH:MM
    dl = data.get("deadline")
    if dl in (None, ""):
        clean["deadline"] = None                      # record only (FR2)
    else:
        try:
            clean["deadline"] = datetime.fromisoformat(str(dl).strip()).isoformat(timespec="minutes")
        except ValueError:
            err["deadline"] = "use a date like 2026-11-05 or 2026-11-05T18:30 (or leave empty)"
    return clean, err


def _minutes(v):
    """'HH:MM' -> minutes since midnight ("09:30" -> 570); ValueError for anything else."""
    h, m = str(v).strip().split(":")
    h, m = int(h), int(m)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError
    return h * 60 + m


def validate_terms(data):
    """Check a lender's terms: price per hour, available hours, private-only flag and description."""
    clean, err = {}, {}
    try:
        p = _num(data.get("price_per_hour") or 0)
        if p < 0 or p > 100000:
            raise ValueError
        clean["price_per_hour"] = p
    except (TypeError, ValueError):
        err["price_per_hour"] = "a number 0 or more (0 = free)"
    # Both empty = always available. A start later than the end (22:00-06:00) means overnight.
    start, end = data.get("avail_from"), data.get("avail_to")
    if start in (None, "") and end in (None, ""):
        clean["avail_from"] = clean["avail_to"] = None
    else:
        try:
            clean["avail_from"], clean["avail_to"] = _minutes(start), _minutes(end)
        except (TypeError, ValueError):
            err["avail_from"] = "give both times as HH:MM (or leave both empty for always)"
    # a ticked checkbox sends 'on', JSON may send true
    private = str(data.get("private_only", "")).lower() in ("1", "true", "on", "yes")
    clean["private_only"] = int(private)
    d = str(data.get("description") or "").strip()
    if len(d) > 200:
        err["description"] = "at most 200 characters"
    clean["description"] = d or None
    return clean, err


def validate_gpu(data):
    """Check a GPU's name, type and memory. A bad field is left out of clean and reported in err."""
    clean, err = {}, {}
    name = str(data.get("name") or "").strip()
    gtype = str(data.get("gpu_type") or "").strip()
    if not 1 <= len(name) <= 60:
        err["name"] = "1 to 60 characters"
    else:
        clean["name"] = name
    if not 1 <= len(gtype) <= 30:
        err["gpu_type"] = "1 to 30 characters"
    else:
        clean["gpu_type"] = gtype
    try:
        m = _num(data.get("memory_gb"))
        if m <= 0 or m > 1024:
            raise ValueError
        clean["memory_gb"] = m
    except (TypeError, ValueError):
        err["memory_gb"] = "must be a number above 0"
    return clean, err
