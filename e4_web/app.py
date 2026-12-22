"""E4 web server: the Flask app for the college portal and the SpareGPU exchange portal.

Run it with `python -m e4_web.app`. It only talks to E2 through Repository and never picks a GPU itself;
placement is the scheduler's job. create_app(portal=...) decides which of the two portals gets built.
"""
import io
import os
import re
import secrets
import socket
import sqlite3
import time
import zipfile
from functools import wraps

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request, session,
                   url_for)

import config
from e2_persistence import BadState, GpuBusy, NotFound, Repository
from e3_runtime.provider_monitor import handle_heartbeat

from . import auth
from .validation import validate_gpu, validate_job, validate_terms

# Only these job columns are sent to the browser; job_view() copies nothing else.
PUBLIC_JOB_FIELDS = (
    "stop_requested", "job_id", "state", "template", "memory_gb", "duration_min", "priority", "deadline",
    "held_reason", "result_note", "gpu_id", "gpu_name", "start_time", "end_time", "submitted_at", "cost",
    "max_price_per_hour", "project_name", "description", "kind", "script_path", "framework", "cpu_ram_gb",
    "provider_name",
)

_PROVIDER_NAME_RE = re.compile(r"[A-Za-z0-9_.\- ]{1,40}")
_LAPTOP_NAME_RE = re.compile(r"[A-Za-z0-9_.\-]{1,40}")
_USERNAME_RE = re.compile(r"[A-Za-z0-9_.\-]{3,30}")
_TRUTHY = ("1", "true", "True")


def _secret_key():
    """Read the cookie-signing key from data/secret_key, creating it on first run.

    Keeping it on disk means a restart does not log everybody out. The file is owner-only.
    """
    config.ensure_dirs()
    path = os.path.join(config.DATA_DIR, "secret_key")
    if not os.path.exists(path):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read().strip()


def _local_path(target, fallback):
    """Return target if it is a path on this site, else fallback.

    '//host' and '/\\host' both make browsers leave the site, so they count as external (open redirect).
    """
    if target.startswith("/") and not target.startswith(("//", "/\\")):
        return target
    return fallback


def _payload():
    """Request data as a dict: JSON body for JSON requests, the form otherwise.

    A JSON body that is not an object (a list, a number) gives {} instead of crashing later on .get().
    """
    data = request.get_json(silent=True) if request.is_json else request.form
    return data if isinstance(data, dict) else {}


def _json_body():
    """The JSON body if it is an object, else {} (for routes that only accept JSON)."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _hhmm(minutes):
    """Minutes since midnight -> 'HH:MM' for the terms form ('' when not set)."""
    return "" if minutes is None else "{:02d}:{:02d}".format(*divmod(minutes, 60))


def _seconds_left(end_time):
    return max(0, int(end_time - time.time()))


def create_app(db_path=None, portal=None):
    """Build the Flask app. db_path is for tests (a temp database); portal is 'college' or 'exchange'."""
    portal = portal or config.PORTAL
    app = Flask(__name__)
    # HttpOnly hides the cookie from scripts, SameSite=Lax keeps it off cross-site POSTs.
    app.config.update(
        SECRET_KEY=os.environ.get("GPUSCHED_SECRET_KEY") or _secret_key(),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=config.SECURE_COOKIES,
        MAX_CONTENT_LENGTH=600 * 1024,
    )
    if config.BEHIND_PROXY:
        # On Render HTTPS ends at the proxy, so trust its X-Forwarded-* headers for the client IP and scheme.
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    app.jinja_env.globals.update(
        now_ts=time.time, csrf_token=auth.csrf_token, workloads=config.WORKLOADS,
        frameworks=config.FRAMEWORKS, portal=portal, currency=config.CURRENCY)

    @app.template_filter("dt")
    def fmt_dt(ts):
        return time.strftime("%d %b %H:%M:%S", time.localtime(ts)) if ts else "-"

    @app.before_request
    def _open():
        # g is per request, so every request gets its own database connection.
        g.repo = Repository(db_path)
        auth.check_csrf()

    @app.teardown_request
    def _close(exc):
        repo = g.pop("repo", None)
        if repo is not None:
            repo.close()

    @app.after_request
    def _headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"           # no clickjacking through an iframe
        resp.headers["Cache-Control"] = "no-store"
        return resp

    def _has_running_job(user):
        return any(j["state"] == "running" for j in g.repo.list_jobs(user["user_id"], limit=50))

    @app.context_processor
    def _ctx():
        # has_gpu: the exchange menu only shows the Editor while the user has a GPU allocated.
        u = auth.current_user()
        is_admin = bool(u and u["role"] == "admin")
        on_exchange = bool(u and portal == "exchange")
        return {
            "user": u,
            "pending_count": g.repo.admin_stats()["pending_providers"] if is_admin else 0,
            "balance": (g.repo.available_credits(u["user_id"])
                        if on_exchange and config.CREDITS_ENABLED else None),
            "has_gpu": on_exchange and _has_running_job(u),
        }

    def portal_only(name):
        """Make a route answer 404 unless this app runs the given portal."""
        def deco(view):
            @wraps(view)
            def wrapper(*args, **kwargs):
                if portal != name:
                    abort(404)
                return view(*args, **kwargs)
            return wrapper
        return deco

    def fail(msg, status, **extra):
        """JSON callers get ({error}, status); browsers get a flash and None, so callers can write
        `fail(...) or render_template(...)`."""
        if auth.wants_json():
            return jsonify(error=msg, **extra), status
        flash(msg, "error")
        return None

    def reject(msg, status, back):
        """Like fail(), but browsers are sent to the endpoint `back` after the flash."""
        if auth.wants_json():
            return jsonify(error=msg), status
        flash(msg, "error")
        return redirect(url_for(back))

    def admin_result(msg, status=200, ok=True):
        """Reply for admin actions: JSON for API callers, otherwise flash and go back to the page that
        posted the form (the hidden `back` field, local paths only) or to the devices page."""
        if auth.wants_json():
            return jsonify(ok=ok, message=msg) if ok else (jsonify(error=msg), status)
        flash(msg, "ok" if ok else "error")
        return redirect(_local_path(request.form.get("back", ""), url_for("admin_devices")))

    # ---- login

    @app.route("/")
    def index():
        return redirect(url_for("home") if auth.current_user() else url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return render_template("login.html")
        data = _payload()
        ip = request.remote_addr or "?"          # the real client IP once ProxyFix is active
        if auth.too_many_failures(ip):
            return (fail("too many failed attempts; wait a minute", 429)
                    or (render_template("login.html"), 429))
        user = g.repo.verify_login(str(data.get("username", "")), str(data.get("password", "")))
        if not user:
            auth.note_failure(ip)
            return fail("wrong username or password", 401) or (render_template("login.html"), 401)
        auth.clear_failures(ip)
        session.clear()                          # drop any old session data (session fixation)
        session["user_id"] = user["user_id"]
        if auth.wants_json():
            return jsonify(ok=True, username=user["username"], role=user["role"])
        return redirect(_local_path(request.args.get("next", ""), url_for("home")))

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ---- jobs

    def job_view(job):
        """Public fields of a job plus queue position, owner name and seconds left."""
        d = {k: job.get(k) for k in PUBLIC_JOB_FIELDS}
        waiting = job["state"] in ("queued", "held")
        d["queue_position"] = g.repo.queue_position(job["job_id"]) if waiting else None
        d["username"] = job.get("username")
        running = job["state"] == "running" and job.get("end_time")
        d["remaining_s"] = _seconds_left(job["end_time"]) if running else None
        return d

    def submit_form(errors, form):
        """Render the job form again with the errors (and what the user typed) filled in."""
        gpus = g.repo.list_active_gpus()
        return render_template(
            "submit.html", errors=errors, form=form, files=g.repo.list_files(auth.current_user()["user_id"]),
            max_gpu=max([x["memory_gb"] for x in gpus], default=0),
            script_ok=any(x["accepts_scripts"] for x in gpus))

    @app.route("/jobs/new")
    @auth.login_required
    def new_job():
        # The editor's Run button can prefill kind and script_path through the query string.
        form = {"priority": "3", "duration_min": "1", "memory_gb": "1",
                "kind": request.args.get("kind", "template"),
                "script_path": request.args.get("script_path", "")}
        return submit_form({}, form)

    @app.route("/jobs", methods=["GET", "POST"])
    @auth.login_required
    def jobs():
        me = auth.current_user()
        if request.method == "POST":                                         # FR1, FR3
            data = request.get_json(silent=True) if request.is_json else request.form
            if not isinstance(data, dict):
                return jsonify(error="invalid JSON"), 400
            clean, errors = validate_job(data)
            missing_script = (not errors and clean["kind"] == "script"
                              and g.repo.get_file(me["user_id"], clean["script_path"]) is None)
            if missing_script:
                errors = {"script_path": "this file is not in your project: "
                                         "write and save it in the Editor first"}
            if errors:
                if auth.wants_json():
                    field = next(iter(errors))
                    return jsonify(field=field, error=errors[field], errors=errors), 400
                return submit_form(errors, data), 400
            job_id = g.repo.submit_job(me["user_id"], **clean)
            if auth.wants_json():
                return jsonify(job_id=job_id, state="queued"), 201
            return redirect(url_for("job_detail", job_id=job_id))
        rows = g.repo.list_jobs(None if me["role"] == "admin" else me["user_id"])
        if auth.wants_json():
            return jsonify([job_view(j) for j in rows])
        return render_template("jobs.html", jobs=[job_view(j) for j in rows])

    def visible_job(job_id):
        """The job if the current user owns it (or is admin), else None. Other people's jobs look
        like they do not exist, so ids cannot be probed (FR18)."""
        me = auth.current_user()
        job = g.repo.get_job(job_id)
        if job is None or (job["user_id"] != me["user_id"] and me["role"] != "admin"):
            return None
        return job

    @app.route("/jobs/<int:job_id>")
    @auth.login_required
    def job_detail(job_id):
        job = visible_job(job_id)
        if job is None:
            if auth.wants_json():
                return jsonify(error="job not found"), 404
            abort(404)
        view = job_view(job)
        return jsonify(view) if auth.wants_json() else render_template("job.html", job=view)

    @app.route("/jobs/<int:job_id>/log")
    @auth.login_required
    def job_log(job_id):
        """Log text from character `offset` on; the job page polls with the offset we send back."""
        job = visible_job(job_id)
        if job is None:
            return jsonify(error="job not found"), 404
        try:
            offset = max(0, int(request.args.get("offset", 0)))
        except ValueError:
            offset = 0
        text, new_offset = g.repo.read_log(job_id, offset)
        return jsonify(text=text, offset=new_offset, state=job["state"])

    # ---- providers (college portal)

    @app.route("/providers", methods=["GET", "POST"])
    @auth.login_required
    def providers():
        me = auth.current_user()
        if portal == "exchange":
            return redirect(url_for("share"))
        if me["role"] != "admin":                # students never register GPUs here
            abort(404)
        token = None
        if request.method == "POST":
            name = str(_payload().get("name", "")).strip()
            if not _PROVIDER_NAME_RE.fullmatch(name):
                return reject("name: 1 to 40 letters, digits, space, - _ .", 400, "providers")
            try:
                pid, token = g.repo.create_provider(me["user_id"], name,
                                                    approved=config.PROVIDER_AUTO_APPROVE)
            except ValueError:
                return reject("a provider with this name already exists", 409, "providers")
            if auth.wants_json():
                return jsonify(provider_id=pid, token=token), 201
        rows = g.repo.list_providers()
        if auth.wants_json():
            return jsonify(rows)
        return render_template("providers.html", providers=rows, token=token, public_view=rows)

    @app.route("/providers/<int:provider_id>/approve", methods=["POST"])
    @auth.admin_required
    def provider_approve(provider_id):
        """approved=0 suspends a provider; unapproved providers get no jobs (see agent_heartbeat)."""
        approved = str(_payload().get("approved", "1")) in _TRUTHY
        try:
            g.repo.set_provider_approved(provider_id, approved)
        except NotFound:
            return admin_result("provider not found", 404, ok=False)
        if auth.wants_json():
            return jsonify(ok=True)
        return admin_result("provider approved" if approved else "provider suspended")

    @app.route("/providers/<int:provider_id>/decline", methods=["POST"])
    @auth.admin_required
    def provider_decline(provider_id):
        try:
            g.repo.delete_provider(provider_id)
        except NotFound:
            return admin_result("provider not found", 404, ok=False)
        except BadState as e:                    # it still has running work
            return admin_result(str(e), 409, ok=False)
        return admin_result("provider request declined and removed")

    # ---- SpareGPU exchange

    def _my_provider(provider_id):
        """The provider if the user owns it (admins may open any), else 404 so others cannot even find it."""
        me = auth.current_user()
        prov = g.repo.get_provider(provider_id)
        if prov is None or (prov["owner_user_id"] != me["user_id"] and me["role"] != "admin"):
            abort(404)
        return prov

    @app.route("/register", methods=["GET", "POST"])
    @portal_only("exchange")
    def register():
        if request.method == "GET":
            return render_template("register.html", errors={}, form={})
        data = _payload()
        name, password = str(data.get("username", "")).strip(), str(data.get("password", ""))
        errors = {}
        if not _USERNAME_RE.fullmatch(name):
            errors["username"] = "3 to 30 letters, digits, _ - ."
        if not 8 <= len(password) <= 100:
            errors["password"] = "at least 8 characters"
        if not errors:
            try:
                welcome = config.SIGNUP_CREDITS if config.CREDITS_ENABLED else 0
                uid = g.repo.register_user(name, password, welcome)
            except sqlite3.IntegrityError:       # username is UNIQUE
                errors["username"] = "this username is taken"
        if errors:
            if auth.wants_json():
                return jsonify(errors=errors), 400
            return render_template("register.html", errors=errors, form=data), 400
        session.clear()
        session["user_id"] = uid
        if auth.wants_json():
            return jsonify(ok=True, user_id=uid), 201
        flash("Welcome to SpareGPU!", "ok")
        return redirect(url_for("market"))

    @app.route("/market")
    @portal_only("exchange")
    @auth.login_required
    def market():
        """Every shared laptop, with flags for this user: own, trusted, locked (private and not theirs,
        so cannot book) and free (price 0, own, or trusted)."""
        me = auth.current_user()
        trusted = g.repo._trusted_ids(me["user_id"])
        gpus = g.repo.list_active_gpus()
        rows = []
        for p in g.repo.list_market():
            pid = p["provider_id"]
            own = p["owner_user_id"] == me["user_id"]
            rows.append({**p, "own": own, "trusted": pid in trusted,
                         "locked": bool(p["private_only"]) and not own and pid not in trusted,
                         "free": p["price_per_hour"] == 0 or own or pid in trusted,
                         "gpus": [x for x in gpus if x["provider_id"] == pid]})
        if auth.wants_json():
            return jsonify(rows)
        return render_template("market.html", providers=rows)

    @app.route("/share", methods=["GET", "POST"])
    @portal_only("exchange")
    @auth.login_required
    def share():
        """Lender page. A laptop registered here is approved at once (it is the owner's machine)."""
        me = auth.current_user()
        token = None
        if request.method == "POST":
            data = _payload()
            name = str(data.get("name", "")).strip()
            terms, errs = validate_terms(data)
            if not _LAPTOP_NAME_RE.fullmatch(name):
                errs["name"] = "1 to 40 letters, digits, - _ ."
            if errs:
                if auth.wants_json():
                    return jsonify(errors=errs), 400
                for m in errs.values():
                    flash(m, "error")
                return redirect(url_for("share"))
            try:
                pid, token = g.repo.create_provider(me["user_id"], name, approved=1, **terms)
            except ValueError:
                return reject("you already have a laptop with this name", 409, "share")
            if auth.wants_json():
                return jsonify(provider_id=pid, token=token), 201
        mine = [p for p in g.repo.list_providers() if p["owner_user_id"] == me["user_id"]]
        earned = sum(r["amount"] for r in g.repo.list_ledger(me["user_id"], 1000)
                     if r["note"].startswith("Earned"))
        return render_template("share.html", providers=mine, token=token, earned=round(earned, 2),
                               port=config.PORT)

    @app.route("/share/<int:provider_id>")
    @portal_only("exchange")
    @auth.login_required
    def share_manage(provider_id):
        prov = _my_provider(provider_id)
        p = next(x for x in g.repo.list_providers() if x["provider_id"] == provider_id)
        earnings = [r for r in g.repo.list_ledger(prov["owner_user_id"], 50)
                    if r["note"].startswith("Earned")]
        return render_template("share_manage.html", p=p, trusted=g.repo.list_trusted(provider_id),
                               ledger=earnings, f=_hhmm)

    @app.route("/share/<int:provider_id>/terms", methods=["POST"])
    @portal_only("exchange")
    @auth.login_required
    def share_terms(provider_id):
        """New terms only apply to bookings made after the change."""
        _my_provider(provider_id)
        terms, errs = validate_terms(_payload())
        if errs:
            if auth.wants_json():
                return jsonify(errors=errs), 400
            for m in errs.values():
                flash(m, "error")
        else:
            g.repo.update_provider_terms(provider_id, **terms)
            if auth.wants_json():
                return jsonify(ok=True)
            flash("Sharing terms saved. They apply to new bookings only.", "ok")
        return redirect(url_for("share_manage", provider_id=provider_id))

    @app.route("/share/<int:provider_id>/pause", methods=["POST"])
    @portal_only("exchange")
    @auth.login_required
    def share_pause(provider_id):
        """Pausing stops new bookings; jobs that are already running carry on."""
        _my_provider(provider_id)
        on = str(_payload().get("enabled", "0")) in _TRUTHY
        g.repo.set_sharing(provider_id, on)
        if auth.wants_json():
            return jsonify(ok=True, sharing=on)
        flash("Sharing is ON: new renters can book." if on
              else "Sharing paused: no new bookings (running jobs continue).", "ok")
        return redirect(url_for("share_manage", provider_id=provider_id))

    @app.route("/share/<int:provider_id>/stop", methods=["POST"])
    @portal_only("exchange")
    @auth.login_required
    def share_stop(provider_id):
        """Emergency stop: sharing off and every running job killed. The owner has the last word."""
        _my_provider(provider_id)
        g.repo.owner_stop_all(provider_id)
        if auth.wants_json():
            return jsonify(ok=True)
        flash("Stopped: sharing is off and every running job on this laptop is being killed.", "ok")
        return redirect(url_for("share_manage", provider_id=provider_id))

    @app.route("/share/<int:provider_id>/trust", methods=["POST"])
    @portal_only("exchange")
    @auth.login_required
    def share_trust(provider_id):
        """Trust a user by name (remove=1 withdraws it). Trusted users may use a private laptop for free."""
        _my_provider(provider_id)
        data = _payload()
        user = g.repo.get_user_by_name(str(data.get("username", "")).strip())
        remove = str(data.get("remove", "")) in ("1", "true")
        if user is None:
            msg = "no such user"
            if auth.wants_json():
                return jsonify(error=msg), 404
            flash(msg, "error")
        else:
            change = g.repo.untrust_user if remove else g.repo.trust_user
            change(provider_id, user["user_id"])
            if auth.wants_json():
                return jsonify(ok=True)
        return redirect(url_for("share_manage", provider_id=provider_id))

    @app.route("/wallet")
    @portal_only("exchange")
    @auth.login_required
    def wallet():
        if not config.CREDITS_ENABLED:
            abort(404)
        uid = auth.current_user()["user_id"]
        if auth.wants_json():
            return jsonify(balance=g.repo.balance(uid), available=g.repo.available_credits(uid),
                           ledger=g.repo.list_ledger(uid))
        return render_template("wallet.html", balance=g.repo.balance(uid), reserved=g.repo.reserved(uid),
                               ledger=g.repo.list_ledger(uid))

    @app.route("/admin/credits", methods=["GET", "POST"])
    @portal_only("exchange")
    @auth.admin_required
    def admin_credits():
        """POST grants (positive) or removes (negative) credits and records it in the ledger."""
        if not config.CREDITS_ENABLED:
            abort(404)
        if request.method == "POST":
            data = _payload()
            user = g.repo.get_user_by_name(str(data.get("username", "")).strip())
            try:
                amount = float(data.get("amount"))
                if not -100000 <= amount <= 100000:      # also false for NaN
                    raise ValueError
            except (TypeError, ValueError):
                amount = None
            if user is None or not amount:
                return admin_result("give an existing username and a non-zero amount", 400, ok=False)
            g.repo.credit(user["user_id"], amount, "Admin grant" if amount > 0 else "Admin adjustment")
            return admin_result(f"{amount:+g} credits for {user['username']}")
        return render_template("admin_credits.html")

    # ---- agent API (called by the provider laptops with a Bearer token, no session or CSRF)

    def agent_provider():
        """The provider that owns the 'Authorization: Bearer <token>' header, or None."""
        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return None
        return g.repo.get_provider_by_token(header[len("Bearer "):].strip())

    def agent_job():
        """Common start of the agent routes that name a job: (job_id, error response)."""
        try:
            return int(_json_body().get("job_id")), None
        except (TypeError, ValueError):
            return None, (jsonify(error="job_id required"), 400)

    def _own_job(prov, job_id):
        """A laptop may only touch jobs running on its own GPUs."""
        return any(a["job_id"] == job_id for a in g.repo.running_assignments(prov["provider_id"]))

    @app.route("/agent/heartbeat", methods=["POST"])
    def agent_heartbeat():
        prov = agent_provider()
        if prov is None:
            return jsonify(error="invalid provider token"), 401
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="invalid JSON"), 400
        try:
            reply = handle_heartbeat(g.repo, prov, data)
        except (KeyError, TypeError, ValueError) as e:
            return jsonify(error=f"bad heartbeat: {e}"), 400
        if not prov["approved"]:
            reply["launches"] = []
            reply["note"] = "waiting for the admin to approve this provider"
        return jsonify(reply)

    @app.route("/agent/log", methods=["POST"])
    def agent_log():
        """Append up to 20000 characters of job output to the live log."""
        prov = agent_provider()
        if prov is None:
            return jsonify(error="invalid provider token"), 401
        job_id, err = agent_job()
        if err:
            return err
        if not _own_job(prov, job_id):
            return jsonify(error="not your job"), 403
        g.repo.append_log(job_id, str(_json_body().get("text", ""))[:20000])
        return jsonify(ok=True)

    @app.route("/agent/finish", methods=["POST"])
    def agent_finish():
        prov = agent_provider()
        if prov is None:
            return jsonify(error="invalid provider token"), 401
        job_id, err = agent_job()
        if err:
            return err
        if _own_job(prov, job_id):
            g.repo.complete_job(job_id, str(_json_body().get("note", "finished"))[:300])
        return jsonify(ok=True)       # a repeated or late report is just acknowledged

    @app.route("/agent/project", methods=["POST"])
    def agent_project():
        """The laptop gets the owner's files, but only for a script/session job that runs on it."""
        prov = agent_provider()
        if prov is None:
            return jsonify(error="invalid provider token"), 401
        job_id, err = agent_job()
        if err:
            return err
        a = next((x for x in g.repo.running_assignments(prov["provider_id"]) if x["job_id"] == job_id), None)
        if a is None or a["kind"] == "template":
            return jsonify(error="not your job"), 403
        return jsonify(files=g.repo.get_project(a["user_id"]))

    @app.route("/agent/term", methods=["POST"])
    def agent_term():
        """Terminal bridge: the agent uploads shell output and gets back what the user typed."""
        prov = agent_provider()
        if prov is None:
            return jsonify(error="invalid provider token"), 401
        job_id, err = agent_job()
        if err:
            return err
        if not _own_job(prov, job_id):
            return jsonify(error="not your job"), 403
        g.repo.term_append_output(job_id, str(_json_body().get("output", "")))
        return jsonify(input=g.repo.term_take_input(job_id))

    # ---- stop and terminal (browser side)

    @app.route("/jobs/<int:job_id>/stop", methods=["POST"])
    @auth.login_required
    def job_stop(job_id):
        me = auth.current_user()
        res = g.repo.cancel_job(job_id, None if me["role"] == "admin" else me["user_id"])
        if res is None:
            if auth.wants_json():
                return jsonify(error="job not found or already finished"), 404
            abort(404)
        if auth.wants_json():
            return jsonify(result=res)
        flash("Job cancelled." if res == "cancelled"
              else "Stop requested; the provider ends the job within a few seconds.", "ok")
        return redirect(url_for("job_detail", job_id=job_id))

    def _term_job(job_id):
        """(job, None) if the user may use this job's terminal, else (None, error response).

        Owner only (not even admins, it is a private shell), script/session jobs only, and only while running.
        """
        job = g.repo.get_job(job_id)
        if job is None or job["user_id"] != auth.current_user()["user_id"]:
            return None, (jsonify(error="job not found"), 404)
        if job["kind"] == "template":
            return None, (jsonify(error="terminal is for your own code jobs and sessions"), 400)
        if job["state"] != "running":
            return None, (jsonify(error="the terminal is available while the job is running",
                                  state=job["state"]), 409)
        return job, None

    @app.route("/jobs/<int:job_id>/term", methods=["GET"])
    @auth.login_required
    def term_read(job_id):
        job, err = _term_job(job_id)
        if err:
            return err
        try:
            after = max(0, int(request.args.get("after", 0)))
        except ValueError:
            after = 0
        g.repo.term_browser_seen(job_id)         # tells the agent somebody is watching
        text, last = g.repo.term_read_output(job_id, after)
        return jsonify(text=text, after=last)

    @app.route("/jobs/<int:job_id>/term", methods=["POST"])
    @auth.login_required
    def term_write(job_id):
        job, err = _term_job(job_id)
        if err:
            return err
        try:
            g.repo.term_send(job_id, str(_json_body().get("data", "")))
        except ValueError as e:                  # e.g. too much input at once
            return jsonify(error=str(e)), 400
        g.repo.term_browser_seen(job_id)
        return jsonify(ok=True)

    # ---- code editor

    @app.route("/editor")
    @auth.login_required
    def editor():
        # On the exchange the editor only opens once the user has a GPU, so it is not a free code host.
        if portal == "exchange" and not _has_running_job(auth.current_user()):
            flash("The editor opens once a GPU has been allocated to you.", "error")
            return redirect(url_for("market"))
        return render_template("editor.html")

    @app.route("/api/files", methods=["GET"])
    @auth.login_required
    def files_get():
        """Without ?path the list of the user's files, with it that file's text. Workspaces are per user."""
        uid = auth.current_user()["user_id"]
        path = request.args.get("path")
        if path is None:
            return jsonify(files=g.repo.list_files(uid))
        content = g.repo.get_file(uid, path)
        if content is None:
            return jsonify(error="file not found"), 404
        return jsonify(path=path, content=content)

    @app.route("/api/files", methods=["PUT"])
    @auth.login_required
    def files_put():
        """Save {path, content}. The repository raises ValueError for bad paths ('..') or big files."""
        data = _json_body()
        if not isinstance(data.get("path"), str) or not isinstance(data.get("content"), str):
            return jsonify(error="path and content required"), 400
        try:
            g.repo.save_file(auth.current_user()["user_id"], data["path"], data["content"])
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True)

    @app.route("/api/files/rename", methods=["POST"])
    @auth.login_required
    def files_rename():
        """Rename a file or a whole folder; nothing changes if the new name is invalid or taken."""
        data = _json_body()
        if not isinstance(data.get("path"), str) or not isinstance(data.get("new_path"), str):
            return jsonify(error="path and new_path required"), 400
        try:
            moved = g.repo.rename_path(auth.current_user()["user_id"], data["path"], data["new_path"])
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True, moved=moved)

    @app.route("/api/gpu-status")
    @auth.login_required
    def gpu_status():
        """What the editor's Run button needs to know, so it does not pretend a run is possible."""
        gpus = g.repo.list_active_gpus()
        return jsonify(online=len(gpus), free=sum(1 for x in gpus if x["current_job_id"] is None),
                       max_memory_gb=max([x["memory_gb"] for x in gpus], default=0),
                       scripts_ok=any(x["accepts_scripts"] for x in gpus))

    @app.route("/api/files", methods=["DELETE"])
    @auth.login_required
    def files_delete():
        """Delete {path}, or a whole folder with {path, folder: true}."""
        uid = auth.current_user()["user_id"]
        data = _json_body()
        path = str(data.get("path", ""))
        if data.get("folder"):
            try:
                deleted = g.repo.delete_prefix(uid, path)
            except ValueError as e:
                return jsonify(error=str(e)), 400
            if not deleted:
                return jsonify(error="folder not found"), 404
            return jsonify(ok=True, deleted=deleted)
        if not g.repo.delete_file(uid, path):
            return jsonify(error="file not found"), 404
        return jsonify(ok=True)

    @app.route("/api/files/backup.zip")
    @auth.login_required
    def files_backup():
        """The user's whole project as a zip, built in memory."""
        me = auth.current_user()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for path, content in g.repo.get_project(me["user_id"]).items():
                z.writestr(path, content)
        safe_name = re.sub(r"[^A-Za-z0-9_.\-]", "_", me["username"])    # it goes into a header
        return app.response_class(buf.getvalue(), mimetype="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{safe_name}_project.zip"'})

    # ---- connect info, pool, home

    @app.route("/connect")
    @auth.login_required
    def connect():
        """Network addresses of this machine, so a provider laptop knows which URL to use.
        100.x is the Tailscale range; localhost is skipped."""
        if portal == "college" and auth.current_user()["role"] != "admin":
            abort(404)
        import psutil
        addrs = []
        for name, infos in psutil.net_if_addrs().items():
            for i in infos:
                if i.family == socket.AF_INET and not i.address.startswith("127."):
                    kind = ("Tailscale (works from any network)" if i.address.startswith("100.")
                            else "local network (same Wi-Fi)")
                    addrs.append({"iface": name, "ip": i.address, "kind": kind})
        return render_template("connect.html", addrs=addrs, port=config.PORT)

    @app.route("/pool")
    @auth.login_required
    def pool():
        """Live GPU list (FR17). Admins see who runs what; everyone else sees only their own job."""
        me = auth.current_user()
        is_admin = me["role"] == "admin"
        rows = []
        for r in g.repo.pool_view():
            busy = r["current_job_id"] is not None
            mine = busy and r["run_user_id"] == me["user_id"]
            who = r["run_username"] if is_admin else ("you" if mine else ("another user" if busy else None))
            rows.append({
                "gpu_id": r["gpu_id"], "name": r["name"], "gpu_type": r["gpu_type"],
                "memory_gb": r["memory_gb"],
                "status": r["status"], "simulated": bool(r["is_simulated"]), "busy": busy,
                "provider": r["provider_name"], "online": bool(r["online"]),
                "job_id": r["run_job_id"] if (mine or is_admin) else None,
                "who": who,
                "free_in_s": _seconds_left(r["run_end_time"]) if busy and r["run_end_time"] else None,
                "mem_used_mb": r["mem_used_mb"], "util_pct": r["util_pct"]})
        queue = len(g.repo.list_open_jobs())
        if auth.wants_json():
            return jsonify(gpus=rows, queue_length=queue)
        return render_template("pool.html", gpus=rows, queue=queue)

    @app.route("/home")
    @auth.login_required
    def home():
        me = auth.current_user()
        if me["role"] == "admin":
            return redirect(url_for("admin"))
        if portal == "exchange":
            return redirect(url_for("market"))
        mine = g.repo.list_jobs(me["user_id"], limit=200)
        counts = {"running": sum(1 for j in mine if j["state"] == "running"),
                  "waiting": sum(1 for j in mine if j["state"] in ("queued", "held"))}
        return render_template("home.html", counts=counts, online=g.repo.admin_stats()["online_providers"])

    # ---- admin (FR19, FR20): every route below is guarded by auth.admin_required on the server

    @app.route("/admin")
    @auth.admin_required
    def admin():
        if auth.wants_json():
            return jsonify(gpus=g.repo.list_all_gpus(), held=[job_view(j) for j in g.repo.list_held_jobs()])
        return render_template("admin_dashboard.html", stats=g.repo.admin_stats(), fleet=g.repo.fleet_view())

    @app.route("/admin/requests")
    @auth.admin_required
    def admin_requests():
        pending = [p for p in g.repo.list_providers() if not p["approved"]]
        all_gpus = g.repo.list_all_gpus()
        gpus_by = {p["provider_id"]: [x for x in all_gpus if x["provider_id"] == p["provider_id"]]
                   for p in pending}
        return render_template("admin_requests.html", pending=pending, gpus_by=gpus_by,
                               held=[job_view(j) for j in g.repo.list_held_jobs()])

    @app.route("/admin/fleet")
    @auth.admin_required
    def admin_fleet():
        return render_template("admin_fleet.html", fleet=g.repo.fleet_view(), stats=g.repo.admin_stats())

    def _devices_page(token=None, new_server=None):
        """The GPU management page: each GPU gets one honest state, most specific first."""
        now = time.time()
        rows = g.repo.pool_view()
        for r in rows:
            if r["status"] == "removed":
                r["state"], r["cls"] = "disabled", "removed"
            elif r["provider_id"] is not None and not r["provider_approved"]:
                r["state"], r["cls"] = "server suspended", "removed"
            elif not r["online"]:
                r["state"], r["cls"] = "offline (no worker)", "held"
            elif r["current_job_id"] is not None:
                r["state"], r["cls"] = "occupied", "running"
            else:
                r["state"], r["cls"] = "available", "free"
            fresh = r["stats_at"] is not None and now - r["stats_at"] <= 15
            r["live"] = fresh and r["online"]
        return render_template("admin_devices.html", gpus=rows, servers=g.repo.list_providers(),
                               token=token, new_server=new_server)

    @app.route("/admin/devices")
    @auth.admin_required
    def admin_devices():
        return _devices_page()

    def _gpu_fields(data, name_key):
        """Run validate_gpu on an admin form; name_key is the field holding the GPU model."""
        model = data.get(name_key)
        return validate_gpu({"name": model, "gpu_type": data.get("gpu_type") or model,
                             "memory_gb": data.get("memory_gb")})

    def _errors_text(errors):
        return "; ".join(f"{k}: {v}" for k, v in errors.items())

    @app.route("/admin/servers", methods=["POST"])
    @auth.admin_required
    def admin_add_server():
        """Register a GPU server. The token is shown once; it stays offline until a worker connects."""
        data = _payload()
        name = str(data.get("name", "")).strip()
        if not _PROVIDER_NAME_RE.fullmatch(name):
            return admin_result("server name: 1 to 40 letters, digits, space, - _ .", 400, ok=False)
        clean, errors = _gpu_fields(data, "gpu_name")
        if errors:
            return admin_result(_errors_text(errors), 400, ok=False)
        try:
            pid, token = g.repo.add_server(auth.current_user()["user_id"], name, clean["name"],
                                           clean["gpu_type"], clean["memory_gb"])
        except ValueError:
            return admin_result("a server with this name already exists (or the values were rejected)",
                                409, ok=False)
        if auth.wants_json():
            return jsonify(provider_id=pid, token=token), 201
        return _devices_page(token=token, new_server=name)

    @app.route("/admin/gpus/<int:gpu_id>/update", methods=["POST"])
    @auth.admin_required
    def admin_update_gpu(gpu_id):
        clean, errors = _gpu_fields(_payload(), "name")
        if errors:
            return admin_result(_errors_text(errors), 400, ok=False)
        try:
            g.repo.update_gpu(gpu_id, clean["name"], clean["gpu_type"], clean["memory_gb"])
        except GpuBusy:
            return admin_result("cannot edit: a job is running on this GPU", 409, ok=False)
        except NotFound:
            return admin_result("GPU not found", 404, ok=False)
        except ValueError as e:
            return admin_result(str(e), 400, ok=False)
        return admin_result("GPU updated")

    @app.route("/admin/held")
    @auth.admin_required
    def admin_held():
        return jsonify([job_view(j) for j in g.repo.list_held_jobs()])

    @app.route("/admin/gpus", methods=["POST"])
    @auth.admin_required
    def admin_add_gpu():
        """Add a simulated GPU record for demos. Real GPUs show up by themselves when an agent connects."""
        if not config.ALLOW_SIMULATED_GPUS:
            return admin_result("simulated GPU records are disabled until the guide approves them; "
                                "real GPUs are discovered automatically", 403, ok=False)
        clean, errors = validate_gpu(_payload())
        if errors:
            return admin_result(_errors_text(errors), 400, ok=False)
        gid = g.repo.add_gpu(clean["name"], clean["gpu_type"], clean["memory_gb"], is_simulated=1)
        return admin_result(f"GPU {gid} added (simulated)")

    @app.route("/admin/gpus/<int:gpu_id>/remove", methods=["POST"])
    @auth.admin_required
    def admin_remove_gpu(gpu_id):
        try:
            g.repo.remove_gpu(gpu_id)
        except GpuBusy:
            return admin_result("cannot remove: a job is running on this GPU (wait until it finishes)",
                                409, ok=False)
        except NotFound:
            return admin_result("GPU not found", 404, ok=False)
        return admin_result(f"GPU {gpu_id} removed from the pool")

    @app.route("/admin/gpus/<int:gpu_id>/restore", methods=["POST"])
    @auth.admin_required
    def admin_restore_gpu(gpu_id):
        try:
            g.repo.restore_gpu(gpu_id)
        except NotFound:
            return admin_result("GPU not found", 404, ok=False)
        return admin_result(f"GPU {gpu_id} is back in the pool")

    @app.route("/admin/gpus/<int:gpu_id>/rename", methods=["POST"])
    @auth.admin_required
    def admin_rename_gpu(gpu_id):
        name = str(_payload().get("name", "")).strip()
        if not 1 <= len(name) <= 60:
            return admin_result("name must be 1 to 60 characters", 400, ok=False)
        try:
            g.repo.rename_gpu(gpu_id, name)
        except NotFound:
            return admin_result("GPU not found", 404, ok=False)
        return admin_result("GPU renamed")

    # ---- error pages: JSON for API callers, a plain HTML page for browsers

    def error_reply(code, json_msg, page_msg):
        if auth.wants_json():
            return jsonify(error=json_msg), code
        return render_template("error.html", code=code, msg=page_msg), code

    @app.errorhandler(403)
    def _403(e):
        return error_reply(403, "not permitted", "You are not allowed to do that.")

    @app.errorhandler(404)
    def _404(e):
        return error_reply(404, "not found", "Page or job not found.")

    @app.errorhandler(400)
    def _400(e):
        # abort(400, msg) puts our own message in description; the template escapes it.
        msg = getattr(e, "description", None)
        return error_reply(400, msg or "bad request", msg or "Bad request")

    return app


def main():
    """Start the dev server. threaded=True so heartbeats and browser polling can be served together."""
    app = create_app()
    print(f"[E4] web server on http://{config.HOST}:{config.PORT}", flush=True)
    app.run(host=config.HOST, port=config.PORT, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
