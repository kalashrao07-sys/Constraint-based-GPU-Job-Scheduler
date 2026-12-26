"""Login session, role guard, CSRF token and login rate limit for the web app.

Every check runs on the server, because hiding a button does not stop a hand-made request.
"""
import hmac
import secrets
import time
from functools import wraps

from flask import abort, g, jsonify, redirect, request, session, url_for

# ip -> (failure count, time of first failure). In memory only, so a restart clears it.
_FAILS = {}


def wants_json():
    """True for API clients, which get JSON errors where browsers get a redirect or an HTML page."""
    if request.is_json:
        return True
    return request.accept_mimetypes.best_match(["text/html", "application/json"]) == "application/json"


def current_user():
    """The logged-in user row, or None.

    The cookie only holds the id. Reading the row on each request means a deleted user or a changed
    role takes effect immediately; g caches it for the rest of the request.
    """
    if "user" not in g:
        uid = session.get("user_id")
        g.user = g.repo.get_user(uid) if uid else None
    return g.user


def login_required(view):
    """Answer 401 (API) or redirect to /login?next=... (browser) when nobody is logged in."""
    @wraps(view)       # Flask takes the endpoint name from the function name
    def wrapper(*args, **kwargs):
        if current_user() is None:
            if wants_json():
                return jsonify(error="login required"), 401
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapper


def admin_required(view):
    """Server-side role check for admin routes (FR19, FR20)."""
    @wraps(view)
    @login_required    # runs first, so current_user() is never None below
    def wrapper(*args, **kwargs):
        if current_user()["role"] != "admin":
            if wants_json():
                return jsonify(error="admin only"), 403
            abort(403)
        return view(*args, **kwargs)
    return wrapper


def csrf_token():
    """This session's form token, created on first use. Other sites cannot read it, so cannot forge a post."""
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


def check_csrf():
    """Require the hidden token on form posts.

    JSON requests are exempt: another site cannot send application/json without a CORS preflight,
    and we never allow one.
    """
    if request.method not in ("POST", "PUT", "PATCH", "DELETE") or request.is_json:
        return
    sent = request.form.get("csrf_token", "")
    # compare_digest takes constant time, so timing does not leak the token
    if not sent or not hmac.compare_digest(sent.encode(), session.get("csrf", "").encode()):
        abort(400, "missing or invalid form token; reload the page and try again")


def too_many_failures(ip):
    """True after 5 failed logins from this IP within 60 seconds."""
    count, first = _FAILS.get(ip, (0, 0))
    return time.time() - first <= 60 and count >= 5


def note_failure(ip):
    """Count a failed login; a failure after the 60 s window starts a new count."""
    count, first = _FAILS.get(ip, (0, 0))
    _FAILS[ip] = (1, time.time()) if time.time() - first > 60 else (count + 1, first)


def clear_failures(ip):
    _FAILS.pop(ip, None)
