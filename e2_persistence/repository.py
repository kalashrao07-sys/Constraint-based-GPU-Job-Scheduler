"""E2: the only module that talks SQL. Other engines call Repository and get plain dicts back.

Writes go through _tx(), which takes the SQLite write lock with BEGIN IMMEDIATE. commit_assignment() uses that
to re-check the hard constraints HC1-HC7 under the lock, so a stale scheduler decision is rejected rather than
double-booking a GPU. Times are epoch seconds; methods that need the clock take an optional now= for tests.
Provider tokens are stored only as SHA-256 hashes and passwords as salted PBKDF2 hashes.
"""
import hashlib
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager

from werkzeug.security import check_password_hash, generate_password_hash

import config
import rules

from . import db


class NotFound(Exception):
    """A job, GPU or provider id does not exist."""


class BadState(Exception):
    """The object exists but is in the wrong state for the operation (e.g. the job is already running)."""


class GpuBusy(Exception):
    """Tried to remove or edit a GPU that has a running job (UC6)."""


class AssignmentRejected(Exception):
    """commit_assignment refused because a hard constraint or state rule would break; nothing is written."""


# Start with a letter/digit/underscore, safe characters only, end in .py, at most 200 chars.
# No ':' or backslash, so drive letters like C: cannot get through.
_SCRIPT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\- /]{0,198}\.py$")


def valid_script_path(path):
    """True if path is a safe relative .py path inside the user's workspace.

    Rejects non-strings, absolute paths, drive letters, backslashes, '..' segments and '//'.
    """
    if not isinstance(path, str) or not _SCRIPT_RE.match(path):
        return False
    # split first so a folder called 'a..b' is fine but a '..' segment is not
    return ".." not in path.split("/") and "//" not in path


# Editor files use the same character whitelist but any extension.
_FILE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\- /]{0,198}$")


def valid_file_path(path):
    """True if path is a safe relative file path for the code editor.

    No '..' or '.' segments, no empty segments ('//', leading '/'), no trailing '/', no backslashes, max 200 chars.
    """
    if not isinstance(path, str) or not _FILE_RE.match(path) or path.endswith("/"):
        return False
    return all(seg not in ("", ".", "..") for seg in path.split("/"))


def _hash_token(token):
    """SHA-256 hex digest of a provider token; only the hash is stored."""
    return hashlib.sha256(token.encode()).hexdigest()


def _d(row):
    """sqlite3.Row -> dict, or None if there was no row."""
    return dict(row) if row is not None else None


# Repository: one object = one SQLite connection. Every process / thread makes its own.
class Repository:
    """All database access for the project; methods return plain dicts so callers never see SQL.

    One Repository holds one connection, so every process/thread should make its own. Errors: NotFound,
    BadState, GpuBusy, AssignmentRejected, and ValueError for bad input or a failed CHECK constraint.
    """

    def __init__(self, path=None):
        """path is the SQLite file (None = config.DB_PATH). The connection opens on first use."""
        self._path = path
        self._conn = None

    # (connection handling and the transaction helper that every write goes through)
    @property
    def conn(self):
        """The connection, opened on first access."""
        if self._conn is None:
            self._conn = db.connect(self._path)
        return self._conn

    def init(self):
        """Create the tables if needed and migrate an old database (see db.init_schema)."""
        db.init_schema(self.conn)

    def close(self):
        """Close the connection. Safe to call twice; using the repository again reopens it."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @contextmanager
    def _tx(self):
        """One write transaction: `with self._tx() as c:`.

        BEGIN IMMEDIATE takes the write lock up front, so nobody can change the data between our reads and
        writes (this is what makes the re-checks in commit_assignment race-safe). Any exception, including
        KeyboardInterrupt, rolls everything back and is re-raised; otherwise the block is committed.
        """
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    def create_user(self, username, password, role="submitter"):
        """Insert a user with a salted PBKDF2 hash and return the new user_id.
        Raises sqlite3.IntegrityError if the username exists or the role fails the CHECK."""
        password_hash = generate_password_hash(password, method="pbkdf2:sha256")
        with self._tx() as c:
            cur = c.execute("INSERT INTO app_user(username,password_hash,role) VALUES(?,?,?)",
                            (username, password_hash, role))
            return cur.lastrowid

    def verify_login(self, username, password):
        """Return {user_id, username, role} if the password is right, else None."""
        row = self.conn.execute("SELECT * FROM app_user WHERE username=?", (username,)).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return {"user_id": row["user_id"], "username": row["username"], "role": row["role"]}
        return None

    def get_user_by_name(self, username):
        """Look a user up by name (no password hash). Returns a dict or None."""
        row = self.conn.execute("SELECT user_id,username,role FROM app_user WHERE username=?", (username,)).fetchone()
        return _d(row)

    def register_user(self, username, password, welcome_credits=0, now=None):
        """SpareGPU sign-up: create a renter plus one ledger row of welcome credits. Returns the user_id.
        Raises sqlite3.IntegrityError when the username is taken. The user and the credit are two separate
        transactions, so a crash in between would leave a user without credits."""
        uid = self.create_user(username, password, "submitter")
        if welcome_credits:
            self.credit(uid, welcome_credits, "Welcome credits", now=now)
        return uid

    def list_market(self, now=None):
        """Approved providers with their terms (price, hours, privacy, online flag) for the browse page."""
        return [r for r in self.list_providers(now) if r["approved"]]

    def get_user(self, user_id):
        """Return {user_id, username, role} for an id, or None."""
        row = self.conn.execute("SELECT user_id,username,role FROM app_user WHERE user_id=?",
                                (user_id,)).fetchone()
        return _d(row)

    def submit_job(self, user_id, template, memory_gb, duration_min, priority, deadline=None, now=None,
                   project_name="", description=None, kind="template", script_path=None,
                   framework=None, cpu_ram_gb=None, max_price_per_hour=None):
        """Store a validated job as 'queued' (E4 hands it to E1) and return the new job_id.

        kind='template' names a prepared workload, 'script' points at a file in the owner's workspace on the
        provider's laptop, 'session' is an interactive terminal with neither. max_price_per_hour is the
        renter's limit (None = any); commit_assignment checks it again (HC6).
        Raises ValueError for a bad script path or values the database CHECKs reject.
        """
        now = time.time() if now is None else now
        # Clear the fields that don't apply so the row satisfies the job CHECK in schema.sql.
        if kind == "script":
            if not valid_script_path(script_path):
                raise ValueError("script path must be a relative .py path without '..'")
            template = None
        elif kind == "session":
            template = script_path = None
        else:
            script_path = None
        try:
            with self._tx() as c:
                cur = c.execute(
                    "INSERT INTO job(user_id,project_name,description,kind,template,script_path,framework,cpu_ram_gb,"
                    "memory_gb,duration_min,priority,deadline,submitted_at,state,max_price_per_hour) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'queued',?)",
                    (user_id, project_name or "", description, kind, template, script_path, framework, cpu_ram_gb,
                     memory_gb, duration_min, priority, deadline, now, max_price_per_hour))
                return cur.lastrowid
        except sqlite3.IntegrityError as err:
            raise ValueError(f"job rejected by database constraints: {err}") from err

    # Shared by get_job / list_jobs / list_held_jobs. The assignment, gpu and provider joins are LEFT joins
    # because a queued job has no assignment yet but still has to show up.
    _JOB_SELECT = (
        "SELECT j.*, u.username, a.assignment_id, a.gpu_id, a.start_time, a.end_time, a.deciding_rule, "
        "a.launched, a.pid, g.name AS gpu_name, pr.name AS provider_name "
        "FROM job j JOIN app_user u ON u.user_id=j.user_id "
        "LEFT JOIN assignment a ON a.job_id=j.job_id LEFT JOIN gpu g ON g.gpu_id=a.gpu_id "
        "LEFT JOIN provider pr ON pr.provider_id=g.provider_id ")

    def get_job(self, job_id):
        """Return one job (with owner name, assignment, GPU and provider info) or None."""
        return _d(self.conn.execute(self._JOB_SELECT + "WHERE j.job_id=?", (job_id,)).fetchone())

    def list_jobs(self, user_id=None, limit=200):
        """Newest jobs first. user_id=None means every user (admin view). limit caps the rows returned."""
        sql = self._JOB_SELECT + ("WHERE j.user_id=? " if user_id is not None else "")
        sql += "ORDER BY j.job_id DESC LIMIT ?"
        args = (user_id, limit) if user_id is not None else (limit,)
        return [dict(r) for r in self.conn.execute(sql, args)]

    def list_open_jobs(self):
        """Queued and held jobs, the scheduler's input. Each dict also has:
        pref_gpu_type (GPU type of the user's latest assignment, for SP3), trusted_providers (ids of providers
        that trust this user) and available_credits (balance minus credits reserved by running jobs, for HC6).
        """
        # The subquery finds the GPU type of this user's most recent assignment; NULL if they have none.
        sql = ("SELECT j.*, (SELECT g.gpu_type FROM assignment a JOIN job j2 ON j2.job_id=a.job_id "
               "JOIN gpu g ON g.gpu_id=a.gpu_id WHERE j2.user_id=j.user_id "
               "ORDER BY a.committed_at DESC LIMIT 1) AS pref_gpu_type "
               "FROM job j WHERE j.state IN ('queued','held')")
        jobs = []
        per_user = {}     # trusted ids and credits depend only on the user, so look each one up once
        for row in self.conn.execute(sql):
            job = dict(row)
            user_id = job["user_id"]
            if user_id not in per_user:
                per_user[user_id] = (self._trusted_ids(user_id), self.available_credits(user_id))
            job["trusted_providers"], job["available_credits"] = per_user[user_id]
            jobs.append(job)
        return jobs

    def list_held_jobs(self):
        """Held jobs (waiting, e.g. 'no GPU big enough'), highest priority first."""
        # a held job has no assignment, so assignment_id is selected as NULL
        return [dict(r) for r in self.conn.execute(
            self._JOB_SELECT.replace("a.assignment_id,", "NULL AS assignment_id,") +
            "WHERE j.state='held' ORDER BY j.priority DESC, j.submitted_at")]

    def queue_position(self, job_id):
        """1-based place among open jobs in scheduling order, or None if the job is not queued/held."""
        rows = self.conn.execute(
            "SELECT job_id FROM job WHERE state IN ('queued','held') ORDER BY priority DESC, submitted_at, job_id"
        ).fetchall()
        for position, row in enumerate(rows, 1):
            if row["job_id"] == job_id:
                return position
        return None

    def set_held(self, job_id, reason):
        """Mark a queued/held job as held with a reason (FR11/FR12). Returns True if a row changed.

        Running jobs are never touched, and nothing is written if the same reason is already stored
        (`IS NOT ?` compares NULL-safely).
        """
        with self._tx() as c:
            cur = c.execute(
                "UPDATE job SET state='held', held_reason=? WHERE job_id=? AND state IN ('queued','held') "
                "AND (state!='held' OR held_reason IS NOT ?)", (reason, job_id, reason))
            return cur.rowcount > 0

    def add_gpu(self, name, gpu_type, memory_gb, is_simulated=0, device_index=None, now=None):
        """Add a local/simulated GPU (no provider) and return its gpu_id. free_since starts at now (SP2).
        Raises ValueError if the CHECK fails (memory_gb > 0)."""
        now = time.time() if now is None else now
        try:
            with self._tx() as c:
                cur = c.execute(
                    "INSERT INTO gpu(name,gpu_type,memory_gb,is_simulated,device_index,free_since) VALUES(?,?,?,?,?,?)",
                    (name, gpu_type, memory_gb, int(is_simulated), device_index, now))
                return cur.lastrowid
        except sqlite3.IntegrityError as err:
            raise ValueError(f"GPU rejected by database constraints: {err}") from err

    def upsert_real_gpu(self, device_index, name, gpu_type, memory_gb, now=None):
        """Register a GPU nvidia-smi found on the server itself and return its gpu_id.
        An existing row only gets name/type/memory refreshed; active/removed stays the admin's choice."""
        now = time.time() if now is None else now
        with self._tx() as c:
            # reuse the row for this device index so a restart does not duplicate the GPU
            row = c.execute("SELECT gpu_id FROM gpu WHERE device_index=? AND is_simulated=0",
                            (device_index,)).fetchone()
            if row:
                c.execute("UPDATE gpu SET name=?, gpu_type=?, memory_gb=? WHERE gpu_id=?",
                          (name, gpu_type, memory_gb, row["gpu_id"]))
                return row["gpu_id"]
            cur = c.execute(
                "INSERT INTO gpu(name,gpu_type,memory_gb,is_simulated,device_index,free_since) VALUES(?,?,?,0,?,?)",
                (name, gpu_type, memory_gb, device_index, now))
            return cur.lastrowid

    def _cutoff(self, now):
        """Heartbeats older than this count as offline."""
        now = time.time() if now is None else now
        return now - config.PROVIDER_OFFLINE_S

    def list_active_gpus(self, now=None):
        """GPUs the scheduler may use: active, and if provider-owned, the provider is approved, sharing and
        has sent a heartbeat recently. Rows carry the provider's terms (scripts, price, hours, privacy, owner).
        """
        # LEFT JOIN keeps server-local GPUs; COALESCE gives them defaults (no scripts, free, not private).
        sql = ("SELECT g.*, p.name AS provider_name, COALESCE(p.accepts_scripts,0) AS accepts_scripts, "
               "p.owner_user_id, COALESCE(p.price_per_hour,0) AS price_per_hour, p.avail_from, p.avail_to, "
               "COALESCE(p.private_only,0) AS private_only "
               "FROM gpu g LEFT JOIN provider p ON p.provider_id=g.provider_id "
               "WHERE g.status='active' AND (g.provider_id IS NULL OR "
               "(p.approved=1 AND p.sharing_enabled=1 AND p.last_seen >= ?)) "
               "ORDER BY g.gpu_id")
        return [dict(r) for r in self.conn.execute(sql, (self._cutoff(now),))]

    def list_all_gpus(self):
        """Every GPU, removed ones included, with its provider name (admin pages)."""
        return [dict(r) for r in self.conn.execute(
            "SELECT g.*, p.name AS provider_name FROM gpu g "
            "LEFT JOIN provider p ON p.provider_id=g.provider_id ORDER BY g.gpu_id")]

    def pool_view(self, now=None):
        """Every GPU with the job on it (if any) and whether its provider is online."""
        # online = local GPU, or approved provider with a fresh heartbeat; run_* columns are NULL for idle GPUs
        sql = ("SELECT g.*, p.name AS provider_name, p.approved AS provider_approved, "
               "(g.provider_id IS NULL OR (p.approved=1 AND p.last_seen >= ?)) AS online, "
               "p.price_per_hour, p.avail_from, p.avail_to, p.sharing_enabled, p.private_only, "
               "j.job_id AS run_job_id, j.template AS run_template, j.user_id AS run_user_id, "
               "u.username AS run_username, a.end_time AS run_end_time FROM gpu g "
               "LEFT JOIN provider p ON p.provider_id=g.provider_id "
               "LEFT JOIN job j ON j.job_id=g.current_job_id LEFT JOIN app_user u ON u.user_id=j.user_id "
               "LEFT JOIN assignment a ON a.job_id=j.job_id ORDER BY g.gpu_id")
        return [dict(r) for r in self.conn.execute(sql, (self._cutoff(now),))]

    def remove_gpu(self, gpu_id):
        """Soft-delete a GPU (status='removed'). Refused while a job runs on it (UC6). Raises NotFound / GpuBusy."""
        with self._tx() as c:
            # check and update share one transaction so a job cannot be assigned in between
            row = c.execute("SELECT * FROM gpu WHERE gpu_id=?", (gpu_id,)).fetchone()
            if row is None:
                raise NotFound(f"GPU {gpu_id} not found")
            if row["current_job_id"] is not None:
                raise GpuBusy(f"GPU {gpu_id} has a running job")
            c.execute("UPDATE gpu SET status='removed' WHERE gpu_id=?", (gpu_id,))

    def restore_gpu(self, gpu_id, now=None):
        """Put a removed GPU back in the pool, resetting free_since so SP2 sees it as newly free. Raises NotFound."""
        now = time.time() if now is None else now
        with self._tx() as c:
            cur = c.execute("UPDATE gpu SET status='active', free_since=? WHERE gpu_id=?", (now, gpu_id))
            if cur.rowcount == 0:
                raise NotFound(f"GPU {gpu_id} not found")

    def rename_gpu(self, gpu_id, name):
        """Change a GPU's display name. Raises NotFound."""
        with self._tx() as c:
            cur = c.execute("UPDATE gpu SET name=? WHERE gpu_id=?", (name, gpu_id))
            if cur.rowcount == 0:
                raise NotFound(f"GPU {gpu_id} not found")

    def update_gpu(self, gpu_id, name, gpu_type, memory_gb):
        """Edit a GPU's name, type and memory. Refused while a job runs on it, since that job was placed using
        the old memory figure. Raises NotFound / GpuBusy / ValueError (CHECK constraint)."""
        try:
            with self._tx() as c:
                row = c.execute("SELECT current_job_id FROM gpu WHERE gpu_id=?", (gpu_id,)).fetchone()
                if row is None:
                    raise NotFound(f"GPU {gpu_id} not found")
                if row["current_job_id"] is not None:
                    raise GpuBusy(f"GPU {gpu_id} has a running job")
                c.execute("UPDATE gpu SET name=?, gpu_type=?, memory_gb=? WHERE gpu_id=?",
                          (name, gpu_type, memory_gb, gpu_id))
        except sqlite3.IntegrityError as err:
            raise ValueError(f"GPU rejected by database constraints: {err}") from err

    def add_server(self, owner_user_id, name, gpu_name, gpu_type, memory_gb, now=None):
        """Register a GPU server: an approved provider that accepts user code, plus its declared GPU (device 0).

        It stays offline, and gets no jobs, until an agent using the returned token connects and replaces the
        declared model/memory with what nvidia-smi reports. Returns (provider_id, plaintext_token).
        Raises ValueError on a duplicate name or bad values.
        """
        pid, token = self.create_provider(owner_user_id, name, accepts_scripts=1, approved=1, now=now)
        try:
            self.sync_provider_gpus(pid, [{"device_index": 0, "name": gpu_name, "gpu_type": gpu_type,
                                           "memory_gb": memory_gb}], now=now)
        except sqlite3.IntegrityError as err:
            self.delete_provider(pid)      # don't leave a server behind without its GPU row
            raise ValueError(f"GPU rejected by database constraints: {err}") from err
        return pid, token

    def update_gpu_stats(self, gpu_id, mem_used_mb, util_pct, now=None):
        """Store the agent's live stats (memory used in MB, utilisation %) with a timestamp."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("UPDATE gpu SET mem_used_mb=?, util_pct=?, stats_at=? WHERE gpu_id=?",
                      (mem_used_mb, util_pct, now, gpu_id))

    def commit_assignment(self, job_id, gpu_id, start_time, end_time, rule, now=None, _fail_before_commit=False):
        """Store a scheduling decision in one transaction (NFR1, HC3): insert the assignment, set the job to
        'running' and mark the GPU occupied. Returns True.

        E1 picked this GPU from data it read earlier, so everything is checked again under the write lock
        (a heartbeat may have lapsed, another scheduler may have taken the GPU, sharing may be paused). On
        any failure the transaction rolls back and nothing is written. Raises NotFound, BadState (job not
        queued/held) or AssignmentRejected.

        Checked here: GPU active, HC1 memory, HC2 free (a conditional UPDATE), HC4 sandbox for user code,
        HC5 availability hours, HC6 max price and free credits, HC7 private GPUs, plus the provider being
        approved, sharing and online. The rate is stored on the assignment: 0 for the owner and trusted
        users, otherwise the provider's price.

        start_time/end_time are epoch seconds; rule is the deciding rule (kept for explanations);
        _fail_before_commit is a test hook that raises just before COMMIT.
        """
        now = time.time() if now is None else now
        with self._tx() as c:
            job = c.execute("SELECT * FROM job WHERE job_id=?", (job_id,)).fetchone()
            if job is None:
                raise NotFound(f"job {job_id} not found")
            if job["state"] not in ("queued", "held"):
                raise BadState(f"job {job_id} is {job['state']}, cannot be assigned")
            rate = 0.0      # credits per hour; stays 0 for server-local GPUs
            gpu = c.execute("SELECT * FROM gpu WHERE gpu_id=?", (gpu_id,)).fetchone()
            if gpu is None or gpu["status"] != "active":
                raise AssignmentRejected("GPU is not an active pool member")
            if gpu["memory_gb"] < job["memory_gb"]:
                raise AssignmentRejected("HC1 violated: GPU memory below the job requirement")
            if gpu["provider_id"] is not None:
                prov = c.execute("SELECT * FROM provider WHERE provider_id=?", (gpu["provider_id"],)).fetchone()
                if (not prov or not prov["approved"] or prov["last_seen"] is None
                        or prov["last_seen"] < self._cutoff(now)):
                    raise AssignmentRejected("the GPU's provider is not approved and online")
                # HC4: user code must never run on a laptop without the sandbox switch
                if job["kind"] in ("script", "session") and not prov["accepts_scripts"]:
                    raise AssignmentRejected("HC4 violated: provider does not accept users' own scripts")
                trusted = c.execute("SELECT 1 FROM provider_trusted WHERE provider_id=? AND user_id=?",
                                    (prov["provider_id"], job["user_id"])).fetchone() is not None
                own = prov["owner_user_id"] == job["user_id"]
                if not prov["sharing_enabled"]:
                    raise AssignmentRejected("the lender has paused sharing on this GPU")
                if prov["private_only"] and not (own or trusted):
                    raise AssignmentRejected("HC7 violated: this GPU is private")
                if not rules.fits_window(prov["avail_from"], prov["avail_to"], start_time, end_time):
                    raise AssignmentRejected("HC5 violated: booking does not fit the lender's available hours")
                rate = 0.0 if (own or trusted) else float(prov["price_per_hour"])
                # HC6 only matters when the job actually costs something
                if rate > 0:
                    if job["max_price_per_hour"] is not None and rate > job["max_price_per_hour"]:
                        raise AssignmentRejected("HC6 violated: price is above the renter's maximum")
                    if config.CREDITS_ENABLED:
                        balance = c.execute("SELECT COALESCE(SUM(amount),0) FROM ledger WHERE user_id=?",
                                            (job["user_id"],)).fetchone()[0]
                    else:
                        balance = float("inf")
                    # credits promised to the user's other running jobs cannot be spent twice
                    reserved = c.execute(
                        "SELECT COALESCE(SUM(a.rate * j.duration_min / 60.0),0) FROM assignment a "
                        "JOIN job j ON j.job_id=a.job_id WHERE j.user_id=? AND j.state='running'",
                        (job["user_id"],)).fetchone()[0]
                    if balance - reserved < rules.estimate_cost(rate, job["duration_min"]) - 1e-9:
                        raise AssignmentRejected("HC6 violated: not enough credits for the booked time")
            elif job["kind"] in ("script", "session"):
                # only provider laptops have a sandbox
                raise AssignmentRejected("HC4 violated: user code needs a provider sandbox")
            # HC2: test and claim in one statement; rowcount 0 means someone else got the GPU first
            cur = c.execute("UPDATE gpu SET current_job_id=? WHERE gpu_id=? AND current_job_id IS NULL",
                            (job_id, gpu_id))
            if cur.rowcount != 1:
                raise AssignmentRejected("HC2 violated: GPU already has a running job")
            c.execute("INSERT INTO assignment(job_id,gpu_id,start_time,end_time,deciding_rule,committed_at,rate) "
                      "VALUES(?,?,?,?,?,?,?)", (job_id, gpu_id, start_time, end_time, rule, now, rate))
            c.execute("UPDATE job SET state='running', held_reason=NULL WHERE job_id=?", (job_id,))
            # fault hooks for the NFR1/NFR4 tests: simulate a crash before COMMIT
            if _fail_before_commit:
                raise RuntimeError("injected failure before COMMIT")
            if os.environ.get("GPUSCHED_FAULT") == "sleep_in_commit":
                mark = os.environ.get("GPUSCHED_FAULT_MARK")
                if mark:        # tells the test we are inside the transaction now
                    with open(mark, "w") as f:
                        f.write(str(os.getpid()))
                time.sleep(float(os.environ.get("GPUSCHED_FAULT_SLEEP", "3")))
        return True

    def create_provider(self, owner_user_id, name, accepts_scripts=0, workspace_root=None, now=None,
                        approved=0, price_per_hour=0.0, avail_from=None, avail_to=None, private_only=0, description=None):
        """Register a laptop and return (provider_id, plaintext_token).

        Only the token's hash is stored, so this return value is the one time the plaintext exists.
        avail_from / avail_to are minutes after midnight (0..1439); None means always available.
        Raises ValueError if a CHECK or UNIQUE constraint fails (duplicate name, negative price, bad minutes).
        """
        now = time.time() if now is None else now
        token = secrets.token_urlsafe(24)
        try:
            with self._tx() as c:
                cur = c.execute(
                    "INSERT INTO provider(owner_user_id,name,token_hash,approved,accepts_scripts,workspace_root,created_at,"
                    "price_per_hour,avail_from,avail_to,private_only,description) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (owner_user_id, name, _hash_token(token), int(bool(approved)), int(bool(accepts_scripts)),
                     workspace_root, now, float(price_per_hour), avail_from, avail_to, int(bool(private_only)),
                     description))
                return cur.lastrowid, token
        except sqlite3.IntegrityError as err:
            raise ValueError(f"provider rejected by database constraints: {err}") from err

    def update_provider_terms(self, provider_id, price_per_hour, avail_from, avail_to, private_only, description):
        """Change a lender's price, hours, privacy and description. Only new bookings are affected.
        Raises NotFound / ValueError."""
        try:
            with self._tx() as c:
                cur = c.execute("UPDATE provider SET price_per_hour=?, avail_from=?, avail_to=?, private_only=?, "
                                "description=? WHERE provider_id=?",
                                (float(price_per_hour), avail_from, avail_to, int(bool(private_only)),
                                 description, provider_id))
                if cur.rowcount == 0:
                    raise NotFound(f"provider {provider_id} not found")
        except sqlite3.IntegrityError as err:
            raise ValueError(f"terms rejected: {err}") from err

    def set_sharing(self, provider_id, enabled):
        """Lender's pause switch: no new jobs are placed while it is off (running jobs continue). Raises NotFound."""
        with self._tx() as c:
            cur = c.execute("UPDATE provider SET sharing_enabled=? WHERE provider_id=?",
                            (int(bool(enabled)), provider_id))
            if cur.rowcount == 0:
                raise NotFound(f"provider {provider_id} not found")

    def owner_stop_all(self, provider_id):
        """Lender's kill switch: pause sharing and ask the agent to stop every job running on this laptop.

        stop_requested=2 means the lender stopped it (1 is the user pressing Stop). The agent polls
        provider_stop_requests() and kills the processes. Both updates share one transaction.
        """
        with self._tx() as c:
            c.execute("UPDATE provider SET sharing_enabled=0 WHERE provider_id=?", (provider_id,))
            c.execute("UPDATE job SET stop_requested=2 WHERE state='running' AND job_id IN ("
                      "SELECT a.job_id FROM assignment a JOIN gpu g ON g.gpu_id=a.gpu_id WHERE g.provider_id=?)",
                      (provider_id,))

    def trust_user(self, provider_id, user_id):
        """Lender trusts a user (renting is free, and private GPUs open up). Trusting twice is fine."""
        with self._tx() as c:
            c.execute("INSERT OR IGNORE INTO provider_trusted(provider_id,user_id) VALUES(?,?)",
                      (provider_id, user_id))

    def untrust_user(self, provider_id, user_id):
        """Remove a user from the trusted list; no error if they were not on it."""
        with self._tx() as c:
            c.execute("DELETE FROM provider_trusted WHERE provider_id=? AND user_id=?", (provider_id, user_id))

    def list_trusted(self, provider_id):
        """Trusted users of one provider as [{user_id, username}], sorted by name."""
        return [dict(r) for r in self.conn.execute(
            "SELECT u.user_id, u.username FROM provider_trusted t JOIN app_user u ON u.user_id=t.user_id "
            "WHERE t.provider_id=? ORDER BY u.username", (provider_id,))]

    def _trusted_ids(self, user_id):
        """Ids of the providers that trust this user (pricing and HC7 in the scheduler)."""
        rows = self.conn.execute("SELECT provider_id FROM provider_trusted WHERE user_id=?", (user_id,))
        return {row[0] for row in rows}

    def balance(self, user_id):
        """Credit balance: the sum of the user's ledger rows, rounded to 4 places."""
        total = self.conn.execute("SELECT COALESCE(SUM(amount),0) FROM ledger WHERE user_id=?",
                                  (user_id,)).fetchone()[0]
        return round(total, 4)

    def reserved(self, user_id):
        """Credits the user's running jobs may still cost (rate x declared time), so they can't be spent twice.
        This is the worst case; complete_job later charges only the time actually used."""
        total = self.conn.execute(
            "SELECT COALESCE(SUM(a.rate * j.duration_min / 60.0),0) FROM assignment a "
            "JOIN job j ON j.job_id=a.job_id WHERE j.user_id=? AND j.state='running'", (user_id,)).fetchone()[0]
        return round(total, 4)

    def available_credits(self, user_id):
        """Balance minus reserved credits."""
        return round(self.balance(user_id) - self.reserved(user_id), 4)

    def credit(self, user_id, amount, note, job_id=None, now=None):
        """Add a ledger row (positive = earned/granted, negative = spent). The ledger is append-only, so there is
        a full history of every credit movement."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("INSERT INTO ledger(user_id,amount,note,job_id,created_at) VALUES(?,?,?,?,?)",
                      (user_id, float(amount), note, job_id, now))

    def list_ledger(self, user_id, limit=100):
        """Newest ledger entries first (for the user's credit history page)."""
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM ledger WHERE user_id=? ORDER BY entry_id DESC LIMIT ?", (user_id, limit))]

    def get_provider_by_token(self, token):
        """Find a provider by the plaintext token its agent sends (looked up by hash). None if unknown or empty."""
        if not token:
            return None
        return _d(self.conn.execute("SELECT * FROM provider WHERE token_hash=?", (_hash_token(token),)).fetchone())

    def get_provider(self, provider_id):
        """Return the provider row as a dict, or None."""
        return _d(self.conn.execute("SELECT * FROM provider WHERE provider_id=?", (provider_id,)).fetchone())

    def list_providers(self, now=None):
        """All providers with owner name, an `online` flag (approved and recent heartbeat) and active GPU count."""
        sql = ("SELECT p.provider_id,p.owner_user_id,p.name,p.approved,p.accepts_scripts,p.workspace_root,"
               "p.last_seen,p.created_at,p.price_per_hour,p.avail_from,p.avail_to,p.sharing_enabled,"
               "p.private_only,p.description,"
               "u.username AS owner, "
               "(p.approved=1 AND p.last_seen IS NOT NULL AND p.last_seen >= ?) AS online, "
               "(SELECT COUNT(*) FROM gpu g WHERE g.provider_id=p.provider_id AND g.status='active') AS gpu_count "
               "FROM provider p JOIN app_user u ON u.user_id=p.owner_user_id ORDER BY p.provider_id")
        return [dict(r) for r in self.conn.execute(sql, (self._cutoff(now),))]

    def delete_provider(self, provider_id):
        """Decline a provider request. Only allowed while it has never run a job; otherwise suspend it instead.
        Rows go child-first (gpu, trusted, provider) because of the foreign keys. Raises NotFound / BadState."""
        with self._tx() as c:
            if c.execute("SELECT 1 FROM provider WHERE provider_id=?", (provider_id,)).fetchone() is None:
                raise NotFound(f"provider {provider_id} not found")
            # keep the history if any assignment ever used one of its GPUs
            used = c.execute("SELECT 1 FROM assignment a JOIN gpu g ON g.gpu_id=a.gpu_id "
                             "WHERE g.provider_id=? LIMIT 1", (provider_id,)).fetchone()
            if used:
                raise BadState("this provider has already run jobs; suspend it instead of declining")
            c.execute("DELETE FROM gpu WHERE provider_id=?", (provider_id,))
            c.execute("DELETE FROM provider_trusted WHERE provider_id=?", (provider_id,))
            c.execute("DELETE FROM provider WHERE provider_id=?", (provider_id,))

    def admin_stats(self, now=None):
        """Counters for the admin dashboard: providers, GPUs, users and jobs."""
        def count(sql, *args):
            return self.conn.execute(sql, args).fetchone()[0]

        cutoff = self._cutoff(now)
        return {
            "pending_providers": count("SELECT COUNT(*) FROM provider WHERE approved=0"),
            "online_providers": count("SELECT COUNT(*) FROM provider WHERE approved=1 AND last_seen >= ?", cutoff),
            "total_providers": count("SELECT COUNT(*) FROM provider"),
            "total_gpus": count("SELECT COUNT(*) FROM gpu WHERE status='active'"),
            "active_users": count("SELECT COUNT(DISTINCT user_id) FROM job "
                                  "WHERE state IN ('queued','held','running')"),
            "running_jobs": count("SELECT COUNT(*) FROM job WHERE state='running'"),
            "waiting_jobs": count("SELECT COUNT(*) FROM job WHERE state IN ('queued','held')"),
        }

    def fleet_view(self, now=None):
        """Providers (plus server-local GPUs) with their GPUs, for the dashboard and fleet page.
        Each group gets total, allocated (busy), available (free and online) and percent busy."""
        now = time.time() if now is None else now
        groups = {}
        for p in self.list_providers(now):
            groups[p["provider_id"]] = dict(p, gpus=[])
        # pseudo-provider for the GPUs installed on the server itself (provider_id NULL)
        local = {"provider_id": None, "name": "Server (local GPUs)", "owner": "-", "approved": 1, "online": 1,
                 "accepts_scripts": 0, "last_seen": None, "gpus": []}
        for r in self.pool_view(now):
            if r["status"] != "active":
                continue
            grp = groups.get(r["provider_id"]) if r["provider_id"] is not None else local
            if grp is None:
                continue
            grp["gpus"].append({
                "gpu_id": r["gpu_id"], "device_index": r["device_index"], "name": r["name"],
                "memory_gb": r["memory_gb"], "busy": r["current_job_id"] is not None,
                "online": bool(r["online"]), "job_id": r["run_job_id"], "username": r["run_username"],
                "end_time": r["run_end_time"], "util_pct": r["util_pct"], "mem_used_mb": r["mem_used_mb"]})
        # local GPUs go last, and only if there are any
        fleet = list(groups.values()) + ([local] if local["gpus"] else [])
        for group in fleet:
            total = len(group["gpus"])
            busy = sum(1 for g in group["gpus"] if g["busy"])
            group["total"], group["allocated"] = total, busy
            group["available"] = sum(1 for g in group["gpus"] if not g["busy"] and g["online"])
            group["percent"] = round(100 * busy / total) if total else 0
        return fleet

    def set_provider_approved(self, provider_id, approved):
        """Approve or suspend a provider. Unapproved providers are never scheduled. Raises NotFound."""
        with self._tx() as c:
            cur = c.execute("UPDATE provider SET approved=? WHERE provider_id=?", (int(bool(approved)), provider_id))
            if cur.rowcount == 0:
                raise NotFound(f"provider {provider_id} not found")

    def set_provider_scripts(self, provider_id, accepts_scripts, workspace_root=None):
        """Record whether the agent accepts users' own scripts (HC4). A None workspace_root keeps the old one.
        Raises NotFound."""
        with self._tx() as c:
            cur = c.execute("UPDATE provider SET accepts_scripts=?, workspace_root=COALESCE(?,workspace_root) "
                            "WHERE provider_id=?", (int(bool(accepts_scripts)), workspace_root, provider_id))
            if cur.rowcount == 0:
                raise NotFound(f"provider {provider_id} not found")

    def touch_provider(self, provider_id, now=None):
        """Heartbeat: the provider's agent is alive right now."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("UPDATE provider SET last_seen=? WHERE provider_id=?", (now, provider_id))

    def sync_provider_gpus(self, provider_id, gpus, now=None):
        """Add the GPUs the agent found (new device_index) or refresh known ones. Returns the gpu_ids.
        Status and free_since of existing GPUs are left alone."""
        now = time.time() if now is None else now
        ids = []
        with self._tx() as c:
            for g in gpus:
                row = c.execute("SELECT gpu_id FROM gpu WHERE provider_id=? AND device_index=?",
                                (provider_id, g["device_index"])).fetchone()
                if row:
                    c.execute("UPDATE gpu SET name=?, gpu_type=?, memory_gb=? WHERE gpu_id=?",
                              (g["name"], g["gpu_type"], g["memory_gb"], row["gpu_id"]))
                    ids.append(row["gpu_id"])
                else:
                    cur = c.execute(
                        "INSERT INTO gpu(provider_id,name,gpu_type,memory_gb,is_simulated,device_index,free_since) "
                        "VALUES(?,?,?,?,0,?,?)",
                        (provider_id, g["name"], g["gpu_type"], g["memory_gb"], g["device_index"], now))
                    ids.append(cur.lastrowid)
        return ids

    # Shared by E3: the assignment, the job fields the agent needs, and GPU/owner info. Plain joins are fine
    # because a running job always has all of these rows.
    _RUN_SELECT = ("SELECT a.*, j.template, j.kind, j.script_path, j.memory_gb, j.duration_min, j.user_id, "
                   "j.stop_requested, g.device_index, g.is_simulated, g.provider_id, u.username FROM assignment a "
                   "JOIN job j ON j.job_id=a.job_id JOIN gpu g ON g.gpu_id=a.gpu_id "
                   "JOIN app_user u ON u.user_id=j.user_id ")

    def unlaunched_assignments(self, provider_id=None):
        """Committed jobs whose process has not started yet (launched=0), oldest first.
        provider_id=None means all providers."""
        sql = self._RUN_SELECT + "WHERE j.state='running' AND a.launched=0 "
        args = ()
        if provider_id is not None:
            sql += "AND g.provider_id=? "
            args = (provider_id,)
        return [dict(r) for r in self.conn.execute(sql + "ORDER BY a.assignment_id", args)]

    def running_assignments(self, provider_id=None):
        """All running jobs (optionally of one provider), oldest assignment first."""
        sql = self._RUN_SELECT + "WHERE j.state='running' "
        args = ()
        if provider_id is not None:
            sql += "AND g.provider_id=? "
            args = (provider_id,)
        return [dict(r) for r in self.conn.execute(sql + "ORDER BY a.assignment_id", args)]

    def provider_launches(self, provider_id):
        """Jobs committed for this provider that its agent has not started yet."""
        return self.unlaunched_assignments(provider_id)

    def provider_active(self, provider_id):
        """Jobs the server believes are running on this provider (launched)."""
        return [a for a in self.running_assignments(provider_id) if a["launched"]]

    def mark_launched(self, assignment_id, pid, now=None):
        """The agent started the process: store launched=1, the time and the OS pid."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("UPDATE assignment SET launched=1, launched_at=?, pid=? WHERE assignment_id=?",
                      (now, pid, assignment_id))

    def offline_provider_ids(self, now=None):
        """Providers that still have running jobs but stopped reporting (laptop closed, network lost).
        E3 requeues those jobs."""
        sql = ("SELECT DISTINCT g.provider_id FROM gpu g JOIN job j ON j.job_id=g.current_job_id "
               "JOIN provider p ON p.provider_id=g.provider_id "
               "WHERE j.state='running' AND (p.last_seen IS NULL OR p.last_seen < ?)")
        return [r["provider_id"] for r in self.conn.execute(sql, (self._cutoff(now),))]

    def overdue_assignments(self, now=None, slack_s=None):
        """Running jobs well past their planned end, which the agent should have reported by now.
        slack_s defaults to twice the kill grace period."""
        now = time.time() if now is None else now
        slack = config.KILL_GRACE_S * 2 if slack_s is None else slack_s
        return [a for a in self.running_assignments() if a["end_time"] + slack < now]

    # Logs can be large and are append-only, so they live in plain files (data/joblogs) rather than SQLite.
    def _log_path(self, job_id):
        """Log file for a job; int() keeps path tricks out of the name."""
        return os.path.join(config.JOBLOG_DIR, f"job_{int(job_id)}.log")

    def append_log(self, job_id, text):
        """Append agent output, capped at LOG_MAX_BYTES so one chatty job cannot fill the disk.
        Returns the number of bytes written."""
        if not text:
            return 0
        os.makedirs(config.JOBLOG_DIR, exist_ok=True)
        path = self._log_path(job_id)
        size = os.path.getsize(path) if os.path.exists(path) else 0
        room = config.LOG_MAX_BYTES - size
        if room <= 0:
            return 0
        data = text.encode("utf-8", "replace")[:room]
        with open(path, "ab") as f:
            f.write(data)
        return len(data)

    def read_log(self, job_id, offset=0):
        """Return (text_from_offset, new_offset). Offsets are bytes, so the page can poll for just the new part."""
        path = self._log_path(job_id)
        if not os.path.exists(path):
            return "", 0
        start = max(0, int(offset))
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read()
        return data.decode("utf-8", "replace"), start + len(data)

    def complete_job(self, job_id, result_note, now=None):
        """running -> completed, free the GPU (FR16) and settle credits. Returns False if it was not running.

        One transaction: mark the job completed (only if still running, so a second call is a no-op), free the
        GPU with free_since=now (SP2), drop leftover terminal rows, then settle. The renter pays rate x time
        actually used (never past end_time) as a negative ledger row and the lender gets the same amount as a
        positive one; the cost is stored on the job. Free jobs write no ledger rows.
        """
        now = time.time() if now is None else now
        with self._tx() as c:
            cur = c.execute("UPDATE job SET state='completed', result_note=? WHERE job_id=? AND state='running'",
                            (result_note, job_id))
            if cur.rowcount == 0:
                return False
            c.execute("UPDATE gpu SET current_job_id=NULL, free_since=? WHERE current_job_id=?", (now, job_id))
            self._clear_terminal(c, job_id)
            # LEFT JOIN provider: a server-local GPU has no lender, so nobody gets paid for it
            booking = c.execute(
                "SELECT a.rate, a.start_time, a.end_time, j.user_id, p.owner_user_id, p.name FROM assignment a "
                "JOIN job j ON j.job_id=a.job_id JOIN gpu g ON g.gpu_id=a.gpu_id "
                "LEFT JOIN provider p ON p.provider_id=g.provider_id WHERE a.job_id=?", (job_id,)).fetchone()
            if config.CREDITS_ENABLED and booking and booking["rate"] > 0 and booking["owner_user_id"] is not None:
                used_s = max(0.0, min(now, booking["end_time"]) - booking["start_time"])
                cost = round(booking["rate"] * used_s / 3600.0, 2)
                c.execute("UPDATE job SET cost=? WHERE job_id=?", (cost, job_id))
                if cost > 0:
                    # equal and opposite rows: credits move from renter to lender, none appear or vanish
                    c.execute("INSERT INTO ledger(user_id,amount,note,job_id,created_at) VALUES(?,?,?,?,?)",
                              (booking["user_id"], -cost, f"Job #{job_id} on {booking['name']}", job_id, now))
                    c.execute("INSERT INTO ledger(user_id,amount,note,job_id,created_at) VALUES(?,?,?,?,?)",
                              (booking["owner_user_id"], cost, f"Earned: job #{job_id} on {booking['name']}",
                               job_id, now))
            return True

    @staticmethod
    def _clear_terminal(c, job_id):
        """Delete the terminal relay rows of a job on an open transaction."""
        for table in ("term_input", "term_output", "term_state"):
            c.execute(f"DELETE FROM {table} WHERE job_id=?", (job_id,))

    def requeue_job(self, job_id, note, now=None):
        """Recovery: put a running job whose process is gone (provider offline, agent restart) back to 'queued'
        and free its GPU. Returns False if it was not running.

        The assignment row is deleted so the job looks never-assigned (job_id is UNIQUE there, and
        check_consistency rejects a queued job with an assignment). Nothing is charged for the lost run.
        """
        now = time.time() if now is None else now
        with self._tx() as c:
            # stop_requested is reset too: otherwise a stale Stop/owner-stop flag would kill the job again
            # as soon as it is placed on a GPU the second time
            cur = c.execute("UPDATE job SET state='queued', held_reason=NULL, result_note=?, stop_requested=0 "
                            "WHERE job_id=? AND state='running'", (note, job_id))
            if cur.rowcount == 0:
                return False
            c.execute("DELETE FROM assignment WHERE job_id=?", (job_id,))
            c.execute("UPDATE gpu SET current_job_id=NULL, free_since=? WHERE current_job_id=?", (now, job_id))
            self._clear_terminal(c, job_id)
            return True

    # job.stop_requested: 0 = nobody asked, 1 = the user pressed Stop, 2 = the lender stopped it (owner_stop_all)
    def cancel_job(self, job_id, user_id=None, now=None):
        """The user pressed Stop/Cancel.

        queued/held jobs become completed with result_note 'cancelled by user'. A running job gets
        stop_requested=1; the agent kills it on its next poll and reports completion, so the GPU and credits
        are handled by complete_job as usual. If user_id is given, only that owner may cancel.
        Returns 'cancelled', 'stopping', or None (not found, already finished, or not yours).
        """
        now = time.time() if now is None else now
        with self._tx() as c:
            row = c.execute("SELECT * FROM job WHERE job_id=?", (job_id,)).fetchone()
            if row is None or (user_id is not None and row["user_id"] != user_id):
                return None
            if row["state"] in ("queued", "held"):
                c.execute("UPDATE job SET state='completed', held_reason=NULL, result_note='cancelled by user' "
                          "WHERE job_id=?", (job_id,))
                return "cancelled"
            if row["state"] == "running":
                c.execute("UPDATE job SET stop_requested=1 WHERE job_id=?", (job_id,))
                return "stopping"
            return None

    def provider_stop_requests(self, provider_id):
        """{job_id: 'user' | 'owner'} for this provider's running jobs that someone asked to stop.
        The agent polls this and kills those processes."""
        return {a["job_id"]: ("owner" if a["stop_requested"] == 2 else "user")
                for a in self.running_assignments(provider_id) if a.get("stop_requested")}

    def provider_terminal_jobs(self, provider_id, now=None):
        """Running jobs of this provider whose terminal page is open right now (see term_active)."""
        return [a["job_id"] for a in self.running_assignments(provider_id) if self.term_active(a["job_id"], now)]

    # A user's files live in project_file (one row per user and path); the server keeps the only copy.
    # These limits (per file, files per user, total size per user) protect the server's disk and memory.
    MAX_FILE_BYTES = 200_000
    MAX_FILES = 200
    MAX_TOTAL_BYTES = 5_000_000

    def list_files(self, user_id):
        """[{path, size, updated_at}] for the user; size is in bytes (hence the cast to BLOB)."""
        return [dict(r) for r in self.conn.execute(
            "SELECT path, LENGTH(CAST(content AS BLOB)) AS size, updated_at FROM project_file "
            "WHERE user_id=? ORDER BY path", (user_id,))]

    def get_file(self, user_id, path):
        """Content of one file, or None if it does not exist."""
        row = self.conn.execute("SELECT content FROM project_file WHERE user_id=? AND path=?",
                                (user_id, path)).fetchone()
        return None if row is None else row["content"]

    def get_project(self, user_id):
        """All of a user's files as {path: content}; a job gets this snapshot."""
        return {r["path"]: r["content"] for r in self.conn.execute(
            "SELECT path, content FROM project_file WHERE user_id=?", (user_id,))}

    def save_file(self, user_id, path, content, now=None):
        """Create or overwrite one file. Raises ValueError for an unsafe path, a file over MAX_FILE_BYTES,
        too many files or a project over the total limit."""
        now = time.time() if now is None else now
        if not valid_file_path(path):
            raise ValueError("file path: letters, digits, _ - . and / only, relative, no '..', at most 200 characters")
        # limits count UTF-8 bytes, not characters
        size = len(content.encode("utf-8"))
        if size > self.MAX_FILE_BYTES:
            raise ValueError(f"file too large (limit {self.MAX_FILE_BYTES // 1000} KB)")
        with self._tx() as c:
            # count only the user's other files so overwriting an existing one never hits the limit
            others, total = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(content AS BLOB))),0) FROM project_file "
                "WHERE user_id=? AND path!=?", (user_id, path)).fetchone()
            if others >= self.MAX_FILES:
                raise ValueError(f"too many files (limit {self.MAX_FILES})")
            if total + size > self.MAX_TOTAL_BYTES:
                raise ValueError("project too large (limit 5 MB)")
            c.execute("INSERT INTO project_file(user_id,path,content,updated_at) VALUES(?,?,?,?) "
                      "ON CONFLICT(user_id,path) DO UPDATE SET content=excluded.content, "
                      "updated_at=excluded.updated_at",
                      (user_id, path, content, now))

    def delete_file(self, user_id, path):
        """Delete one file. Returns True if something was deleted."""
        with self._tx() as c:
            return c.execute("DELETE FROM project_file WHERE user_id=? AND path=?", (user_id, path)).rowcount > 0

    def delete_prefix(self, user_id, folder):
        """Delete every file under 'folder/' and return how many went."""
        folder = folder.strip("/")
        if not folder or not valid_file_path(folder + "/x"):
            raise ValueError("invalid folder name")
        with self._tx() as c:
            # the trailing '/' keeps 'src' from matching 'src2/a.py'; ESCAPE makes '_' and '%' literal
            esc = folder.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            return c.execute("DELETE FROM project_file WHERE user_id=? AND path LIKE ? ESCAPE '\\'",
                             (user_id, esc + "/%")).rowcount

    def rename_path(self, user_id, old, new):
        """Rename a file, or a whole folder (every path under 'old/'), in one transaction. Returns how many
        files moved. Raises ValueError for an invalid name, a missing source or a name already in use."""
        old, new = old.strip("/"), new.strip("/")
        if not valid_file_path(old) or not valid_file_path(new):
            raise ValueError("file path: letters, digits, _ - . and / only, relative, no '..', at most 200 characters")
        if old == new:
            return 0
        if new.startswith(old + "/"):
            raise ValueError("a folder cannot be moved inside itself")
        with self._tx() as c:
            esc = old.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            rows = c.execute(
                "SELECT path FROM project_file WHERE user_id=? AND (path=? OR path LIKE ? ESCAPE '\\')",
                (user_id, old, esc + "/%")).fetchall()
            if not rows:
                raise ValueError("nothing to rename: file or folder not found")
            moves = [(r["path"], new + r["path"][len(old):]) for r in rows]
            for _, dst in moves:
                if not valid_file_path(dst):
                    raise ValueError("the new name makes a path that is too long or invalid")
            # Refuse to overwrite anything that is not itself being moved away.
            moving = {src for src, _ in moves}
            for _, dst in moves:
                taken = c.execute("SELECT 1 FROM project_file WHERE user_id=? AND path=?", (user_id, dst)).fetchone()
                if dst not in moving and taken:
                    raise ValueError(f"'{dst}' already exists")
            # go through temporary names so overlapping old/new names cannot hit the UNIQUE key
            for i, (src, _) in enumerate(moves):
                c.execute("UPDATE project_file SET path=? WHERE user_id=? AND path=?", (f"\x00tmp{i}", user_id, src))
            for i, (_, dst) in enumerate(moves):
                c.execute("UPDATE project_file SET path=? WHERE user_id=? AND path=?", (dst, user_id, f"\x00tmp{i}"))
            return len(moves)

    # Provider laptops sit behind NAT and the server cannot reach them, so browser and agent both talk to the
    # server, which stores the text in between: term_input (browser -> agent), term_output (agent -> browser)
    # and term_state (when the browser last looked).
    MAX_TERM_CHUNK = 4000

    def term_browser_seen(self, job_id, now=None):
        """Browser heartbeat: the terminal page is open right now."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("INSERT INTO term_state(job_id,browser_seen) VALUES(?,?) "
                      "ON CONFLICT(job_id) DO UPDATE SET browser_seen=excluded.browser_seen", (job_id, now))

    def term_active(self, job_id, now=None, window_s=10):
        """True if the browser polled within the last window_s seconds."""
        now = time.time() if now is None else now
        r = self.conn.execute("SELECT browser_seen FROM term_state WHERE job_id=?", (job_id,)).fetchone()
        return bool(r and r["browser_seen"] >= now - window_s)

    def term_send(self, job_id, data):
        """Queue keyboard input from the browser for the agent. Raises ValueError if the chunk is too long or
        50 chunks are already waiting (so the table cannot grow without limit)."""
        if len(data) > self.MAX_TERM_CHUNK:
            raise ValueError("input too long")
        with self._tx() as c:
            pending = c.execute("SELECT COUNT(*) FROM term_input WHERE job_id=? AND delivered=0",
                                (job_id,)).fetchone()[0]
            if pending >= 50:
                raise ValueError("too much unsent input; wait for the terminal to catch up")
            c.execute("INSERT INTO term_input(job_id,data) VALUES(?,?)", (job_id, data))

    def term_take_input(self, job_id):
        """The agent collects all pending input for a job as a list of strings.
        Rows up to the highest id read are marked delivered in the same transaction, so none is lost or repeated."""
        with self._tx() as c:
            rows = c.execute("SELECT id,data FROM term_input WHERE job_id=? AND delivered=0 ORDER BY id",
                             (job_id,)).fetchall()
            if rows:
                c.execute("UPDATE term_input SET delivered=1 WHERE job_id=? AND id<=?", (job_id, rows[-1]["id"]))
            return [r["data"] for r in rows]

    def term_append_output(self, job_id, data):
        """Store output from the agent, keeping roughly the latest 500 rows per job."""
        if not data:
            return
        with self._tx() as c:
            c.execute("INSERT INTO term_output(job_id,data) VALUES(?,?)", (job_id, data[:self.MAX_TERM_CHUNK * 4]))
            # rolling buffer: drop anything more than 500 ids behind the newest
            c.execute("DELETE FROM term_output WHERE job_id=? AND id <= "
                      "(SELECT COALESCE(MAX(id),0)-500 FROM term_output WHERE job_id=?)", (job_id, job_id))

    def term_read_output(self, job_id, after_id=0):
        """Output after after_id as (joined_text, newest_id), so the browser can ask for only what is new."""
        rows = self.conn.execute("SELECT id,data FROM term_output WHERE job_id=? AND id>? ORDER BY id",
                                 (job_id, int(after_id))).fetchall()
        return "".join(r["data"] for r in rows), (rows[-1]["id"] if rows else int(after_id))

    def term_clear(self, job_id):
        """Delete all terminal data of a job (input, output and state)."""
        with self._tx() as c:
            self._clear_terminal(c, job_id)

    def check_consistency(self):
        """Return a list of problems; an empty list means the stored data is consistent.
        Tests and the admin page use it to show the HC rules hold. Each query looks for one contradiction."""
        def q(sql):
            return [dict(r) for r in self.conn.execute(sql)]

        problems = []
        # HC3: a running job must have an assignment row (LEFT JOIN + 'a.job_id IS NULL' finds the missing ones).
        for r in q("SELECT j.job_id FROM job j LEFT JOIN assignment a ON a.job_id=j.job_id "
                   "WHERE j.state='running' AND a.job_id IS NULL"):
            problems.append(f"job {r['job_id']} is running without an assignment (HC3)")
        # A queued/held job must NOT have an assignment (requeue_job deletes it).
        for r in q("SELECT a.job_id FROM assignment a JOIN job j ON j.job_id=a.job_id "
                   "WHERE j.state IN ('queued','held')"):
            problems.append(f"job {r['job_id']} has an assignment but is not running/completed")
        # HC3: a running job's GPU must show that job as occupying it (IS NOT is the NULL-safe !=).
        for r in q("SELECT j.job_id FROM job j JOIN assignment a ON a.job_id=j.job_id "
                   "JOIN gpu g ON g.gpu_id=a.gpu_id WHERE j.state='running' AND g.current_job_id IS NOT j.job_id"):
            problems.append(f"job {r['job_id']} is running but its GPU does not show it as occupied")
        # Reverse check: a GPU marked busy must point at a job that exists and is running.
        for r in q("SELECT g.gpu_id, g.current_job_id FROM gpu g LEFT JOIN job j ON j.job_id=g.current_job_id "
                   "WHERE g.current_job_id IS NOT NULL AND (j.job_id IS NULL OR j.state!='running')"):
            problems.append(f"GPU {r['gpu_id']} is marked busy with job {r['current_job_id']}, which is not running")
        # HC2: GROUP BY gpu with HAVING n>1 finds a GPU with more than one running job.
        for r in q("SELECT a.gpu_id, COUNT(*) n FROM assignment a JOIN job j ON j.job_id=a.job_id "
                   "WHERE j.state='running' GROUP BY a.gpu_id HAVING n>1"):
            problems.append(f"GPU {r['gpu_id']} has {r['n']} running jobs (HC2)")
        # HC1: a running job must not sit on a GPU with less memory than it needs.
        for r in q("SELECT j.job_id FROM job j JOIN assignment a ON a.job_id=j.job_id "
                   "JOIN gpu g ON g.gpu_id=a.gpu_id WHERE j.state='running' AND g.memory_gb < j.memory_gb"):
            problems.append(f"job {r['job_id']} runs on a GPU with too little memory (HC1)")
        return problems
