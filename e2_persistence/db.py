"""E2: SQLite connection helper and schema setup (used by repository.py and the tests).

The schema version lives in PRAGMA user_version. Only v3 -> v4 (SpareGPU columns) is migrated in place;
older files have to be deleted and re-seeded.
"""
import os
import sqlite3

import config

_SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
SCHEMA_VERSION = 4


def connect(path=None):
    """Open a new connection (None = config.DB_PATH). Each process/thread needs its own.

    Rows come back as sqlite3.Row. Autocommit mode is on (isolation_level=None) because Repository._tx()
    issues BEGIN IMMEDIATE / COMMIT itself and Python must not open transactions behind its back.
    """
    config.ensure_dirs()
    conn = sqlite3.connect(path or config.DB_PATH, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    # WAL lets readers and the writer work at the same time and keeps the main file intact if we crash mid-commit.
    conn.execute("PRAGMA journal_mode=WAL")
    # SQLite only enforces foreign keys when this is set on every connection.
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def init_schema(conn):
    """Create the tables, or upgrade a v3 database to v4. Raises RuntimeError for anything older."""
    have_job = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job'").fetchone()
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if have_job and version == 3:
        _migrate_3_to_4(conn)
        version = 4
    if have_job and version != SCHEMA_VERSION:
        raise RuntimeError("This database was created by an older version of the project. "
                           "Stop everything and delete the file data/scheduler.db (and data/joblogs), "
                           "then run  python -m e2_persistence.seed  again.")
    # schema.sql only has CREATE ... IF NOT EXISTS, so running it on every start is harmless.
    with open(_SCHEMA, encoding="utf-8") as f:
        conn.executescript(f.read())
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")   # PRAGMA cannot take ? parameters; constant is ours


# Columns added in v4, mirrored in schema.sql. NOT NULL columns need a DEFAULT for ALTER TABLE.
_V4_COLUMNS = {
    "provider": [
        ("price_per_hour", "REAL NOT NULL DEFAULT 0"),
        ("avail_from", "INTEGER"),
        ("avail_to", "INTEGER"),
        ("sharing_enabled", "INTEGER NOT NULL DEFAULT 1"),
        ("private_only", "INTEGER NOT NULL DEFAULT 0"),
        ("description", "TEXT"),
    ],
    "job": [("max_price_per_hour", "REAL"), ("cost", "REAL")],
    "assignment": [("rate", "REAL NOT NULL DEFAULT 0")],
}


def _migrate_3_to_4(conn):
    """Add the SpareGPU columns to a v3 database. Running it twice is harmless."""
    for table, columns in _V4_COLUMNS.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns:
            # SQLite has no ADD COLUMN IF NOT EXISTS
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
