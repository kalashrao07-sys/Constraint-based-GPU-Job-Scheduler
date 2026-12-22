"""E2: persistence. The only package that touches the SQLite database; other engines import from here.

Repository does all reads and writes. The exceptions are AssignmentRejected (a hard constraint would break),
GpuBusy, NotFound and BadState. valid_script_path / valid_file_path check user-supplied paths.
"""
from .repository import (  # noqa: F401
    AssignmentRejected,
    BadState,
    GpuBusy,
    NotFound,
    Repository,
    valid_file_path,
    valid_script_path,
)
