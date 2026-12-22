"""Start everything:
    python run.py                      college portal (KLE branding, port 5000)
    python run.py --portal exchange    SpareGPU exchange (own data folder, port 5100)
"""
import os
import sys

# --portal is copied into GPUSCHED_PORTAL, which config.py reads on import, so it has to happen before
# any import that pulls in config. The child processes inherit the variable too.
if "--portal" in sys.argv:
    flag_pos = sys.argv.index("--portal")
    os.environ["GPUSCHED_PORTAL"] = sys.argv[flag_pos + 1] if flag_pos + 1 < len(sys.argv) else ""

from e3_runtime.supervisor import main  # noqa: E402

if __name__ == "__main__":
    main()
