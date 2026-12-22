"""Runs a user's script in the Docker sandbox with PyTorch's GPU memory capped to the declared amount (HC1)."""
import os
import runpy
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: sandbox_wrapper.py <script.py>")
    script = sys.argv[1]
    declared = float(os.environ.get("GPUSCHED_MEMORY_GB", "0") or 0)
    try:
        import torch
        if declared > 0 and torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            # beyond this fraction PyTorch raises out-of-memory instead of taking more than declared
            torch.cuda.set_per_process_memory_fraction(min(1.0, declared / total), 0)
            print(f"[sandbox] GPU memory capped to {declared:.2f} of {total:.2f} GB", flush=True)
    except Exception as e:  # no PyTorch (e.g. a TensorFlow user): the declared value stays advisory
        print(f"[sandbox] memory cap not applied ({e.__class__.__name__})", flush=True)
    sys.argv = [script]  # the script should see a normal command line
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))  # so it can import its sibling files
    # run_name makes `if __name__ == "__main__"` work as with 'python script.py'
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
