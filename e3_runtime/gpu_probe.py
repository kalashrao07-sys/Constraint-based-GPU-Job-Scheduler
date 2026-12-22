"""Finds the laptop's GPUs and reads live memory / utilisation through nvidia-smi."""
import subprocess


def _smi(query):
    """Run nvidia-smi for the given fields; returns one list of strings per GPU."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError("nvidia-smi not available - is the NVIDIA driver installed? "
                           "(use --dev only on a machine without an NVIDIA GPU)") from e
    return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def probe_gpus(dev=False, dev_mem_gb=4.0):
    """List of {'device_index','name','gpu_type','memory_gb'}, sent in every heartbeat.

    --dev fakes one GPU so the system can be demoed on a laptop without an NVIDIA card."""
    if dev:
        return [{"device_index": 0, "name": "DEV (no real GPU)", "gpu_type": "DEV",
                 "memory_gb": float(dev_mem_gb)}]
    gpus = []
    for idx, name, mem_mib in _smi("index,name,memory.total"):
        # nvidia-smi reports MiB; gpu_type is the short model name, e.g. 'RTX 3060'.
        gpus.append({"device_index": int(idx), "name": name,
                     "gpu_type": name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip(),
                     "memory_gb": round(float(mem_mib) / 1024.0, 2)})
    return gpus


def read_stats(dev=False):
    """{device_index: (mem_used_mb, util_pct)} for the pool page; empty when nvidia-smi fails."""
    if dev:
        return {0: (0.0, 0.0)}
    try:
        return {int(i): (float(m), float(u)) for i, m, u in _smi("index,memory.used,utilization.gpu")}
    except (RuntimeError, ValueError):
        return {}
