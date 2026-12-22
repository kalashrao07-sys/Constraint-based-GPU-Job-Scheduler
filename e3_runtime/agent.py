"""E3 provider agent: runs on the GPU owner's laptop and is the only part that touches the GPU.

    python -m e3_runtime.agent --server http://SERVER_IP:5000 --token <provider token> [--docker]

Every AGENT_POLL_S it sends a heartbeat, starts the jobs the scheduler assigned, streams their logs, kills
jobs that overrun or were stopped, relays terminals and reports finished jobs. If the heartbeats stop for
PROVIDER_OFFLINE_S the server's watchdog re-queues the provider's jobs.

Restarts: after an agent restart kill_orphans() removes whatever the previous run left behind and the server
re-queues those jobs. After a server restart the agent just keeps retrying and the jobs keep running.

Safety (HC4): prepared workloads come from the JOB_SCRIPTS whitelist. A user's own code is only accepted with
--docker and then runs inside a locked-down container; --unsafe-native-scripts skips the container and is
meant for development machines without Docker. No text typed on the website goes onto a command line except
one validated script path, passed as a single argv item.
"""
import argparse
import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import psutil

import config
from . import gpu_probe, recovery

# The workload scripts live here; the folder is mounted read-only into containers.
JOBS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs")
# The website can only pick a key from this dict, never a file name.
JOB_SCRIPTS = {"matmul": os.path.join(JOBS_DIR, "matmul_benchmark.py"),
               "train": os.path.join(JOBS_DIR, "mlp_training.py")}
DEFAULT_IMAGE = "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"
# Most log bytes sent per request, so each POST stays small.
CHUNK = 16000


class ScriptRejected(Exception):
    """A job must not be started (bad path, no sandbox, unknown kind). The user sees it as a failure."""


def safe_join(base, rel):
    """base/rel, guaranteed to stay inside base (no '..', no absolute path, no symlink escape)."""
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")):
        raise ScriptRejected("invalid path")
    if ".." in rel.replace("\\", "/").split("/"):
        raise ScriptRejected("invalid path")
    # realpath follows symlinks, so a link pointing outside the folder is caught by the check below.
    full = os.path.realpath(os.path.join(base, rel))
    root = os.path.realpath(base)
    if os.path.commonpath([root, full]) != root:
        raise ScriptRejected("path escapes the job folder")
    return full


def write_project(jobdir, files):
    """Replace jobdir with a fresh copy of the user's files. Returns how many files were written."""
    # Start empty so nothing from an older run can leak into this job.
    shutil.rmtree(jobdir, ignore_errors=True)
    os.makedirs(jobdir)
    written = 0
    for rel, content in files.items():
        try:
            full = safe_join(jobdir, rel)
        except ScriptRejected:
            continue  # file names come from the user; unsafe ones are dropped
        os.makedirs(os.path.dirname(full), exist_ok=True)
        # newline="" keeps the user's line endings as they are
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        written += 1
    return written


def container_name(job_id):
    """Fixed container name per job so it can be killed later. int() stops any injected text."""
    return f"gpusched_job_{int(job_id)}"


def build_docker_command(a, jobdir, opts):
    """The `docker run` command for an assignment (pure function, unit-tested).

    Only fixed flags, numbers and names derived from numbers go in; the single user-chosen value (the script
    path) was validated and is one argv item. What the flags are for (HC4):
      --rm, --name, --label    auto-remove; known name for kill/exec; label so kill_orphans() finds it later
      --memory + --memory-swap same value, so there is no swap and the RAM limit is real
      --pids-limit 256         stops fork bombs
      --network none           no network unless the owner chose --docker-network bridge
      --cap-drop ALL, no-new-privileges, --read-only, -u 1000:1000
                               no capabilities, no setuid tricks, read-only root fs, non-root user
      --tmpfs /tmp             the only writable scratch space (RAM, 512 MB, gone on exit)
      --gpus device=N          exactly the assigned GPU, not the others
      mounts                   our job scripts read-only at /gpusched, this job's own copy of the user's
                               files at /work (also the working dir). Nothing else of the laptop is visible.
    """
    jid = int(a["job_id"])
    ram = max(1.0, float(opts.get("ram_gb", 8)))  # at least 1 GB; float() keeps text off the command line
    cpus = float(opts.get("cpus", 2))
    cmd = ["docker", "run", "--rm", "--name", container_name(jid), "--label", "gpusched=1",
           "--memory", f"{ram:g}g", "--memory-swap", f"{ram:g}g", "--cpus", f"{cpus:g}",
           "--pids-limit", "256", "--network", opts.get("network", "none"),
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
           "--tmpfs", "/tmp:rw,size=512m", "-u", "1000:1000",
           "-e", "HOME=/tmp", "-e", "PYTHONUNBUFFERED=1",
           "-e", f"GPUSCHED_MEMORY_GB={float(a['memory_gb']):g}",
           "-e", f"GPUSCHED_DEADLINE_EPOCH={float(a['end_time']):.3f}",
           "--mount", f"type=bind,source={JOBS_DIR},target=/gpusched,readonly"]
    # --dev machines have no NVIDIA GPU and docker would fail on --gpus
    if not opts.get("dev"):
        cmd += ["--gpus", f"device={int(a.get('device_index') or 0)}"]
    cmd += ["--mount", f"type=bind,source={jobdir},target=/work", "-w", "/work", opts["image"]]
    if a["kind"] == "template":
        cmd += ["python", "-u", "/gpusched/" + os.path.basename(JOB_SCRIPTS[a["template"]]),
                "--memory-gb", f"{float(a['memory_gb']):.3f}",
                "--deadline-epoch", f"{float(a['end_time']):.3f}",
                "--overhead-gb", str(config.CUDA_OVERHEAD_GB),
                "--device", "cpu" if opts.get("dev") else "cuda"]
    elif a["kind"] == "script":
        # sandbox_wrapper.py caps the GPU memory, then runs the user's file (no shell involved)
        cmd += ["python", "-u", "/gpusched/sandbox_wrapper.py", a["script_path"]]
    else:
        # interactive session: keep the box alive, terminals attach with 'docker exec'
        cmd += ["sleep", "infinity"]
    return cmd


def summarise(log_path, rc):
    """One-line note for the website, made from the job's log and exit code."""
    last, result = "", None
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if line.startswith("RESULT "):
                    result = line[7:]
                elif line:
                    last = line
    except OSError:
        pass  # no log file: fall back to the exit code alone
    if rc == 0 and result:
        try:
            return "finished: " + ", ".join(f"{k}={v}" for k, v in json.loads(result).items())
        except ValueError:
            return "finished: " + result
    if rc == 0:
        return "finished"
    return f"failed (exit code {rc}): {last[:200]}" if last else f"failed (exit code {rc})"


class Api:
    """Minimal HTTP client: JSON POST with the provider token as Bearer header."""
    def __init__(self, server, token):
        self.server, self.token = server.rstrip("/"), token

    def post(self, path, payload, timeout=10):
        req = urllib.request.Request(self.server + path, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.token})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")


class TermSession:
    """One interactive shell inside a job's container; a reader thread collects its output."""
    def __init__(self, cmd):
        # stderr goes into stdout so the user sees both
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.out = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        # read1 returns what is available now; b"" means the shell exited
        for chunk in iter(lambda: self.proc.stdout.read1(2048), b""):
            self.out.put(chunk.decode("utf-8", "replace"))

    def write(self, text):
        try:
            self.proc.stdin.write(text.encode("utf-8"))
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass  # shell already gone; nothing to type into

    def drain(self):
        """Everything the reader thread has queued so far (never blocks)."""
        parts = []
        while not self.out.empty():
            parts.append(self.out.get_nowait())
        return "".join(parts)

    def close(self):
        with contextlib.suppress(OSError):
            self.proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=3)
        # Closing the pipes lets the reader thread end and frees the file descriptors.
        for pipe in (self.proc.stdin, self.proc.stdout):
            with contextlib.suppress(OSError, ValueError):
                pipe.close()


class Agent:
    """Owns the running jobs (self.live) and the per-job terminals."""
    def __init__(self, api, workdir, dev=False, dev_mem_gb=4.0, docker=False, native_scripts=False,
                 image=DEFAULT_IMAGE, network="none", cpus=2.0, ram_gb=8.0):
        self.api, self.dev, self.dev_mem_gb = api, dev, dev_mem_gb
        self.docker, self.native_scripts = docker, native_scripts
        self.opts = {"image": image, "network": network, "cpus": cpus, "ram_gb": ram_gb, "dev": dev}
        self.workdir = workdir
        self.logdir = os.path.join(workdir, "joblogs")
        self.jobsdir = os.path.join(workdir, "jobs")
        # pid + start time of each running job, so kill_orphans() still works after a crash
        self.state_file = os.path.join(workdir, "agent_state.json")
        os.makedirs(self.logdir, exist_ok=True)
        os.makedirs(self.jobsdir, exist_ok=True)
        self.live = {}            # assignment_id -> entry dict
        self.terms = {}           # job_id -> TermSession
        self.term_jobs = set()    # jobs whose owner has the terminal open (from the last heartbeat)
        self.exec_factory = self._docker_exec  # tests swap this for a plain shell
        self.last_stop = set()
        self.stop_reasons = {}

    @property
    def sandbox_ok(self):
        """Sent to the server as 'accepts_scripts', so only providers with a sandbox get user code."""
        return self.docker or self.native_scripts

    # ---- crash safety
    def _save_state(self):
        # The start time tells the real job apart from an unrelated process that reused the pid.
        data = {str(aid): {"pid": e["proc"].pid, "created": e["proc"].create_time()}
                for aid, e in self.live.items() if e["rc"] is None and e["proc"] is not None}
        tmp = self.state_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, self.state_file)  # atomic, so a crash never leaves a half-written file

    def kill_orphans(self):
        """After an agent restart: kill the previous run's job processes and containers (server re-queues)."""
        killed = self._kill_saved_processes()
        if self.docker:
            killed += self._remove_labelled_containers()
        return killed

    def _kill_saved_processes(self):
        try:
            with open(self.state_file, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}  # missing or corrupt file: nothing to clean up
        killed = 0
        for rec in old.values():
            try:
                proc = psutil.Process(rec["pid"])
                # same pid and same start time = really our old job
                if abs(proc.create_time() - rec["created"]) < 1.0:
                    recovery.kill_tree(proc)
                    killed += 1
            except (psutil.Error, KeyError, TypeError):
                pass  # process already gone, or a malformed record
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump({}, f)
        return killed

    def _remove_labelled_containers(self):
        try:
            listing = subprocess.run(["docker", "ps", "-aq", "--filter", "label=gpusched=1"],
                                     capture_output=True, text=True, timeout=20, check=False)
            ids = listing.stdout.split()
            if ids:
                subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            return 0  # docker not reachable; nothing we can remove
        return len(ids)

    # ---- launching
    def fetch_project(self, a):
        """Download the user's project from the server into a fresh job folder."""
        jobdir = os.path.join(self.jobsdir, f"job_{a['job_id']}")
        files = self.api.post("/agent/project", {"job_id": a["job_id"]}).get("files", {})
        write_project(jobdir, files)
        return jobdir, files

    def build(self, a):
        """Return (command, cwd, container_name_or_None, jobdir). Raises ScriptRejected."""
        kind = a["kind"]
        if kind == "template":
            return self._build_template(a)
        # Everything below runs the user's own code, so a sandbox is required.
        if not self.sandbox_ok:
            raise ScriptRejected("this provider does not run users' own code (start the agent with --docker)")
        if kind == "session" and not self.docker:
            raise ScriptRejected("interactive sessions need Docker")
        if kind not in ("script", "session"):
            raise ScriptRejected("unknown job kind")
        jobdir, files = self.fetch_project(a)
        if self.docker:
            if kind == "script":
                self._check_script(a, jobdir, files)
            return build_docker_command(a, jobdir, self.opts), self.workdir, container_name(a["job_id"]), jobdir
        # --unsafe-native-scripts: runs directly on the laptop, development only
        full = self._check_script(a, jobdir, files)
        return [sys.executable, "-u", full], os.path.dirname(full), None, jobdir

    def _check_script(self, a, jobdir, files):
        """The script has to be one of the uploaded files and stay inside the job folder."""
        if a["script_path"] not in files:
            raise ScriptRejected(f"script not found in your project files: {a['script_path']}")
        return safe_join(jobdir, a["script_path"])

    def _build_template(self, a):
        if a["template"] not in JOB_SCRIPTS:
            raise ScriptRejected("unknown prepared workload")
        jobdir = os.path.join(self.jobsdir, f"job_{a['job_id']}")
        os.makedirs(jobdir, exist_ok=True)
        if self.docker:
            return build_docker_command(a, jobdir, self.opts), self.workdir, container_name(a["job_id"]), jobdir
        # No Docker: run our own whitelisted script with this Python (no user code involved)
        args = ["--memory-gb", f"{float(a['memory_gb']):.3f}",
                "--deadline-epoch", f"{float(a['end_time']):.3f}",
                "--overhead-gb", str(config.CUDA_OVERHEAD_GB),
                "--device", "cpu" if self.dev else "cuda"]
        return [sys.executable, "-u", JOB_SCRIPTS[a["template"]], *args], self.workdir, None, jobdir

    def _new_entry(self, a, log, popen, proc, container, rc=None, note=None):
        return {"popen": popen, "proc": proc, "job_id": a["job_id"], "end": a["end_time"], "log": log,
                "offset": 0, "rc": rc, "note": note, "assignment_id": a["assignment_id"],
                "container": container, "kind": a["kind"], "stopped": False}

    def launch(self, a):
        """Start an assignment as a child process, log its output to a file and record it in self.live."""
        aid, jid = a["assignment_id"], a["job_id"]
        log = os.path.join(self.logdir, f"job_{jid}.log")
        popen = None
        try:
            cmd, cwd, cname, _jobdir = self.build(a)
            env = os.environ.copy()
            env.update({"PYTHONUNBUFFERED": "1", "GPUSCHED_MEMORY_GB": str(a["memory_gb"]),
                        "GPUSCHED_DEADLINE_EPOCH": f"{float(a['end_time']):.3f}"})
            if not self.dev and a.get("device_index") is not None:
                # only matters for native runs; Docker picks the GPU with --gpus
                env["CUDA_VISIBLE_DEVICES"] = str(a["device_index"])
            # The child gets its own copy of the file descriptor, so we can close ours right away.
            with open(log, "w", encoding="utf-8") as lf:
                popen = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.live[aid] = self._new_entry(a, log, popen, psutil.Process(popen.pid), cname)
            self._save_state()
            print(f"[agent] job {jid} ({a['kind']}) started (pid {popen.pid}{', docker' if cname else ''})",
                  flush=True)
        except Exception as e:
            # Don't leave a started process behind if only the bookkeeping failed.
            if popen is not None and popen.poll() is None:
                popen.kill()
                popen.wait()
            with open(log, "w", encoding="utf-8") as lf:
                lf.write(f"could not start: {e}\n")
            # Recorded as already failed, so finish_ready() reports it to the server.
            self.live[aid] = self._new_entry(a, log, None, None, None,
                                             rc="failed", note=f"failed to start: {e}")
            print(f"[agent] job {jid} could not start: {e}", flush=True)

    def kill_job(self, e):
        """Force-stop a job: its container first, then the process tree, then any terminal."""
        if e["container"]:
            # Killing only the 'docker run' client would leave the container itself running.
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(["docker", "kill", e["container"]],
                               capture_output=True, timeout=20, check=False)
        if e["proc"] is not None:
            recovery.kill_tree(e["proc"])
        if e["popen"] is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                e["popen"].wait(timeout=5)  # reap the process
        self._close_terminal(e["job_id"])

    def _close_terminal(self, job_id):
        term = self.terms.pop(job_id, None)
        if term:
            term.close()

    # ---- one cycle
    def heartbeat(self):
        """Report GPUs and running jobs; read back launches, stop requests and terminal requests."""
        gpus = gpu_probe.probe_gpus(self.dev, self.dev_mem_gb)
        stats = gpu_probe.read_stats(self.dev)
        for g in gpus:
            if g["device_index"] in stats:
                g["mem_used_mb"], g["util_pct"] = stats[g["device_index"]]
        # The server compares this list with its own to spot jobs that got lost.
        running = [{"assignment_id": aid, "pid": e["proc"].pid if e["proc"] else None}
                   for aid, e in self.live.items()]
        reply = self.api.post("/agent/heartbeat",
                              {"gpus": gpus, "running": running, "accepts_scripts": self.sandbox_ok})
        self.term_jobs = set(reply.get("term_jobs", []))
        self.last_stop = set(reply.get("stop_jobs", []))
        # JSON object keys are strings
        self.stop_reasons = {int(k): v for k, v in reply.get("stop_reasons", {}).items()}
        return reply

    def ship_logs(self, e):
        """Send the next unsent piece of the job's log to the server."""
        try:
            with open(e["log"], "rb") as f:
                f.seek(e["offset"])
                data = f.read(CHUNK)
        except OSError:
            return
        if data:
            self.api.post("/agent/log", {"job_id": e["job_id"], "text": data.decode("utf-8", "replace")})
            e["offset"] += len(data)

    def poll_jobs(self, now):
        """Check each running job: exited, stopped by request, or past its time limit?"""
        for e in self.live.values():
            if e["rc"] is not None or e["popen"] is None:
                continue
            rc = e["popen"].poll()  # None while still running
            if rc is None and e["job_id"] in self.last_stop:
                self.kill_job(e)
                e["rc"] = "killed"
                owner_stop = self.stop_reasons.get(e["job_id"]) == "owner"
                e["note"] = "stopped by the GPU owner" if owner_stop else "stopped by user"
            elif rc is None and now > e["end"] + config.KILL_GRACE_S:
                self.kill_job(e)
                e["rc"] = "killed"
                e["note"] = ("session ended: time limit reached" if e["kind"] == "session"
                             else "stopped: exceeded the declared duration")
            elif rc is not None:
                e["rc"], e["note"] = rc, summarise(e["log"], rc)

    def finish_ready(self):
        """For ended jobs: upload the rest of the log, tell the server, delete the job folder."""
        for aid in list(self.live):
            e = self.live[aid]
            if e["rc"] is None:
                continue
            while True:  # keep going until nothing new is sent, so the log tail is not lost
                before = e["offset"]
                self.ship_logs(e)
                if e["offset"] == before:
                    break
            self.api.post("/agent/finish", {"job_id": e["job_id"], "assignment_id": aid, "note": e["note"]})
            print(f"[agent] job {e['job_id']} {e['note']}", flush=True)
            # the user's files should not stay on the lender's laptop
            shutil.rmtree(os.path.join(self.jobsdir, f"job_{e['job_id']}"), ignore_errors=True)
            self._close_terminal(e["job_id"])
            del self.live[aid]
            self._save_state()

    # ---- interactive terminal
    def _docker_exec(self, e):
        # -i keeps stdin open for piped keystrokes; same user and folder as the job itself
        return ["docker", "exec", "-i", "-u", "1000:1000", "-w", "/work", e["container"], "bash"]

    def pump_terminals(self):
        """Relay for open terminals (called about every 0.3 s): ship shell output up, write typed input down.

        The browser never connects to the laptop; typed input comes back in the reply to our POST.
        """
        by_job = {e["job_id"]: e for e in self.live.values() if e["rc"] is None}
        for jid in list(self.terms):
            if jid not in self.term_jobs or jid not in by_job:  # terminal closed, or its job ended
                self.terms.pop(jid).close()
        for jid in self.term_jobs:
            e = by_job.get(jid)
            # terminals only exist inside the sandbox
            if e is None or not (e["container"] or self.exec_factory is not self._docker_exec):
                continue
            if jid not in self.terms:
                try:
                    self.terms[jid] = TermSession(self.exec_factory(e))
                except OSError as ex:
                    error = f"[terminal could not start: {ex}]\n"
                    self.api.post("/agent/term", {"job_id": jid, "output": error})
                    continue
            term = self.terms[jid]
            reply = self.api.post("/agent/term", {"job_id": jid, "output": term.drain()})
            for chunk in reply.get("input", []):
                term.write(chunk)

    def step(self, now=None):
        """One full cycle: heartbeat, launch, check jobs, ship logs, finish, terminals."""
        now = time.time() if now is None else now
        reply = self.heartbeat()
        for a in reply.get("launches", []):
            # the server repeats a launch until we report it running, so skip ones we already have
            if a["assignment_id"] not in self.live:
                self.launch(a)
        self.poll_jobs(now)
        for e in list(self.live.values()):
            self.ship_logs(e)
        self.finish_ready()
        self.pump_terminals()


def run_once(agent, last_full, now=None):
    """One pass of the main loop. Returns the time of the last full cycle.

    A full cycle runs every AGENT_POLL_S; in between only open terminals are pumped.
    """
    now = time.time() if now is None else now
    if now - last_full >= config.AGENT_POLL_S:
        last_full = now
        agent.step()
    elif agent.term_jobs:
        agent.pump_terminals()
    return last_full


def _check_docker(image):
    """Exit early with a clear message if Docker or the image is missing."""
    try:
        subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                       capture_output=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        sys.exit("Docker is not running. Start Docker Desktop and try again.")
    found = subprocess.run(["docker", "image", "inspect", image],
                           capture_output=True, check=False, timeout=30)
    if found.returncode != 0:
        sys.exit(f"Image missing. Run once:  docker pull {image}")


def _parse_args(argv):
    ap = argparse.ArgumentParser(description="GPU provider agent")
    ap.add_argument("--server", required=True)
    # token from the website (Providers > Register)
    ap.add_argument("--token", default=os.environ.get("GPUSCHED_TOKEN"))
    ap.add_argument("--dev", action="store_true",
                    help="no NVIDIA GPU: advertise a DEV GPU and run jobs on CPU")
    ap.add_argument("--dev-mem-gb", type=float, default=4.0)
    ap.add_argument("--docker", action="store_true",
                    help="run jobs in Docker containers; required to accept users' own code")
    ap.add_argument("--image", default=DEFAULT_IMAGE, help="container image with PyTorch (pull it first)")
    ap.add_argument("--docker-network", choices=["none", "bridge"], default="none",
                    help="'none' (default) = no internet inside jobs; "
                         "'bridge' lets jobs pip install / download data")
    ap.add_argument("--cpus", type=float, default=2.0)
    ap.add_argument("--ram-gb", type=float, default=8.0, help="CPU RAM limit per container")
    ap.add_argument("--unsafe-native-scripts", action="store_true",
                    help="development only: run users' scripts directly on this laptop without Docker")
    ap.add_argument("--workdir", default=os.path.join(os.path.expanduser("~"), ".gpu_agent"))
    return ap.parse_args(argv)


def main(argv=None):
    """Entry point: check the setup, clean up orphans, then poll the server forever."""
    args = _parse_args(argv)
    if not args.token:
        sys.exit("token missing: pass --token or set GPUSCHED_TOKEN "
                 "(create it on the website: Providers > Register)")
    if args.docker:
        _check_docker(args.image)
    os.makedirs(args.workdir, exist_ok=True)
    agent = Agent(Api(args.server, args.token), args.workdir, args.dev, args.dev_mem_gb, args.docker,
                  args.unsafe_native_scripts, args.image, args.docker_network, args.cpus, args.ram_gb)
    killed = agent.kill_orphans()
    if killed:
        print(f"[agent] stopped {killed} job process(es)/container(s) left from the previous run", flush=True)
    if args.docker:
        mode = "Docker sandbox"
    elif args.unsafe_native_scripts:
        mode = "UNSAFE native scripts"
    else:
        mode = "prepared workloads only"
    print(f"[agent] connected to {args.server} ({mode})", flush=True)
    warned, last_full = False, 0.0  # warned: print a repeated error only once
    while True:
        try:
            last_full = run_once(agent, last_full)
            warned = False
        except (urllib.error.URLError, OSError, ValueError) as e:
            # server down or restarting: keep retrying, running jobs are not touched
            if not warned:
                print(f"[agent] server unreachable ({e}); retrying", flush=True)
                warned = True
        except Exception as e:
            # Any other error (bad reply, psutil, ...) must not kill the agent and orphan its jobs.
            if not warned:
                print(f"[agent] cycle failed ({type(e).__name__}: {e}); retrying",
                      file=sys.stderr, flush=True)
                warned = True
        time.sleep(0.3 if agent.term_jobs else 0.5)


if __name__ == "__main__":
    main()
