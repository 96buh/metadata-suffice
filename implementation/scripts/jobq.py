"""Tiny resumable job queue (one jsonl file per queue, any number of workers per GPU).

    python scripts/jobq.py worker --queue E0 [--queue E1 ...]   # run in tmux; one process per slot
    python scripts/jobq.py status --queue E0
    python scripts/jobq.py unlock --queue E0                     # drop locks of dead jobs (FAILED/killed)

Job line: {"id": ..., "script": "train.py", "args": [...], "after": [ids], "needs": [paths under MSUFF_ROOT]}
A job runs as `python scripts/<script> --out runs/<id> <args>`; it is done when runs/<id>/DONE exists.
Claiming is an atomic mkdir of queue/locks/<id>. Jobs are taken in file order once their deps are DONE.
The queue file is re-read every poll, so jobs can be appended while workers run.

MSUFF_POLITE=1 (shared lab GPUs, the user's rule): other students come first.
  - A job starts only after the GPU has had no process of ANOTHER unix user for MSUFF_FREE_WINDOW s (default 600),
    and while no process matching MSUFF_DEFER_TO (default: a python process running .../queues/polite.py, the
    mir-project queue runner of the same user) exists: mir-project's queue goes first unless the two sessions agree otherwise.
  - While a job runs, a GPU process of another unix user appearing -> the job's process group is killed, its lock
    released and the job put back in the queue (it reruns from scratch later); logged as YIELD.
  - Back-to-back jobs start without the free window, but continuous occupancy is capped: a job is not started if
    it would end past MSUFF_MAX_HOLD s (default 3 h) of holding the GPU (its length estimated as the longest job so
    far, at least MSUFF_JOB_EST s, default 45 min); the worker then leaves the GPU free for MSUFF_BREAK s (10 min) so
    a waiting classmate can take it, and starts again only after the usual free window.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

LOCKS = os.path.join(common.QUEUE, "locks")
MIN_FREE_GB = float(os.environ.get("MSUFF_MIN_FREE_GB", "11"))   # don't start a job unless this much GPU memory is free
# card-share cap: don't start a job if (memory already used on the card + our own cap) would pass this share of the card
MAX_CARD_SHARE = float(os.environ.get("MSUFF_MAX_CARD_SHARE", "0"))
MAX_OOM_RETRIES = 5
POLITE = os.environ.get("MSUFF_POLITE", "0") == "1"
FREE_WINDOW = float(os.environ.get("MSUFF_FREE_WINDOW", "600"))
# regex on the full command line; anchored so a bash loop that merely mentions polite.py does not count
MAX_HOLD = float(os.environ.get("MSUFF_MAX_HOLD", str(3 * 3600)))
BREAK = float(os.environ.get("MSUFF_BREAK", "600"))
JOB_EST = float(os.environ.get("MSUFF_JOB_EST", str(45 * 60)))
DEFER_TO = os.environ.get("MSUFF_DEFER_TO", r"^[^ ]*python[0-9.]* [^ ]*queues/polite\.py")


def gpu_pids():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        return [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:
        return []


def foreign_user_pids():
    """GPU processes owned by another unix user (another student)."""
    me, out = os.getuid(), []
    for p in gpu_pids():
        try:
            if os.stat(f"/proc/{p}").st_uid != me:
                out.append(p)
        except FileNotFoundError:
            pass
        except PermissionError:
            out.append(p)
    return out


def deferred_procs():
    """Processes of the project we defer to (mir-project's polite.py queue runner), waiting or running."""
    if not DEFER_TO:
        return []
    r = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", DEFER_TO], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.isdigit() and int(x) != os.getpid()]


def wait_polite(slot, since=None):
    """Block until no other user has used the GPU for FREE_WINDOW s and the deferred project is idle.
    since: start of an idle period already under way (our own break)."""
    said = ""
    while True:
        why = ("other user " + str(foreign_user_pids())) if foreign_user_pids() else \
              ("mir-project queue " + str(deferred_procs())) if deferred_procs() else ""
        if why:
            since = None
            if why.split(" [")[0] != said:
                print(f"[worker {slot}] {time.strftime('%H:%M:%S')} polite: waiting ({why})", flush=True)
                said = why.split(" [")[0]
        elif since is None:
            since = time.time()
        elif time.time() - since >= FREE_WINDOW:
            return
        time.sleep(20)


def run_polite(cmd, lf, slot):
    """Run cmd in its own session; kill it when another user's GPU process appears. Returns (rc, yielded)."""
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=common.CODE, start_new_session=True)
    while proc.poll() is None:
        time.sleep(10)
        other = foreign_user_pids()
        if other and proc.poll() is None:
            print(f"[worker {slot}] {time.strftime('%H:%M:%S')} YIELD to other user's GPU process {other}", flush=True)
            os.killpg(proc.pid, signal.SIGTERM)
            for _ in range(15):
                if proc.poll() is not None:
                    break
                time.sleep(1)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return proc.returncode, True
    return proc.returncode, False


def gpu_free_gb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                                       "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]], text=True)
        return float(out.strip().splitlines()[0]) / 1024
    except Exception:
        return 1e9


def card_would_exceed():
    """True if starting a job (capped at MSUFF_MEM_FRACTION, + ~0.6 GB CUDA context) would push the card past
    MSUFF_MAX_CARD_SHARE of its memory, given what is already in use."""
    if MAX_CARD_SHARE <= 0:
        return False
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                                       "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]], text=True)
        used, total = (float(x) for x in out.strip().splitlines()[0].split(","))
    except Exception:
        return False
    ours = float(os.environ.get("MSUFF_MEM_FRACTION", "0.5")) * total + 600
    return used + ours > MAX_CARD_SHARE * total


def jobs_of(qs):
    out = []
    for q in qs:
        out += common.read_jsonl(os.path.join(common.QUEUE, q + ".jsonl"))
    return out


def state(j):
    rd = os.path.join(common.RUNS, j["id"])
    if os.path.exists(os.path.join(rd, "DONE")):
        return "done"
    if os.path.exists(os.path.join(rd, "FAILED")):
        return "failed"
    if os.path.exists(os.path.join(LOCKS, j["id"])):
        return "running"
    return "pending"


def ready(j, st):
    # deps outside this queue (e.g. jobs moved between hosts) count as done when runs/<id>/DONE exists
    return all((st[a] if a in st else state({"id": a})) == "done" for a in j.get("after", [])) and \
        all(os.path.exists(os.path.join(common.ROOT, p)) for p in j.get("needs", []))


def worker(qs, slot, drain=False):
    os.makedirs(LOCKS, exist_ok=True)
    os.makedirs(common.LOGS, exist_ok=True)
    host = socket.gethostname()
    print(f"[worker {host}/{slot}] queues={qs}", flush=True)
    hold_start, est = None, JOB_EST              # polite mode: start of the current continuous occupancy
    while True:
        if POLITE:
            busy = foreign_user_pids() or deferred_procs()
            if hold_start is not None and not busy and time.time() - hold_start + est > MAX_HOLD:
                t_b = time.time()
                print(f"[worker {slot}] {time.strftime('%H:%M:%S')} held the GPU {(t_b - hold_start) / 3600:.1f} h: "
                      f"BREAK {BREAK / 60:.0f} min", flush=True)
                time.sleep(BREAK)
                hold_start = None
                wait_polite(slot, since=t_b)
            elif hold_start is None or busy:
                hold_start = None
                wait_polite(slot)
            if hold_start is None:
                hold_start = time.time()
        if card_would_exceed():                  # the card is shared: total use must stay under the agreed share
            print(f"[worker {slot}] {time.strftime('%H:%M:%S')} card share would pass {MAX_CARD_SHARE:.0%}: holding",
                  flush=True)
            time.sleep(60)
            continue
        if gpu_free_gb() < MIN_FREE_GB:          # GPU shared with other users / the other slot: wait
            time.sleep(30 + 7 * int(slot) if str(slot).isdigit() else 30)
            continue
        jobs = jobs_of(qs)
        st = {j["id"]: state(j) for j in jobs}
        picked = None
        for j in jobs:
            if st[j["id"]] == "pending" and ready(j, st):
                try:
                    os.mkdir(os.path.join(LOCKS, j["id"]))
                except FileExistsError:
                    continue
                picked = j
                break
        if picked is None:
            # single-worker drain: also exit when the pending jobs can never start (a dependency FAILED)
            if drain and not any(st[j["id"]] == "pending" and ready(j, st) for j in jobs) and \
                    not any(v == "running" for v in st.values()):
                print("[worker] --drain: nothing left to start, exiting", flush=True)
                return
            if os.path.exists(os.path.join(common.QUEUE, "STOP")):
                print("[worker] STOP file found, exiting", flush=True)
                return
            time.sleep(60)
            continue
        j = picked
        rd = os.path.join(common.RUNS, j["id"])
        os.makedirs(rd, exist_ok=True)
        with open(os.path.join(LOCKS, j["id"], "owner"), "w") as f:
            f.write(f"{host} slot{slot} pid{os.getpid()} {time.ctime()}\n")
        cmd = [sys.executable, os.path.join(common.CODE, "scripts", j.get("script", "train.py")), "--out", rd] + \
            [str(a) for a in j.get("args", [])]
        logp = os.path.join(common.LOGS, j["id"] + ".log")
        print(f"[worker {slot}] {time.strftime('%H:%M:%S')} start {j['id']}", flush=True)
        t0 = time.time()
        yielded = False
        with open(logp, "w") as lf:
            lf.write(" ".join(cmd) + "\n")
            lf.flush()
            if POLITE:
                rc, yielded = run_polite(cmd, lf, slot)
            else:
                rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=common.CODE)
        if yielded:                                  # preempted by another student: back to the queue, rerun later
            os.rename(logp, f"{logp}.yield{int(time.time())}")
            subprocess.call(["rm", "-rf", os.path.join(LOCKS, j["id"])])
            hold_start = None
            continue
        est = max(est, time.time() - t0)
        if rc != 0 or not os.path.exists(os.path.join(rd, "DONE")):
            oom = "OutOfMemoryError" in open(logp, errors="ignore").read()
            ocount = os.path.join(rd, "oom_retries")
            n = int(open(ocount).read()) if os.path.exists(ocount) else 0
            if oom and n < MAX_OOM_RETRIES:          # transient (shared GPU): put it back in the queue
                with open(ocount, "w") as f:
                    f.write(str(n + 1))
                os.rename(logp, f"{logp}.oom{n + 1}")
                subprocess.call(["rm", "-rf", os.path.join(LOCKS, j["id"])])
                print(f"[worker {slot}] OOM -> requeued {j['id']} (retry {n + 1})", flush=True)
                time.sleep(120)
                continue
            with open(os.path.join(rd, "FAILED"), "w") as f:
                f.write(f"rc={rc}\n")
        print(f"[worker {slot}] {time.strftime('%H:%M:%S')} end {j['id']} rc={rc} ({time.time() - t0:.0f}s)", flush=True)


def status(qs):
    jobs = jobs_of(qs)
    st = {j["id"]: state(j) for j in jobs}
    from collections import Counter
    print(Counter(st.values()))
    for j in jobs:
        s = st[j["id"]]
        if s in ("running", "failed"):
            print(f"  {s:8s} {j['id']}")


def unlock(qs):
    for j in jobs_of(qs):
        s = state(j)
        lk = os.path.join(LOCKS, j["id"])
        rd = os.path.join(common.RUNS, j["id"])
        if s == "failed" or (s == "running" and os.path.exists(os.path.join(lk, "owner"))
                             and not _alive(open(os.path.join(lk, "owner")).read())):
            subprocess.call(["rm", "-rf", lk, os.path.join(rd, "FAILED")])
            print("unlocked", j["id"])


def _alive(owner):
    try:
        host, _, pid = owner.split()[:3]
        if host != socket.gethostname():
            return True
        os.kill(int(pid[3:]), 0)
        return True
    except (OSError, ValueError):
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["worker", "status", "unlock"])
    ap.add_argument("--queue", nargs="+", required=True)
    ap.add_argument("--slot", default="0")
    ap.add_argument("--drain", action="store_true", help="exit once no pending job is left (batch schedulers)")
    A = ap.parse_args()
    {"worker": lambda: worker(A.queue, A.slot, A.drain), "status": lambda: status(A.queue), "unlock": lambda: unlock(A.queue)}[A.cmd]()
