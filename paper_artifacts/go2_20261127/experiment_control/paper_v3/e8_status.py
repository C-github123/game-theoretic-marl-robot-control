"""E8 queue status. Prints job counts, running jobs, failures and the frozen allocation checks only.
It never reads an evaluation outcome (no interim look at falls or tracking)."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

C = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3")
S = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e8")
VARIANTS = ("E8_same_sign", "E8_reversed", "E8_one_sided", "E8_swing_only")

state = json.loads((C / "queue_state.json").read_text())
jobs = {k: v for k, v in state["jobs"].items() if "_E8_" in k}
count = lambda kind, status: sum(1 for k, v in jobs.items() if k.startswith(kind) and v["status"] == status)
pid = state.get("pid")
alive = bool(pid) and Path("/proc/%d" % pid).exists() and "scheduler.py" in Path(
    "/proc/%d/cmdline" % pid).read_bytes().decode(errors="replace")
line = "E8 train done %d/80 running %d failed %d | eval done %d/240 running %d failed %d | scheduler %s | pause %s" % (
    count("train", "completed"), count("train", "running"), count("train", "failed"),
    count("eval", "completed"), count("eval", "running"), count("eval", "failed"),
    "alive" if alive else "NOT RUNNING(status=%s)" % state.get("status"), state.get("pause_reason") or (C / "PAUSE").exists())
line += " | free GiB /data %.1f /data2 %.1f | updated %s" % (
    shutil.disk_usage("/data").free / 2**30, shutil.disk_usage("/data2").free / 2**30, state.get("updated_at"))
print(line)
if "-v" in sys.argv:
    for k, v in sorted(jobs.items()):
        if v["status"] == "running":
            extra = ""
            if k.startswith("train"):
                run = S / k[len("train_"):].rsplit("_", 1)[0] / ("seed_" + k.rsplit("_", 1)[1])
                p = run / "progress.json"
                extra = " iteration %s" % (json.loads(p.read_text()).get("iteration") if p.exists() else "?")
            print("  running", k, "gpu", v.get("gpu"), "pid", v.get("pid"), "since", v.get("started_at"), extra)
        if v.get("failures"):
            print("  FAILURES", k, v["status"], v["failures"][-1])
    for variant in VARIANTS:
        ok = bad = warm = 0
        coefs = set()
        for run in sorted((S / variant).glob("seed_*")) if (S / variant).is_dir() else []:
            if "." in run.name:
                continue
            a = run / "allocation_startup.json"
            if a.exists():
                r = json.loads(a.read_text())
                coefs.add(tuple(r["configured_coefficients"]))
                ok += r["status"] == "PASS"
                bad += r["status"] != "PASS"
            w = run / "checks" / "allocation_82.json"
            if w.exists():
                r = json.loads(w.read_text())
                warm += r["status"] == "PASS"
                bad += r["status"] != "PASS"
        print("  %s: startup PASS %d, warm-up(82) PASS %d, FAIL %d, coefficients %s" % (variant, ok, warm, bad, sorted(coefs)))
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                                      text=True, timeout=30)
        print("  gpus: " + " | ".join(x.strip() for x in out.strip().splitlines()))
    except Exception as exc:  # status must not fail because of nvidia-smi
        print("  nvidia-smi unavailable:", exc)
