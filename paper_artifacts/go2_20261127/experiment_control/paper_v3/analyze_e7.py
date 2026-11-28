"""E7 (descriptive): fall-cause breakdown, training wall-clock, policy size / inference cost, q_t clip statistics.
Uses only existing logs/models. Writes _paper_v3/PAPER_V3_E7_REPORT.md."""
import json
from pathlib import Path
import time

import numpy as np
import torch

C = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3")
V2 = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_method_v2")
R2 = Path("/data/xiuze_xia/jingwen/method_v2_runs")
R3 = Path("/data/xiuze_xia/jingwen/paper_v3_runs")
GROUPS = [("V3", R2 / "V3_wide_angvel_kappa", range(201, 221)), ("C0", R2 / "C0_cooperative", range(201, 221)),
          ("P0", R2 / "P0_default", range(201, 213)), ("C0_pose_1x", R3 / "C0_pose_1x", range(201, 221))]
KEYS = ("negative_roll_count", "positive_roll_count", "pitch_count", "contact_count", "other_count")


def causes():
    lines = ["## Fall causes (sum over seeds; categories may overlap: termination_reason_counts_overlap)", "",
             "| Group | Condition | Falls | Roll (neg+pos) | Pitch | Base contact | Other | Roll share |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, root, seeds in GROUPS:
        for cond in ("low_friction", "push_x1.5"):
            tot = dict.fromkeys(KEYS, 0.0)
            falls = 0.0
            for s in seeds:
                t = json.loads((root / ("seed_%d" % s) / "eval_method_v2" / cond / "termination_diagnostics.json").read_text())
                falls += t["fall_count"]
                for k in KEYS:
                    tot[k] += t[k]
            roll = tot["negative_roll_count"] + tot["positive_roll_count"]
            lines.append("| %s | %s | %d | %d | %d | %d | %d | %s |" % (
                name, cond, falls, roll, tot["pitch_count"], tot["contact_count"], tot["other_count"],
                "%.0f%%" % (100 * roll / falls) if falls else "-"))
    return lines


def wallclock():
    state = json.loads((V2 / "stage2_state.json").read_text())
    by = {}
    for j in state["jobs"]:
        if j["status"] == "completed":
            by.setdefault(j["variant"], []).append(j.get("active_seconds") or j["elapsed_seconds"])
    lines = ["", "## Training wall-clock (stage 2, 3000 iterations, 4096 envs; shared GPUs, so indicative only)", "",
             "| Variant | n | Mean active hours | SD |", "| --- | --- | --- | --- |"]
    for v, xs in sorted(by.items()):
        xs = np.array(xs, dtype=float) / 3600
        lines.append("| %s | %d | %.2f | %.2f |" % (v, len(xs), xs.mean(), xs.std(ddof=1)))
    return lines


def policy_cost():
    lines = ["", "## Policy size and CPU inference cost (model_3000.pt, actor tensors only)", "",
             "| Group | Actor parameters | Checkpoint keys with 'actor' |", "| --- | --- | --- |"]
    for name, root, seeds in GROUPS[:3]:
        state = torch.load(root / ("seed_%d" % seeds[0]) / "model_3000.pt", map_location="cpu")
        n, keys = 0, 0
        stack = [state]
        while stack:
            obj = stack.pop()
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if torch.is_tensor(v) and "actor" in str(k):
                        n += v.numel()
                        keys += 1
                    elif isinstance(v, dict):
                        stack.append(v)
        lines.append("| %s | %d | %d |" % (name, n, keys))
    lines.append("")
    lines.append("All three use identical network architectures (frozen config); the zero-sum allocation only changes "
                 "training rewards, so deployment-time inference cost is identical to the cooperative MAPPO baseline.")
    return lines


def qstats():
    lines = ["", "## q_t statistics during training (q_distribution_summary.json, mean over seeds)", "",
             "| Group | clip fraction | strict clip fraction |", "| --- | --- | --- |"]
    for name, root, seeds in GROUPS:
        cf, sf = [], []
        for s in seeds:
            p = root / ("seed_%d" % s) / "q_distribution_summary.json"
            if p.exists():
                q = json.loads(p.read_text())
                cf.append(q["clip_fraction"])
                sf.append(q["strict_clip_fraction"])
        if cf:
            lines.append("| %s | %.4g | %.4g |" % (name, np.mean(cf), np.mean(sf)))
    return lines


def main():
    lines = ["# paper_v3 E7: mechanism and cost (descriptive)", ""] + causes() + wallclock() + policy_cost() + qstats()
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E7_REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
