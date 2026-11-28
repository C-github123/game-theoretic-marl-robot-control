"""E4 ablation + sensitivity (exploratory, preregistered). Each variant vs V3 on the SAME seeds (V3 = stage-2 runs).
Ablations (seeds 201-210): Holm over the 3 low_friction tests; push/nominal raw p. Sensitivity (201-205): raw p."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
C = ROOT / "runs/unified_retrain/_paper_v3"
R2 = Path("/data/xiuze_xia/jingwen/method_v2_runs")
R3 = Path("/data/xiuze_xia/jingwen/paper_v3_runs")
spec = importlib.util.spec_from_file_location("registered_stats", ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
ABL = ("A_sigma", "A_angvel", "A_kappa")
SEN = ("S_sig03", "S_sig05", "S_k03", "S_k07")
DESC = dict(A_sigma="V3 with sigma_rp 0.2", A_angvel="V3 with w_pose_angvel 0", A_kappa="V3 with kappa 0.2",
            S_sig03="sigma_rp 0.3", S_sig05="sigma_rp 0.5", S_k03="kappa 0.3", S_k07="kappa 0.7")
CONDS = ("low_friction", "nominal", "push_x1.5")


def val(root, variant, seed, cond):
    p = root / variant / ("seed_%d" % seed) / "eval_method_v2" / cond / "scenario_result.json"
    r = json.loads(p.read_text())
    assert r["training_seed"] == seed and r["scenario"] == cond
    f = 100.0 * r["fall_event_count"] / r["episode_count"]
    assert math.isclose(f, r["falls_per_100_episodes"], rel_tol=1e-12, abs_tol=1e-12)
    return f, r["velocity_tracking_error"]


def holm(ps):
    order, adj, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    lines = ["# paper_v3 E4 ablation and sensitivity (exploratory)", "",
             "Each variant vs V3 on identical seeds (V3 from stage 2). Falls/100ep mean +/- SD; tracking m/s.", "",
             "| Variant | Change | Seeds | Condition | Variant falls | V3 falls | diff [95% CI] | raw p | Holm-3 p | Variant track | V3 track |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = []
    for group, seeds in ((ABL, range(201, 211)), (SEN, range(201, 206))):
        for v in group:
            for c in CONDS:
                a = [val(R3, v, s, c) for s in seeds]
                b = [val(R2, "V3_wide_angvel_kappa", s, c) for s in seeds]
                fa, fb = [x[0] for x in a], [x[0] for x in b]
                r = M.permutation_test(fa, fb, permutations=1000000, seed=20261122)
                r.update(M.effect_estimates(fa, fb), variant=v, condition=c, seeds=list(seeds),
                         ta=float(np.mean([x[1] for x in a])), tb=float(np.mean([x[1] for x in b])), fa=fa, fb=fb)
                rows.append(r)
    lf = [r for r in rows if r["variant"] in ABL and r["condition"] == "low_friction"]
    for r, a in zip(lf, holm([r["p"] for r in lf])):
        r["holm3"] = a
    for r in rows:
        lines.append("| %s | %s | %d-%d | %s | %.2f +/- %.2f | %.2f +/- %.2f | %.2f [%.2f, %.2f] | %.3g | %s | %.4f | %.4f |" % (
            r["variant"], DESC[r["variant"]], r["seeds"][0], r["seeds"][-1], r["condition"],
            np.mean(r["fa"]), np.std(r["fa"], ddof=1), np.mean(r["fb"]), np.std(r["fb"], ddof=1),
            r["difference"], r["welch_ci95"][0], r["welch_ci95"][1], r["p"],
            "%.3g" % r["holm3"] if "holm3" in r else "-", r["ta"], r["tb"]))
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E4_REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
