"""paper_v3 E2 analysis (preregistered H4/H5 + exploratory), using the registered confirm_lowfric_v1 statistics.

V3 and C0 values come from the stage 2 evaluation outputs (method_v2_runs); C0_pose_* from paper_v3_runs, produced by
the identical evaluator. Refuses to produce H4/H5 unless all 20 C0_pose_1x seeds x 3 conditions are complete & valid.
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
C = ROOT / "runs/unified_retrain/_paper_v3"
V2RUNS = Path("/data/xiuze_xia/jingwen/method_v2_runs")
V3RUNS = Path("/data/xiuze_xia/jingwen/paper_v3_runs")
REFERENCE = ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py"
CONDITIONS = ("low_friction", "nominal", "push_x1.5")
B, RNG = 1000000, 20261122

spec = importlib.util.spec_from_file_location("registered_stats", REFERENCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def result(root, variant, seed, condition):
    out = root / variant / ("seed_%d" % seed) / "eval_method_v2" / condition
    if not (out / "method_v2_evaluator.json").exists():
        return None
    value = json.loads((out / "scenario_result.json").read_text())
    ev = json.loads((out / "method_v2_evaluator.json").read_text())
    assert ev["condition"] == condition and value["training_seed"] == seed and value["scenario"] == condition
    if condition == "low_friction":
        assert json.loads((out / "validation.json").read_text())["low_friction_checked"]
    if condition == "push_x1.5":
        assert [s["step"] for s in ev["push_samples"]] == [100, 200, 700, 1400]
    falls, episodes = value["fall_event_count"], value["episode_count"]
    endpoint = 100.0 * falls / episodes
    assert math.isclose(endpoint, value["falls_per_100_episodes"], rel_tol=1e-12, abs_tol=1e-12)
    return dict(falls=endpoint, tracking=value["velocity_tracking_error"])


def collect(root, variant, seeds, condition):
    rows = {s: result(root, variant, s, condition) for s in seeds}
    return rows


def test(a, b):
    r = M.permutation_test(a, b, permutations=B, seed=RNG)
    r.update(M.effect_estimates(a, b))
    return r


def fmt(r):
    return "%.3g +/- %.3g | %.3g +/- %.3g | %.3g [%.3g, %.3g] | g=%s | p=%.3g" % (
        r["proposed_mean"], r["proposed_sd"], r["comparator_mean"], r["comparator_sd"], r["difference"],
        r["welch_ci95"][0], r["welch_ci95"][1],
        "%.3g" % r["hedges_g"] if r["hedges_g"] is not None else "NA", r["p"])


def main():
    seeds20, seeds10 = range(201, 221), range(201, 211)
    data = {}
    for cond in CONDITIONS:
        data[("V3", cond)] = collect(V2RUNS, "V3_wide_angvel_kappa", seeds20, cond)
        data[("C0", cond)] = collect(V2RUNS, "C0_cooperative", seeds20, cond)
        data[("P1", cond)] = collect(V3RUNS, "C0_pose_1x", seeds20, cond)
        data[("P3", cond)] = collect(V3RUNS, "C0_pose_3x", seeds10, cond)
    done = {k: sum(v is not None for v in d.values()) for k, d in data.items()}
    lines = ["# paper_v3 E2 report: cooperative posture-shaping control", "",
             "Preregistration SHA-256: `%s`" % (C / "PAPER_V3_PREREGISTRATION.sha256").read_text().split()[0], "",
             "Completed evaluations per group: " + ", ".join("%s/%s=%d" % (k[0], k[1], v) for k, v in sorted(done.items())), ""]
    complete_1x = all(done[("P1", c)] == 20 for c in CONDITIONS)
    if not complete_1x:
        lines.append("C0_pose_1x incomplete: H4/H5 NOT computed (no interim testing).")
        (C / "PAPER_V3_E2_STATUS.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    vals = lambda g, c, seeds: [data[(g, c)][s]["falls"] for s in seeds]
    h4 = test(vals("V3", "low_friction", seeds20), vals("P1", "low_friction", seeds20))
    h5 = test(vals("V3", "push_x1.5", seeds20), vals("P1", "push_x1.5", seeds20))
    h4["supported"] = h4["p"] < .05 and h4["difference"] < 0
    h5["supported"] = h5["p"] < .05 and h5["difference"] < 0
    lines += ["Two-sided Monte Carlo permutation tests (B=1,000,000, rng 20261122 reset per test), Welch 95% CI, Hedges g;",
              "difference = first group minus second. Endpoint falls/100 episodes.", "",
              "| Test | Condition | First mean+/-SD | Second mean+/-SD | Diff [95% CI] | Hedges g | raw p | Supported |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    row = lambda name, cond, r, sup: "| %s | %s | %s | %s |" % (name, cond, fmt(r).replace(" | p=", " | "), sup)
    lines.append(row("H4 (primary) V3 vs C0_pose_1x", "low_friction", h4, h4["supported"]))
    lines.append(row("H5 (secondary) V3 vs C0_pose_1x", "push_x1.5", h5, h5["supported"]))
    lines += ["", "## Exploratory (descriptive + raw p; no claims)", ""]
    for cond in CONDITIONS:
        if cond != "nominal":
            lines.append(row("C0_pose_1x vs C0", cond, test(vals("P1", cond, seeds20), vals("C0", cond, seeds20)), "-"))
    if all(done[("P3", c)] == 10 for c in CONDITIONS):
        for cond in ("low_friction", "push_x1.5"):
            lines.append(row("V3 (201-210) vs C0_pose_3x", cond, test(vals("V3", cond, seeds10), vals("P3", cond, seeds10)), "-"))
            lines.append(row("V3 (all 20) vs C0_pose_3x", cond, test(vals("V3", cond, seeds20), vals("P3", cond, seeds10)), "-"))
    else:
        lines.append("C0_pose_3x incomplete (%s); exploratory 3x comparisons pending." % {c: done[("P3", c)] for c in CONDITIONS})
    lines += ["", "## Descriptive (falls/100ep, tracking m/s)", "", "| Group | Condition | n | Falls mean +/- SD | Tracking mean +/- SD |",
              "| --- | --- | --- | --- | --- |"]
    names = dict(V3="V3", C0="C0_cooperative", P1="C0_pose_1x", P3="C0_pose_3x")
    for g in ("V3", "C0", "P1", "P3"):
        for cond in CONDITIONS:
            rs = [r for r in data[(g, cond)].values() if r is not None]
            if len(rs) >= 2:
                f = [r["falls"] for r in rs]
                t = [r["tracking"] for r in rs]
                lines.append("| %s | %s | %d | %.3g +/- %.3g | %.3g +/- %.3g |" % (
                    names[g], cond, len(rs), np.mean(f), np.std(f, ddof=1), np.mean(t), np.std(t, ddof=1)))
    lines += ["", "## Per-seed C0_pose_1x falls/100ep", "", "| Seed | low_friction | nominal | push_x1.5 |", "| --- | --- | --- | --- |"]
    for s in seeds20:
        lines.append("| %d | %.4g | %.4g | %.4g |" % (s, *(data[("P1", c)][s]["falls"] for c in CONDITIONS)))
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E2_REPORT.md").write_text(text)
    (C / "paper_v3_e2_analysis.json").write_text(json.dumps(dict(H4=h4, H5=h5), indent=1, default=float) + "\n")
    print(text)


if __name__ == "__main__":
    main()
