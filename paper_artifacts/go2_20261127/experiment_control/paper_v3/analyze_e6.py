"""E6 robustness conditions (exploratory, preregistered): V3 vs C0 permutation tests Holm over the 4 conditions
(falls/100ep); V3 vs P0 raw p; tracking descriptive. Nominal / low_friction from stage 2 shown for reference."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
C = ROOT / "runs/unified_retrain/_paper_v3"
V2RUNS = Path("/data/xiuze_xia/jingwen/method_v2_runs")
E6 = Path("/data/xiuze_xia/jingwen/paper_v3_runs/E6_robustness")
spec = importlib.util.spec_from_file_location("registered_stats", ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
CONDS = ("payload_1kg", "payload_2kg", "motor_0.8", "slippery")
GROUPS = {"V3_wide_angvel_kappa": range(201, 221), "C0_cooperative": range(201, 221), "P0_default": range(201, 213)}


def load(variant, seed, cond):
    if cond in ("nominal", "low_friction"):
        out = V2RUNS / variant / ("seed_%d" % seed) / "eval_method_v2" / cond
    else:
        out = E6 / variant / ("seed_%d" % seed) / cond
        assert (out / "paper_v3_e6.json").exists()
    r = json.loads((out / "scenario_result.json").read_text())
    assert r["training_seed"] == seed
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
    allc = ("nominal", "low_friction") + CONDS
    data = {(g, c): [load(g, s, c) for s in seeds] for g, seeds in GROUPS.items() for c in allc}
    lines = ["# paper_v3 E6 robustness conditions (exploratory)", "",
             "Falls/100ep mean +/- SD; tracking (m/s) mean. nominal/low_friction = stage 2 (reference).", "",
             "| Condition | V3 falls | C0 falls | P0 falls | V3 track | C0 track | P0 track |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in allc:
        cells = []
        for g in GROUPS:
            f = [x[0] for x in data[(g, c)]]
            cells.append("%.2f +/- %.2f" % (np.mean(f), np.std(f, ddof=1)))
        cells += ["%.4f" % np.mean([x[1] for x in data[(g, c)]]) for g in GROUPS]
        lines.append("| %s | %s |" % (c, " | ".join(cells)))
    tests = []
    for comp in ("C0_cooperative", "P0_default"):
        for c in CONDS:
            a = [x[0] for x in data[("V3_wide_angvel_kappa", c)]]
            b = [x[0] for x in data[(comp, c)]]
            r = M.permutation_test(a, b, permutations=1000000, seed=20261122)
            r.update(M.effect_estimates(a, b), comparator=comp, condition=c)
            tests.append(r)
    c0 = [t for t in tests if t["comparator"] == "C0_cooperative"]
    for t, a in zip(c0, holm([t["p"] for t in c0])):
        t["holm4_p"] = a
    lines += ["", "V3 minus comparator, falls/100ep (B=1e6, rng 20261122). Holm over 4 conditions for V3 vs C0; P0 raw only.", "",
              "| Condition | Comparator | diff [95% CI] | g | raw p | Holm p |", "| --- | --- | --- | --- | --- | --- |"]
    for t in tests:
        g = t["hedges_g"]
        lines.append("| %s | %s | %.2f [%.2f, %.2f] | %s | %.3g | %s |" % (
            t["condition"], t["comparator"], t["difference"], t["welch_ci95"][0], t["welch_ci95"][1],
            "%.2f" % g if g is not None and math.isfinite(g) else "NA", t["p"],
            "%.3g" % t["holm4_p"] if "holm4_p" in t else "-"))
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E6_REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
