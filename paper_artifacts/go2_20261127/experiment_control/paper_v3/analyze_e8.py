"""E8 analysis (preregistered H6-H9 + secondary), registered confirm_lowfric_v1 statistics.
Refuses to test until all 80 runs x 3 conditions are complete (no interim testing)."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
C = ROOT / "runs/unified_retrain/_paper_v3"
R2 = Path("/data/xiuze_xia/jingwen/method_v2_runs")
R8 = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e8")
spec = importlib.util.spec_from_file_location("registered_stats", ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
CONDS = ("low_friction", "nominal", "push_x1.5")
SEEDS = range(201, 221)
VARIANTS = (("E8_same_sign", "H6"), ("E8_reversed", "H7"), ("E8_one_sided", "H8"), ("E8_swing_only", "H9"))
MARGIN = 9.38  # half of the H1 difference (18.76 falls per 100 episodes), fixed in the preregistration


def val(root, variant, seed, cond):
    out = root / variant / ("seed_%d" % seed) / "eval_method_v2" / cond
    if not (out / "method_v2_evaluator.json").exists():
        return None
    r = json.loads((out / "scenario_result.json").read_text())
    ev = json.loads((out / "method_v2_evaluator.json").read_text())
    assert ev["condition"] == cond and r["training_seed"] == seed and r["scenario"] == cond
    if cond == "low_friction":
        assert json.loads((out / "validation.json").read_text())["low_friction_checked"]
    if cond == "push_x1.5":
        assert [s["step"] for s in ev["push_samples"]] == [100, 200, 700, 1400]
    f = 100.0 * r["fall_event_count"] / r["episode_count"]
    assert math.isclose(f, r["falls_per_100_episodes"], rel_tol=1e-12, abs_tol=1e-12)
    return f, r["velocity_tracking_error"]


def check_allocation(variant, seed):
    """The frozen guard's record for the run: realized coefficients and PASS status at every checked iteration."""
    run = R8 / variant / ("seed_%d" % seed)
    start = json.loads((run / "allocation_startup.json").read_text())
    latest = json.loads((run / "checks" / "allocation_latest.json").read_text())
    cfg = json.loads((run / "paper_v3_config.json").read_text())
    assert start["status"] == "PASS" and latest["status"] == "PASS" and latest["iteration"] == 3000
    assert start["configured_coefficients"] == list(cfg["expected_coefficients"]), (variant, seed)
    return tuple(start["configured_coefficients"])


def holm(ps):
    order, adj, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def test(a, b):
    r = M.permutation_test(a, b, permutations=1000000, seed=20261122)
    r.update(M.effect_estimates(a, b))
    return r


def main():
    data = {}
    for cond in CONDS:
        data[("V3", cond)] = [val(R2, "V3_wide_angvel_kappa", s, cond) for s in SEEDS]
        data[("C0", cond)] = [val(R2, "C0_cooperative", s, cond) for s in SEEDS]
        for variant, _ in VARIANTS:
            data[(variant, cond)] = [val(R8, variant, s, cond) for s in SEEDS]
    done = {k: sum(v is not None for v in d) for k, d in data.items()}
    lines = ["# paper_v3 E8 report: allocation sign structure at the selected configuration", "",
             "Preregistration SHA-256: `%s`" % (C / "PAPER_V3_E8_PREREGISTRATION.sha256").read_text().split()[0], "",
             "Completed evaluations: " + ", ".join("%s/%s=%d" % (k[0], k[1], v) for k, v in sorted(done.items())), ""]
    if any(done[(v, c)] != 20 for v, _ in VARIANTS for c in CONDS):
        lines.append("E8 incomplete: H6-H9 NOT computed (no interim testing).")
        (C / "PAPER_V3_E8_STATUS.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    assert all(done[(g, c)] == 20 for g in ("V3", "C0") for c in CONDS)
    realized = {v: sorted({check_allocation(v, s) for s in SEEDS}) for v, _ in VARIANTS}
    lines += ["Realized (stance, swing) coefficients verified by the frozen allocation guard in all 20 runs: "
              + "; ".join("%s %s" % (v, realized[v]) for v, _ in VARIANTS), ""]
    assert all(len(p) == 1 for p in realized.values())
    falls = lambda g, c: [x[0] for x in data[(g, c)]]
    track = lambda g, c: [x[1] for x in data[(g, c)]]
    primary = [dict(test(falls("V3", "low_friction"), falls(v, "low_friction")), variant=v, hyp=h) for v, h in VARIANTS]
    for r, a in zip(primary, holm([r["p"] for r in primary])):
        lo, hi = r["welch_ci95"]
        r["holm4"] = a
        r["supported"] = bool(a < .05 and r["difference"] < 0)
        r["variant_better"] = bool(a < .05 and r["difference"] > 0)
        r["ci_within_margin"] = bool(lo >= -MARGIN and hi <= MARGIN)
        r["wording"] = ("selected has fewer falls" if r["supported"] else "variant has fewer falls" if r["variant_better"]
                        else "comparable" if r["ci_within_margin"] else "not distinguished")
    row = lambda name, r, extra: "| %s | %.2f +/- %.2f | %.2f +/- %.2f | %.2f [%.2f, %.2f] | %s | %.3g | %s |" % (
        name, r["proposed_mean"], r["proposed_sd"], r["comparator_mean"], r["comparator_sd"], r["difference"],
        r["welch_ci95"][0], r["welch_ci95"][1],
        "%.2f" % r["hedges_g"] if r["hedges_g"] is not None and math.isfinite(r["hedges_g"]) else "NA", r["p"], extra)
    head = ["| Test | First mean +/- SD | Second mean +/- SD | Diff [95% CI] | Hedges g | raw p | Holm-4 p / supported / wording |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += ["Two-sided permutation tests (B=1e6, rng 20261122), Welch CI, Hedges g; diff = first minus second; falls/100 episodes.",
              "Comparability margin for the wording rule: +/-%.2f falls/100 episodes." % MARGIN, "",
              "## Primary (low_friction; Holm over H6-H9)", ""] + head
    for r in primary:
        lines.append(row("%s: V3 vs %s" % (r["hyp"], r["variant"]), r,
                         "%.3g / %s / %s" % (r["holm4"], r["supported"], r["wording"])))
    all_supported = all(r["supported"] for r in primary)
    lines += ["", "All four supported: %s. Interpretation rule: %s" % (
        all_supported,
        "among the five tested coefficient pairs only the antisymmetric pair gives the low-friction reduction."
        if all_supported else
        "the reduction is NOT specific to the antisymmetric form; not supported for: "
        + ", ".join(r["variant"] for r in primary if not r["supported"]) + ".")]
    lines += ["", "## Secondary (raw p, descriptive)", ""] + head
    for v, _ in VARIANTS:
        lines.append(row("V3 vs %s, push_x1.5" % v, test(falls("V3", "push_x1.5"), falls(v, "push_x1.5")), "-"))
    for v, _ in VARIANTS:
        for c in ("low_friction", "push_x1.5"):
            lines.append(row("%s vs C0, %s" % (v, c), test(falls(v, c), falls("C0", c)), "-"))
    lines.append(row("E8_one_sided vs E8_swing_only, low_friction",
                     test(falls("E8_one_sided", "low_friction"), falls("E8_swing_only", "low_friction")), "-"))
    lines += ["", "## Descriptive", "", "| Group | Condition | n | Falls mean +/- SD | Tracking mean +/- SD (m/s) |",
              "| --- | --- | --- | --- | --- |"]
    for g in ("V3", "C0") + tuple(v for v, _ in VARIANTS):
        for c in CONDS:
            f, t = falls(g, c), track(g, c)
            lines.append("| %s | %s | %d | %.2f +/- %.2f | %.4f +/- %.4f |" % (
                g, c, len(f), np.mean(f), np.std(f, ddof=1), np.mean(t), np.std(t, ddof=1)))
    lines += ["", "## Per-seed falls/100 episodes (low_friction / push_x1.5)", "",
              "| Seed | " + " | ".join(v for v, _ in VARIANTS) + " |", "| --- |" + " --- |" * len(VARIANTS)]
    for i, s in enumerate(SEEDS):
        lines.append("| %d | " % s + " | ".join("%.2f / %.2f" % (data[(v, "low_friction")][i][0], data[(v, "push_x1.5")][i][0])
                                               for v, _ in VARIANTS) + " |")
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E8_REPORT.md").write_text(text)
    (C / "paper_v3_e8_analysis.json").write_text(json.dumps(dict(primary=primary, all_supported=all_supported,
                                                                 margin=MARGIN), indent=1, default=float) + "\n")
    print(text)


if __name__ == "__main__":
    main()
