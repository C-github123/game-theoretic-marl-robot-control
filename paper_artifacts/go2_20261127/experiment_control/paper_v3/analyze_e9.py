"""E9 analysis (preregistered H10 + secondary), registered confirm_lowfric_v1 statistics.
Refuses to test until all 20 runs x 3 conditions are complete (no interim testing)."""
import csv
import importlib.util
import json
import math
from pathlib import Path
import statistics

import numpy as np

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
C = ROOT / "runs/unified_retrain/_paper_v3"
R2 = Path("/data/xiuze_xia/jingwen/method_v2_runs")
R9 = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e9")
spec = importlib.util.spec_from_file_location("registered_stats", ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
CONDS = ("low_friction", "nominal", "push_x1.5")
SEEDS = range(201, 221)
E9 = "E9_single_matched"
MARGIN = 9.38  # half of the H1 difference (18.76 falls per 100 episodes), fixed in the preregistration
PARAMETERS = {"actor": 389682, "critic": 387625, "std": 12}
ENDPOINTS = (("falls_per_100_ep", "falls per 100 episodes (primary)"), ("falls_per_min", "falls per robot-minute"),
             ("fail_30s_pct", "% environments with a fall within 30 s"), ("rmst_seconds", "time to first fall, capped at 30 s (s)"))


def val(root, variant, seed, cond):
    out = root / variant / ("seed_%d" % seed) / "eval_method_v2" / cond
    if not (out / "method_v2_evaluator.json").exists():
        return None
    r = json.loads((out / "scenario_result.json").read_text())
    ev = json.loads((out / "method_v2_evaluator.json").read_text())
    assert ev["condition"] == cond and r["training_seed"] == seed and r["scenario"] == cond
    assert r["num_envs"] == 512 and r["eval_steps"] == 1500
    if cond == "low_friction":
        assert json.loads((out / "validation.json").read_text())["low_friction_checked"]
    if cond == "push_x1.5":
        assert [s["step"] for s in ev["push_samples"]] == [100, 200, 700, 1400]
    f = 100.0 * r["fall_event_count"] / r["episode_count"]
    assert math.isclose(f, r["falls_per_100_episodes"], rel_tol=1e-12, abs_tol=1e-12)
    n, horizon, dt = int(r["num_envs"]), int(r["eval_steps"]), float(r["policy_dt_seconds"])
    first, falls = {}, 0
    with (out / "per_episode_results.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["outcome"] == "fall":
                falls += 1
                env, end = int(row["environment_id"]), int(row["end_step"])
                first[env] = min(first.get(env, end), end)
    assert falls == r["fall_event_count"]
    times = [min(first.get(e, horizon), horizon) * dt for e in range(n)]
    return dict(falls_per_100_ep=f, tracking=r["velocity_tracking_error"],
                falls_per_min=falls / (n * horizon * dt / 60.0), fail_30s_pct=100.0 * len(first) / n,
                rmst_seconds=statistics.fmean(times))


def check_run(seed):
    """Reward and capacity records written by launcher_e9.py: every reward check PASS, parameter count as registered."""
    run = R9 / E9 / ("seed_%d" % seed)
    start = json.loads((run / "e9_reward_startup.json").read_text())
    rows = [json.loads(x) for x in (run / "e9_team_reward.jsonl").read_text().splitlines() if x.strip()]
    params = json.loads((run / "e9_parameters.json").read_text())
    cfg = json.loads((run / "e9_config.json").read_text())
    done = json.loads((run / "RUN_COMPLETE.json").read_text())
    assert start["status"] == "PASS" and all(r["status"] == "PASS" for r in rows) and rows[-1]["steps"] == 72000
    assert params["single_policy"] == PARAMETERS and cfg["hidden_dims"] == [744, 372, 186]
    assert done["method"] == "single_agent_ppo" and done["seed"] == seed and done["iteration"] == 3000
    return max(r["max_abs_error"] for r in rows), statistics.fmean(r["role_part_abs_mean"] for r in rows)


def test(a, b):
    r = M.permutation_test(a, b, permutations=1000000, seed=20261122)
    r.update(M.effect_estimates(a, b))
    return r


def main():
    data = {}
    for cond in CONDS:
        data[("V3", cond)] = [val(R2, "V3_wide_angvel_kappa", s, cond) for s in SEEDS]
        data[("C0", cond)] = [val(R2, "C0_cooperative", s, cond) for s in SEEDS]
        data[("E9", cond)] = [val(R9, E9, s, cond) for s in SEEDS]
    done = {k: sum(v is not None for v in d) for k, d in data.items()}
    lines = ["# paper_v3 E9 report: single policy matched in objective, training budget and parameter count", "",
             "Preregistration SHA-256: `%s`" % (C / "PAPER_V3_E9_PREREGISTRATION.sha256").read_text().split()[0], "",
             "Completed evaluations: " + ", ".join("%s/%s=%d" % (k[0], k[1], v) for k, v in sorted(done.items())), ""]
    if any(done[("E9", c)] != 20 for c in CONDS):
        lines.append("E9 incomplete: H10 NOT computed (no interim testing).")
        (C / "PAPER_V3_E9_STATUS.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    assert all(done[(g, c)] == 20 for g in ("V3", "C0") for c in CONDS)
    checks = [check_run(s) for s in SEEDS]
    lines += ["Reward r = R_D + 0.5 (C_stance + C_swing) verified at every training step in all 20 runs "
              "(largest absolute deviation %.3g; mean absolute role-specific part %.4g per step). "
              "Parameter counts as registered in all 20 runs: actor %d, critic %d." % (
                  max(c[0] for c in checks), statistics.fmean(c[1] for c in checks), PARAMETERS["actor"], PARAMETERS["critic"]), ""]
    get = lambda g, c, k="falls_per_100_ep": [x[k] for x in data[(g, c)]]
    primary = test(get("V3", "low_friction"), get("E9", "low_friction"))
    lo, hi = primary["welch_ci95"]
    primary["supported"] = bool(primary["p"] < .05 and primary["difference"] < 0)
    primary["single_policy_better"] = bool(primary["p"] < .05 and primary["difference"] > 0)
    primary["ci_within_margin"] = bool(lo >= -MARGIN and hi <= MARGIN)
    primary["wording"] = ("selected has fewer falls" if primary["supported"] else "single policy has fewer falls"
                          if primary["single_policy_better"] else "comparable" if primary["ci_within_margin"]
                          else "not distinguished")
    row = lambda name, r, extra: "| %s | %.3f +/- %.3f | %.3f +/- %.3f | %.3f [%.3f, %.3f] | %s | %.3g | %s |" % (
        name, r["proposed_mean"], r["proposed_sd"], r["comparator_mean"], r["comparator_sd"], r["difference"],
        r["welch_ci95"][0], r["welch_ci95"][1],
        "%.2f" % r["hedges_g"] if r["hedges_g"] is not None and math.isfinite(r["hedges_g"]) else "NA", r["p"], extra)
    head = ["| Test | First mean +/- SD | Second mean +/- SD | Diff [95% CI] | Hedges g | raw p | supported / wording |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += ["Two-sided permutation tests (B=1e6, rng 20261122), Welch CI, Hedges g; diff = first minus second.",
              "Comparability margin for the wording rule: +/-%.2f falls/100 episodes." % MARGIN, "",
              "## Primary (low_friction, falls per 100 episodes)", ""] + head
    lines.append(row("H10: V3 vs %s" % E9, primary, "%s / %s" % (primary["supported"], primary["wording"])))
    lines += ["", "Interpretation rule: %s" % (
        "the selected configuration has fewer low-friction falls than the matched single policy."
        if primary["supported"] else
        "the single matched policy has FEWER low-friction falls than the selected configuration; the paper must say so."
        if primary["single_policy_better"] else
        "H10 is NOT supported; no advantage over single-policy control may be claimed (%s)." % primary["wording"])]
    lines += ["", "## Secondary (raw p, descriptive)", ""] + head
    secondary = {}
    for key, label in ENDPOINTS[1:]:
        secondary["V3_vs_E9_low_friction_" + key] = r = test(get("V3", "low_friction", key), get("E9", "low_friction", key))
        lines.append(row("V3 vs E9, low_friction, %s" % label, r, "-"))
    for g in ("V3", "C0"):
        for c in (("push_x1.5",) if g == "V3" else ("low_friction", "push_x1.5")):
            secondary["%s_vs_E9_%s" % (g, c)] = r = test(get(g, c), get("E9", c))
            lines.append(row("%s vs E9, %s, falls per 100 episodes" % (g, c), r, "-"))
    lines += ["", "## Descriptive", "",
              "| Group | Condition | n | Falls/100 ep | Falls/robot-min | % env with a fall | First fall (s) | Tracking (m/s) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    ms = lambda x, d: "%.*f +/- %.*f" % (d, np.mean(x), d, np.std(x, ddof=1))
    for g in ("V3", "C0", "E9"):
        for c in CONDS:
            lines.append("| %s | %s | 20 | %s | %s | %s | %s | %s |" % (
                g, c, ms(get(g, c), 2), ms(get(g, c, "falls_per_min"), 3), ms(get(g, c, "fail_30s_pct"), 2),
                ms(get(g, c, "rmst_seconds"), 2), ms(get(g, c, "tracking"), 4)))
    lines += ["", "## Per-seed falls/100 episodes (low_friction / push_x1.5 / nominal)", "", "| Seed | V3 | C0 | E9 |",
              "| --- | --- | --- | --- |"]
    for i, s in enumerate(SEEDS):
        lines.append("| %d | " % s + " | ".join("%.2f / %.2f / %.2f" % tuple(
            data[(g, c)][i]["falls_per_100_ep"] for c in ("low_friction", "push_x1.5", "nominal")) for g in ("V3", "C0", "E9")) + " |")
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E9_REPORT.md").write_text(text)
    (C / "paper_v3_e9_analysis.json").write_text(json.dumps(dict(primary=primary, secondary=secondary, margin=MARGIN,
                                                                 per_seed={"%s/%s" % k: v for k, v in data.items()}),
                                                            indent=1, default=float) + "\n")
    print(text)


if __name__ == "__main__":
    main()
