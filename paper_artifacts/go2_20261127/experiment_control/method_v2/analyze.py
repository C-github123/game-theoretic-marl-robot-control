"""Stage-gated selection and the unchanged confirmatory statistical estimators."""
import argparse
import csv
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from evaluate import CONTROL, ROOT, CONDITIONS, sha

VARIANTS = ("P0_default", "V1_wide", "V2_wide_angvel", "V3_wide_angvel_kappa", "V4_wide_angvel_scale", "C0_cooperative")
REFERENCE = ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py"
REFERENCE_HASH = "d7d53517d5a2ed10f5bd4c92f7581b9c9a5116f510440fa1603adaf6c0d61159"
RNG_SEED = 20261122
PERMUTATIONS = 1000000


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def statistical_methods():
    assert sha(REFERENCE) == REFERENCE_HASH
    spec = importlib.util.spec_from_file_location("method_v2_registered_statistics", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gate(stage):
    from eval_queue import check_registration, prepare
    check_registration(stage)
    plan_path = CONTROL / ("run_plan.json" if stage == 1 else "stage2_run_plan.json")
    plan = prepare(stage, plan_path)
    path = CONTROL / ("stage%d_eval_state.json" % stage)
    state = read(path)
    validation = read(CONTROL / ("stage%d_EVALUATION_VALIDATION.json" % stage))
    assert state["status"] == "completed" and all(job["status"] == "completed" for job in state["jobs"])
    assert validation["status"] == "PASS" and validation["eval_state_sha256"] == sha(path)
    key = lambda job: (job["variant"], job["seed"], job["condition"])
    expected = {key(job) for job in plan["jobs"]}
    assert {key(job) for job in state["jobs"]} == {key(job) for job in validation["jobs"]} == expected
    assert len(state["jobs"]) == len(validation["jobs"]) == len(expected)
    checks = {key(job): job for job in validation["jobs"]}
    for job in state["jobs"]:
        check = checks[key(job)]
        assert check["status"] == "PASS" and check["output"] == job["output"]
        assert sha(Path(job["output"]) / "scenario_result.json") == check["result_sha256"]
    return state["jobs"], checks


def load_rows(stage):
    jobs, checks = gate(stage)
    rows = []
    for job in jobs:
        path = Path(job["output"]) / "scenario_result.json"
        value = read(path)
        assert value["group"] == job["method"] and value["training_seed"] == job["seed"] and value["scenario"] == job["condition"]
        falls, episodes = value["fall_event_count"], value["episode_count"]
        assert isinstance(falls, int) and not isinstance(falls, bool) and falls >= 0
        assert isinstance(episodes, int) and not isinstance(episodes, bool) and episodes > 0
        endpoint = 100.0 * falls / episodes
        assert math.isclose(endpoint, value["falls_per_100_episodes"], rel_tol=1e-12, abs_tol=1e-12)
        tracking = value.get("velocity_tracking_error")
        assert tracking is not None and math.isfinite(tracking), "未找到: velocity_tracking_error"
        rows.append(dict(variant=job["variant"], seed=job["seed"], condition=job["condition"],
                         falls_per_100_episodes=endpoint, fall_event_count=falls, episode_count=episodes,
                         velocity_tracking_error=tracking, result_path=str(path), result_sha256=sha(path),
                         run_dir=job["run_dir"]))
    return rows


def stats(values):
    assert len(values) >= 2 and all(math.isfinite(value) for value in values)
    return dict(n=len(values), mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))


def stage1_selection(rows):
    index = {(row["variant"], row["seed"], row["condition"]): row for row in rows}
    summaries = {}
    for variant in VARIANTS:
        low = [index[variant, seed, "low_friction"]["falls_per_100_episodes"] for seed in range(101, 105)]
        push = [index[variant, seed, "push_x1.5"]["falls_per_100_episodes"] for seed in range(101, 105)]
        tracking = [index[variant, seed, "nominal"]["velocity_tracking_error"] for seed in range(101, 105)]
        summaries[variant] = dict(low_friction=stats(low), push_x1_5=stats(push), score=stats([a + b for a, b in zip(low, push)]),
                                  nominal_tracking=stats(tracking))
    baseline = summaries["C0_cooperative"]
    admissible = []
    for variant in VARIANTS[:-1]:
        summary = summaries[variant]
        summary["tracking_eligible"] = summary["nominal_tracking"]["mean"] <= 1.15 * baseline["nominal_tracking"]["mean"]
        summary["strict_score_improvement"] = summary["score"]["mean"] < baseline["score"]["mean"]
        if summary["tracking_eligible"] and summary["strict_score_improvement"]:
            admissible.append(variant)
    selected = min(admissible, key=lambda variant: summaries[variant]["score"]["mean"]) if admissible else None
    return dict(status="SELECTED" if selected else "NO_ELIGIBLE_IMPROVEMENT", selected_variant=selected,
                summaries=summaries, eligible_improvements=admissible,
                tie_break="First in P0,V1,V2,V3,V4 order", inferential_claims=False)


def value_text(value):
    return "未找到" if value is None else "%.6g" % value


def summary_text(summary):
    return "%.6g +/- %.6g" % (summary["mean"], summary["sd"])


def raw_table(rows):
    lines = ["| Variant | Seed | Low friction falls / episodes | Low friction falls/100ep | Push x1.5 falls / episodes | Push x1.5 falls/100ep | Sum score | Nominal falls / episodes | Nominal falls/100ep | Nominal tracking (m/s) |",
             "| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: |"]
    index = {(row["variant"], row["seed"], row["condition"]): row for row in rows}
    for variant, seed in sorted({(row["variant"], row["seed"]) for row in rows}):
        low = index[variant, seed, "low_friction"]
        nominal = index[variant, seed, "nominal"]
        push = index[variant, seed, "push_x1.5"]
        lines.append("| %s | %d | %d / %d | %.8g | %d / %d | %.8g | %.8g | %d / %d | %.8g | %.8g |" % (variant, seed,
            low["fall_event_count"], low["episode_count"], low["falls_per_100_episodes"],
            push["fall_event_count"], push["episode_count"], push["falls_per_100_episodes"],
            low["falls_per_100_episodes"] + push["falls_per_100_episodes"],
            nominal["fall_event_count"], nominal["episode_count"], nominal["falls_per_100_episodes"], nominal["velocity_tracking_error"]))
    return lines


def q_report(rows):
    lines = ["## Training q_t diagnostics", "",
        "Deterministic training samples: all 4096 environments every 100 environment steps. These measurements are descriptive. C0 may compute a latent q_t but applies zero stance/swing q contributions.", "",
        "| Variant | Seed | q_t mean abs | q_t SD | q_t p01 / p50 / p99 | clip fraction | strict clip fraction | expected scale ratio | observed ratio min / max |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |"]
    summaries = []
    for row in sorted([row for row in rows if row["condition"] == "nominal"], key=lambda row: (row["variant"], row["seed"])):
        path = Path(row["run_dir"]) / "q_distribution_summary.json"
        if not path.is_file():
            lines.append("| %s | %d | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 |" % (row["variant"], row["seed"]))
            summaries.append(dict(variant=row["variant"], seed=row["seed"], status="NOT_FOUND"))
            continue
        item = read(path)
        q, scale = item.get("q_t", {}), item.get("scaling_check", {})
        quantiles = q.get("quantiles") or {}
        lines.append("| %s | %d | %s | %s | %s / %s / %s | %s | %s | %s | %s / %s |" % (
            row["variant"], row["seed"], value_text(q.get("mean_abs")), value_text(q.get("sd")),
            *(value_text(quantiles.get(key)) for key in ("p01", "p50", "p99")),
            value_text(item.get("clip_fraction")), value_text(item.get("strict_clip_fraction")),
            value_text(scale.get("expected_preclip_ratio")), value_text(scale.get("observed_scale_over_reference_alpha_min")),
            value_text(scale.get("observed_scale_over_reference_alpha_max")) ))
        summaries.append(dict(variant=row["variant"], seed=row["seed"], summary=item, summary_sha256=sha(path)))
    v4 = [row for row in summaries if row["variant"] == "V4_wide_angvel_scale"]
    verified = bool(v4) and all("summary" in row and
        math.isclose(row["summary"].get("scaling_check", {}).get("expected_preclip_ratio", float("nan")), 4.0) and
        math.isclose(row["summary"].get("scaling_check", {}).get("observed_scale_over_reference_alpha_min", float("nan")), 4.0, rel_tol=1e-6) and
        math.isclose(row["summary"].get("scaling_check", {}).get("observed_scale_over_reference_alpha_max", float("nan")), 4.0, rel_tol=1e-6)
        for row in v4)
    lines += ["", "V4 preclip amplification by 4: " + ("verified from observed schedule scales." if verified else "未找到 sufficient measurements to verify."),
              "Actual q_t distributions may differ across learned trajectories; observed amplification refers to the multiplier on the same raw q signal.", ""]
    lines += ["The preceding table pools all training phases. The following table separates warmup (alpha=0), ramp (0<alpha<1), and full schedule (alpha=1). Phase statistics are aggregated from the logged deterministic samples; no training steps or seeds are excluded.", "",
              "| Variant | Seed | Phase | Count | q_t mean abs | q_t SD | clip fraction |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in sorted([row for row in rows if row["condition"] == "nominal"], key=lambda row: (row["variant"], row["seed"])):
        path = Path(row["run_dir"]) / "q_distribution.jsonl"
        if not path.is_file():
            lines.append("| %s | %d | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 |" % (row["variant"], row["seed"]))
            continue
        phases = {phase: dict(count=0, total=0.0, square=0.0, absolute=0.0, clips=0.0) for phase in ("warmup", "ramp", "full")}
        for raw in path.read_text().splitlines():
            sample = json.loads(raw)
            phase = "warmup" if sample["schedule_alpha"] == 0 else "full" if sample["schedule_alpha"] == 1 else "ramp"
            aggregate, q = phases[phase], sample["q_t"]
            count = q["count"]
            aggregate["count"] += count
            aggregate["total"] += count * q["mean"]
            aggregate["square"] += (count - 1) * q["sd"] ** 2 + count * q["mean"] ** 2
            aggregate["absolute"] += count * q["mean_abs"]
            aggregate["clips"] += count * sample["clip_fraction"]
        for phase, aggregate in phases.items():
            count = aggregate["count"]
            absolute = aggregate["absolute"] / count if count else None
            sd = math.sqrt(max(0.0, (aggregate["square"] - aggregate["total"] ** 2 / count) / (count - 1))) if count > 1 else None
            clips = aggregate["clips"] / count if count else None
            lines.append("| %s | %d | %s | %d | %s | %s | %s |" % (row["variant"], row["seed"], phase, count,
                value_text(absolute), value_text(sd), value_text(clips)))
    lines.append("")
    return lines, summaries


def analyze_stage1(rows):
    selection = stage1_selection(rows)
    selection["stage1_plan_sha256"] = sha(CONTROL / "STAGE1_PLAN_v2.md")
    lines = ["# Method V2 Stage 1 Report", "", "Exploratory tuning only, n=4 training seeds per variant (101-104). No significance tests or inferential claims.", "",
        "Selected variant: " + (selection["selected_variant"] or "NONE. 阶段 1 没有找到优于 Cooperative 的变体；停止，不进入阶段 2。"), "",
        "Tracking eligibility: mean nominal velocity_tracking_error <= 1.15 times C0. Score is the seed mean of low-friction falls/100ep plus push_x1.5 falls/100ep; strict improvement over C0 is required.", "",
        "STAGE1_PLAN_v2 SHA-256: `" + selection["stage1_plan_sha256"] + "`", "",
        "## Mean and Sample SD", "", "| Variant | Low friction | Push x1.5 | Sum score | Nominal tracking (m/s) | Tracking eligible | Strict improvement |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for variant, summary in selection["summaries"].items():
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (variant, *(summary_text(summary[key]) for key in
            ("low_friction", "push_x1_5", "score", "nominal_tracking")), summary.get("tracking_eligible", "reference"), summary.get("strict_score_improvement", "reference")))
    lines += ["", "## Per-Seed Raw Values", ""] + raw_table(rows) + [""]
    diagnostics, summaries = q_report(rows)
    lines += diagnostics
    selection["training_q_summaries"] = summaries
    write_new(CONTROL / "stage1_selection.json", selection)
    return lines, selection


def analyze_stage2(rows):
    selected = read(CONTROL / "stage1_selection.json")["selected_variant"]
    methods = statistical_methods()
    values = lambda variant, condition: [row["falls_per_100_episodes"] for row in rows if row["variant"] == variant and row["condition"] == condition]
    hypotheses = []
    for name, comparator, condition in (("H1", "C0_cooperative", "low_friction"),
                                         ("H2", "C0_cooperative", "push_x1.5"),
                                         ("H3", "P0_default", "low_friction")):
        if name == "H3" and selected == "P0_default":
            hypotheses.append(dict(id=name, comparator=comparator, condition=condition, status="NOT_APPLICABLE",
                                   p=None, holm_internal_p=1.0, supported=False, reason="Selected variant is P0; no independent self-comparison."))
            continue
        a, b = values(selected, condition), values(comparator, condition)
        assert len(a) == 20 and len(b) == (12 if name == "H3" else 20)
        result = methods.permutation_test(a, b, permutations=PERMUTATIONS, seed=RNG_SEED)
        result.update(methods.effect_estimates(a, b))
        result.update(id=name, comparator=comparator, condition=condition, status="TESTED", values_selected=a, values_comparator=b)
        hypotheses.append(result)
    adjusted = methods.holm_two([result["p"] if result["p"] is not None else 1.0 for result in hypotheses[1:]])
    hypotheses[0]["supported"] = hypotheses[0]["p"] < .05 and hypotheses[0]["difference"] < 0
    for result, p in zip(hypotheses[1:], adjusted):
        result["holm_p"] = p if result["status"] == "TESTED" else None
        if result["status"] == "TESTED":
            result["supported"] = p < .05 and result["difference"] < 0
    lines = ["# Method V2 Stage 2 Report", "", "Selected variant: " + selected + ". New independent training seeds 201-220; P0 comparison seeds 201-212.", "",
        "STAGE2_PREREGISTRATION SHA-256: `" + sha(CONTROL / "STAGE2_PREREGISTRATION.md") + "`", "",
        "H1 " + ("supported" if hypotheses[0]["supported"] else "not supported") + ". All outcomes are retained regardless of direction or significance.", "",
        "Two-sided independent-label Monte Carlo permutation tests, B=1,000,000, RNG seed 20261122 reset for each hypothesis, p=(b+1)/(B+1), alpha=0.05. H1 uses its raw p; H2/H3 use Holm family size 2. Support additionally requires a negative mean difference. H3 uses all 20 selected-variant runs and 12 P0 runs, following the previous preregistration's unpaired analysis.", "",
        "| Hypothesis | Condition | Comparator | n selected / comparator | Selected mean +/- SD | Comparator mean +/- SD | Difference | Welch 95% CI | Hedges g | b / B | Raw p | Holm p | Supported |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- |"]
    for result in hypotheses:
        if result["status"] != "TESTED":
            lines.append("| H3 | low_friction | P0_default | - | NOT_APPLICABLE | NOT_APPLICABLE | - | - | - | - | - | - | False |")
            continue
        lines.append("| %s | %s | %s | %d / %d | %.6g +/- %.6g | %.6g +/- %.6g | %.6g | [%.6g, %.6g] | %s | %d / %d | %.8g | %s | %s |" % (
            result["id"], result["condition"], result["comparator"], result["n_proposed"], result["n_comparator"], result["proposed_mean"], result["proposed_sd"],
            result["comparator_mean"], result["comparator_sd"], result["difference"], *result["welch_ci95"],
            value_text(result["hedges_g"]), result["b_extreme"], result["B"], result["p"], value_text(result.get("holm_p")) if result["id"] != "H1" else "not adjusted", result["supported"]))
    lines += ["", "## Per-Seed Raw Values", ""] + raw_table(rows) + [""]
    summaries = []
    for variant in sorted({row["variant"] for row in rows}):
        for condition in CONDITIONS:
            group = [row for row in rows if row["variant"] == variant and row["condition"] == condition]
            summaries.append(dict(variant=variant, condition=condition,
                falls_per_100_episodes=stats([row["falls_per_100_episodes"] for row in group]),
                velocity_tracking_error=stats([row["velocity_tracking_error"] for row in group])))
    lines += ["## Descriptive Summaries", "", "| Variant | Condition | Falls/100ep mean +/- SD | Tracking mean +/- SD (m/s) |",
              "| --- | --- | --- | --- |"]
    lines.extend("| %s | %s | %s | %s |" % (summary["variant"], summary["condition"],
        summary_text(summary["falls_per_100_episodes"]), summary_text(summary["velocity_tracking_error"])) for summary in summaries)
    lines.append("")
    return lines, dict(selected_variant=selected, hypotheses=hypotheses, descriptive_summaries=summaries,
                       statistics_source_sha256=REFERENCE_HASH, permutations=PERMUTATIONS, rng_seed=RNG_SEED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    report = CONTROL / ("STAGE%d_REPORT.md" % args.stage)
    assert not report.exists(), "Refusing to overwrite existing report"
    rows = load_rows(args.stage)
    lines, analysis = analyze_stage1(rows) if args.stage == 1 else analyze_stage2(rows)
    analysis.update(created_at=datetime.now().astimezone().isoformat(), stage=args.stage, raw_values=rows,
                    analysis_script_sha256=sha(Path(__file__)))
    write_new(CONTROL / ("stage%d_analysis.json" % args.stage), analysis)
    with (CONTROL / ("stage%d_raw_values.csv" % args.stage)).open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines += ["## Deviations", "", (CONTROL / "DEVIATIONS.md").read_text() if (CONTROL / "DEVIATIONS.md").exists() else "未找到", ""]
    with report.open("x") as stream:
        stream.write("\n".join(lines))
    print(str(report), flush=True)


if __name__ == "__main__":
    main()
