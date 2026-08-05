import csv
import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_metric_calculations.py"
SPEC = importlib.util.spec_from_file_location("audit_metric_calculations", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_descriptive_statistics_exposes_error_conventions():
    stats = MODULE.descriptive_statistics([1.0, 2.0, 4.0])
    assert stats["count"] == 3
    assert math.isclose(stats["mean"], 7.0 / 3.0)
    assert math.isclose(stats["sample_se"], stats["sample_sd"] / math.sqrt(3.0))
    assert math.isclose(
        stats["population_se"], stats["population_sd"] / math.sqrt(3.0)
    )
    displayed = MODULE.with_one_decimal_display(stats)
    assert displayed["display_one_decimal"]["mean"] == format(stats["mean"], ".1f")


def test_tuning_summary_ignores_blank_and_nonfinite_values(tmp_path):
    summary = tmp_path / "summary.csv"
    write_csv(
        summary,
        ["run", "T90_vs_baseline"],
        [
            {"run": "a", "T90_vs_baseline": "3"},
            {"run": "b", "T90_vs_baseline": ""},
            {"run": "c", "T90_vs_baseline": "nan"},
            {"run": "d", "T90_vs_baseline": "5"},
        ],
    )
    values = MODULE.read_filtered_column(summary, "T90_vs_baseline", {})
    stats = MODULE.descriptive_statistics(values)
    assert stats["count"] == 2
    assert stats["minimum"] == 3.0
    assert stats["maximum"] == 5.0


def test_nominal_pairing_uses_matching_seed_histories(tmp_path):
    baseline = tmp_path / "baseline.csv"
    ours = tmp_path / "ours.csv"
    fields = ["tag", "iteration", "value"]
    tag = MODULE.DEFAULT_REWARD_TAG
    write_csv(
        baseline,
        fields,
        [
            {"tag": tag, "iteration": index, "value": value}
            for index, value in enumerate([0.0, 0.4, 0.8, 1.0])
        ],
    )
    write_csv(
        ours,
        fields,
        [
            {"tag": tag, "iteration": index, "value": value}
            for index, value in enumerate([0.0, 0.3, 0.7, 0.9])
        ],
    )
    result = MODULE.recompute_nominal(
        ["seed-a,{},{}".format(baseline, ours)],
        tag,
        final_window=1,
        smooth_window=1,
        sustain=1,
    )
    assert result["per_seed"][0]["seed"] == "seed-a"
    assert math.isclose(result["per_seed"][0]["reward_ratio"], 0.9)


def test_release_sources_contain_pairing_and_weighting_fixes():
    runner = (ROOT / "rsl_rl_marl" / "runners" / "mappo_on_policy_runner.py").read_text()
    evaluator = (ROOT / "legged_gym" / "scripts" / "eval_mappo_robustness.py").read_text()
    assert 'or "q0" in name' not in runner
    assert "episode_length_sum += num_episodes * mean_episode_length" in evaluator
    assert "episode_length_sum / episode_count" in evaluator
