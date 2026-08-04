import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_robustness.py"
SPEC = importlib.util.spec_from_file_location("summarize_robustness", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_canonical_robustness_statistics():
    raw = ROOT / "paper_results" / "robustness" / "robustness_eval.csv"
    rows = MODULE.read_rows(raw)
    grouped = MODULE.grouped_values(rows)
    summary = {
        (row["scenario"], row["metric"]): row
        for row in MODULE.build_final_summary(rows, grouped)
    }

    push_tracking = summary[("push", "tracking_error")]
    assert math.isclose(push_tracking["baseline_mean"], 0.23783083756764725)
    assert math.isclose(push_tracking["zero_sum_mean"], 0.2197433511416117)
    assert math.isclose(push_tracking["improvement_mean"], 6.429241674724189)

    command_lengths = grouped[("command_change", "baseline", "episode_length")]
    assert math.isclose(MODULE.mean(command_lengths), 612.8333333333334)
    assert math.isclose(MODULE.sample_std(command_lengths), 96.41763900402827)


def test_evaluation_launcher_pins_reward_allocation():
    launcher = (ROOT / "scripts" / "eval_paper_3seed.sh").read_text()
    for option in (
        "--adv-q-scale=0.0",
        "--disable-zero-sum-reward",
        "--adv-q-scale=0.0015",
        "--q-kappa=0.20",
        "--q-clip=0.03",
        "--zero-sum-warmup-iter=80",
        "--zero-sum-ramp-end-iter=140",
        '"${reward_args[@]}"',
    ):
        assert option in launcher


if __name__ == "__main__":
    test_canonical_robustness_statistics()
    test_evaluation_launcher_pins_reward_allocation()
    print("PASS  canonical robustness statistics")
