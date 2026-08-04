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


if __name__ == "__main__":
    test_canonical_robustness_statistics()
    print("PASS  canonical robustness statistics")

