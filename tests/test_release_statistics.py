import importlib.util
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_robustness.py"
SPEC = importlib.util.spec_from_file_location("summarize_robustness", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_robustness_statistics_from_synthetic_rows(tmp_path):
    raw = tmp_path / "robustness_eval.csv"
    rows = []
    for scenario in ("low_friction", "push", "command_change"):
        for method in ("baseline", "zero_sum_q0015"):
            for seed, value in enumerate((3.0, 4.0, 5.0), start=1):
                rows.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "seed": f"s{seed}",
                        "tracking_error": value - (1.0 if method == "zero_sum_q0015" else 0.0),
                        "episode_length": value,
                    }
                )
    with raw.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    rows = MODULE.read_rows(raw)
    grouped = MODULE.grouped_values(rows)
    command_lengths = grouped[("command_change", "baseline", "episode_length")]
    push_tracking = grouped[("push", "zero_sum_q0015", "tracking_error")]
    assert math.isclose(MODULE.mean(command_lengths), 4.0)
    assert math.isclose(MODULE.sample_std(command_lengths), 1.0)
    assert math.isclose(MODULE.mean(push_tracking), 3.0)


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
    test_evaluation_launcher_pins_reward_allocation()
    print("PASS  release statistics")
