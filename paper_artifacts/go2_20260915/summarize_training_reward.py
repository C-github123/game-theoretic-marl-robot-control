"""Rebuild final-iteration reward statistics using only the standard library."""
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = ["C0", "QS_LOW", "QS_HIGH", "K_LOW", "K_HIGH", "QC_LOW", "QC_HIGH"]


def main():
    with (ROOT / "tables/final_training_reward_per_seed.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 21
    assert {r["group"] for r in rows} == set(GROUPS)
    summary = []
    for group in GROUPS:
        selected = [r for r in rows if r["group"] == group]
        assert len(selected) == 3 and {r["seed"] for r in selected} == {"1", "2", "3"}
        assert all(int(r["iteration"]) == 3000 for r in selected)
        params = {(r["q_scale"], r["kappa"], r["q_clip"]) for r in selected}
        assert len(params) == 1
        values = [float(r["final_training_reward"]) for r in selected]
        assert all(math.isfinite(v) for v in values)
        mean = statistics.mean(values)
        if group == "C0":
            default = mean
            assert default != 0
        q_scale, kappa, q_clip = next(iter(params))
        summary.append(dict(group=group, q_scale=q_scale, kappa=kappa, q_clip=q_clip,
                            n_training_seeds=3, final_training_reward_mean=mean,
                            final_training_reward_sample_sd=statistics.stdev(values),
                            relative_to_default_percent=100 * (mean - default) / default))
    with (ROOT / "tables/final_training_reward_summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    labels = ["C0 default", "q_scale=0.00075", "q_scale=0.00300", "kappa=0.10",
              "kappa=0.40", "q_clip=0.015", "q_clip=0.060"]
    lines = ["| 配置 | Final training reward | Sample SD | 相对默认 |",
             "| --- | ---: | ---: | ---: |"]
    for label, row in zip(labels, summary):
        delta = "—" if row["group"] == "C0" else f"{row['relative_to_default_percent']:+.2f}%"
        lines.append(f"| {label} | {row['final_training_reward_mean']:.3f} | "
                     f"{row['final_training_reward_sample_sd']:.3f} | {delta} |")
    (ROOT / "tables/final_training_reward.md").write_text("\n".join(lines) + "\n")
    print("PASS: 7 groups, 21 seed records, iteration 3000; mean, sample SD and percentages rebuilt")


if __name__ == "__main__":
    main()
