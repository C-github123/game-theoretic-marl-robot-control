#!/usr/bin/env python3
import argparse
import csv
import math
import re
from pathlib import Path


def fnum(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def final_mean(series, window):
    vals = [v for _, v in series[-window:] if math.isfinite(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def final_std(series, window):
    vals = [v for _, v in series[-window:] if math.isfinite(v)]
    if not vals:
        return float("nan")
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))


def t90(series, window):
    target = final_mean(series, window)
    if not math.isfinite(target):
        return float("nan")
    threshold = 0.9 * target
    for iteration, value in series:
        if math.isfinite(value) and value >= threshold:
            return float(iteration)
    return float("nan")


def stable_iter(series, window, tol_ratio=0.10, abs_tol=1e-4, min_iters=200):
    target = final_mean(series, window)
    if not series or not math.isfinite(target):
        return float("nan")
    tol = max(abs(target) * tol_ratio, abs_tol)
    for start_idx, (start_it, _) in enumerate(series):
        end_it = start_it + min_iters
        covered = False
        ok = True
        for iteration, value in series[start_idx:]:
            if iteration > end_it:
                break
            covered = True
            if not math.isfinite(value) or abs(value - target) > tol:
                ok = False
                break
        if ok and covered:
            return float(start_it)
    return float("nan")


def safe_ratio(num, den):
    if math.isfinite(num) and math.isfinite(den) and abs(den) > 1e-12:
        return num / den
    return float("nan")


def reconstruct(row, key):
    direct = fnum(row.get(key))
    if math.isfinite(direct):
        return direct
    shared = fnum(row.get("shared"))
    q_t = fnum(row.get("q_t"))
    if key == "swing_agent":
        role = fnum(row.get("swing_role"))
        return shared + role - q_t
    if key == "stance_agent":
        role = fnum(row.get("stance_role"))
        return shared + role + q_t
    return float("nan")


def load_curves(path):
    grouped = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            run = row.get("run", "run")
            iteration = fnum(row.get("iteration"))
            if not math.isfinite(iteration):
                continue
            item = {
                "iteration": int(iteration),
                "joint": fnum(row.get("mean_joint_reward")),
                "swing": reconstruct(row, "swing_agent"),
                "stance": reconstruct(row, "stance_agent"),
                "role_gap": fnum(row.get("role_gap")),
                "shared": fnum(row.get("shared")),
                "q_abs": fnum(row.get("q_abs")),
                "q_clip_frac": fnum(row.get("q_clip_frac")),
                "done_rate": fnum(row.get("done_rate")),
                "episode_length": fnum(row.get("episode_length")),
            }
            if not math.isfinite(item["role_gap"]):
                item["role_gap"] = item["stance"] - item["swing"]
            grouped.setdefault(run, []).append(item)
    for rows in grouped.values():
        rows.sort(key=lambda item: item["iteration"])
    return grouped


def series(rows, key):
    return [(row["iteration"], row[key]) for row in rows if math.isfinite(row.get(key, float("nan")))]


def fmt(value):
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6g}"
    return str(value)


def clean_run_name(run):
    return re.sub(r"^[A-Z][a-z]{2}\d{2}_\d{2}-\d{2}-\d{2}_", "", str(run))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("curves_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--final-window", type=int, default=300)
    parser.add_argument("--stable-window", type=int, default=200)
    args = parser.parse_args()

    grouped = load_curves(args.curves_csv)
    if not grouped:
        raise SystemExit(f"no rows found in {args.curves_csv}")

    baseline_run = next((run for run in grouped if "baseline" in run.lower()), next(iter(grouped)))
    baseline_joint = final_mean(series(grouped[baseline_run], "joint"), args.final_window)
    baseline_role_t90 = float("nan")

    rows = []
    for run, items in grouped.items():
        joint = series(items, "joint")
        swing = series(items, "swing")
        stance = series(items, "stance")
        role_gap = series(items, "role_gap")
        shared = series(items, "shared")
        q_abs = series(items, "q_abs")
        q_clip_frac = series(items, "q_clip_frac")
        t90_swing = t90(swing, args.final_window)
        t90_stance = t90(stance, args.final_window)
        role_t90 = max(t90_swing, t90_stance) if math.isfinite(t90_swing) and math.isfinite(t90_stance) else float("nan")
        if run == baseline_run:
            baseline_role_t90 = role_t90
        rows.append({
            "run": clean_run_name(run),
            "joint_T90": t90(joint, args.final_window),
            "final_joint_reward": final_mean(joint, args.final_window),
            "joint_ratio_vs_baseline": safe_ratio(final_mean(joint, args.final_window), baseline_joint),
            "T90_swing": t90_swing,
            "T90_stance": t90_stance,
            "Role_T90": role_t90,
            "Role_T90_delta_vs_baseline": role_t90 - baseline_role_t90 if math.isfinite(role_t90) and math.isfinite(baseline_role_t90) else float("nan"),
            "role_gap_stable_iter": stable_iter(role_gap, args.final_window, min_iters=args.stable_window),
            "role_gap_mean": final_mean(role_gap, args.final_window),
            "role_gap_std": final_std(role_gap, args.final_window),
            "q_abs_mean": final_mean(q_abs, args.final_window),
            "q_ratio": safe_ratio(final_mean(q_abs, args.final_window), abs(final_mean(shared, args.final_window))),
            "q_clip_frac_mean": final_mean(q_clip_frac, args.final_window),
            "done_rate_mean": final_mean(series(items, "done_rate"), args.final_window),
            "episode_length_mean": final_mean(series(items, "episode_length"), args.final_window),
        })

    fields = list(rows[0].keys())
    out_dir = args.out_dir or args.curves_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "roleproof_from_curves.csv"
    md_path = out_dir / "roleproof_from_curves.md"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Role-proof metrics from curves", "", "| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row[field]) for field in fields) + " |")
    md_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
