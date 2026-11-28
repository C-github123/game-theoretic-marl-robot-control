"""Alternative fall metrics from stored per-episode evaluation records (read-only, CPU only).

Scope: stage-2 confirmatory runs (V3, C0, P0) and the E2 cooperative posture controls.
It deliberately does NOT touch the E8 storage root.

For each (group, seed, scenario) it reads per_episode_results.csv and scenario_result.json and reports
  falls                 number of fall events in the measured horizon
  episodes              stored denominator of "falls per 100 episodes"
  censored              episodes still running at the horizon (counted in the denominator)
  falls_per_100_ep      stored primary metric
  falls_per_min         falls per simulated robot-minute = falls / (num_envs * horizon_seconds / 60)
  env_with_fall         number of environments with at least one fall in the horizon
  success_30s           1 - env_with_fall / num_envs
  rmst_seconds          mean over environments of min(time of first fall, horizon), in seconds
  median_first_fall_s   median over environments of the same censored time
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOTS = {
    "V3_wide_angvel_kappa": ("/data/xiuze_xia/jingwen/method_v2_runs", range(201, 221)),
    "C0_cooperative": ("/data/xiuze_xia/jingwen/method_v2_runs", range(201, 221)),
    "P0_default": ("/data/xiuze_xia/jingwen/method_v2_runs", range(201, 213)),
    "C0_pose_1x": ("/data/xiuze_xia/jingwen/paper_v3_runs", range(201, 221)),
    "C0_pose_3x": ("/data/xiuze_xia/jingwen/paper_v3_runs", range(201, 211)),
}
SCENARIOS = ("low_friction", "nominal", "push_x1.5")
FIELDS = ("group", "seed", "scenario", "num_envs", "horizon_steps", "dt", "falls", "episodes", "censored",
          "time_limit", "falls_per_100_ep", "falls_per_min", "env_with_fall", "success_30s", "rmst_seconds",
          "median_first_fall_s", "max_falls_one_env")

rows = []
for group, (root, seeds) in ROOTS.items():
    for seed in seeds:
        for scenario in SCENARIOS:
            d = Path(root) / group / ("seed_%d" % seed) / "eval_method_v2" / scenario
            res = json.loads((d / "scenario_result.json").read_text())
            n, horizon, dt = int(res["num_envs"]), int(res["eval_steps"]), float(res["policy_dt_seconds"])
            assert n == 512 and horizon == 1500, (group, seed, scenario, n, horizon)
            first = {}
            count = {}
            falls = censored = limit = 0
            with (d / "per_episode_results.csv").open(newline="", encoding="utf-8") as stream:
                for r in csv.DictReader(stream):
                    env = int(r["environment_id"])
                    if r["outcome"] == "fall":
                        falls += 1
                        count[env] = count.get(env, 0) + 1
                        end = int(r["end_step"])
                        if env not in first or end < first[env]:
                            first[env] = end
                    elif r["outcome"] == "right_censored":
                        censored += 1
                    elif r["outcome"] == "time_limit":
                        limit += 1
                    else:
                        raise ValueError(r["outcome"])
            assert falls == int(res["fall_event_count"]), (group, seed, scenario)
            assert falls + censored + limit == int(res["episode_count"]), (group, seed, scenario)
            times = [min(first.get(e, horizon), horizon) * dt for e in range(n)]
            rows.append(dict(
                group=group, seed=seed, scenario=scenario, num_envs=n, horizon_steps=horizon, dt=dt,
                falls=falls, episodes=int(res["episode_count"]), censored=censored, time_limit=limit,
                falls_per_100_ep=float(res["falls_per_100_episodes"]),
                falls_per_min=falls / (n * horizon * dt / 60.0),
                env_with_fall=len(first), success_30s=1.0 - len(first) / n,
                rmst_seconds=statistics.fmean(times), median_first_fall_s=statistics.median(times),
                max_falls_one_env=max(count.values()) if count else 0))

writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
writer.writeheader()
writer.writerows(rows)
