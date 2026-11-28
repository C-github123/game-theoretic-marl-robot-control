"""E5 analysis: seed-level falls/100 episodes and tracking error; V3 vs C0/P0/PPO permutation tests (raw p)."""
import csv, glob, json, math, os, sys
import numpy as np

sys.path.insert(0, "/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_confirm_lowfric_v1")
import analyze_confirm as ac  # permutation_test, effect_estimates (imported, not modified)

OUT = "/data/xiuze_xia/jingwen/paper_v3_runs/E5_mujoco"
GROUPS = ("V3", "C0", "P0", "PPO")
EXPECTED = {"V3": list(range(201, 211)), "C0": list(range(201, 211)), "P0": list(range(201, 211)), "PPO": list(range(1, 9))}


def load(fr):
    rows = []
    for f in sorted(glob.glob(f"{OUT}/{fr}/*_seed*.csv")):
        rows += list(csv.DictReader(open(f)))
    return rows


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


result = {}
all_rows = []
for fr in ("nominal", "low"):
    rows = load(fr)
    all_rows += rows
    seed_level = {}
    for g in GROUPS:
        seeds = sorted({int(r["training_seed"]) for r in rows if r["group"] == g})
        assert seeds == EXPECTED[g], (fr, g, seeds)
        per = []
        for s in seeds:
            rs = [r for r in rows if r["group"] == g and int(r["training_seed"]) == s]
            assert len(rs) == 10 and sorted(int(r["episode"]) for r in rs) == list(range(10)), (fr, g, s)
            falls = sum(int(r["fall"]) for r in rs)
            te = [fnum(r["tracking_error"]) for r in rs if int(r["tracked_steps"]) > 0]
            ye = [fnum(r["yaw_error"]) for r in rs if int(r["tracked_steps"]) > 0]
            vx = [fnum(r["mean_vx"]) for r in rs if int(r["tracked_steps"]) > 0]
            te_nf = [fnum(r["tracking_error"]) for r in rs if int(r["fall"]) == 0]
            causes = {}
            for r in rs:
                if r["fall_cause"]:
                    causes[r["fall_cause"]] = causes.get(r["fall_cause"], 0) + 1
            per.append(dict(seed=s, falls=falls, falls_per_100=100.0 * falls / len(rs),
                            tracking_error=float(np.mean(te)) if te else float("nan"),
                            tracking_error_nonfall=float(np.mean(te_nf)) if te_nf else float("nan"),
                            yaw_error=float(np.mean(ye)) if ye else float("nan"),
                            mean_vx=float(np.mean(vx)) if vx else float("nan"), fall_causes=causes,
                            first_fall_times=[fnum(r["fall_time_s"]) for r in rs if int(r["fall"])]))
        seed_level[g] = per

    def summ(g, key):
        v = np.array([p[key] for p in seed_level[g]], dtype=float)
        v = v[np.isfinite(v)]
        return dict(mean=float(v.mean()) if v.size else None, sd=float(v.std(ddof=1)) if v.size > 1 else None, n=int(v.size))

    summary = {g: {k: summ(g, k) for k in ("falls_per_100", "tracking_error", "tracking_error_nonfall", "yaw_error", "mean_vx")}
               for g in GROUPS}
    for g in GROUPS:
        summary[g]["total_falls"] = int(sum(p["falls"] for p in seed_level[g]))
        summary[g]["episodes"] = 10 * len(seed_level[g])
        summary[g]["seeds_with_any_fall"] = int(sum(p["falls"] > 0 for p in seed_level[g]))
    tests = {}
    for comp in ("C0", "P0", "PPO"):
        a = [p["falls_per_100"] for p in seed_level["V3"]]
        b = [p["falls_per_100"] for p in seed_level[comp]]
        t = {}
        if np.ptp(np.concatenate([a, b])) == 0:
            t["note"] = "all seed-level fall rates identical; permutation p = 1 by construction"
        t["fall_rate"] = dict(permutation=ac.permutation_test(a, b, permutations=1000000, seed=20261122),
                              effects=ac.effect_estimates(a, b) if (np.var(a) + np.var(b)) > 0 else None)
        at = [p["tracking_error"] for p in seed_level["V3"]]
        bt = [p["tracking_error"] for p in seed_level[comp]]
        if np.all(np.isfinite(at)) and np.all(np.isfinite(bt)):
            t["tracking_error"] = dict(permutation=ac.permutation_test(at, bt, permutations=1000000, seed=20261122),
                                       effects=ac.effect_estimates(at, bt))
        tests["V3_vs_" + comp] = t
    result[fr] = dict(summary=summary, seed_level=seed_level, tests=tests)

json.dump(result, open(f"{OUT}/e5_analysis.json", "w"), indent=1, default=float)
with open(f"{OUT}/e5_all_episodes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(all_rows[0].keys()))
    w.writeheader(); w.writerows(all_rows)
for fr in ("nominal", "low"):
    print("==", fr)
    for g in GROUPS:
        s = result[fr]["summary"][g]
        print(g, "falls/100 %.1f +- %.1f (total %d/%d, seeds w/ fall %d)" % (s["falls_per_100"]["mean"], s["falls_per_100"]["sd"], s["total_falls"], s["episodes"], s["seeds_with_any_fall"]),
              "track %.4f +- %.4f" % (s["tracking_error"]["mean"], s["tracking_error"]["sd"]),
              "vx %.3f yaw %.3f" % (s["mean_vx"]["mean"], s["yaw_error"]["mean"]))
    for k, t in result[fr]["tests"].items():
        fp = t["fall_rate"]["permutation"]
        line = "%s fall diff %.2f p=%.4g" % (k, fp["difference"], fp["p"])
        if "tracking_error" in t:
            tp = t["tracking_error"]["permutation"]; te = t["tracking_error"]["effects"]
            line += " | track diff %.4f p=%.4g g=%.2f" % (tp["difference"], tp["p"], te["hedges_g"] or float("nan"))
        if t["fall_rate"]["effects"]:
            e = t["fall_rate"]["effects"]
            line += " | fall CI %s g=%s" % (np.round(e["welch_ci95"], 2).tolist(), None if e["hedges_g"] is None else round(e["hedges_g"], 2))
        print(line)
    for g in GROUPS:
        print(g, [(p["seed"], p["falls"], round(p["tracking_error"], 3), round(p["mean_vx"], 3), p["fall_causes"]) for p in result[fr]["seed_level"][g]])
