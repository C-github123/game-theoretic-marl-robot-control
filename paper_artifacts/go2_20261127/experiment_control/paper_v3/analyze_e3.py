"""E3 friction sweep analysis (exploratory, preregistered): falls/100ep vs mu for V3, C0, P0 (stage-2 checkpoints).
mu=0.30 reuses stage-2 low_friction; per-mu V3-vs-C0 and V3-vs-P0 permutation tests at the 6 new mu, Holm over 12."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
C = ROOT / "runs/unified_retrain/_paper_v3"
V2RUNS = Path("/data/xiuze_xia/jingwen/method_v2_runs")
E3 = Path("/data/xiuze_xia/jingwen/paper_v3_runs/E3_friction")
spec = importlib.util.spec_from_file_location("registered_stats", ROOT / "runs/unified_retrain/_confirm_lowfric_v1/analyze_confirm.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
MUS = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)
GROUPS = {"V3_wide_angvel_kappa": range(201, 221), "C0_cooperative": range(201, 221), "P0_default": range(201, 213)}


def value(variant, seed, mu):
    if abs(mu - 0.30) < 1e-9:
        out = V2RUNS / variant / ("seed_%d" % seed) / "eval_method_v2" / "low_friction"
    else:
        out = E3 / variant / ("seed_%d" % seed) / ("mu_%.2f" % mu)
        check = json.loads((out / "paper_v3_e3.json").read_text())
        assert all(abs(v - mu) < 1e-6 for v in check["verified_friction_values"])
    r = json.loads((out / "scenario_result.json").read_text())
    assert r["training_seed"] == seed and r["scenario"] == "low_friction"
    f = 100.0 * r["fall_event_count"] / r["episode_count"]
    assert math.isclose(f, r["falls_per_100_episodes"], rel_tol=1e-12, abs_tol=1e-12)
    return f


def main():
    data = {(g, mu): [value(g, s, mu) for s in seeds] for g, seeds in GROUPS.items() for mu in MUS}
    tests = []
    for mu in MUS:
        if abs(mu - 0.30) < 1e-9:
            continue
        for comp in ("C0_cooperative", "P0_default"):
            r = M.permutation_test(data[("V3_wide_angvel_kappa", mu)], data[(comp, mu)], permutations=1000000, seed=20261122)
            r.update(M.effect_estimates(data[("V3_wide_angvel_kappa", mu)], data[(comp, mu)]), mu=mu, comparator=comp)
            tests.append(r)
    ps = [t["p"] for t in tests]
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    for t, a in zip(tests, adj):
        t["holm12_p"] = a
    lines = ["# paper_v3 E3 friction sweep (exploratory)", "",
             "Falls/100 episodes, mean +/- SD (n: V3 20, C0 20, P0 12). mu=0.30 = stage-2 low_friction.", "",
             "| mu | V3 | C0 | P0 |", "| --- | --- | --- | --- |"]
    for mu in MUS:
        lines.append("| %.2f | %s |" % (mu, " | ".join("%.1f +/- %.1f" % (np.mean(data[(g, mu)]), np.std(data[(g, mu)], ddof=1))
                                                    for g in GROUPS)))
    lines += ["", "Permutation tests V3 minus comparator (B=1e6, rng 20261122), Holm over 12:", "",
              "| mu | comparator | diff [95% CI] | g | raw p | Holm p |", "| --- | --- | --- | --- | --- | --- |"]
    for t in tests:
        lines.append("| %.2f | %s | %.1f [%.1f, %.1f] | %.2f | %.3g | %.3g |" % (
            t["mu"], t["comparator"], t["difference"], t["welch_ci95"][0], t["welch_ci95"][1],
            t["hedges_g"] if t["hedges_g"] is not None else float("nan"), t["p"], t["holm12_p"]))
    text = "\n".join(lines) + "\n"
    (C / "PAPER_V3_E3_REPORT.md").write_text(text)
    (C / "paper_v3_e3_analysis.json").write_text(json.dumps(dict(tests=tests, values={"%s|%.2f" % k: v for k, v in data.items()}),
                                                             indent=1, default=float) + "\n")
    print(text)


if __name__ == "__main__":
    main()
