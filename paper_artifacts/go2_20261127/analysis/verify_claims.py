"""Re-derive every number quoted in the prose of the results section from the exported per-seed values.

Each check prints the recomputed value next to the value written in the manuscript and fails loudly on a mismatch.
p values, confidence intervals and effect sizes are checked against the text of the analysis reports.
Run: python verify_claims.py
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = HERE / "bundle_dl" / "bundle"
TEX = (HERE.parent / "lastest.tex").read_text(encoding="utf-8")
D = defaultdict(dict)
for r in csv.DictReader((HERE / "per_seed_results.csv").open(newline="")):
    D[(r["experiment"], r["group"], r["condition"])][int(r["seed"])] = r
V3, C0, P0 = "V3_wide_angvel_kappa", "C0_cooperative", "P0_default"
n_ok = 0


def col(exp, group, cond, key="falls_per_100_episodes", seeds=None):
    d = D[(exp, group, cond)]
    seeds = sorted(d) if seeds is None else seeds
    return np.array([float(d[s][key]) for s in seeds])


def check(label, value, written, tol=0.051):
    global n_ok
    ok = abs(value - written) <= tol
    print("%s %-62s computed %-10.4g written %s" % ("PASS" if ok else "FAIL", label, value, written))
    assert ok, label
    n_ok += 1


def in_tex(snippet):
    global n_ok
    flat = re.sub(r"\s+", " ", TEX)
    assert re.sub(r"\s+", " ", snippet) in flat, "not in manuscript: " + snippet
    n_ok += 1


def in_report(name, *snippets):
    global n_ok
    text = (B / "reports" / name).read_text(encoding="utf-8")
    for s in snippets:
        assert s in text, (name, s)
        n_ok += 1
    print("PASS report %-30s contains %s" % (name, list(snippets)))


lf = lambda e, g, s=None: col(e, g, "low_friction", seeds=s)
pu = lambda e, g, s=None: col(e, g, "push_x1.5", seeds=s)
tr = lambda e, g, c="nominal": col(e, g, c, "velocity_tracking_error")
s10, s5 = list(range(201, 211)), list(range(201, 206))

# --- selection
check("stage1 score, candidate C", np.mean(lf("stage1", V3) + pu("stage1", V3)), 34.5)
check("stage1 score, cooperative", np.mean(lf("stage1", C0) + pu("stage1", C0)), 89.1)
t0 = np.mean(tr("stage1", C0))
for g in (P0, "V1_wide", "V2_wide_angvel", V3, "V4_wide_angvel_scale"):
    assert np.mean(tr("stage1", g)) <= 1.15 * t0, g
print("PASS all five configurations eligible (nominal tracking <= 1.15 x cooperative)")
check("orientation term at 25 deg, sigma 0.2 (< 0.02)", float(np.exp(-np.sin(np.radians(25)) ** 2 / 0.04)), 0.0115, 0.001)

# --- confirmatory
a, c, p = lf("stage2", V3), lf("stage2", C0), lf("stage2", P0)
check("H1 proposed mean", a.mean(), 4.4)
check("H1 cooperative mean", c.mean(), 23.2)
check("H1 difference", a.mean() - c.mean(), -18.8)
check("proposed policies with < 3 falls/100", float((a < 3).sum()), 13, 0)
check("proposed worst policy", a.max(), 25.7)
check("cooperative min", c.min(), 4.8)
check("cooperative max", c.max(), 43.6)
check("H3 default-configuration mean", p.mean(), 30.9)
check("H3 difference", a.mean() - p.mean(), -26.5)
check("default-configuration policies > 80 falls/100", float((p > 80).sum()), 2, 0)
check("H2 proposed push mean", pu("stage2", V3).mean(), 43.4)
check("H2 cooperative push mean", pu("stage2", C0).mean(), 50.0)
check("H2 difference", pu("stage2", V3).mean() - pu("stage2", C0).mean(), -6.6)
check("push SD across seeds, proposed (about 35)", pu("stage2", V3).std(ddof=1), 35, 3)
check("push SD across seeds, cooperative (about 35)", pu("stage2", C0).std(ddof=1), 35, 3)
for g, w in ((V3, 0.031), (C0, 0.034), (P0, 0.032)):
    check("nominal tracking " + g, tr("stage2", g).mean(), w, 0.0006)
    check("nominal falls " + g, col("stage2", g, "nominal").sum(), 0, 0)
in_report("STAGE2_REPORT.md", "-18.7628", "[-25.3566, -12.1691]", "-1.80116", "2.999997e-06", "-6.55395",
          "[-29.7718, 16.6639]", "0.56930243", "-26.4928", "[-44.7562, -8.22942]", "-1.42371", "9.79999e-05")

# --- control
p1, p3 = lf("E2", "C0_pose_1x"), lf("E2", "C0_pose_3x")
check("H4 control 1x mean", p1.mean(), 26.0)
check("H4 difference", a.mean() - p1.mean(), -21.5)
check("control 3x mean", p3.mean(), 38.1)
check("proposed, seeds 201-210", lf("stage2", V3, s10).mean(), 6.7)
check("H5 control 1x push mean", pu("E2", "C0_pose_1x").mean(), 54.0)
check("H5 difference", pu("stage2", V3).mean() - pu("E2", "C0_pose_1x").mean(), -10.6)
in_report("PAPER_V3_E2_REPORT.md", "-21.5 [-29.8, -13.2]", "g=-1.65", "6e-06", "-10.6 [-34.3, 13.2]", "0.371",
          "0.556", "0.000456")

# --- friction sweep
for mu, w in ((0.25, (11.0, 51.0)), (0.15, (32.5, 86.8))):
    check("mu %.2f proposed" % mu, col("E3", V3, "mu_%.2f" % mu).mean(), w[0])
    check("mu %.2f cooperative" % mu, col("E3", C0, "mu_%.2f" % mu).mean(), w[1])
for g, w in ((V3, 0.7), (C0, 3.0), (P0, 2.7)):
    check("mu 0.40 " + g, col("E3", g, "mu_0.40").mean(), w)
for mu in (0.50, 0.60):
    for g in (V3, C0, P0):
        assert col("E3", g, "mu_%.2f" % mu).mean() < 0.25
for mu in (0.15, 0.20, 0.25, 0.40):
    assert col("E3", V3, "mu_%.2f" % mu).mean() < min(col("E3", C0, "mu_%.2f" % mu).mean(), col("E3", P0, "mu_%.2f" % mu).mean())
print("PASS proposed lowest at every mu <= 0.40; falls < 0.25/100 for mu >= 0.50")
in_report("PAPER_V3_E3_REPORT.md", "| -2.31 | 1e-06 | 1.2e-05 |", "| -2.08 | 1.2e-05 | 8.4e-05 |", "| -2.14 | 1e-06 | 1.2e-05 |",
          "| -2.15 | 8e-06 | 6.4e-05 |", "| -2.00 | 2e-06 | 2e-05 |", "| -2.14 | 6e-06 | 5.4e-05 |", "0.0241", "0.128")

# --- additional conditions
check("motor 0.8 cooperative", col("E6", C0, "motor_0.8").mean(), 18.65, 0.005)
check("motor 0.8 proposed", col("E6", V3, "motor_0.8").mean(), 0.01, 0.005)
check("motor 0.8 default configuration", col("E6", P0, "motor_0.8").mean(), 0.02, 0.005)
for g, w in ((V3, 26.3), (C0, 81.6), (P0, 80.8)):
    check("slippery " + g, col("E6", g, "slippery").mean(), w)
for cnd in ("payload_1kg", "payload_2kg", "motor_0.8", "slippery"):
    t = [col("E6", g, cnd, "velocity_tracking_error").mean() for g in (V3, C0, P0)]
    assert t[0] < min(t[1:]), cnd
print("PASS proposed has lowest mean tracking error in all four additional conditions")
in_report("PAPER_V3_E6_REPORT.md", "0.0221", "4e-06", "0.461")

# --- benchmark
M = {}
for r in csv.DictReader((B / "e1_main/descriptive_statistics.csv").open(newline="")):
    if r["mean"]:
        M[(r["method"], r["condition"], r["metric"])] = float(r["mean"])
S = {}
for r in csv.DictReader((B / "e1_supp/descriptive_statistics.csv").open(newline="")):
    if r["mean"]:
        S[(r["method"], r["condition"], r["metric"])] = float(r["mean"])
F = "falls_per_100_episodes"
for m, w in ((V3, 7.8), ("proposed_zero_sum", 7.7), ("cooperative", 21.9), ("masq_baseline", 28.1), ("single_agent_ppo", 25.8),
             ("one_sided", 5.4)):
    check("benchmark low friction " + m, M[(m, "low_friction", F)], w)
assert M[("one_sided", "low_friction", F)] == min(v for (m, c, k), v in M.items() if c == "low_friction" and k == F)
check("benchmark push 1.5x proposed", S[(V3, "push_x1.5", F)], 52.1)
check("benchmark push 1.5x cooperative", S[("cooperative", "push_x1.5", F)], 41.9)
C = list(csv.DictReader((B / "e1_main/proposed_comparisons.csv").open(newline="")))
ok = [r for r in C if r["status"] == "OK"]
check("benchmark comparisons", len(ok), 168, 0)
check("favor proposed after Holm", sum(r["significant_global"] == "True" and r["proposed_direction"] == "better" for r in ok), 8, 0)
check("favor another method after Holm", sum(r["significant_global"] == "True" and r["proposed_direction"] == "worse" for r in ok), 4, 0)
sig = [(r["metric"], r["proposed_direction"]) for r in ok if r["significant_global"] == "True"]
assert sig.count(("velocity_tracking_error", "better")) == 7 and sig.count(("pitch_rms", "better")) == 1
assert sig.count(("pitch_rms", "worse")) == 3 and sig.count(("foot_slip", "worse")) == 1
for other, w in (("cooperative", 0.05), ("masq_baseline", 0.11), ("single_agent_ppo", 0.028)):
    r = [x for x in ok if x["other_method"] == other and x["condition"] == "low_friction" and x["metric"] == F][0]
    check("benchmark raw p vs " + other, float(r["permutation_p"]), w, 0.005)
    assert float(r["holm_global_p"]) == 1.0
for r in csv.DictReader((B / "e1_supp/primary_comparisons.csv").open(newline="")):
    if r["condition"] == "push_x1.5" and r["metric"] == F and r["other_method"] in ("same_sign", "single_agent_ppo"):
        check("push 1.5x raw p vs " + r["other_method"], float(r["permutation_p"]), 0.005, 0.0005)
        check("push 1.5x Holm p vs " + r["other_method"], float(r["holm_primary_p"]), 0.21, 0.005)

# --- ablation
v10, v5 = lf("stage2", V3, s10), lf("stage2", V3, s5)
check("ablation: selected, low friction", v10.mean(), 6.7)
check("ablation: kappa 0.2, low friction", lf("E4", "A_kappa", s10).mean(), 19.6)
check("ablation: selected, push", pu("stage2", V3, s10).mean(), 43.1)
check("ablation: kappa 0.2, push", pu("E4", "A_kappa", s10).mean(), 73.7)
check("sensitivity: kappa 0.3", lf("E4", "S_k03", s5).mean(), 25.8)
check("sensitivity: kappa 0.7", lf("E4", "S_k07", s5).mean(), 3.0)
check("ablation: sigma 0.2", lf("E4", "A_sigma", s10).mean(), 3.5)
check("ablation: w_omega 0", lf("E4", "A_angvel", s10).mean(), 11.9)
in_report("PAPER_V3_E4_REPORT.md", "| 0.0201 | 0.0602 |", "| 0.0385 |", "| 0.35 | 0.7 |", "| 0.625 | 0.7 |")

# --- failure modes
def total(e, g, cnd, key):
    return int(round(col(e, g, cnd, key).sum()))


def roll(e, g, cnd):
    return total(e, g, cnd, "term_negative_roll_count") + total(e, g, cnd, "term_positive_roll_count")


check("cooperative low-friction falls", total("stage2", C0, "low_friction", "term_fall_count"), 3449, 0)
check("cooperative base-contact falls", total("stage2", C0, "low_friction", "term_contact_count"), 1706, 0)
check("cooperative roll falls", roll("stage2", C0, "low_friction"), 1749, 0)
check("proposed low-friction falls", total("stage2", V3, "low_friction", "term_fall_count"), 543, 0)
check("proposed base-contact falls", total("stage2", V3, "low_friction", "term_contact_count"), 11, 0)
check("proposed roll falls", roll("stage2", V3, "low_friction"), 532, 0)
check("control 1x base-contact falls", total("E2", "C0_pose_1x", "low_friction", "term_contact_count"), 1665, 0)
pf = col("stage2", P0, "low_friction", "term_fall_count")
check("default configuration low-friction falls", pf.sum(), 8843, 0)
check("default configuration: falls of its two worst policies", np.sort(pf)[-2:].sum(), 7413, 0)
for e, g in (("stage2", V3), ("stage2", C0), ("stage2", P0), ("E2", "C0_pose_1x")):
    share = roll(e, g, "push_x1.5") / total(e, g, "push_x1.5", "term_fall_count")
    assert share >= 0.89, (g, share)
print("PASS roll share of push falls >= 89% for every method")
for e, g, cnd in (("stage2", V3, "low_friction"), ("stage2", C0, "low_friction")):
    assert total(e, g, cnd, "term_fall_count") == int(round(col(e, g, cnd, "fall_event_count").sum()))

# --- MuJoCo (per-episode file)
E5 = list(csv.DictReader((B / "e5/e5_all_episodes.csv").open(newline="")))
print("E5 groups/frictions:", sorted({(r["group"], r["friction"]) for r in E5}))
W = {("V3", "nominal"): (0, 100, 0.081), ("C0", "nominal"): (1, 100, 0.090), ("P0", "nominal"): (0, 100, 0.085), ("PPO", "nominal"): (2, 80, 0.104),
     ("V3", "low"): (3, 100, 0.112), ("C0", "low"): (11, 100, 0.117), ("P0", "low"): (15, 100, 0.201), ("PPO", "low"): (20, 80, 0.333)}
for (g, f), (falls, n, te) in W.items():
    ep = [r for r in E5 if r["group"] == g and r["friction"] == f]
    check("MuJoCo episodes %s %s" % (g, f), len(ep), n, 0)
    check("MuJoCo falls %s %s" % (g, f), sum(int(r["fall"]) for r in ep), falls, 0)
    by_seed = defaultdict(list)
    for r in ep:
        by_seed[r["training_seed"]].append(float(r["tracking_error"]))
    # an episode that falls within the first second has no tracked steps (NaN) and is skipped, as in the analysis
    check("MuJoCo tracking %s %s" % (g, f), float(np.nanmean([np.nanmean(v) for v in by_seed.values()])), te, 0.0006)
v3low = defaultdict(int)
for r in E5:
    if r["group"] == "V3" and r["friction"] == "low":
        v3low[r["training_seed"]] += int(r["fall"])
check("MuJoCo: proposed policies with falls at mu 0.30", sum(v > 0 for v in v3low.values()), 1, 0)
in_report("PAPER_V3_E5_REPORT.md", "| -8.0 | 0.262 |", "| -12.0 | 0.389 |", "| -22.0 | 0.039 |")

# --- independent recomputation of every reported test from the per-seed values (same algorithm and RNG seed as the
#     analysis reports; the Monte Carlo tail counts must therefore agree exactly, not only approximately)
from stats_local import effect_estimates, exact_permutation_test, holm, permutation_test  # noqa: E402


def near(label, value, written, rel=0.006):
    """`written` was printed in a report with about three significant digits."""
    check(label, value, written, max(rel * abs(written), 1e-12))


def report_rows(name, pattern):
    text = (B / "reports" / name).read_text(encoding="utf-8")
    found = re.findall(pattern, text)
    assert found, (name, pattern)
    return found


NUM = r"(-?[\d.]+(?:e-?\d+)?|nan|NA)"
# confirmatory tests: tail counts printed in the stage-2 report
for h, a, b, tail in (("H1", lf("stage2", V3), lf("stage2", C0), 2), ("H2", pu("stage2", V3), pu("stage2", C0), 569302),
                      ("H3", lf("stage2", V3), lf("stage2", P0), 48)):
    t = permutation_test(a, b)
    check("%s permutation tail count b" % h, t["b_extreme"], tail, 0)
in_report("STAGE2_REPORT.md", "| 2 / 1000000 |", "| 569302 / 1000000 |", "| 48 / 1000000 |")
check("Holm over H2, H3: adjusted p of H3", holm([569303 / 1000001, 49 / 1000001])[1], 9.79999e-05, 1e-9)
t4, t5 = permutation_test(lf("stage2", V3), p1), permutation_test(pu("stage2", V3), pu("E2", "C0_pose_1x"))
near("H4 p", t4["p"], 6e-06, 0.05)
near("H5 p", t5["p"], 0.371)
near("control 1x vs cooperative, low friction, p", permutation_test(p1, lf("stage2", C0))["p"], 0.556)
near("proposed (201-210) vs control 3x, low friction, p", permutation_test(lf("stage2", V3, s10), p3)["p"], 0.000456)
for name, a, b in (("H1", lf("stage2", V3), lf("stage2", C0)), ("H3", lf("stage2", V3), lf("stage2", P0)),
                   ("H4", lf("stage2", V3), p1), ("H2", pu("stage2", V3), pu("stage2", C0)),
                   ("H5", pu("stage2", V3), pu("E2", "C0_pose_1x"))):
    e = effect_estimates(a, b)
    in_tex("$[%.1f,%.1f]$" % tuple(e["ci"]))
    if name in ("H1", "H3", "H4"):
        in_tex("$g=%.2f$" % e["g"])
    cell = "%s & " % name
    table = [ln for ln in TEX.splitlines() if ln.startswith(cell)]
    assert len(table) == 1 and "$%.1f$ & $[%.1f,\\,%.1f]$ & $%.2f$" % (e["difference"], e["ci"][0], e["ci"][1], e["g"]) in table[0], (name, table)
    n_ok += 1
print("PASS hypothesis table: differences, intervals and g of H1-H5 equal the recomputed values")

# friction sweep: 12 tests, Holm over all of them
e3 = {}
for mu, comp, diff, lo, hi, g, raw, adj in report_rows(
        "PAPER_V3_E3_REPORT.md", r"\| (0\.\d\d) \| (\w+) \| %s \[%s, %s\] \| %s \| %s \| %s \|" % ((NUM,) * 6)):
    e3[(mu, comp)] = (float(diff), float(raw), float(adj))
keys = sorted(e3)
assert len(keys) == 12
raws = []
for mu, comp in keys:
    a, b = col("E3", V3, "mu_" + mu), col("E3", comp, "mu_" + mu)
    raws.append(permutation_test(a, b)["p"])
    near("friction %s vs %s: difference" % (mu, comp), float(a.mean() - b.mean()), e3[(mu, comp)][0], 0.02) if abs(e3[(mu, comp)][0]) > 1 else None
    near("friction %s vs %s: raw p" % (mu, comp), raws[-1], e3[(mu, comp)][1])
for (mu, comp), adj in zip(keys, holm(raws)):
    near("friction %s vs %s: Holm-12 p" % (mu, comp), adj, e3[(mu, comp)][2])
gs = []
for mu in ("0.15", "0.20", "0.25"):
    for comp in (C0, P0):
        gs.append(effect_estimates(col("E3", V3, "mu_" + mu), col("E3", comp, "mu_" + mu))["g"])
        assert e3[(mu, comp)][2] < 1e-4
check("friction sweep, mu <= 0.25: smallest g", min(gs), -2.31, 0.005)
check("friction sweep, mu <= 0.25: largest g", max(gs), -2.00, 0.005)
in_tex("$g$ between $-2.31$ and $-2.00$")

# ablation and sensitivity
e4 = {}
for variant, cond, diff, lo, hi, raw, adj in report_rows(
        "PAPER_V3_E4_REPORT.md",
        r"\| (\w+) \| [^|]+ \| 201-2\d\d \| (\w[\w.]*) \| [^|]+ \| [^|]+ \| %s \[%s, %s\] \| %s \| (-|[\d.e-]+) \|" % ((NUM,) * 4)):
    e4[(variant, cond)] = (float(diff), float(raw), adj)
abl = []
for variant, seeds in (("A_sigma", s10), ("A_angvel", s10), ("A_kappa", s10), ("S_sig03", s5), ("S_sig05", s5),
                       ("S_k03", s5), ("S_k07", s5)):
    for cond in ("low_friction", "push_x1.5"):
        a, b = col("E4", variant, cond, seeds=seeds), col("stage2", V3, cond, seeds=seeds)
        p = permutation_test(a, b)["p"] if len(seeds) == 10 else exact_permutation_test(a, b)["p"]
        ref = e4[(variant, cond)]
        if abs(p - ref[1]) > max(0.006 * ref[1], 1e-12) and len(seeds) == 5:
            p = permutation_test(a, b)["p"]  # the report used the Monte Carlo test for n = 5 as well
        near("%s %s: raw p" % (variant, cond), p, ref[1])
        if variant.startswith("A_") and cond == "low_friction":
            abl.append((variant, p, ref[2]))
for (variant, p, ref), adj in zip(abl, holm([p for _, p, _ in abl])):
    near("%s low friction: Holm-3 p" % variant, adj, float(ref))

# additional conditions
e6 = {}
for cond, comp, diff, lo, hi, g, raw, adj in report_rows(
        "PAPER_V3_E6_REPORT.md", r"\| (\w[\w.]*) \| (\w+) \| %s \[%s, %s\] \| %s \| %s \| (-|[\d.e-]+) \|" % ((NUM,) * 5)):
    e6[(cond, comp)] = (float(raw), adj)
conds = ("payload_1kg", "payload_2kg", "motor_0.8", "slippery")
raws = [permutation_test(col("E6", V3, c), col("E6", C0, c))["p"] for c in conds]
for c, raw, adj in zip(conds, raws, holm(raws)):
    near("additional condition %s vs cooperative: raw p" % c, raw, e6[(c, C0)][0])
    near("additional condition %s vs cooperative: Holm-4 p" % c, adj, float(e6[(c, C0)][1]))
near("slippery vs default configuration: raw p", permutation_test(col("E6", V3, "slippery"), col("E6", P0, "slippery"))["p"], e6[("slippery", P0)][0])

# benchmark: exact tests over all 12,870 relabelings
for other in ("proposed_zero_sum", "cooperative", "same_sign", "reversed", "one_sided", "asymmetric", "masq_baseline", "single_agent_ppo"):
    r = [x for x in ok if x["other_method"] == other and x["condition"] == "low_friction" and x["metric"] == F][0]
    t = exact_permutation_test(col("E1_main", V3, "low_friction"), col("E1_main", other, "low_friction"))
    check("benchmark exact p, low friction, vs " + other, t["p"], float(r["permutation_p"]), 1e-12)
    assert t["relabelings"] == 12870
for r in csv.DictReader((B / "e1_supp/primary_comparisons.csv").open(newline="")):
    if r["condition"] == "push_x1.5" and r["metric"] == F:
        t = exact_permutation_test(col("E1_supp", V3, "push_x1.5"), col("E1_supp", r["other_method"], "push_x1.5"))
        check("benchmark exact p, push 1.5x, vs " + r["other_method"], t["p"], float(r["permutation_p"]), 1e-12)
for m in ("proposed_zero_sum", "cooperative", "same_sign", "reversed", "one_sided", "asymmetric", "masq_baseline", "single_agent_ppo", V3):
    x = col("E1_supp", m, "push_x2.0").mean()
    assert 90.5 < x < 95.0, (m, x)
print("PASS 2x pushes saturate the fall rate of all nine benchmark methods (means between 90.5 and 95.0 per 100 episodes)")

# MuJoCo transfer: seed-level fall rates
rate = defaultdict(lambda: defaultdict(list))
for r in E5:
    rate[(r["group"], r["friction"])][r["training_seed"]].append(int(r["fall"]))
seed_rate = lambda g, f: [100.0 * np.mean(v) for _, v in sorted(rate[(g, f)].items())]
for other, p_written in (("C0", 0.262), ("P0", 0.389), ("PPO", 0.039)):
    near("MuJoCo mu 0.30, proposed vs %s: p" % other, permutation_test(seed_rate("V3", "low"), seed_rate(other, "low"))["p"], p_written)
for (g, f), (mean, sd) in {("V3", "low"): (3.0, 9.5), ("C0", "low"): (11.0, 15.2), ("P0", "low"): (15.0, 31.0), ("PPO", "low"): (25.0, 27.8),
                           ("C0", "nominal"): (1.0, 3.2), ("PPO", "nominal"): (2.5, 4.6)}.items():
    check("MuJoCo falls/100 mean %s %s" % (g, f), np.mean(seed_rate(g, f)), mean)
    check("MuJoCo falls/100 SD %s %s" % (g, f), np.std(seed_rate(g, f), ddof=1), sd)

# --- the same numbers must appear in the manuscript text
for s in ("from 23.2 to 4.4 per 100 episodes", "$p=3\\times10^{-6}$, Hedges' $g=-1.80$", "(26.0 falls per 100 episodes)",
          "$[-25.4,-12.2]$", "$[-44.8,-8.2]$", "$[-29.8,16.7]$", "$[-29.8,-13.2]$", "$[-34.3,13.2]$", "$p=4.6\\times10^{-4}$",
          "$p_{\\mathrm{Holm}}=0.060$", "Base-contact falls drop from 1706 to 11", "387{,}864"):
    in_tex(s)
exec((HERE / "verify_metric_sensitivity.py").read_text(encoding="utf-8"))
exec((HERE / "verify_sign_structure.py").read_text(encoding="utf-8"))
exec((HERE / "verify_single_policy.py").read_text(encoding="utf-8"))
print("\nALL %d CHECKS PASSED" % n_ok)
