"""Table: sign structure of the allocation at the selected configuration (H6-H9, confirmatory).

Input: per_seed_results.csv (experiment "E8": four coefficient pairs, seeds 201-220, trained with the auxiliary signal
of the selected configuration) and the stage-2 runs of the proposed method and of the cooperative baseline.
Every test is recomputed here and must equal the analysis output of the experiment (paper_v3_e8_analysis.json).
Imported by gen_tables.py.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stats_local import effect_estimates, holm, permutation_test

HERE = Path(__file__).resolve().parent
V3, C0 = ("stage2", "V3_wide_angvel_kappa"), ("stage2", "C0_cooperative")
MARGIN = 9.38  # comparability margin of the analysis plan, falls per 100 episodes
# label, hypothesis, (experiment, group), (stance coefficient, swing coefficient)
VARIANTS = [("Same sign", "H6", ("E8", "E8_same_sign"), ("1", "1")),
            ("Stance only", "H8", ("E8", "E8_one_sided"), ("2", "0")),
            ("Reversed", "H7", ("E8", "E8_reversed"), ("-1", "1")),
            ("Swing only", "H9", ("E8", "E8_swing_only"), ("0", "-2"))]


def load():
    data = defaultdict(dict)
    with (HERE / "per_seed_results.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            data[(r["experiment"], r["group"], r["condition"])][int(r["seed"])] = r
    return data


def values(data, group, condition, key="falls_per_100_episodes"):
    d = data[group + (condition,)]
    assert sorted(d) == list(range(201, 221)), (group, condition, sorted(d))
    return np.array([float(d[s][key]) for s in sorted(d)])


def tests(data):
    """The four pre-specified comparisons, in the order of VARIANTS, with Holm adjustment over the family of four."""
    a = values(data, V3, "low_friction")
    out = []
    for label, hyp, group, coef in VARIANTS:
        b = values(data, group, "low_friction")
        t = dict(permutation_test(a, b), **effect_estimates(a, b))
        t.update(label=label, hyp=hyp, group=group, coef=coef, mean=b.mean(), sd=b.std(ddof=1))
        out.append(t)
    for t, adj in zip(out, holm([t["p"] for t in out])):
        t["holm"] = adj
        t["supported"] = adj < 0.05 and t["difference"] < 0
        t["comparable"] = (not t["supported"]) and -MARGIN <= t["ci"][0] and t["ci"][1] <= MARGIN
    return out


def sci(p):
    if p >= 0.9995:
        return "1"
    if p >= 0.001:
        return ("%.3f" % p) if p < 0.1 else ("%.2f" % p)
    m, e = ("%.1e" % p).split("e")
    return "%s\\times10^{%d}" % (m, int(e))


def ms(x, fmt="%.1f"):
    return "\\msd{%s}{%s}" % (fmt % np.mean(x), fmt % np.std(x, ddof=1))


def main():
    data = load()
    result = tests(data)
    reference = {t["hyp"]: t for t in json.loads(
        (HERE / "bundle_dl" / "bundle" / "reports" / "paper_v3_e8_analysis.json").read_text(encoding="utf-8"))["primary"]}
    for t in result:
        r = reference[t["hyp"]]
        assert r["variant"] == t["group"][1] and t["b_extreme"] == r["b_extreme"], t["hyp"]
        assert abs(t["p"] - r["p"]) < 1e-12 and abs(t["holm"] - r["holm4"]) < 1e-12, t["hyp"]
        assert abs(t["difference"] - r["difference"]) < 1e-9 and abs(t["g"] - r["hedges_g"]) < 1e-9, t["hyp"]
        assert t["supported"] == r["supported"] and t["comparable"] == (r["wording"] == "comparable"), t["hyp"]

    def row(label, coef, group, test, hyp):
        cells = [label, "$(%s,%s)$" % coef, ms(values(data, group, "low_friction"))]
        if test is None:
            cells += ["--", "--", "--", "--", "--"]
        else:
            cells += [hyp, "$%.1f$" % test["difference"], "$[%.1f,\\,%.1f]$" % tuple(test["ci"]), "$%.2f$" % test["g"],
                      "$%s$" % sci(test["holm"])]
        cells += [ms(values(data, group, "push_x1.5")),
                  ms(values(data, group, "nominal", "velocity_tracking_error"), "%.3f")]
        return " & ".join(cells) + "\\\\"

    h1 = dict(permutation_test(values(data, V3, "low_friction"), values(data, C0, "low_friction")),
              **effect_estimates(values(data, V3, "low_friction"), values(data, C0, "low_friction")))
    h1["holm"] = h1["p"]  # H1 is a single unadjusted test of an earlier plan
    body = [row("Proposed", ("1", "-1"), V3, None, None)]
    body += [row(t["label"], t["coef"], t["group"], t, t["hyp"]) for t in result[:2]]
    body.append("\\addlinespace[3pt]")
    body.append(row("Cooperative", ("0", "0"), C0, h1, "H1"))
    body += [row(t["label"], t["coef"], t["group"], t, t["hyp"]) for t in result[2:]]
    text = """\\begin{table}[pos=!htbp]
\\centering\\renewcommand{\\baselinestretch}{1}\\small
\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.05}
\\caption{Sign structure of the allocation at the selected configuration (H6--H9, 20 training seeds per allocation). The three allocations with a positive stance coefficient have similar low-friction fall rates, and the three with a zero or negative stance coefficient fall about as often as the cooperative baseline or more often. $\\Delta$ is the mean of the proposed allocation minus the mean of the row. Values are mean $\\pm$ sample standard deviation across training seeds.}
\\label{tab:sign_structure}
\\begin{tabular}{@{}lcrcrcrcrc@{}}
\\toprule
 & & \\multicolumn{6}{c}{Low friction, falls per 100 episodes $\\downarrow$} & Push $1.5\\times$ & Nominal\\\\\\cmidrule(lr){3-8}
Allocation & $(c_{\\mathrm{st}},c_{\\mathrm{sw}})$ & Falls & Test & $\\Delta$ & 95\\%% CI & $g$ & $p_{\\mathrm{Holm}}$ & Falls $\\downarrow$ & $E_v$ (m/s) $\\downarrow$\\\\\\midrule
%s
\\bottomrule\\end{tabular}
\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize All rows use the auxiliary signal of the selected configuration and seeds 201--220. The proposed and cooperative rows are the confirmatory runs of Table~\\ref{tab:descriptive}. H6--H9 form one Holm family of four two-sided permutation tests ($10^6$ relabelings). The $p$ value of H1 is unadjusted and repeats Table~\\ref{tab:hypotheses}. Welch 95\\%% confidence intervals, and $g$ is Hedges' $g$. The push and nominal columns are secondary outcomes.\\end{minipage}
\\end{table}
""" % "\n".join(body)
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "tab_sign_structure.tex").write_text(text, encoding="utf-8")
    print("wrote tab_sign_structure")


main()
