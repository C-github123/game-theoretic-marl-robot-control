"""Table: the pre-specified low-friction comparisons under alternative fall endpoints (exploratory, post hoc).

Input: alt_metrics_per_seed.csv, one row per trained policy and test condition, aggregated from the stored per-episode
records of the confirmatory runs and the posture-shaping controls. Columns used: falls per 100 episodes, falls per
simulated robot-minute, fraction of the 512 environments without a fall in 30 s, mean time to the first fall capped at
30 s. Imported by gen_tables.py.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from stats_local import effect_estimates, permutation_test

HERE = Path(__file__).resolve().parent
V3, C0, P0, C1 = "V3_wide_angvel_kappa", "C0_cooperative", "P0_default", "C0_pose_1x"
ENDPOINTS = [  # column, label in the table, format
    ("falls_per_100_ep", "Falls per 100 episodes $\\downarrow$", "%.1f"),
    ("falls_per_min", "Falls per robot-minute $\\downarrow$", "%.2f"),
    ("fail_30s_pct", "Environments with a fall (\\%) $\\downarrow$", "%.1f"),
    ("rmst_seconds", "Time to first fall (s) $\\uparrow$", "%.1f"),
]
COMPARATORS = [("H1", C0), ("H4", C1), ("H3", P0)]


def load():
    data = defaultdict(dict)
    with (HERE / "alt_metrics_per_seed.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            row = {k: float(v) for k, v in r.items() if k not in ("group", "scenario")}
            row["fail_30s_pct"] = 100.0 * (1.0 - row["success_30s"])
            data[(r["group"], r["scenario"])][int(r["seed"])] = row
    return data


def values(data, group, scenario, column):
    d = data[(group, scenario)]
    return np.array([d[s][column] for s in sorted(d)])


def sci(p):
    if p >= 0.001:
        return ("%.3f" % p) if p < 0.1 else ("%.2f" % p)
    m, e = ("%.1e" % p).split("e")
    return "%s\\times10^{%d}" % (m, int(e))


def main():
    data = load()
    body = []
    for column, label, fmt in ENDPOINTS:
        a = values(data, V3, "low_friction", column)
        assert len(a) == 20
        cells = ["\\msd{%s}{%s}" % (fmt % a.mean(), fmt % a.std(ddof=1))]
        for _, group in COMPARATORS:
            b = values(data, group, "low_friction", column)
            assert len(b) == (12 if group == P0 else 20)
            p = permutation_test(a, b)["p"]
            e = effect_estimates(a, b)
            better = e["difference"] > 0 if column == "rmst_seconds" else e["difference"] < 0
            assert better and p < 1e-4, (column, group, p)
            cells += ["\\msd{%s}{%s}" % (fmt % b.mean(), fmt % b.std(ddof=1)), "$%s$" % sci(p)]
        body.append("%s & %s\\\\" % (label, " & ".join(cells)))
    text = """\\begin{table}[pos=!htbp]
\\centering\\renewcommand{\\baselinestretch}{1}\\small
\\setlength{\\tabcolsep}{2.4pt}\\renewcommand{\\arraystretch}{1.05}
\\caption{Low-friction comparisons of H1, H4, and H3 under alternative fall endpoints (exploratory, not pre-specified). The proposed method is better than each comparator on every endpoint. Values are mean $\\pm$ sample standard deviation across training seeds.}
\\label{tab:metric_sensitivity}
\\begin{tabular}{@{}lccccccc@{}}
\\toprule
 & Proposed & \\multicolumn{2}{c}{Cooperative (H1)} & \\multicolumn{2}{c}{Posture control $1\\times$ (H4)} & \\multicolumn{2}{c}{Default configuration (H3)}\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}
Endpoint & & Value & $p$ & Value & $p$ & Value & $p$\\\\\\midrule
%s
\\bottomrule\\end{tabular}
\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize $p$ is the unadjusted two-sided permutation test against the proposed method ($10^6$ relabelings). Seeds 201--220 ($n=20$) for the proposed method, the cooperative baseline, and the posture control, and 201--212 ($n=12$) for the default configuration. The first row is the primary metric of Table~\\ref{tab:hypotheses}. A robot-minute is one minute of simulated time of one robot. The third row is the percentage of the 512 environments in which the robot fell at least once within the 30~s horizon. The fourth row is the time to the first fall in each environment, capped at 30~s and averaged over environments.\\end{minipage}
\\end{table}
""" % "\n".join(body)
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "tab_metric_sensitivity.tex").write_text(text, encoding="utf-8")
    print("wrote tab_metric_sensitivity")


main()
