"""LaTeX tables for the manuscript, computed from per_seed_results.csv and the E1/E5 analysis CSVs.

Means, sample SDs, mean differences, Welch confidence intervals and Hedges g are computed here from the per-seed
values (stats_local.py). Permutation p values are taken from the analysis reports (constants below, source noted);
verify_claims.py recomputes them independently.

Run: python gen_tables.py   (writes tables/*.tex)
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stats_local import effect_estimates

HERE = Path(__file__).resolve().parent
B = HERE / "bundle_dl" / "bundle"
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)

rows = list(csv.DictReader((HERE / "per_seed_results.csv").open(newline="")))
D = defaultdict(dict)
for r in rows:
    D[(r["experiment"], r["group"], r["condition"])][int(r["seed"])] = r


def col(exp, group, cond, key="falls_per_100_episodes", seeds=None):
    d = D[(exp, group, cond)]
    seeds = sorted(d) if seeds is None else seeds
    return np.array([float(d[s][key]) for s in seeds])


def ms(x, fmt="%.1f"):
    return "\\msd{%s}{%s}" % (fmt % np.mean(x), fmt % np.std(x, ddof=1))


def sci(p):
    if p >= 0.001:
        return ("%.3f" % p) if p < 0.1 else ("%.2f" % p)
    m, e = ("%.1e" % p).split("e")
    return "%s\\times10^{%d}" % (m, int(e))


def write(name, text):
    (OUT / (name + ".tex")).write_text(text.strip() + "\n", encoding="utf-8")
    print("wrote", name)


V3, C0, P0 = "V3_wide_angvel_kappa", "C0_cooperative", "P0_default"
NOTE = "\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize %s\\end{minipage}"
HEAD = "\\centering\\renewcommand{\\baselinestretch}{1}\\small\n\\setlength{\\tabcolsep}{%dpt}\\renewcommand{\\arraystretch}{1.05}"

# ---------------------------------------------------------------- stage 1 (selection)
s1 = [("Default configuration", P0, "0.2", "0.2", "0", "0.0015"),
      ("Candidate A", "V1_wide", "0.2", "0.4", "0", "0.0015"),
      ("Candidate B", "V2_wide_angvel", "0.2", "0.4", "0.25", "0.0015"),
      ("Candidate C (selected)", V3, "0.5", "0.4", "0.25", "0.0015"),
      ("Candidate D", "V4_wide_angvel_scale", "0.2", "0.4", "0.25", "0.006"),
      ("Cooperative", C0, "--", "--", "--", "--")]
body = []
for name, g, k, sg, w, sc in s1:
    lf, pu = col("stage1", g, "low_friction"), col("stage1", g, "push_x1.5")
    tr = col("stage1", g, "nominal", "velocity_tracking_error")
    body.append("%s & %s & %s & %s & %s & %s & %s & %.1f & %s\\\\" % (
        name, k, sg, w, sc, ms(lf), ms(pu), np.mean(lf + pu), ms(tr, "%.3f")))
assert abs(np.mean(col("stage1", V3, "low_friction")) - 5.3916) < 1e-3
write("tab_selection", """
\\begin{table}[pos=!htbp]
%s
\\caption{Exploratory selection of the auxiliary-signal configuration (four training seeds, 101--104, per row). Candidate~C has the lowest selection score and is the configuration used in the rest of the paper. Values are mean $\\pm$ sample standard deviation across seeds.}
\\label{tab:selection}
\\begin{tabular}{@{}lccccrrrr@{}}
\\toprule
 & & & & & \\multicolumn{2}{c}{Falls per 100 episodes $\\downarrow$} & & \\\\\\cmidrule(lr){6-7}
Configuration & $\\kappa$ & $\\sigma_{\\mathrm{ori}}$ & $w_\\omega$ & $q_{\\mathrm{scale}}$ & Low friction & Push $1.5\\times$ & Score $\\downarrow$ & \\makecell{Nominal\\\\$E_v$ (m/s)}\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 3, "\n".join(body), NOTE % "The score is the mean over seeds of the low-friction and push fall rates added per seed. A configuration was eligible only if its mean nominal tracking error $E_v$ did not exceed 1.15 times that of the cooperative baseline; all five were eligible. The cooperative baseline does not use the auxiliary signal."))

# ---------------------------------------------------------------- confirmatory descriptive
groups = [("Proposed", "stage2", V3), ("Cooperative", "stage2", C0), ("Cooperative + posture $1\\times$", "E2", "C0_pose_1x"),
          ("Cooperative + posture $3\\times$", "E2", "C0_pose_3x"), ("Default configuration", "stage2", P0)]
body = []
for name, e, g in groups:
    n = len(col(e, g, "low_friction"))
    body.append("%s & %d & %s & %s & %s & %s & %s\\\\" % (
        name, n, ms(col(e, g, "low_friction")), ms(col(e, g, "push_x1.5")),
        ms(col(e, g, "nominal", "velocity_tracking_error"), "%.3f"),
        ms(col(e, g, "low_friction", "velocity_tracking_error"), "%.3f"),
        ms(col(e, g, "push_x1.5", "velocity_tracking_error"), "%.3f")))
assert abs(np.mean(col("stage2", V3, "low_friction")) - 4.44399) < 1e-4
assert abs(np.mean(col("stage2", C0, "low_friction")) - 23.2068) < 1e-3
assert abs(np.mean(col("E2", "C0_pose_1x", "low_friction")) - 26.0) < 0.05
write("tab_descriptive", """
\\begin{table}[pos=!htbp]
%s
\\caption{Confirmatory runs and cooperative posture-shaping controls: fall rate and velocity-tracking error $E_v$ by test condition. The proposed method has the lowest fall rate on low-friction ground; no method fell on nominal ground except one $3\\times$-control policy. Values are mean $\\pm$ sample standard deviation across training seeds.}
\\label{tab:descriptive}
\\begin{tabular}{@{}lcrrccc@{}}
\\toprule
 & & \\multicolumn{2}{c}{Falls per 100 episodes $\\downarrow$} & \\multicolumn{3}{c}{$E_v$ (m/s) $\\downarrow$}\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}
Method & $n$ & Low friction & Push $1.5\\times$ & Nominal & Low friction & Push $1.5\\times$\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 4, "\n".join(body), NOTE % "$n$ is the number of independently trained policies. Seeds: 201--220 ($n=20$), 201--212 ($n=12$), 201--210 ($n=10$). Each policy is evaluated in 512 parallel environments for 1500 steps."))

# ---------------------------------------------------------------- hypothesis tests
# p values: STAGE2_REPORT.md (H1-H3) and PAPER_V3_E2_REPORT.md (H4, H5). Differences, intervals and g: from the data.
H = [("H1", "Low friction", "Cooperative", ("stage2", C0), "low_friction", 2.999997e-06, None, "Yes"),
     ("H2", "Push $1.5\\times$", "Cooperative", ("stage2", C0), "push_x1.5", 0.56930243, 0.569302, "No"),
     ("H3", "Low friction", "Default configuration", ("stage2", P0), "low_friction", 4.8999951e-05, 9.79999e-05, "Yes"),
     ("H4", "Low friction", "Coop.\\ + posture $1\\times$", ("E2", "C0_pose_1x"), "low_friction", 6e-06, None, "Yes"),
     ("H5", "Push $1.5\\times$", "Coop.\\ + posture $1\\times$", ("E2", "C0_pose_1x"), "push_x1.5", 0.371, None, "No"),
     # H10: p from PAPER_V3_E9_REPORT.md / paper_v3_e9_analysis.json
     ("H10", "Low friction", "Matched single policy", ("E9", "E9_single_matched"), "low_friction", 0.02469197530802469, None, "Yes")]
body = []
for h, cond, comp, (exp, group), key, p, ph, sup in H:
    a, b = col("stage2", V3, key), col(exp, group, key)
    e = effect_estimates(a, b)
    assert (sup == "Yes") == ((ph if ph is not None else p) < 0.05 and e["difference"] < 0), h
    body.append("%s & %s & %s & %d/%d & $%.1f$ & $[%.1f,\\,%.1f]$ & $%.2f$ & $%s$ & %s & %s\\\\" % (
        h, cond, comp, len(a), len(b), e["difference"], e["ci"][0], e["ci"][1], e["g"], sci(p),
        ("$%s$" % sci(ph)) if ph else "--", sup))
write("tab_hypotheses", """
\\begin{table}[pos=!htbp]
%s
\\caption{Pre-specified tests on falls per 100 episodes. The low-friction comparisons with cooperative training (H1, H4), with the default configuration (H3), and with a single policy matched in objective, budget, and parameter count (H10) are supported. The two push comparisons (H2, H5) are not. H6--H9 are reported in Table~\\ref{tab:sign_structure}. $\\Delta$ is the proposed method's mean minus the comparator's mean, so negative values favor the proposed method.}
\\label{tab:hypotheses}
\\begin{tabular}{@{}lllcrcrccc@{}}
\\toprule
 & Condition & Comparator & $n$ & $\\Delta$ & 95\\%% CI & $g$ & $p$ & $p_{\\mathrm{Holm}}$ & Supported\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 3, "\n".join(body), NOTE % "$n$: proposed/comparator training seeds. Two-sided permutation tests with $10^6$ label permutations; Welch 95\\% confidence intervals; $g$ is Hedges' $g$. H1 and H4 are primary and unadjusted; H2 and H3 form a Holm family of size two; H5 is secondary and unadjusted. H4 and H5 were specified after the outcome of H1--H3 was known and before the control policies were trained. H10 is a single unadjusted test, specified after the outcomes of H1--H9 were known and before the single policies were trained."))

# ---------------------------------------------------------------- friction sweep (Holm p from PAPER_V3_E3_REPORT.md)
E3P = {0.15: (1.2e-05, 8.4e-05), 0.20: (1.2e-05, 6.4e-05), 0.25: (2e-05, 5.4e-05), 0.40: (0.0241, 0.128),
       0.50: (0.0587, 1.0), 0.60: (1.0, 1.0)}
body = []
for mu in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60):
    def c(g):
        return col("stage2", g, "low_friction") if mu == 0.30 else col("E3", g, "mu_%.2f" % mu)
    if mu == 0.30:
        pc, pp = "(H1)", "(H3)"
    else:
        pc, pp = ["$%s$" % sci(p) if p < 1 else "$1$" for p in E3P[mu]]
    body.append("%.2f & %s & %s & %s & %s & %s\\\\" % (mu, ms(c(V3)), ms(c(C0)), ms(c(P0)), pc, pp))
assert abs(np.mean(col("E3", V3, "mu_0.15")) - 32.5) < 0.06 and abs(np.mean(col("E3", C0, "mu_0.25")) - 51.0) < 0.06
write("tab_friction", """
\\begin{table}[pos=!htbp]
%s
\\caption{Falls per 100 episodes as a function of the friction coefficient $\\mu$ (exploratory). The proposed method has the lowest mean at every $\\mu\\le0.40$, and the differences from both comparators at $\\mu\\le0.25$ remain after Holm adjustment. Values are mean $\\pm$ sample standard deviation across training seeds.}
\\label{tab:friction}
\\begin{tabular}{@{}crrrcc@{}}
\\toprule
 & & & & \\multicolumn{2}{c}{$p_{\\mathrm{Holm}}$, proposed vs.}\\\\\\cmidrule(lr){5-6}
$\\mu$ & Proposed ($n=20$) & Cooperative ($n=20$) & Default ($n=12$) & Cooperative & Default\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 5, "\n".join(body), NOTE % "The row $\\mu=0.30$ repeats the confirmatory evaluation (Table~\\ref{tab:hypotheses}) and is not part of the Holm family, which contains the other 12 tests."))

# ---------------------------------------------------------------- additional conditions (Holm p from PAPER_V3_E6_REPORT.md)
E6 = [("Payload $+1$~kg", "payload_1kg", "$1$"), ("Payload $+2$~kg", "payload_2kg", "$0.46$"),
      ("Motor strength $\\times0.8$", "motor_0.8", "$0.022$"), ("Slippery ground", "slippery", "$4\\times10^{-6}$")]
body = []
for name, cnd, p in E6:
    body.append("%s & %s & %s & %s & %s & %.3f & %.3f & %.3f\\\\" % (
        name, ms(col("E6", V3, cnd), "%.2f"), ms(col("E6", C0, cnd), "%.2f"), ms(col("E6", P0, cnd), "%.2f"), p,
        np.mean(col("E6", V3, cnd, "velocity_tracking_error")), np.mean(col("E6", C0, cnd, "velocity_tracking_error")),
        np.mean(col("E6", P0, cnd, "velocity_tracking_error"))))
assert abs(np.mean(col("E6", C0, "motor_0.8")) - 18.65) < 0.01 and abs(np.mean(col("E6", V3, "slippery")) - 26.31) < 0.01
write("tab_robustness", """
\\begin{table}[pos=!htbp]
%s
\\caption{Additional test conditions applied to the confirmatory checkpoints (exploratory). The proposed method falls less than the cooperative baseline with weakened motors and on slippery ground; added payload causes almost no falls for any method. Fall rates are mean $\\pm$ sample standard deviation across training seeds; $E_v$ is the mean.}
\\label{tab:robustness}
\\begin{tabular}{@{}lrrrcccc@{}}
\\toprule
 & \\multicolumn{3}{c}{Falls per 100 episodes $\\downarrow$} & & \\multicolumn{3}{c}{$E_v$ (m/s) $\\downarrow$}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}
Condition & Proposed & Cooperative & Default & $p_{\\mathrm{Holm}}$ & Prop. & Coop. & Def.\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 4, "\n".join(body), NOTE % "$p_{\\mathrm{Holm}}$: proposed vs.\\ cooperative on fall rate, Holm-adjusted over the four conditions. Slippery ground: ground friction $0.15$, with the friction of each robot's collision shapes drawn once from $U(0.15,0.30)$. $n=20$, 20, and 12 seeds."))

# ---------------------------------------------------------------- benchmark, seeds 1-8
def e1(path):
    out = {}
    for r in csv.DictReader((B / path).open(newline="")):
        if r["mean"] and r["std"]:
            out[(r["method"], r["condition"], r["metric"])] = (float(r["mean"]), float(r["std"]))
    return out


M, S = e1("e1_main/descriptive_statistics.csv"), e1("e1_supp/descriptive_statistics.csv")
names = [("Proposed (selected configuration)", V3, "$+q$", "$-q$"), ("Default configuration", "proposed_zero_sum", "$+q$", "$-q$"),
         ("Cooperative", "cooperative", "0", "0"), ("Same sign", "same_sign", "$+q$", "$+q$"),
         ("Reversed", "reversed", "$-q$", "$+q$"), ("Stance only", "one_sided", "$+2q$", "0"),
         ("Asymmetric", "asymmetric", "$+\\tfrac43q$", "$-\\tfrac23q$"),
         ("Leg-based (four agents)", "masq_baseline", "--", "--"), ("Single-agent PPO", "single_agent_ppo", "--", "--")]
body = []
for name, m, a, b in names:
    cells = []
    # every cell is computed from the per-seed values and must agree with the analysis output of the benchmark
    for exp, cond, key, ref, fmt in (("E1_main", "low_friction", "falls_per_100_episodes", M, "%.1f"),
                                     ("E1_supp", "push_x1.5", "falls_per_100_episodes", S, "%.1f"),
                                     ("E1_main", "nominal", "velocity_tracking_error", M, "%.3f"),
                                     ("E1_main", "push_disturbance", "velocity_tracking_error", M, "%.3f")):
        x = col(exp, m, cond, key)
        assert len(x) == 8, (m, cond, len(x))
        mean, sd = ref[(m, cond, key)]
        assert abs(np.mean(x) - mean) < 1e-9 and abs(np.std(x, ddof=1) - sd) < 1e-9, (m, cond, key)
        cells.append(ms(x, fmt))
    body.append("%s & %s & %s & %s\\\\" % (name, a, b, " & ".join(cells)))
    if m == "proposed_zero_sum":
        body.append("\\addlinespace[2pt]")
write("tab_benchmark", """
\\begin{table}[pos=!htbp]
%s
\\caption{Benchmark against alternative allocations and baselines (eight training seeds, 1--8, per method; exploratory). All alternative allocations use the auxiliary-signal parameters of the default configuration (Table~\\ref{tab:sign_structure} reports them with the selected configuration and 20 seeds). No difference in fall rate between the proposed method and another method remains after Holm adjustment. Values are mean $\\pm$ sample standard deviation across seeds.}
\\label{tab:benchmark}
\\begin{tabular}{@{}lccrrcc@{}}
\\toprule
 & \\multicolumn{2}{c}{Auxiliary term} & \\multicolumn{2}{c}{Falls per 100 episodes $\\downarrow$} & \\multicolumn{2}{c}{$E_v$ (m/s) $\\downarrow$}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}
Method & Stance & Swing & Low friction & Push $1.5\\times$ & Nominal & Push $1\\times$\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 4, "\n".join(body), NOTE % "No policy fell on nominal ground or under $1\\times$ pushes except one leg-based policy. The stance-only allocation gives $2q_t$ to the stance policy so that the difference between the two role rewards equals that of the proposed allocation."))

# ---------------------------------------------------------------- ablation / sensitivity (p from PAPER_V3_E4_REPORT.md)
s10, s5 = list(range(201, 211)), list(range(201, 206))
A = [("Selected configuration", "stage2", V3, s10, "0.5", "0.4", "0.25", "--"),
     ("\\quad $\\kappa$ reverted", "E4", "A_kappa", s10, "0.2", "0.4", "0.25", "0.020"),
     ("\\quad $\\sigma_{\\mathrm{ori}}$ reverted", "E4", "A_sigma", s10, "0.5", "0.2", "0.25", "0.35"),
     ("\\quad $w_\\omega$ reverted", "E4", "A_angvel", s10, "0.5", "0.4", "0", "0.63"),
     None,
     ("Selected configuration", "stage2", V3, s5, "0.5", "0.4", "0.25", "--"),
     ("\\quad $\\kappa=0.3$", "E4", "S_k03", s5, "0.3", "0.4", "0.25", "0.18"),
     ("\\quad $\\kappa=0.7$", "E4", "S_k07", s5, "0.7", "0.4", "0.25", "0.56"),
     ("\\quad $\\sigma_{\\mathrm{ori}}=0.3$", "E4", "S_sig03", s5, "0.5", "0.3", "0.25", "0.65"),
     ("\\quad $\\sigma_{\\mathrm{ori}}=0.5$", "E4", "S_sig05", s5, "0.5", "0.5", "0.25", "0.60")]
body = []
for a in A:
    if a is None:
        body.append("\\addlinespace[3pt]")
        continue
    name, e, g, seeds, k, sg, w, p = a
    body.append("%s & %d & %s & %s & %s & %s & %s & %s & %.3f\\\\" % (
        name, len(seeds), k, sg, w, ms(col(e, g, "low_friction", seeds=seeds)), p if p == "--" else "$%s$" % p,
        ms(col(e, g, "push_x1.5", seeds=seeds)), np.mean(col(e, g, "nominal", "velocity_tracking_error", seeds=seeds))))
assert abs(np.mean(col("E4", "A_kappa", "low_friction", seeds=s10)) - 19.64) < 0.01
assert abs(np.mean(col("stage2", V3, "low_friction", seeds=s10)) - 6.71) < 0.01
write("tab_ablation", """
\\begin{table}[pos=!htbp]
%s
\\caption{Ablation and sensitivity of the auxiliary-signal parameters (exploratory). Reverting the posture weight $\\kappa$ to $0.2$ raises the low-friction fall rate from 6.7 to 19.6 per 100 episodes; reverting $\\sigma_{\\mathrm{ori}}$ or $w_\\omega$ changes it little. Each variant is compared with the selected configuration trained with the same seeds. Values are mean $\\pm$ sample standard deviation across seeds.}
\\label{tab:ablation}
\\begin{tabular}{@{}lccccrcrc@{}}
\\toprule
 & & & & & \\multicolumn{2}{c}{Low friction} & Push $1.5\\times$ & Nominal\\\\\\cmidrule(lr){6-7}
Variant & $n$ & $\\kappa$ & $\\sigma_{\\mathrm{ori}}$ & $w_\\omega$ & Falls $\\downarrow$ & $p$ & Falls $\\downarrow$ & $E_v$ (m/s)\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 4, "\n".join(body), NOTE % "Falls are per 100 episodes. $p$: unadjusted two-sided permutation test against the selected configuration on the same seeds (201--210 for the ablations, 201--205 for the sensitivity settings). Holm adjustment over the three ablation tests gives $p=0.060$ for $\\kappa$ and $0.70$ for the other two."))

# ---------------------------------------------------------------- fall causes
body = []
tot = {}
for name, e, g in (("Proposed", "stage2", V3), ("Cooperative", "stage2", C0), ("Cooperative + posture $1\\times$", "E2", "C0_pose_1x"),
                   ("Default configuration", "stage2", P0)):
    cells = []
    for cnd in ("low_friction", "push_x1.5"):
        k = lambda key: int(round(col(e, g, cnd, key).sum()))
        falls, roll, pitch, contact = k("term_fall_count"), k("term_negative_roll_count") + k("term_positive_roll_count"), k("term_pitch_count"), k("term_contact_count")
        tot[(g, cnd)] = (falls, roll, pitch, contact)
        cells += ["%d" % falls, "%d" % roll, "%d" % pitch, "%d" % contact]
    body.append("%s & %d & %s\\\\" % (name, len(col(e, g, "low_friction")), " & ".join(cells)))
assert tot[(V3, "low_friction")] == (543, 532, 0, 11), tot[(V3, "low_friction")]
assert tot[(C0, "low_friction")] == (3449, 1749, 1, 1706), tot[(C0, "low_friction")]
write("tab_fallcauses", """
\\begin{table}[pos=!htbp]
%s
\\caption{Termination causes of the falls, summed over training seeds. On low-friction ground the cooperative policies fall by excessive roll and by base contact in nearly equal numbers, whereas base-contact falls are almost absent for the proposed method (11 of 543).}
\\label{tab:fallcauses}
\\begin{tabular}{@{}lcrrrrrrrr@{}}
\\toprule
 & & \\multicolumn{4}{c}{Low friction} & \\multicolumn{4}{c}{Push $1.5\\times$}\\\\\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}
Method & $n$ & Falls & Roll & Pitch & Contact & Falls & Roll & Pitch & Contact\\\\\\midrule
%s
\\bottomrule\\end{tabular}
%s
\\end{table}
""" % (HEAD % 4, "\n".join(body), NOTE % "Roll: $|\\text{roll}|>0.8$~rad. Pitch: $|\\text{pitch}|>1.0$~rad. Contact: contact force above 1~N on the base. A fall can satisfy more than one criterion at the same step, so the causes can add to slightly more than the number of falls. Totals are not normalized by the number of seeds $n$."))

# ---------------------------------------------------------------- MuJoCo
ep = list(csv.DictReader((B / "e5" / "e5_all_episodes.csv").open(newline="")))
print("E5 columns:", list(ep[0].keys()))

import gen_metric_sensitivity  # noqa: E402,F401  (writes tab_metric_sensitivity)
import gen_sign_structure  # noqa: E402,F401  (writes tab_sign_structure)
