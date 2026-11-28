"""Manuscript figures, generated from per_seed_results.csv (exported read-only from the evaluation outputs).

Run:  python make_figures.py          (writes figs/fig_confirmatory.pdf, fig_friction_sweep.pdf, fig_ablation.pdf, fig_sign_structure.pdf)

Style: conventional journal figure. Serif type that matches the manuscript text, closed axes frame with inward ticks,
no background grid, black and two dark colors, error bars instead of shaded bands, and marker shape plus line style as
a second channel so that the series can be told apart in grayscale print.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "per_seed_results.csv"
FIGS = HERE.parent / "figs"

BLACK, BLUE, RED, GRAY = "#000000", "#1f4e9c", "#b3261e", "#6b6b6b"
PDF_META = {"CreationDate": None}  # no time stamp, so that an unchanged figure is an unchanged file

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "ytick.right": True,
    "xtick.top": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def load():
    data = defaultdict(dict)
    with DATA.open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["experiment"], r["group"], r["condition"])
            data[key][int(r["seed"])] = float(r["falls_per_100_episodes"])
    return data


def values(data, experiment, group, condition, seeds=None):
    d = data[(experiment, group, condition)]
    if seeds is None:
        seeds = sorted(d)
    missing = [s for s in seeds if s not in d]
    assert not missing, (experiment, group, condition, missing)
    return np.array([d[s] for s in seeds], dtype=float)


def boot_ci(x, n=10000, seed=20261126):
    """Percentile bootstrap 95% interval of the mean over training seeds."""
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def strip(ax, x0, y, selected, width=0.26, seed=7):
    """Per-seed values as open circles with a deterministic horizontal jitter."""
    rng = np.random.default_rng(seed + int(round(x0 * 10)))
    order = np.argsort(y)
    offs = np.zeros(len(y))
    offs[order] = np.linspace(-width, width, len(y))[rng.permutation(len(y))]
    ax.scatter(x0 + offs, y, s=13, facecolor="white" if not selected else BLUE, edgecolor=BLUE if selected else GRAY,
               linewidth=0.7, zorder=3, clip_on=False)


def mean_mark(ax, x0, y, half=0.34, fmt="%.1f"):
    m = float(np.mean(y))
    lo, hi = boot_ci(y)
    ax.errorbar([x0], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=BLACK, elinewidth=0.9, capsize=2.5,
                capthick=0.9, zorder=4)
    ax.plot([x0 - half, x0 + half], [m, m], color=BLACK, linewidth=1.3, zorder=5, solid_capstyle="butt")
    ax.annotate(fmt % m, (x0 + half, m), xytext=(2.5, 0), textcoords="offset points", va="center", ha="left",
                fontsize=8, color=BLACK, zorder=6)


def fig_confirmatory(data):
    groups = [("Proposed", "stage2", "V3_wide_angvel_kappa", True),
              ("Cooperative", "stage2", "C0_cooperative", False),
              ("Coop. +\nposture 1$\\times$", "E2", "C0_pose_1x", False),
              ("Coop. +\nposture 3$\\times$", "E2", "C0_pose_3x", False),
              ("Default\nconfig.", "stage2", "P0_default", False)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, (cond, title) in zip(axes, (("low_friction", "(a) Low friction ($\\mu=0.30$)"),
                                        ("push_x1.5", "(b) Pushes, $1.5\\times$"))):
        for i, (name, exp, group, selected) in enumerate(groups):
            y = values(data, exp, group, cond)
            strip(ax, i, y, selected)
            mean_mark(ax, i, y)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(groups) - 0.15)
        ax.set_ylim(-4, 100)
        ax.set_title(title, loc="left", pad=4)
    axes[0].set_ylabel("Falls per 100 episodes")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.91, bottom=0.17, wspace=0.05)
    fig.savefig(FIGS / "fig_confirmatory.pdf", metadata=PDF_META)
    plt.close(fig)


def fig_friction(data):
    mus = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    series = [("Proposed", "V3_wide_angvel_kappa", BLACK, "o", "-", BLACK, 0.0),
              ("Cooperative", "C0_cooperative", RED, "s", "--", "white", -0.004),
              ("Default configuration", "P0_default", BLUE, "^", "-.", "white", 0.004)]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for name, group, color, marker, ls, face, dx in series:
        means, los, his = [], [], []
        for mu in mus:
            if abs(mu - 0.30) < 1e-9:
                y = values(data, "stage2", group, "low_friction")
            else:
                y = values(data, "E3", group, "mu_%.2f" % mu)
            lo, hi = boot_ci(y)
            means.append(y.mean()); los.append(lo); his.append(hi)
        means, los, his = map(np.array, (means, los, his))
        ax.errorbar(np.array(mus) + dx, means, yerr=[means - los, his - means], color=color, linestyle=ls,
                    linewidth=1.0, marker=marker, markersize=4.5, markerfacecolor=face, markeredgecolor=color,
                    markeredgewidth=0.9, ecolor=color, elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=3,
                    label="%s ($n=%d$)" % (name, len(y)))
    ax.set_xticks(mus)
    ax.set_xticklabels(["%.2f" % m for m in mus])
    ax.set_xlim(0.125, 0.625)
    ax.set_ylim(-3, 100)
    ax.set_xlabel("Friction coefficient $\\mu$")
    ax.set_ylabel("Falls per 100 episodes")
    ax.legend(loc="upper right", frameon=False, handlelength=2.6, borderaxespad=0.4)
    fig.subplots_adjust(left=0.14, right=0.975, top=0.97, bottom=0.165)
    fig.savefig(FIGS / "fig_friction_sweep.pdf", metadata=PDF_META)
    plt.close(fig)


def fig_ablation(data):
    s10, s5 = list(range(201, 211)), list(range(201, 206))
    v3 = ("stage2", "V3_wide_angvel_kappa")
    panels = [
        ("(a) Posture weight $\\kappa$",
         [("0.2", ("E4", "A_kappa"), s10, False), ("0.3", ("E4", "S_k03"), s5, False),
          ("0.5", v3, s10, True), ("0.7", ("E4", "S_k07"), s5, False)]),
        ("(b) Orientation width $\\sigma_{\\mathrm{ori}}$",
         [("0.2", ("E4", "A_sigma"), s10, False), ("0.3", ("E4", "S_sig03"), s5, False),
          ("0.4", v3, s10, True), ("0.5", ("E4", "S_sig05"), s5, False)]),
        ("(c) Weight $w_\\omega$",
         [("0", ("E4", "A_angvel"), s10, False), ("0.25", v3, s10, True)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True, gridspec_kw=dict(width_ratios=[4, 4, 2.3]))
    for ax, (title, items) in zip(axes, panels):
        for i, (tick, (exp, group), seeds, selected) in enumerate(items):
            y = values(data, exp, group, "low_friction", seeds)
            strip(ax, i, y, selected, width=0.2)
            mean_mark(ax, i, y, half=0.28)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(["%s\n($n=%d$)" % (t, len(s)) for t, _, s, _ in items])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(items) - 0.1)
        ax.set_ylim(-3, 80)
        ax.set_title(title, loc="left", pad=4)
    axes[0].set_ylabel("Falls per 100 episodes\n(low friction)")
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.2, wspace=0.06)
    fig.savefig(FIGS / "fig_ablation.pdf", metadata=PDF_META)
    plt.close(fig)


def fig_sign_structure(data):
    """Six coefficient pairs with the auxiliary signal of the selected configuration, seeds 201-220."""
    groups = [("$(1,-1)$", "stage2", "V3_wide_angvel_kappa", True),
              ("$(1,1)$", "E8", "E8_same_sign", False),
              ("$(2,0)$", "E8", "E8_one_sided", False),
              ("$(0,0)$", "stage2", "C0_cooperative", False),
              ("$(-1,1)$", "E8", "E8_reversed", False),
              ("$(0,-2)$", "E8", "E8_swing_only", False)]
    names = ["Proposed", "Same sign", "Stance only", "Coop.", "Reversed", "Swing only"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)
    for ax, (cond, title) in zip(axes, (("low_friction", "(a) Low friction ($\\mu=0.30$)"),
                                        ("push_x1.5", "(b) Pushes, $1.5\\times$"))):
        for i, (tick, exp, group, selected) in enumerate(groups):
            y = values(data, exp, group, cond, list(range(201, 221)))
            strip(ax, i, y, selected, width=0.2)
            mean_mark(ax, i, y, half=0.27)
        ax.axvline(2.5, color=GRAY, linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)
        ax.text(1.0, 103.5, "$c_{\\mathrm{st}}>0$", ha="center", va="center", fontsize=8.5)
        ax.text(4.0, 103.5, "$c_{\\mathrm{st}}\\leq 0$", ha="center", va="center", fontsize=8.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(["%s\n%s" % (n, g[0]) for n, g in zip(names, groups)], fontsize=7.6)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(groups) - 0.1)
        ax.set_ylim(-4, 109)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, loc="left", pad=4)
    axes[0].set_ylabel("Falls per 100 episodes")
    fig.text(0.535, 0.015, "Allocation and coefficient pair $(c_{\\mathrm{st}},c_{\\mathrm{sw}})$", ha="center", va="bottom",
             fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.915, bottom=0.2, wspace=0.05)
    fig.savefig(FIGS / "fig_sign_structure.pdf", metadata=PDF_META)
    plt.close(fig)


if __name__ == "__main__":
    d = load()
    fig_confirmatory(d)
    fig_friction(d)
    fig_ablation(d)
    fig_sign_structure(d)
    print("figures written to", FIGS)
