#!/usr/bin/env python3
"""Plot role-gap stabilization from two TensorBoard runs."""

import os
import argparse

try:
    import numpy.typing as npt

    if not hasattr(npt, "NDArray"):
        class _NDArrayCompat:
            def __class_getitem__(cls, item):
                return object

        npt.NDArray = _NDArrayCompat
except Exception:
    pass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_scalar_from_run(run_dir, tag_candidates):
    event_acc = EventAccumulator(run_dir)
    event_acc.Reload()

    tags = event_acc.Tags().get("scalars", [])
    selected_tag = None

    for cand in tag_candidates:
        for tag in tags:
            if cand in tag:
                selected_tag = tag
                break
        if selected_tag is not None:
            break

    if selected_tag is None:
        print(f"\nAvailable scalar tags in {run_dir}:")
        for tag in tags:
            print("  ", tag)
        raise ValueError(f"No matching tag found. Tried: {tag_candidates}")

    events = event_acc.Scalars(selected_tag)
    steps = np.array([e.step for e in events], dtype=float)
    values = np.array([e.value for e in events], dtype=float)

    order = np.argsort(steps)
    return steps[order], values[order], selected_tag


def rolling_mean(x, window):
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


def rolling_std(x, window):
    std = np.full_like(x, np.nan, dtype=float)
    for i in range(len(x)):
        left = max(0, i - window + 1)
        segment = x[left:i + 1]
        if len(segment) >= max(5, window // 5):
            std[i] = np.std(segment)
    return std


def find_stable_iteration(steps, roll_std, threshold, patience):
    valid = np.isfinite(roll_std)
    for i in range(len(roll_std)):
        if not valid[i]:
            continue
        end = min(len(roll_std), i + patience)
        segment = roll_std[i:end]
        if len(segment) < patience:
            continue
        if np.all(np.isfinite(segment)) and np.all(segment < threshold):
            return steps[i]
    return None


def find_strict_stable_iteration(steps, roll_std, threshold):
    valid = np.isfinite(roll_std)
    for i in range(len(roll_std)):
        if not valid[i]:
            continue
        segment = roll_std[i:]
        if np.all(np.isfinite(segment)) and np.all(segment < threshold):
            return steps[i]
    return None


def plot_zoom_panel(ax, b_steps, b_std, o_steps, o_std, threshold, b_stable, o_stable, args):
    baseline_color = "#4C78A8"
    ours_color = "#F58518"

    ax.plot(b_steps, b_std, label="Cooperative baseline", color=baseline_color, linewidth=2.0)
    ax.plot(o_steps, o_std, label="Ours", color=ours_color, linewidth=2.0)
    ax.axhline(
        threshold,
        linestyle=":",
        linewidth=1.4,
        color="#333333",
        label="Low-variance threshold",
    )

    if b_stable is not None and o_stable is not None:
        earlier = int(round(b_stable - o_stable))
        ax.axvspan(o_stable, b_stable, color=ours_color, alpha=0.14, linewidth=0)
        ax.text(
            (o_stable + b_stable) / 2,
            min(args.zoom_ymax * 0.84, max(threshold * 2.2, args.zoom_ymax * 0.22)),
            f"{earlier}-iteration earlier low-variance window",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#4A3A24",
        )

    if o_stable is not None:
        ax.axvline(o_stable, linestyle="--", linewidth=1.4, color=ours_color)
        ax.text(
            o_stable - 6,
            max(threshold * 0.72, args.zoom_ymax * 0.04),
            f"Ours\n{int(o_stable)}",
            ha="right",
            va="top",
            color=ours_color,
        )

    if b_stable is not None:
        ax.axvline(b_stable, linestyle="--", linewidth=1.4, color=baseline_color)
        ax.text(
            b_stable + 6,
            max(threshold * 0.72, args.zoom_ymax * 0.04),
            f"Baseline\n{int(b_stable)}",
            ha="left",
            va="top",
            color=baseline_color,
        )

    ax.set_xlim(args.zoom_xmin, args.zoom_xmax)
    ax.set_ylim(0, args.zoom_ymax)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Rolling std of role gap")
    ax.grid(True, alpha=0.18)


def plot_low_variance_window_bar(ax, b_stable, o_stable):
    baseline_color = "#4C78A8"
    ours_color = "#F58518"
    labels = ["Baseline", "Ours"]
    values = [b_stable, o_stable]
    colors = [baseline_color, ours_color]

    if b_stable is None or o_stable is None:
        ax.text(0.5, 0.5, "Low-variance window\nnot found", ha="center", va="center")
        ax.set_axis_off()
        return

    ax.bar(labels, values, color=colors, width=0.62)
    for label, value, color in zip(labels, values, colors):
        ax.text(label, value + 12, f"{int(value)}", ha="center", va="bottom", color=color)

    ymin = min(values) - 70
    ymax = max(values) + 90
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("First window iteration")
    ax.grid(True, axis="y", alpha=0.18)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--ours-run", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--zoom-xmin", type=float, default=1900)
    parser.add_argument("--zoom-xmax", type=float, default=2250)
    parser.add_argument("--zoom-ymax", type=float, default=0.02)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tag_candidates = [
        "rew_role_gap",
        "role_gap",
        "Role/role_gap",
        "MAPPO/role_gap",
        "MAPPO/Global/rew_role_gap",
        "Episode/rew_role_gap",
        "Train/role_gap",
        "role_gap_mean",
        "mean_role_gap",
    ]

    b_steps, b_gap, b_tag = load_scalar_from_run(args.baseline_run, tag_candidates)
    o_steps, o_gap, o_tag = load_scalar_from_run(args.ours_run, tag_candidates)

    b_gap_smooth = rolling_mean(b_gap, args.window)
    o_gap_smooth = rolling_mean(o_gap, args.window)

    b_std = rolling_std(b_gap, args.window)
    o_std = rolling_std(o_gap, args.window)

    if args.threshold is None:
        tail_start = int(len(b_std) * 0.8)
        tail_std = b_std[tail_start:]
        threshold = np.nanmean(tail_std) * 1.2
    else:
        threshold = args.threshold

    b_stable = find_stable_iteration(b_steps, b_std, threshold, args.patience)
    o_stable = find_stable_iteration(o_steps, o_std, threshold, args.patience)
    b_strict_stable = find_strict_stable_iteration(b_steps, b_std, threshold)
    o_strict_stable = find_strict_stable_iteration(o_steps, o_std, threshold)

    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)

    axes[0].plot(b_steps, b_gap_smooth, label="Cooperative baseline", color="#4C78A8")
    axes[0].plot(o_steps, o_gap_smooth, label="Ours", color="#F58518")
    axes[0].set_ylabel("Role gap")
    axes[0].legend(frameon=False)
    axes[0].set_title("Role-gap stabilization during training")
    axes[0].grid(True, alpha=0.22)
    axes[0].text(0.01, 0.92, "(a) Role-gap signal", transform=axes[0].transAxes)

    axes[1].plot(b_steps, b_std, label="Cooperative baseline", color="#4C78A8")
    axes[1].plot(o_steps, o_std, label="Ours", color="#F58518")
    axes[1].axhline(
        threshold,
        linestyle=":",
        linewidth=1.2,
        color="#333333",
        label="Low-variance threshold",
    )

    if b_stable is not None:
        for ax in axes:
            ax.axvline(b_stable, linestyle="--", linewidth=1.2, color="#4C78A8")
        axes[1].text(b_stable, threshold, f"  Baseline {int(b_stable)}", va="bottom")

    if o_stable is not None:
        for ax in axes:
            ax.axvline(o_stable, linestyle="--", linewidth=1.2, color="#F58518")
        axes[1].text(o_stable, threshold, f"  Ours {int(o_stable)}", va="top")

    axes[1].set_ylabel("Rolling std")
    axes[1].set_xlabel("Iteration")
    axes[1].legend(frameon=False)
    axes[1].grid(True, alpha=0.22)
    axes[1].text(0.01, 0.92, "(b) Rolling standard deviation of role gap", transform=axes[1].transAxes)

    fig.tight_layout()

    out_png = os.path.join(args.out_dir, "role_gap_stabilization.png")
    out_pdf = os.path.join(args.out_dir, "role_gap_stabilization.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    zoom_fig, zoom_ax = plt.subplots(figsize=(5.2, 3.0))
    plot_zoom_panel(
        zoom_ax,
        b_steps,
        b_std,
        o_steps,
        o_std,
        threshold,
        b_stable,
        o_stable,
        args,
    )
    zoom_ax.set_title("Earlier low-variance role-gap window")
    zoom_ax.legend(frameon=False, loc="upper left")
    zoom_fig.tight_layout()

    zoom_png = os.path.join(args.out_dir, "role_gap_stabilization_zoom.png")
    zoom_pdf = os.path.join(args.out_dir, "role_gap_stabilization_zoom.pdf")
    zoom_fig.savefig(zoom_png, dpi=300, bbox_inches="tight")
    zoom_fig.savefig(zoom_pdf, bbox_inches="tight")
    plt.close(zoom_fig)

    paper_fig, paper_axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.0),
        gridspec_kw={"width_ratios": [2.25, 1.0], "wspace": 0.42},
    )
    plot_zoom_panel(
        paper_axes[0],
        b_steps,
        b_std,
        o_steps,
        o_std,
        threshold,
        b_stable,
        o_stable,
        args,
    )
    paper_axes[0].set_title("(a) Rolling std of role gap, zoomed view")
    paper_axes[0].legend(frameon=False, loc="upper left")
    plot_low_variance_window_bar(paper_axes[1], b_stable, o_stable)
    paper_axes[1].set_title("(b) First low-variance window")
    paper_fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.84, wspace=0.42)

    paper_png = os.path.join(args.out_dir, "role_gap_stabilization_paper.png")
    paper_pdf = os.path.join(args.out_dir, "role_gap_stabilization_paper.pdf")
    paper_fig.savefig(paper_png, dpi=300, bbox_inches="tight")
    paper_fig.savefig(paper_pdf, bbox_inches="tight")
    plt.close(paper_fig)

    print(f"Baseline tag: {b_tag}")
    print(f"Ours tag: {o_tag}")
    print(f"Threshold: {threshold:.6g}")
    print(f"Baseline first {args.patience}-iteration low-variance window: {b_stable}")
    print(f"Ours first {args.patience}-iteration low-variance window: {o_stable}")
    if b_stable is not None and o_stable is not None:
        print(f"Ours earlier by: {b_stable - o_stable:.0f} iterations")
    print(f"Baseline strict stable iteration, no later threshold crossing: {b_strict_stable}")
    print(f"Ours strict stable iteration, no later threshold crossing: {o_strict_stable}")

    print(f"Saved to: {out_png}")
    print(f"Saved to: {out_pdf}")
    print(f"Saved to: {zoom_png}")
    print(f"Saved to: {zoom_pdf}")
    print(f"Saved to: {paper_png}")
    print(f"Saved to: {paper_pdf}")


if __name__ == "__main__":
    main()
