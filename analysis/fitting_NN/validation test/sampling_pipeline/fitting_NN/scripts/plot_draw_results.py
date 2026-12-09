from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"M1": "#999999", "M2": "#0072B2", "M3": "#D55E00"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    trajectory = pd.read_csv(root / "metrics" / "mac2b_m3_posterior_trajectory.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for prefix, label, color, style in (
        ("lr_pos", "win learning rate", "#0072B2", "-"),
        ("lr_neg", "loss learning rate", "#D55E00", "--"),
    ):
        ax.plot(trajectory["trial"], trajectory[f"{prefix}_median"], color=color,
                linestyle=style, linewidth=1.8, label=label)
        ax.fill_between(trajectory["trial"], trajectory[f"{prefix}_q05"],
                        trajectory[f"{prefix}_q95"], color=color, alpha=0.18, linewidth=0)
    ax.set(xlabel="Feedback trial", ylabel="Learning rate", ylim=(0, 1),
           title=f"mac2B M3 posterior trajectory — {root.name}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "mac2b_m3_posterior_trajectory.png", dpi=300)
    fig.savefig(figures / "mac2b_m3_posterior_trajectory.pdf")
    plt.close(fig)

    comparison = pd.read_csv(root / "metrics" / "ic_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, criterion in zip(axes, ("looic", "waic")):
        pivot = comparison.pivot(index="group", columns="model", values=criterion)
        delta = pivot.subtract(pivot.min(axis=1), axis=0)
        delta[["M1", "M2", "M3"]].plot.bar(ax=ax, color=[COLORS[m] for m in ("M1", "M2", "M3")])
        ax.set_title(criterion.upper())
        ax.set_ylabel("Difference from group-best (lower is better)")
        ax.tick_params(axis="x", rotation=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, title="Model")
    axes[0].get_legend().remove()
    fig.suptitle(f"Model comparison — {root.name}")
    fig.tight_layout()
    fig.savefig(figures / "model_comparison.png", dpi=300)
    fig.savefig(figures / "model_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

