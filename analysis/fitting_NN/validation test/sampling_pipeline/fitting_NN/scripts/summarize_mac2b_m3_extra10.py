"""Create the locked ten-draw mac2B/M3 sensitivity tables, report, and figures."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GENERATED = {
    "log_lik",
    "lr_pos_time",
    "lr_neg_time",
    "w_time",
    "p_time",
    "L_time",
    "y_pred",
    "choice_rep",
}
LR_VARIABLES = {"lr_pos_mu1", "lr_pos_mu2", "lr_neg_mu1", "lr_neg_mu2"}
PARAMETER_ORDER = [
    "lr_pos_mu1",
    "lr_pos_mu2",
    "lr_neg_mu1",
    "lr_neg_mu2",
    "tau_mu",
    "theta_mu_out",
]


def family(name: str) -> str:
    return name.split("[", 1)[0]


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - spread, center + spread


def diagnostics(draw_root: Path, draw: int, config: dict) -> dict:
    fit_dir = draw_root / "fits" / "M3_condA_mac2B_final"
    summary = pd.read_csv(fit_dir / "parameter_summary.csv")
    sampled = summary.loc[~summary["variable"].map(family).isin(GENERATED | {"lp__"})].copy()
    chain = pd.read_csv(fit_dir / "diagnostic_summary.csv")
    rhats = sampled["rhat"].dropna()
    bulk = sampled["ess_bulk"].dropna()
    tail = sampled["ess_tail"].dropna()
    if rhats.empty or bulk.empty or tail.empty:
        raise SystemExit(f"draw {draw}: incomplete R-hat/ESS fields")
    max_rhat = float(rhats.max())
    min_bulk = float(bulk.min())
    min_tail = float(tail.min())
    divergences = int(chain["num_divergent"].sum())
    treedepth = int(chain["num_max_treedepth"].sum())
    ebfmi_min = float(chain["ebfmi"].min())
    gate = config["clean_gate"]
    strict_gate = config["strict_explanatory_gate"]
    clean = (
        divergences <= gate["max_divergences"]
        and treedepth <= gate["max_treedepth_hits"]
        and max_rhat <= gate["max_rhat"]
        and min_bulk >= gate["min_bulk_ess"]
    )
    strict = (
        clean
        and max_rhat <= strict_gate["max_rhat"]
        and min_bulk >= strict_gate["min_bulk_ess"]
        and min_tail >= strict_gate["min_tail_ess"]
        and ebfmi_min >= strict_gate["min_ebfmi"]
    )
    return {
        "draw": draw,
        "model": "M3",
        "group": "mac2B",
        "max_rhat": max_rhat,
        "min_ess_bulk": min_bulk,
        "min_ess_tail": min_tail,
        "n_rhat_gt_1p01": int((sampled["rhat"] > 1.01).sum()),
        "n_rhat_gt_1p05": int((sampled["rhat"] > 1.05).sum()),
        "n_bulk_ess_lt_400": int((sampled["ess_bulk"] < 400).sum()),
        "n_tail_ess_lt_400": int((sampled["ess_tail"] < 400).sum()),
        "divergences": divergences,
        "treedepth_hits": treedepth,
        "ebfmi_min": ebfmi_min,
        "clean": clean,
        "strict_explanatory_pass": strict,
        "posterior_interpretation": "eligible" if clean else "not_substantively_interpretable",
    }


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def diagnostic_figure(d: pd.DataFrame, output: Path) -> None:
    colors = np.where(d["clean"], "#0072B2", "#D55E00")
    x = np.arange(len(d))
    labels = d["draw"].astype(str).str[-2:]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes[0, 0].scatter(x, d["max_rhat"], c=colors, marker="o")
    axes[0, 0].axhline(1.05, color="black", ls="--", lw=1)
    axes[0, 0].axhline(1.01, color="0.45", ls=":", lw=1)
    axes[0, 0].set_ylabel("Maximum R-hat")
    axes[0, 1].scatter(x, d["min_ess_bulk"], c=colors, marker="o", label="bulk")
    axes[0, 1].scatter(x, d["min_ess_tail"], facecolors="none", edgecolors=colors,
                       marker="s", label="tail")
    axes[0, 1].axhline(400, color="black", ls="--", lw=1)
    axes[0, 1].set_ylabel("Minimum ESS")
    axes[0, 1].legend(frameon=False)
    axes[1, 0].bar(x - 0.18, d["divergences"], width=0.36, color="#CC79A7",
                   label="divergences")
    axes[1, 0].bar(x + 0.18, d["treedepth_hits"], width=0.36, color="#009E73",
                   label="treedepth")
    axes[1, 0].set_ylabel("HMC events")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].scatter(x, d["ebfmi_min"], c=colors, marker="o")
    axes[1, 1].axhline(0.3, color="black", ls="--", lw=1)
    axes[1, 1].set_ylabel("Minimum E-BFMI")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(x, labels, rotation=45)
        ax.set_xlabel("Draw suffix")
    fig.suptitle("mac2B/M3 convergence across ten frozen episode draws")
    fig.tight_layout()
    save_figure(fig, output / "convergence_diagnostics")


def parameter_figure(parameters: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=False)
    for ax, variable in zip(axes.flat, PARAMETER_ORDER):
        block = parameters.loc[parameters["variable"] == variable].sort_values("draw")
        y = np.arange(len(block))
        colors = np.where(block["clean"], "#0072B2", "#D55E00")
        for i, row in enumerate(block.itertuples(index=False)):
            ax.plot([row.q05, row.q95], [i, i], color=colors[i], lw=1.2,
                    ls="-" if row.clean else "--")
            ax.scatter(row.median, i, color=colors[i], s=20,
                       marker="o" if row.clean else "x")
        ax.set_yticks(y, block["draw"].astype(str).str[-2:])
        ax.set_title(variable)
        ax.spines[["top", "right"]].set_visible(False)
        ax.invert_yaxis()
    fig.suptitle("Group-level posterior summaries (orange/dashed = non-clean)")
    fig.tight_layout()
    save_figure(fig, output / "group_parameter_forest")


def trajectory_figure(trajectories: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
    for ax, (draw, block) in zip(axes.flat, trajectories.groupby("draw", sort=True)):
        clean = bool(block["clean"].iloc[0])
        trial = block["trial"].to_numpy(dtype=float)
        ax.fill_between(trial, block["lr_pos_q05"], block["lr_pos_q95"],
                        color="#0072B2", alpha=0.14)
        ax.fill_between(trial, block["lr_neg_q05"], block["lr_neg_q95"],
                        color="#D55E00", alpha=0.14)
        ax.plot(trial, block["lr_pos_median"], color="#0072B2", ls="-", lw=1.3,
                label="positive")
        ax.plot(trial, block["lr_neg_median"], color="#D55E00", ls="--", lw=1.3,
                label="negative")
        ax.set_title(f"{draw} | {'clean' if clean else 'NON-CLEAN'}",
                     color="black" if clean else "#D55E00", fontsize=9)
        if not clean:
            ax.set_facecolor("0.94")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 1)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Feedback trial")
    for ax in axes[:, 0]:
        ax.set_ylabel("Learning rate")
    fig.suptitle("mac2B/M3 learning-rate trajectories across ten episode draws")
    fig.tight_layout()
    save_figure(fig, output / "learning_rate_trajectory_small_multiples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / "config" / "mac2b_m3_extra10.json").read_text(encoding="utf-8"))
    result_base = root / "results" / config["results_subdir"]
    summary_dir = result_base / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    diagnostic_rows = []
    parameter_frames = []
    trajectory_frames = []
    for draw in config["draws"]:
        draw_root = result_base / f"draw_{draw}"
        required = [
            draw_root / "DRAW_COMPLETE",
            draw_root / "metrics" / "mac2b_m3_group_parameters.csv",
            draw_root / "metrics" / "mac2b_m3_posterior_trajectory.csv",
        ]
        if not all(path.is_file() for path in required):
            raise SystemExit(f"draw {draw} is incomplete; report generation stopped")
        diagnostic_rows.append(diagnostics(draw_root, int(draw), config))
    convergence = pd.DataFrame(diagnostic_rows).sort_values("draw")
    clean_map = convergence.set_index("draw")["clean"].to_dict()

    for draw in config["draws"]:
        draw_root = result_base / f"draw_{draw}"
        params = pd.read_csv(draw_root / "metrics" / "mac2b_m3_group_parameters.csv")
        params.insert(0, "draw", int(draw))
        params["clean"] = bool(clean_map[int(draw)])
        params["posterior_interpretation"] = np.where(
            params["clean"], "eligible", "not_substantively_interpretable"
        )
        parameter_frames.append(params)
        trajectory = pd.read_csv(draw_root / "metrics" / "mac2b_m3_posterior_trajectory.csv")
        trajectory.insert(0, "draw", int(draw))
        trajectory["clean"] = bool(clean_map[int(draw)])
        trajectory_frames.append(trajectory)

    parameters = pd.concat(parameter_frames, ignore_index=True)
    trajectories = pd.concat(trajectory_frames, ignore_index=True)
    convergence.to_csv(summary_dir / "convergence_by_draw.csv", index=False)
    parameters.to_csv(summary_dir / "group_parameters_by_draw.csv", index=False)
    trajectories.to_csv(summary_dir / "trajectory_by_draw.csv", index=False)

    parameter_pairs = []
    for variable in parameters["variable"].unique():
        block = parameters.loc[parameters["variable"] == variable].set_index("draw")
        for a, b in itertools.combinations(config["draws"], 2):
            denominator = math.sqrt(block.loc[a, "sd"] ** 2 + block.loc[b, "sd"] ** 2)
            shift = abs(block.loc[a, "mean"] - block.loc[b, "mean"]) / denominator if denominator else np.nan
            both_clean = bool(clean_map[a] and clean_map[b])
            parameter_pairs.append(
                {
                    "variable": variable,
                    "draw_a": a,
                    "draw_b": b,
                    "standardized_shift": shift,
                    "within_one_pooled_sd": bool(shift <= 1) if np.isfinite(shift) else False,
                    "primary_lr_parameter": variable in LR_VARIABLES,
                    "both_clean": both_clean,
                    "interpretation": "eligible" if both_clean else "not_interpretable_due_to_nonclean_fit",
                }
            )
    parameter_pair_df = pd.DataFrame(parameter_pairs)
    parameter_pair_df.to_csv(summary_dir / "parameter_pairwise_shifts.csv", index=False)

    trajectory_pairs = []
    for a, b in itertools.combinations(config["draws"], 2):
        da = trajectories.loc[trajectories["draw"] == a].set_index("trial")
        db = trajectories.loc[trajectories["draw"] == b].set_index("trial")
        for prefix in ("lr_pos", "lr_neg"):
            diff = da[f"{prefix}_median"] - db[f"{prefix}_median"]
            pooled = np.sqrt(da[f"{prefix}_sd"] ** 2 + db[f"{prefix}_sd"] ** 2)
            z = np.abs(diff) / pooled.replace(0, np.nan)
            both_clean = bool(clean_map[a] and clean_map[b])
            trajectory_pairs.append(
                {
                    "draw_a": a,
                    "draw_b": b,
                    "trajectory": prefix,
                    "rmse": float(np.sqrt(np.mean(diff**2))),
                    "max_abs_difference": float(np.max(np.abs(diff))),
                    "median_abs_z": float(np.nanmedian(z)),
                    "fraction_abs_z_le_1p96": float(np.nanmean(z <= 1.96)),
                    "both_clean": both_clean,
                    "interpretation": "eligible" if both_clean else "not_interpretable_due_to_nonclean_fit",
                }
            )
    trajectory_pair_df = pd.DataFrame(trajectory_pairs)
    trajectory_pair_df.to_csv(summary_dir / "trajectory_pairwise.csv", index=False)

    qualitative = []
    for draw, block in trajectories.groupby("draw", sort=True):
        early = block.loc[block["trial"] <= 20]
        late = block.loc[block["trial"] > 100]
        early_pos, early_neg = early["lr_pos_median"].mean(), early["lr_neg_median"].mean()
        late_pos, late_neg = late["lr_pos_median"].mean(), late["lr_neg_median"].mean()
        early_order = "pos>neg" if early_pos > early_neg else "pos<neg"
        late_order = "pos>neg" if late_pos > late_neg else "pos<neg"
        qualitative.append(
            {
                "draw": int(draw),
                "clean": bool(clean_map[int(draw)]),
                "early_pos": early_pos,
                "early_neg": early_neg,
                "late_pos": late_pos,
                "late_neg": late_neg,
                "early_order": early_order,
                "late_order": late_order,
                "crossover": early_order != late_order,
                "interpretation": "eligible" if clean_map[int(draw)] else "not_interpretable_due_to_nonclean_fit",
            }
        )
    qualitative_df = pd.DataFrame(qualitative)
    qualitative_df.to_csv(summary_dir / "qualitative_trajectory.csv", index=False)

    diagnostic_figure(convergence, summary_dir)
    parameter_figure(parameters, summary_dir)
    trajectory_figure(trajectories, summary_dir)

    clean_n = int(convergence["clean"].sum())
    strict_n = int(convergence["strict_explanatory_pass"].sum())
    lower, upper = wilson(clean_n, len(convergence))
    eligible_param_pairs = parameter_pair_df.loc[
        parameter_pair_df["both_clean"] & parameter_pair_df["primary_lr_parameter"]
    ]
    eligible_trajectory_pairs = trajectory_pair_df.loc[trajectory_pair_df["both_clean"]]
    report = f"""# mac2B/M3 additional ten-draw episode-sampling sensitivity report

## Predefined analysis

- Frozen episode-draw seeds: 20261010--20261019.
- Fits passing the original clean gate: **{clean_n}/10**.
- Wilson 95% interval for the descriptive clean-fit proportion: **{lower:.3f}--{upper:.3f}**.
- Fits passing all strict explanatory checks: **{strict_n}/10**.
- All ten fits clean: **{clean_n == 10}**.

## Posterior sensitivity among clean fits

- Eligible learning-rate parameter pairs: **{len(eligible_param_pairs)}**.
- Eligible parameter pairs within one pooled posterior SD: **{int(eligible_param_pairs['within_one_pooled_sd'].sum()) if len(eligible_param_pairs) else 0}/{len(eligible_param_pairs)}**.
- Eligible trajectory pairs with at least 90% of trialwise |z| <= 1.96: **{int((eligible_trajectory_pairs['fraction_abs_z_le_1p96'] >= 0.90).sum()) if len(eligible_trajectory_pairs) else 0}/{len(eligible_trajectory_pairs)}**.

## Interpretation

The convergence rate is an outcome of the ten prespecified episode draws, not a selection rule. All draws are retained. Parameter and trajectory comparisons involving any non-clean fit are marked as unsuitable for substantive interpretation. These ten additional draws quantify sensitivity within the frozen sampling design; they do not prove invariance over every possible episode assignment. The original three-draw audit is not merged into this report.
"""
    (summary_dir / "EXTRA10_STABILITY_REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
