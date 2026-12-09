from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GENERATED = {"log_lik", "lr_pos_time", "lr_neg_time", "w_time", "p_time", "L_time",
             "y_pred", "choice_rep"}


def family(name: str) -> str:
    return name.split("[", 1)[0]


def fit_diagnostics(draw_root: Path, draw: int) -> list[dict]:
    rows = []
    for fit_dir in sorted((draw_root / "fits").glob("M*_condA_*_final")):
        parts = fit_dir.name.split("_")
        model, group = parts[0], parts[2]
        summary = pd.read_csv(fit_dir / "parameter_summary.csv")
        fitted = summary.loc[~summary["variable"].map(family).isin(GENERATED | {"lp__"})]
        chain = pd.read_csv(fit_dir / "diagnostic_summary.csv")
        max_rhat = fitted["rhat"].dropna().max()
        min_ess = fitted["ess_bulk"].dropna().min()
        divergences = int(chain["num_divergent"].sum())
        treedepth = int(chain["num_max_treedepth"].sum())
        clean = divergences == 0 and treedepth == 0 and max_rhat <= 1.05 and min_ess >= 400
        rows.append({
            "draw": draw, "model": model, "group": group, "max_rhat": max_rhat,
            "min_ess_bulk": min_ess, "n_rhat_gt_1p01": int((fitted["rhat"] > 1.01).sum()),
            "n_rhat_gt_1p05": int((fitted["rhat"] > 1.05).sum()),
            "n_ess_lt_400": int((fitted["ess_bulk"] < 400).sum()),
            "divergences": divergences, "treedepth_hits": treedepth,
            "ebfmi_min": chain["ebfmi"].min(), "clean": clean,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / "config" / "analysis_config.json").read_text(encoding="utf-8"))
    summary_dir = root / "results" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    diagnostics = []
    comparisons = []
    pairwise = []
    parameters = []
    trajectories: dict[int, pd.DataFrame] = {}
    for draw in config["draws"]:
        draw_root = root / "results" / f"draw_{draw}"
        diagnostics.extend(fit_diagnostics(draw_root, draw))
        c = pd.read_csv(draw_root / "metrics" / "ic_comparison.csv"); c.insert(0, "draw", draw)
        p = pd.read_csv(draw_root / "metrics" / "ic_pairwise.csv"); p.insert(0, "draw", draw)
        q = pd.read_csv(draw_root / "metrics" / "mac2b_m3_group_parameters.csv"); q.insert(0, "draw", draw)
        comparisons.append(c); pairwise.append(p); parameters.append(q)
        trajectories[draw] = pd.read_csv(draw_root / "metrics" / "mac2b_m3_posterior_trajectory.csv")

    diagnostic_df = pd.DataFrame(diagnostics)
    comparison_df = pd.concat(comparisons, ignore_index=True)
    pairwise_df = pd.concat(pairwise, ignore_index=True)
    parameter_df = pd.concat(parameters, ignore_index=True)
    diagnostic_df.to_csv(summary_dir / "convergence_all_fits.csv", index=False)
    comparison_df.to_csv(summary_dir / "model_comparison_by_draw.csv", index=False)
    pairwise_df.to_csv(summary_dir / "model_pairwise_by_draw.csv", index=False)
    parameter_df.to_csv(summary_dir / "mac2b_m3_parameters_by_draw.csv", index=False)

    model_stability = []
    for group in config["groups"]:
        block = comparison_df.loc[comparison_df["group"] == group]
        winners_waic = block.loc[block.groupby("draw")["waic"].idxmin(), "model"].tolist()
        winners_loo = block.loc[block.groupby("draw")["looic"].idxmin(), "model"].tolist()
        model_stability.append({"group": group, "waic_winners": ";".join(winners_waic),
                                "looic_winners": ";".join(winners_loo),
                                "waic_stable": len(set(winners_waic)) == 1,
                                "looic_stable": len(set(winners_loo)) == 1})
    model_stability_df = pd.DataFrame(model_stability)
    model_stability_df.to_csv(summary_dir / "model_stability.csv", index=False)

    parameter_shift = []
    lr_vars = {"lr_pos_mu1", "lr_pos_mu2", "lr_neg_mu1", "lr_neg_mu2"}
    for variable in parameter_df["variable"].unique():
        block = parameter_df.loc[parameter_df["variable"] == variable].set_index("draw")
        for a, b in itertools.combinations(config["draws"], 2):
            z = abs(block.loc[a, "mean"] - block.loc[b, "mean"]) / np.sqrt(
                block.loc[a, "sd"] ** 2 + block.loc[b, "sd"] ** 2)
            parameter_shift.append({"variable": variable, "draw_a": a, "draw_b": b,
                                    "standardized_shift": z, "within_one_sd": z <= 1,
                                    "primary_lr_parameter": variable in lr_vars})
    parameter_shift_df = pd.DataFrame(parameter_shift)
    parameter_shift_df.to_csv(summary_dir / "mac2b_m3_parameter_stability.csv", index=False)

    trajectory_rows = []
    for a, b in itertools.combinations(config["draws"], 2):
        da, db = trajectories[a], trajectories[b]
        for prefix in ("lr_pos", "lr_neg"):
            diff = da[f"{prefix}_median"] - db[f"{prefix}_median"]
            pooled = np.sqrt(da[f"{prefix}_sd"] ** 2 + db[f"{prefix}_sd"] ** 2)
            z = np.abs(diff) / pooled.replace(0, np.nan)
            trajectory_rows.append({
                "draw_a": a, "draw_b": b, "trajectory": prefix,
                "rmse": float(np.sqrt(np.mean(diff ** 2))),
                "max_abs_difference": float(np.max(np.abs(diff))),
                "median_abs_z": float(np.nanmedian(z)),
                "fraction_abs_z_le_1p96": float(np.nanmean(z <= 1.96)),
                "stable": bool(np.nanmean(z <= 1.96) >= 0.90),
            })
    trajectory_df = pd.DataFrame(trajectory_rows)
    trajectory_df.to_csv(summary_dir / "mac2b_m3_trajectory_stability.csv", index=False)

    qualitative_rows = []
    for draw, data in trajectories.items():
        early_pos = float(data.loc[data["trial"] <= 20, "lr_pos_median"].mean())
        early_neg = float(data.loc[data["trial"] <= 20, "lr_neg_median"].mean())
        late_pos = float(data.loc[data["trial"] > 100, "lr_pos_median"].mean())
        late_neg = float(data.loc[data["trial"] > 100, "lr_neg_median"].mean())
        early_order = "pos>neg" if early_pos > early_neg else "pos<neg"
        late_order = "pos>neg" if late_pos > late_neg else "pos<neg"
        qualitative_rows.append({
            "draw": draw, "early_pos": early_pos, "early_neg": early_neg,
            "late_pos": late_pos, "late_neg": late_neg,
            "early_order": early_order, "late_order": late_order,
            "crossover": early_order != late_order,
        })
    qualitative_df = pd.DataFrame(qualitative_rows)
    qualitative_df.to_csv(summary_dir / "mac2b_m3_qualitative_trajectory.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    styles = ["-", "--", ":"]
    for style, draw in zip(styles, config["draws"]):
        d = trajectories[draw]
        ax.plot(d["trial"], d["lr_pos_median"], color="#0072B2", ls=style,
                label=f"win — {draw}")
        ax.plot(d["trial"], d["lr_neg_median"], color="#D55E00", ls=style,
                label=f"loss — {draw}")
    ax.set(xlabel="Feedback trial", ylabel="Learning rate", ylim=(0, 1),
           title="mac2B M3 posterior trajectories across episode draws")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(summary_dir / "mac2b_m3_trajectory_overlay.png", dpi=300)
    fig.savefig(summary_dir / "mac2b_m3_trajectory_overlay.pdf")
    plt.close(fig)

    all_clean = bool(diagnostic_df["clean"].all())
    models_stable = bool(model_stability_df[["waic_stable", "looic_stable"]].all().all())
    lr_params_stable = bool(parameter_shift_df.loc[parameter_shift_df["primary_lr_parameter"],
                                                   "within_one_sd"].all())
    trajectories_stable = bool(trajectory_df["stable"].all())
    qualitative_stable = (qualitative_df["early_order"].nunique() == 1 and
                          qualitative_df["late_order"].nunique() == 1 and
                          qualitative_df["crossover"].nunique() == 1)
    report = f"""# Episode-sampling stability report

- Fits passing the predefined clean convergence gate: {int(diagnostic_df['clean'].sum())}/{len(diagnostic_df)}.
- All 36 fits clean: **{all_clean}**.
- WAIC and LOOIC winners stable across three draws for every group: **{models_stable}**.
- All four mac2B M3 learning-rate group parameters remain within one pooled posterior SD: **{lr_params_stable}**.
- Early/late learning-rate ordering and crossover status agree across all three draws: **{qualitative_stable}**.
- At least 90% of trialwise standardized differences are ≤ 1.96 for every trajectory pair: **{trajectories_stable}**.

These three predefined draws quantify sampling sensitivity; they do not prove invariance over every possible episode draw. Inspect Pareto-k columns before interpreting PSIS-LOO differences.
"""
    (summary_dir / "STABILITY_REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

