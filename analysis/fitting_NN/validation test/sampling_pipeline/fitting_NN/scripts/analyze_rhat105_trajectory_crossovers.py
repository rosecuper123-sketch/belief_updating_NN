from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_CONVERGENCE = {
    "draw", "max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
    "treedepth_hits", "ebfmi_min", "clean",
}
REQUIRED_TRAJECTORY = {
    "draw", "trial", "lr_pos_median", "lr_neg_median", "lr_pos_sd", "lr_neg_sd",
    "lr_pos_q05", "lr_pos_q95", "lr_neg_q05", "lr_neg_q95",
}


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"{label} is missing columns: {', '.join(missing)}")


def crossover_details(trials: np.ndarray, difference: np.ndarray) -> dict:
    finite = np.isfinite(trials) & np.isfinite(difference)
    trials = trials[finite]
    difference = difference[finite]
    if len(trials) < 2:
        raise SystemExit("A trajectory has fewer than two finite trial values")

    nonzero = np.flatnonzero(difference != 0)
    events: list[tuple[float, str]] = []
    for left_idx, right_idx in zip(nonzero[:-1], nonzero[1:]):
        left = difference[left_idx]
        right = difference[right_idx]
        if np.sign(left) == np.sign(right):
            continue
        direction = "neg_to_pos" if left < 0 < right else "pos_to_neg"
        if right_idx > left_idx + 1:
            zero_trials = trials[left_idx + 1:right_idx]
            location = float(zero_trials[0])
        else:
            location = float(
                trials[left_idx]
                + (-left) * (trials[right_idx] - trials[left_idx]) / (right - left)
            )
        events.append((location, direction))

    zero_runs = 0
    in_zero = False
    for value in difference:
        if value == 0 and not in_zero:
            zero_runs += 1
            in_zero = True
        elif value != 0:
            in_zero = False

    return {
        "crossover": bool(events),
        "n_crossovers": len(events),
        "first_crossover_trial": events[0][0] if events else np.nan,
        "first_crossover_direction": events[0][1] if events else "none",
        "zero_contact_runs": zero_runs,
    }


def trajectory_order(value: float) -> str:
    if value > 0:
        return "pos>neg"
    if value < 0:
        return "pos<neg"
    return "pos=neg"


def pairwise_metrics(trajectory: pd.DataFrame, draws: list[int]) -> pd.DataFrame:
    rows = []
    for draw_a, draw_b in itertools.combinations(draws, 2):
        a = trajectory.loc[trajectory["draw"] == draw_a].set_index("trial")
        b = trajectory.loc[trajectory["draw"] == draw_b].set_index("trial")
        if not a.index.equals(b.index):
            raise SystemExit(f"Trial indices differ between draws {draw_a} and {draw_b}")
        for prefix in ("lr_pos", "lr_neg"):
            x = a[f"{prefix}_median"].astype(float)
            y = b[f"{prefix}_median"].astype(float)
            delta = x - y
            pooled_sd = np.sqrt(
                a[f"{prefix}_sd"].astype(float) ** 2
                + b[f"{prefix}_sd"].astype(float) ** 2
            )
            z = np.abs(delta) / pooled_sd.replace(0, np.nan)
            rows.append({
                "draw_a": draw_a,
                "draw_b": draw_b,
                "trajectory": prefix,
                "pearson_r": x.corr(y, method="pearson"),
                "spearman_r": x.rank().corr(y.rank(), method="pearson"),
                "rmse": float(np.sqrt(np.mean(delta.to_numpy() ** 2))),
                "max_abs_difference": float(np.max(np.abs(delta.to_numpy()))),
                "median_abs_z": float(np.nanmedian(z.to_numpy())),
                "fraction_abs_z_le_1p96": float(np.nanmean(z.to_numpy() <= 1.96)),
            })
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(trajectory: pd.DataFrame, diagnostics: pd.DataFrame,
                      crossovers: pd.DataFrame, output: Path) -> None:
    draws = sorted(trajectory["draw"].unique())
    ncols = 3
    nrows = math.ceil(len(draws) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.7 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    dmap = diagnostics.set_index("draw")
    cmap = crossovers.set_index("draw")
    for ax, draw in zip(axes, draws):
        block = trajectory.loc[trajectory["draw"] == draw].sort_values("trial")
        trial = block["trial"].to_numpy(float)
        pos = block["lr_pos_median"].to_numpy(float)
        neg = block["lr_neg_median"].to_numpy(float)
        ax.fill_between(trial, block["lr_pos_q05"].to_numpy(float),
                        block["lr_pos_q95"].to_numpy(float), color="#0072B2", alpha=0.13)
        ax.fill_between(trial, block["lr_neg_q05"].to_numpy(float),
                        block["lr_neg_q95"].to_numpy(float), color="#D55E00", alpha=0.13)
        clean = as_bool(dmap.loc[draw, "clean"])
        width = 2.4 if clean else 1.4
        style = "-" if clean else "--"
        ax.plot(trial, pos, color="#0072B2", lw=width, ls=style, label="positive")
        ax.plot(trial, neg, color="#D55E00", lw=width, ls=style, label="negative")
        first = cmap.loc[draw, "first_crossover_trial"]
        if np.isfinite(first):
            y_cross = float(np.interp(first, trial, (pos + neg) / 2))
            ax.scatter([first], [y_cross], color="black", marker="x", s=45, zorder=5)
            ax.axvline(first, color="0.35", lw=0.8, ls=":")
        ax.set_title(
            f"{draw} | Rhat={dmap.loc[draw, 'max_rhat']:.4f} | "
            f"bulk={dmap.loc[draw, 'min_ess_bulk']:.1f}\n"
            f"{'CROSS' if cmap.loc[draw, 'crossover'] else 'NO CROSS'}"
            f" | {'clean' if clean else 'ESS-low'}",
            fontsize=9,
        )
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(draws):]:
        ax.set_visible(False)
    for ax in axes:
        if ax.get_visible():
            ax.set_xlabel("Feedback trial")
            ax.set_ylabel("Learning rate")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("mac2B/M3 posterior-median learning-rate crossovers (R-hat <= 1.05)")
    fig.tight_layout()
    save_figure(fig, output, "learning_rate_crossovers_rhat105")


def plot_differences(trajectory: pd.DataFrame, diagnostics: pd.DataFrame,
                     crossovers: pd.DataFrame, output: Path) -> None:
    draws = sorted(trajectory["draw"].unique())
    ncols = 3
    nrows = math.ceil(len(draws) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.3 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    dmap = diagnostics.set_index("draw")
    cmap = crossovers.set_index("draw")
    for ax, draw in zip(axes, draws):
        block = trajectory.loc[trajectory["draw"] == draw].sort_values("trial")
        trial = block["trial"].to_numpy(float)
        difference = (
            block["lr_pos_median"].to_numpy(float)
            - block["lr_neg_median"].to_numpy(float)
        )
        clean = as_bool(dmap.loc[draw, "clean"])
        ax.axhline(0, color="black", lw=1)
        ax.fill_between(trial, 0, difference, where=difference >= 0,
                        color="#0072B2", alpha=0.22, interpolate=True)
        ax.fill_between(trial, 0, difference, where=difference < 0,
                        color="#D55E00", alpha=0.22, interpolate=True)
        ax.plot(trial, difference, color="black", lw=2.2 if clean else 1.3,
                ls="-" if clean else "--")
        first = cmap.loc[draw, "first_crossover_trial"]
        if np.isfinite(first):
            ax.scatter([first], [0], color="#009E73", marker="D", s=35, zorder=5)
        ax.set_title(f"{draw} | {cmap.loc[draw, 'first_crossover_direction']}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(draws):]:
        ax.set_visible(False)
    for ax in axes:
        if ax.get_visible():
            ax.set_xlabel("Feedback trial")
            ax.set_ylabel("positive - negative")
    fig.suptitle("Difference between posterior-median learning-rate trajectories")
    fig.tight_layout()
    save_figure(fig, output, "learning_rate_difference_crossovers_rhat105")


def plot_pairwise_heatmaps(pairwise: pd.DataFrame, draws: list[int], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    specs = [
        ("lr_pos", "pearson_r", "Positive: Pearson r", 0, 1, "viridis"),
        ("lr_neg", "pearson_r", "Negative: Pearson r", 0, 1, "viridis"),
        ("lr_pos", "rmse", "Positive: RMSE", 0, None, "magma_r"),
        ("lr_neg", "rmse", "Negative: RMSE", 0, None, "magma_r"),
    ]
    for ax, (trajectory, metric, title, vmin, vmax, cmap) in zip(axes.flat, specs):
        matrix = np.full((len(draws), len(draws)), np.nan)
        np.fill_diagonal(matrix, 1.0 if metric == "pearson_r" else 0.0)
        block = pairwise.loc[pairwise["trajectory"] == trajectory]
        index = {draw: i for i, draw in enumerate(draws)}
        for row in block.itertuples(index=False):
            i, j = index[row.draw_a], index[row.draw_b]
            value = getattr(row, metric)
            matrix[i, j] = matrix[j, i] = value
        image = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap)
        for i in range(len(draws)):
            for j in range(len(draws)):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (metric == "pearson_r" and matrix[i, j] < 0.5) else "black")
        labels = [str(draw)[-2:] for draw in draws]
        ax.set_xticks(range(len(draws)), labels, rotation=45)
        ax.set_yticks(range(len(draws)), labels)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Supplementary pairwise trajectory similarity")
    fig.tight_layout()
    save_figure(fig, output, "pairwise_shape_similarity_rhat105")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    summary = root / "results" / "mac2b_m3_extra10" / "summary"
    convergence_file = summary / "convergence_by_draw.csv"
    trajectory_file = summary / "trajectory_by_draw.csv"
    if not convergence_file.is_file() or not trajectory_file.is_file():
        raise SystemExit("Missing summary inputs. Run .\\server\\11_report_mac2b_m3_extra10.ps1 first.")

    convergence = pd.read_csv(convergence_file)
    trajectory = pd.read_csv(trajectory_file)
    require_columns(convergence, REQUIRED_CONVERGENCE, "convergence_by_draw.csv")
    require_columns(trajectory, REQUIRED_TRAJECTORY, "trajectory_by_draw.csv")
    if convergence["draw"].duplicated().any():
        raise SystemExit("convergence_by_draw.csv contains duplicate draws")
    if trajectory[["draw", "trial"]].duplicated().any():
        raise SystemExit("trajectory_by_draw.csv contains duplicate draw/trial rows")

    convergence["draw"] = convergence["draw"].astype(int)
    trajectory["draw"] = trajectory["draw"].astype(int)
    eligible = convergence.loc[convergence["max_rhat"].astype(float) <= 1.05].copy()
    eligible = eligible.sort_values("draw")
    draws = eligible["draw"].tolist()
    if len(draws) < 2:
        raise SystemExit(f"Only {len(draws)} fit(s) satisfy max R-hat <= 1.05; crossover consistency cannot be compared")
    filtered = trajectory.loc[trajectory["draw"].isin(draws)].copy()
    missing = sorted(set(draws) - set(filtered["draw"].unique()))
    if missing:
        raise SystemExit(f"Missing trajectories for eligible draws: {missing}")
    trial_sets = [tuple(group.sort_values("trial")["trial"].tolist())
                  for _, group in filtered.groupby("draw")]
    if len(set(trial_sets)) != 1:
        raise SystemExit("Eligible draws do not have identical trial indices")

    crossover_rows = []
    for draw in draws:
        block = filtered.loc[filtered["draw"] == draw].sort_values("trial")
        trials = block["trial"].to_numpy(float)
        difference = (
            block["lr_pos_median"].to_numpy(float)
            - block["lr_neg_median"].to_numpy(float)
        )
        details = crossover_details(trials, difference)
        early = float(np.mean(difference[:20]))
        late = float(np.mean(difference[-20:]))
        diag = eligible.loc[eligible["draw"] == draw].iloc[0]
        crossover_rows.append({
            "draw": draw,
            "max_rhat": float(diag["max_rhat"]),
            "min_ess_bulk": float(diag["min_ess_bulk"]),
            "min_ess_tail": float(diag["min_ess_tail"]),
            "clean": as_bool(diag["clean"]),
            **details,
            "early_mean_pos_minus_neg": early,
            "late_mean_pos_minus_neg": late,
            "early_order": trajectory_order(early),
            "late_order": trajectory_order(late),
        })
    crossovers = pd.DataFrame(crossover_rows)
    pairwise = pairwise_metrics(filtered, draws)

    crossed = crossovers.loc[crossovers["crossover"]]
    directions = sorted(crossed["first_crossover_direction"].unique().tolist())
    summary_row = {
        "rhat_threshold": 1.05,
        "n_included": len(draws),
        "included_draws": ";".join(map(str, draws)),
        "n_full_clean": int(crossovers["clean"].sum()),
        "n_with_crossover": int(crossovers["crossover"].sum()),
        "all_crossover_status_same": bool(crossovers["crossover"].nunique() == 1),
        "first_directions": ";".join(directions) if directions else "none",
        "all_first_directions_same": bool(len(directions) <= 1),
        "min_first_crossover_trial": float(crossed["first_crossover_trial"].min()) if len(crossed) else np.nan,
        "max_first_crossover_trial": float(crossed["first_crossover_trial"].max()) if len(crossed) else np.nan,
    }
    output = root / "results" / "mac2b_m3_extra10" / "trajectory_similarity_rhat105"
    output.mkdir(parents=True, exist_ok=True)
    crossovers.to_csv(output / "crossover_by_draw.csv", index=False, encoding="utf-8-sig")
    pairwise.to_csv(output / "pairwise_shape_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summary_row]).to_csv(output / "crossover_summary.csv", index=False, encoding="utf-8-sig")

    plot_trajectories(filtered, eligible, crossovers, output)
    plot_differences(filtered, eligible, crossovers, output)
    plot_pairwise_heatmaps(pairwise, draws, output)

    lines = [
        "# mac2B/M3学习率后验中位曲线交叉检查",
        "",
        f"本分析按最大R-hat不超过1.05纳入{len(draws)}次拟合：{', '.join(map(str, draws))}。",
        f"其中仅{int(crossovers['clean'].sum())}次满足原预定义完整clean门槛；其余拟合ESS不足，因此以下结果属于探索性描述。",
        "",
        f"{int(crossovers['crossover'].sum())}/{len(draws)}次拟合的正、负反馈学习率后验中位曲线发生至少一次几何交叉。",
        f"交叉状态是否在全部拟合中一致：{'是' if summary_row['all_crossover_status_same'] else '否'}。",
        f"发生交叉的拟合中，首次交叉方向为：{summary_row['first_directions']}。",
        "",
        "这里的交叉是后验中位曲线的几何交叉，不代表学习率差值在联合后验意义上显著改变符号。",
        "R-hat合格但ESS不足的轨迹不能被视为已经完整收敛，也不能单独支持机制性结论。",
        "",
        "## 逐拟合结果",
        "",
        "| draw | clean | max R-hat | min bulk ESS | crossover | first trial | direction | n crossings | early order | late order |",
        "|---:|:---:|---:|---:|:---:|---:|:---|---:|:---:|:---:|",
    ]
    for row in crossovers.itertuples(index=False):
        first = "NA" if not np.isfinite(row.first_crossover_trial) else f"{row.first_crossover_trial:.2f}"
        lines.append(
            f"| {row.draw} | {'yes' if row.clean else 'no'} | {row.max_rhat:.4f} | "
            f"{row.min_ess_bulk:.1f} | {'yes' if row.crossover else 'no'} | {first} | "
            f"{row.first_crossover_direction} | {row.n_crossovers} | {row.early_order} | {row.late_order} |"
        )
    (output / "CROSSOVER_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(crossovers.to_string(index=False))
    print(f"\nIncluded draws: {draws}")
    print(f"Crossovers: {int(crossovers['crossover'].sum())}/{len(draws)}")
    print(f"All crossover status same: {summary_row['all_crossover_status_same']}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
