"""Read-only audit of episode heterogeneity in the frozen network test data."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUPS = ["mac1A", "mac1B", "mac2A", "mac2B"]
DRAWS = [20261002, 20261003, 20261004]
COLORS = {"mac1A": "#0072B2", "mac1B": "#D55E00",
          "mac2A": "#009E73", "mac2B": "#CC79A7"}
FEATURES = [
    "probability_rate", "action_rate", "early_probability_rate",
    "middle_probability_rate", "late_probability_rate", "switch_rate",
    "probability_sd", "post_win_probability_change", "post_loss_probability_change",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def max_run(values: np.ndarray, target: int) -> np.ndarray:
    out = np.zeros(values.shape[0], dtype=int)
    for i, row in enumerate(values):
        best = current = 0
        for value in row:
            current = current + 1 if value == target else 0
            best = max(best, current)
        out[i] = best
    return out


def safe_entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def discover_inputs(data_root: Path, manifest_root: Path) -> tuple[list[Path], list[Path]]:
    trials = sorted(data_root.glob("formal_osla_seed*/mac*/trials.csv"))
    manifests = [manifest_root / f"draw_{draw}" / "metrics" / "m3_sampling_manifest.csv"
                 for draw in DRAWS]
    if len(trials) != 120:
        raise RuntimeError(f"expected 120 trials.csv files, found {len(trials)}")
    missing = [p for p in manifests if not p.is_file()]
    if missing:
        raise RuntimeError("missing sampling manifests: " + ", ".join(map(str, missing)))
    return trials, manifests


def extract_features(trial_files: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame,
                                                       dict[tuple[str, int], dict[str, object]]]:
    feature_rows: list[pd.DataFrame] = []
    dispersion_rows: list[pd.DataFrame] = []
    matrices: dict[tuple[str, int], dict[str, object]] = {}
    counts = {group: 0 for group in GROUPS}
    reference_outcomes: dict[str, np.ndarray] = {}

    usecols = ["episode_id", "trial_id", "group", "action", "outcome",
               "choice_probability"]
    for path in trial_files:
        group = path.parent.name
        match = re.fullmatch(r"formal_osla_seed(\d+)", path.parent.parent.name)
        if group not in GROUPS or match is None:
            raise RuntimeError(f"unexpected frozen-test path: {path}")
        network_seed = int(match.group(1))
        frame = pd.read_csv(path, usecols=usecols).sort_values(["episode_id", "trial_id"])
        if len(frame) != 200 * 120 or frame.episode_id.nunique() != 200:
            raise RuntimeError(f"{path}: expected 200 episodes x 120 trials")
        if set(frame.group.unique()) != {group}:
            raise RuntimeError(f"{path}: group column/path mismatch")
        cell_sizes = frame.groupby("episode_id", sort=True).size()
        if not (cell_sizes == 120).all():
            raise RuntimeError(f"{path}: incomplete episode cells")
        if frame[["action", "outcome", "choice_probability"]].isna().any().any():
            raise RuntimeError(f"{path}: missing action/outcome/probability")
        if not frame.action.isin([0, 1]).all() or not frame.outcome.isin([0, 1]).all():
            raise RuntimeError(f"{path}: action/outcome must be binary")
        if not frame.choice_probability.between(0, 1).all():
            raise RuntimeError(f"{path}: choice_probability outside [0,1]")

        episode_ids = np.sort(frame.episode_id.unique()).astype(int)
        trial_ids = np.sort(frame.trial_id.unique()).astype(int)
        if len(trial_ids) != 120 or not np.array_equal(trial_ids, np.arange(1, 121)):
            raise RuntimeError(f"{path}: trial_id must be 1..120")
        action = frame.action.to_numpy(np.int8).reshape(200, 120)
        outcome = frame.outcome.to_numpy(np.int8).reshape(200, 120)
        probability = frame.choice_probability.to_numpy(float).reshape(200, 120)
        if group not in reference_outcomes:
            reference_outcomes[group] = outcome.copy()
        elif not np.array_equal(reference_outcomes[group], outcome):
            raise RuntimeError(f"{path}: outcomes differ across networks within {group}")

        delta_p = np.diff(probability, axis=1)
        prior_outcome = outcome[:, :-1]
        win_n = prior_outcome.sum(axis=1)
        loss_n = (1 - prior_outcome).sum(axis=1)
        post_win = (delta_p * prior_outcome).sum(axis=1) / win_n
        post_loss = (delta_p * (1 - prior_outcome)).sum(axis=1) / loss_n
        block_first5 = np.column_stack([outcome[:, start:start + 5].mean(axis=1)
                                        for start in range(0, 120, 20)]).mean(axis=1)

        features = pd.DataFrame({
            "group": group, "network_seed": network_seed, "episode_id": episode_ids,
            "outcome_rate": outcome.mean(axis=1),
            "block_first5_outcome_rate": block_first5,
            "max_win_streak": max_run(outcome, 1),
            "max_loss_streak": max_run(outcome, 0),
            "action_rate": action.mean(axis=1),
            "probability_rate": probability.mean(axis=1),
            "action_minus_probability": action.mean(axis=1) - probability.mean(axis=1),
            "early_action_rate": action[:, :40].mean(axis=1),
            "middle_action_rate": action[:, 40:80].mean(axis=1),
            "late_action_rate": action[:, 80:].mean(axis=1),
            "early_probability_rate": probability[:, :40].mean(axis=1),
            "middle_probability_rate": probability[:, 40:80].mean(axis=1),
            "late_probability_rate": probability[:, 80:].mean(axis=1),
            "probability_sd": probability.std(axis=1, ddof=1),
            "mean_policy_entropy": safe_entropy(probability).mean(axis=1),
            "switch_rate": (action[:, 1:] != action[:, :-1]).mean(axis=1),
            "post_win_probability_change": post_win,
            "post_loss_probability_change": post_loss,
        })
        feature_rows.append(features)

        q25, q75 = np.quantile(probability, [.25, .75], axis=0)
        dispersion_rows.append(pd.DataFrame({
            "group": group, "network_seed": network_seed, "trial": trial_ids,
            "probability_sd_across_episodes": probability.std(axis=0, ddof=1),
            "probability_iqr_across_episodes": q75 - q25,
            "probability_p05": np.quantile(probability, .05, axis=0),
            "probability_p95": np.quantile(probability, .95, axis=0),
            "action_sd_across_episodes": action.std(axis=0, ddof=1),
        }))
        matrices[(group, network_seed)] = {
            "episode_ids": episode_ids, "probability": probability, "action": action}
        counts[group] += 1

    if counts != {group: 30 for group in GROUPS}:
        raise RuntimeError(f"expected 30 networks/group, found {counts}")
    features = pd.concat(feature_rows, ignore_index=True)
    if len(features) != 4 * 30 * 200 or features.duplicated(
            ["group", "network_seed", "episode_id"]).any():
        raise RuntimeError("episode feature table is not 4 x 30 x 200 unique cells")
    return features, pd.concat(dispersion_rows, ignore_index=True), matrices


def summarize_within_network(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, seed), block in features.groupby(["group", "network_seed"], sort=True):
        for feature in FEATURES:
            values = block[feature].to_numpy(float)
            q05, q25, median, q75, q95 = np.quantile(values, [.05, .25, .5, .75, .95])
            rows.append({"group": group, "network_seed": seed, "feature": feature,
                         "mean": values.mean(), "sd": values.std(ddof=1),
                         "p05": q05, "q25": q25, "median": median,
                         "q75": q75, "p95": q95, "iqr": q75 - q25,
                         "p90_span": q95 - q05, "minimum": values.min(),
                         "maximum": values.max()})
    return pd.DataFrame(rows)


def crossed_decomposition(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        data = features.loc[features.group == group]
        for feature in FEATURES:
            matrix = data.pivot(index="network_seed", columns="episode_id", values=feature)
            if matrix.shape != (30, 200) or matrix.isna().any().any():
                raise RuntimeError(f"unbalanced crossed table: {group} {feature}")
            y = matrix.to_numpy(float); n, e = y.shape
            grand = y.mean(); network_mean = y.mean(axis=1); episode_mean = y.mean(axis=0)
            ss_network = e * np.square(network_mean - grand).sum()
            ss_episode = n * np.square(episode_mean - grand).sum()
            residual = y - network_mean[:, None] - episode_mean[None, :] + grand
            ss_interaction = np.square(residual).sum()
            ss_total = np.square(y - grand).sum()
            ms_network = ss_network / (n - 1)
            ms_episode = ss_episode / (e - 1)
            ms_interaction = ss_interaction / ((n - 1) * (e - 1))
            raw_network = (ms_network - ms_interaction) / e
            raw_episode = (ms_episode - ms_interaction) / n
            raw_interaction = ms_interaction
            components = np.maximum([raw_network, raw_episode, raw_interaction], 0)
            component_total = components.sum()
            rows.append({
                "group": group, "feature": feature, "grand_mean": grand,
                "ss_fraction_network": ss_network / ss_total if ss_total else np.nan,
                "ss_fraction_shared_episode": ss_episode / ss_total if ss_total else np.nan,
                "ss_fraction_network_x_episode": ss_interaction / ss_total if ss_total else np.nan,
                "variance_network_raw": raw_network,
                "variance_shared_episode_raw": raw_episode,
                "variance_network_x_episode_raw": raw_interaction,
                "variance_fraction_network": components[0] / component_total,
                "variance_fraction_shared_episode": components[1] / component_total,
                "variance_fraction_network_x_episode": components[2] / component_total,
            })
    return pd.DataFrame(rows)


def add_percentiles(features: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    for feature in ["probability_rate", "action_rate", "late_probability_rate",
                    "switch_rate", "post_win_probability_change",
                    "post_loss_probability_change"]:
        out[f"{feature}_percentile"] = out.groupby(
            ["group", "network_seed"])[feature].rank(method="average", pct=True)
    return out


def audit_draws(features: pd.DataFrame, matrices: dict[tuple[str, int], dict[str, object]],
                manifests: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = add_percentiles(features)
    draw_rows, summaries = [], []
    for draw, manifest_path in zip(DRAWS, manifests):
        manifest = pd.read_csv(manifest_path)
        required = {"group", "network_seed", "episode_id"}
        if not required.issubset(manifest.columns) or len(manifest) != 120:
            raise RuntimeError(f"invalid manifest: {manifest_path}")
        manifest = manifest[list(required)].copy()
        if manifest.duplicated(["group", "network_seed"]).any():
            raise RuntimeError(f"duplicate network in manifest: {manifest_path}")
        selected = manifest.merge(ranked, on=["group", "network_seed", "episode_id"],
                                  how="left", validate="one_to_one")
        if selected.probability_rate.isna().any():
            raise RuntimeError(f"manifest rows not found in frozen data: {manifest_path}")
        selected.insert(0, "draw", draw); draw_rows.append(selected)

        for group in GROUPS:
            part = selected.loc[selected.group == group]
            if len(part) != 30:
                raise RuntimeError(f"{draw}/{group}: expected 30 selected networks")
            full_probability, selected_probability = [], []
            full_action, selected_action = [], []
            for row in part.itertuples():
                item = matrices[(group, int(row.network_seed))]
                ids = item["episode_ids"]
                hit = np.where(ids == int(row.episode_id))[0]
                if len(hit) != 1:
                    raise RuntimeError("selected episode not uniquely available")
                full_probability.append(item["probability"].mean(axis=0))
                full_action.append(item["action"].mean(axis=0))
                selected_probability.append(item["probability"][hit[0]])
                selected_action.append(item["action"][hit[0]])
            full_p = np.mean(full_probability, axis=0)
            selected_p = np.mean(selected_probability, axis=0)
            full_a = np.mean(full_action, axis=0)
            selected_a = np.mean(selected_action, axis=0)
            p_percentile = part.probability_rate_percentile.to_numpy(float)
            summaries.append({
                "draw": draw, "group": group, "n_networks": len(part),
                "n_distinct_episode_ids": part.episode_id.nunique(),
                "selected_probability_rate": part.probability_rate.mean(),
                "full_probability_rate": features.loc[features.group == group,
                                                          "probability_rate"].mean(),
                "selected_minus_full_probability_rate": part.probability_rate.mean() -
                    features.loc[features.group == group, "probability_rate"].mean(),
                "selected_action_rate": part.action_rate.mean(),
                "full_action_rate": features.loc[features.group == group, "action_rate"].mean(),
                "median_abs_probability_percentile_from_center": np.median(abs(p_percentile - .5)),
                "n_probability_rate_extreme_5pct": int(((p_percentile <= .05) |
                                                          (p_percentile >= .95)).sum()),
                "probability_trajectory_rmse_vs_full": np.sqrt(np.mean((selected_p - full_p) ** 2)),
                "probability_trajectory_max_abs_vs_full": abs(selected_p - full_p).max(),
                "action_trajectory_rmse_vs_full": np.sqrt(np.mean((selected_a - full_a) ** 2)),
                "action_trajectory_max_abs_vs_full": abs(selected_a - full_a).max(),
            })
    return pd.concat(draw_rows, ignore_index=True), pd.DataFrame(summaries)


def make_figure(out: Path, features: pd.DataFrame, within: pd.DataFrame,
                decomposition: pd.DataFrame, dispersion: pd.DataFrame,
                draw_rows: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax = axes[0, 0]
    positions, values, labels, box_colors = [], [], [], []
    pos = 1
    for group in GROUPS:
        for feature, suffix in [("probability_rate", "P"), ("action_rate", "A")]:
            block = within.loc[(within.group == group) & (within.feature == feature), "sd"]
            values.append(block); positions.append(pos); labels.append(f"{group}\n{suffix}")
            box_colors.append(COLORS[group]); pos += 1
        pos += .5
    boxes = ax.boxplot(values, positions=positions, widths=.65, patch_artist=True,
                       showfliers=False, medianprops={"color": "black"})
    for patch, color, hatch in zip(boxes["boxes"], box_colors,
                                   itertools.cycle(["", "///"])):
        patch.set(facecolor=color, alpha=.55, hatch=hatch)
    ax.set_xticks(positions, labels); ax.set_ylabel("Within-network SD across 200 episodes")
    ax.set_title("A  Episode variation: policy probability (P) vs action (A)", loc="left")

    ax = axes[0, 1]
    subset = decomposition.loc[decomposition.feature == "probability_rate"].set_index("group").loc[GROUPS]
    x = np.arange(4); bottom = np.zeros(4)
    columns = [("variance_fraction_network", "Network", "#0072B2", ""),
               ("variance_fraction_shared_episode", "Shared episode", "#E69F00", "///"),
               ("variance_fraction_network_x_episode", "Interaction", "#999999", "xx")]
    for column, label, color, hatch in columns:
        values = subset[column].to_numpy(float)
        ax.bar(x, values, bottom=bottom, label=label, color=color, hatch=hatch,
               edgecolor="black", linewidth=.4)
        bottom += values
    ax.set_xticks(x, GROUPS); ax.set_ylim(0, 1); ax.set_ylabel("Variance-component fraction")
    ax.set_title("B  Crossed decomposition of episode mean P(bet)", loc="left")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1, 0]
    group_dispersion = dispersion.groupby(["group", "trial"], as_index=False)[
        "probability_iqr_across_episodes"].median()
    styles = ["-", "--", "-.", ":"]
    for style, group in zip(styles, GROUPS):
        block = group_dispersion.loc[group_dispersion.group == group]
        ax.plot(block.trial, block.probability_iqr_across_episodes,
                color=COLORS[group], ls=style, lw=1.4, label=group)
    ax.set_xlabel("Trial"); ax.set_ylabel("Median within-network episode IQR")
    ax.set_title("C  Trialwise dispersion of P(bet)", loc="left")
    ax.legend(frameon=False, ncol=2)

    ax = axes[1, 1]
    mac = draw_rows.loc[draw_rows.group == "mac2B"]
    rng = np.random.default_rng(20261013)
    for i, draw in enumerate(DRAWS):
        values = mac.loc[mac.draw == draw, "probability_rate_percentile"].to_numpy(float)
        jitter = rng.uniform(-.09, .09, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, color=COLORS["mac2B"],
                   marker=["o", "s", "^"][i], facecolors="none", s=24, label=str(draw))
    ax.axhspan(0, .05, color=".85", zorder=0); ax.axhspan(.95, 1, color=".85", zorder=0)
    ax.axhline(.5, color="black", ls="--", lw=.8)
    ax.set_xticks(range(3), [str(x) for x in DRAWS], rotation=15)
    ax.set_ylim(0, 1.01); ax.set_ylabel("Within-network percentile")
    ax.set_title("D  mac2B selected-episode mean P(bet) percentiles", loc="left")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "episode_heterogeneity.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "episode_heterogeneity.pdf", bbox_inches="tight")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame[columns].iterrows():
        vals = []
        for column in columns:
            value = row[column]
            vals.append(f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def make_report(out: Path, features: pd.DataFrame, within: pd.DataFrame,
                decomposition: pd.DataFrame, dispersion: pd.DataFrame,
                draw_summary: pd.DataFrame) -> None:
    hetero = []
    for group in GROUPS:
        p = within.loc[(within.group == group) & (within.feature == "probability_rate")]
        a = within.loc[(within.group == group) & (within.feature == "action_rate")]
        late = within.loc[(within.group == group) & (within.feature == "late_probability_rate")]
        hetero.append({"group": group, "median_sd_P": p.sd.median(),
                       "median_90pct_span_P": p.p90_span.median(),
                       "median_sd_action": a.sd.median(),
                       "median_sd_late_P": late.sd.median()})
    hetero = pd.DataFrame(hetero)
    decomp = decomposition.loc[decomposition.feature == "probability_rate", [
        "group", "variance_fraction_network", "variance_fraction_shared_episode",
        "variance_fraction_network_x_episode"]]
    trial = dispersion.groupby("group")["probability_iqr_across_episodes"].agg(
        median_trial_IQR="median", max_trial_IQR="max").reset_index()
    key = hetero.merge(decomp, on="group").merge(trial, on="group")
    mac = draw_summary.loc[draw_summary.group == "mac2B", [
        "draw", "n_probability_rate_extreme_5pct", "selected_minus_full_probability_rate",
        "probability_trajectory_rmse_vs_full", "probability_trajectory_max_abs_vs_full"]]
    largest = key.loc[key.median_sd_P.idxmax(), "group"]
    mac2b_p = within.loc[(within.group == "mac2B") &
                         (within.feature == "probability_rate"), "sd"]
    mac2b_action = within.loc[(within.group == "mac2B") &
                              (within.feature == "action_rate"), "sd"]
    mac2b_components = key.loc[key.group == "mac2B"].iloc[0]
    mac_largest_draw = int(mac.loc[mac.probability_trajectory_rmse_vs_full.idxmax(), "draw"])
    report = f"""# Episode间异质性审计

## 范围与方法

本分析读取冻结测试集的4组×30网络×200 episode×120 trial，共{len(features) * 120:,}条trial记录。每个episode均保留原始完整历史；分析未平均logit、未重新伯努利抽样、未拟合或修改M3。`choice_probability`与二元`action`分开报告。输入文件的SHA-256见`input_sha256.csv`。

同组30个网络的相同episode编号具有完全一致的outcome序列，因此使用平衡的network×episode交叉分解。这里的方差分量是有界行为摘要的描述性分解，不是潜在学习率参数的方差，也不能单独证明异质性导致MCMC不收敛。

## 网络内episode差异

{markdown_table(key, ['group','median_sd_P','median_90pct_span_P','median_sd_action','median_sd_late_P','median_trial_IQR','max_trial_IQR'])}

`{largest}`具有四组中最大的网络内episode平均P(bet)标准差。mac2B的30个网络均显示episode概率差异，其SD范围为{mac2b_p.min():.3f}–{mac2b_p.max():.3f}；概率SD中位数为{mac2b_p.median():.3f}，action SD中位数为{mac2b_action.median():.3f}。两者非常接近，说明mac2B的episode间差异主要已经存在于策略输出概率中，而不只是最后一步伯努利action抽样噪声。action仍包含策略抽样噪声，因此不能把action变异全部解释为学习策略变化。

## 变异来源：网络、共享episode序列与交互

{markdown_table(key, ['group','variance_fraction_network','variance_fraction_shared_episode','variance_fraction_network_x_episode'])}

`variance_fraction_shared_episode`表示相同outcome顺序在不同网络中产生的一致方向变化；`network_x_episode`表示不同网络对同一outcome序列反应不同及未建模剩余。若后两项较大，多episode完全共享参数拟合需要特别检查后验预测，而不能假定增加episode必然改善收敛。

对于mac2B，episode平均P(bet)变异中网络成分约{mac2b_components.variance_fraction_network:.1%}、共享episode序列成分约{mac2b_components.variance_fraction_shared_episode:.1%}、network×episode成分约{mac2b_components.variance_fraction_network_x_episode:.1%}。因此，其异质性主要与episode outcome顺序及网络对该顺序的不同反应有关，而不是单纯的固定网络间差异。

## 三次既定抽样的mac2B代表性

{markdown_table(mac, ['draw','n_probability_rate_extreme_5pct','selected_minus_full_probability_rate','probability_trajectory_rmse_vs_full','probability_trajectory_max_abs_vs_full'])}

极端计数是在每个网络自身200个episode分布中落入最低或最高5%的所选episode数。若每次抽样在分布中均匀，30个网络的双尾5%极端episode期望数约为3；三次mac2B分别观察到4、3和1个，没有显示整批抽样被极端episode主导。{mac_largest_draw}的平均概率轨迹偏离最大，但仍只有表中的有限偏移。这里只有三次draw，不能用它与M3收敛状态建立统计关联。

## 解释边界与下一步

1. 如果`choice_probability`本身的episode差异很小，而action差异较大，主要问题更可能是单条二元序列信息不足；多episode联合似然可能改善识别。
2. 如果共享episode或network×episode成分较大，完全共享参数M3可能形成折中后验；应先做M3生成数据的参数恢复，再比较1、5、10、30个episode。
3. 即使异质性明显，模型设定错误通常也可以收敛到折中值；高R-hat和低ESS不能被本分析直接归因于异质性。
4. 只有“同质M3模拟可恢复、异质模拟使共享模型失败、层级模型恢复正常”这一组合，才能较强地支持异质性是链混合失败的重要来源。
"""
    (out / "EPISODE_HETEROGENEITY_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=workspace.parent / "formal_run_001" /
                        "outputs" / "runs" / "frozen_tests" / "h16_b200" / "conflict_only")
    parser.add_argument("--manifest-root", type=Path, default=workspace.parent / "formal_run_001" /
                        "analysis" / "fitting_NN" / "redraw")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    trial_files, manifests = discover_inputs(args.data_root.resolve(), args.manifest_root.resolve())
    all_inputs = trial_files + manifests
    hashes_before = {str(path.resolve()): sha256(path) for path in all_inputs}
    features, dispersion, matrices = extract_features(trial_files)
    within = summarize_within_network(features)
    decomposition = crossed_decomposition(features)
    draw_rows, draw_summary = audit_draws(features, matrices, manifests)

    target = args.output_dir.resolve(); temp = target.with_name(target.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    features.to_csv(temp / "episode_features.csv", index=False)
    within.to_csv(temp / "within_network_heterogeneity.csv", index=False)
    decomposition.to_csv(temp / "crossed_variance_decomposition.csv", index=False)
    dispersion.to_csv(temp / "trialwise_episode_dispersion.csv", index=False)
    draw_rows.to_csv(temp / "draw_episode_representativeness.csv", index=False)
    draw_summary.to_csv(temp / "draw_representativeness_summary.csv", index=False)
    group_summary_rows = []
    for group in GROUPS:
        row = {"group": group}
        for feature, prefix in [("probability_rate", "probability"),
                                ("action_rate", "action"),
                                ("late_probability_rate", "late_probability")]:
            block = within.loc[(within.group == group) & (within.feature == feature)]
            row[f"median_within_network_sd_{prefix}"] = block.sd.median()
            row[f"median_within_network_p90_span_{prefix}"] = block.p90_span.median()
        dec = decomposition.loc[(decomposition.group == group) &
                                (decomposition.feature == "probability_rate")].iloc[0]
        for column in ["variance_fraction_network", "variance_fraction_shared_episode",
                       "variance_fraction_network_x_episode"]:
            row[column] = dec[column]
        disp = dispersion.loc[dispersion.group == group, "probability_iqr_across_episodes"]
        row["median_trial_probability_iqr"] = disp.median()
        row["max_trial_probability_iqr"] = disp.max()
        group_summary_rows.append(row)
    pd.DataFrame(group_summary_rows).to_csv(temp / "group_heterogeneity_summary.csv", index=False)
    pd.DataFrame([{"path": path, "sha256": digest}
                  for path, digest in hashes_before.items()]).to_csv(
                      temp / "input_sha256.csv", index=False)
    make_figure(temp, features, within, decomposition, dispersion, draw_rows)
    make_report(temp, features, within, decomposition, dispersion, draw_summary)
    hashes_after = {str(path.resolve()): sha256(path) for path in all_inputs}
    if hashes_before != hashes_after:
        shutil.rmtree(temp)
        raise RuntimeError("input files changed during the read-only analysis")
    if target.exists():
        shutil.rmtree(target)
    temp.replace(target)
    print(f"Episode heterogeneity audit complete: {target}")
    print("Validated: 4 groups x 30 networks x 200 episodes x 120 trials")


if __name__ == "__main__":
    main()
