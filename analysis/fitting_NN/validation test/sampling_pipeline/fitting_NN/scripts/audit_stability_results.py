"""Read-only audit of the frozen three-draw episode-sampling results."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

GENERATED = {"log_lik", "lr_pos_time", "lr_neg_time", "w_time", "p_time",
             "L_time", "y_pred", "choice_rep", "lp__"}
LR_VARS = ("lr_pos_mu1", "lr_pos_mu2", "lr_neg_mu1", "lr_neg_mu2")
DRAWS = [20261002, 20261003, 20261004]
MODELS = ["M1", "M2", "M3"]
GROUPS = ["mac1A", "mac1B", "mac2A", "mac2B"]
EXPECTED_FAILURES = {
    (20261002, "M2", "mac1B"), (20261002, "M3", "mac2B"),
    (20261003, "M3", "mac1A"), (20261003, "M2", "mac1B"),
    (20261003, "M1", "mac2A"), (20261003, "M3", "mac2B"),
    (20261004, "M3", "mac1A"), (20261004, "M3", "mac2A"),
    (20261004, "M3", "mac2B"),
}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def family(value: object) -> str:
    return str(value).split("[", 1)[0]


def as_bool(value: object) -> bool:
    return bool(value) if isinstance(value, (bool, np.bool_)) else str(value).lower() == "true"


def require(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise RuntimeError(f"{label}: missing columns {missing}")


def text_value(value: object) -> str:
    if value is None or pd.isna(value):
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3f}"
    return str(value)


def md_table(frame: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines += ["| " + " | ".join(text_value(row[c]) for c in columns) + " |"
              for _, row in frame.loc[:, columns].iterrows()]
    return "\n".join(lines)


def input_files(root: Path) -> list[Path]:
    files = [root / "config" / "analysis_config.json"]
    summary_names = ["convergence_all_fits.csv", "model_comparison_by_draw.csv",
                     "model_pairwise_by_draw.csv", "model_stability.csv",
                     "mac2b_m3_parameters_by_draw.csv", "mac2b_m3_parameter_stability.csv",
                     "mac2b_m3_trajectory_stability.csv", "mac2b_m3_qualitative_trajectory.csv"]
    files += [root / "results" / "summary" / name for name in summary_names]
    for draw in DRAWS:
        dr = root / "results" / f"draw_{draw}"
        expected_fit_dirs = {f"{model}_condA_{group}_final"
                             for model, group in itertools.product(MODELS, GROUPS)}
        fits_root = dr / "fits"
        actual_fit_dirs = ({p.name for p in fits_root.iterdir() if p.is_dir()}
                           if fits_root.is_dir() else set())
        if actual_fit_dirs != expected_fit_dirs:
            missing_dirs = sorted(expected_fit_dirs - actual_fit_dirs)
            extra_dirs = sorted(actual_fit_dirs - expected_fit_dirs)
            raise RuntimeError(f"draw {draw} must contain exactly 12 fit directories; "
                               f"missing={missing_dirs}, extra={extra_dirs}")
        files += [dr / "metrics" / name for name in
                  ["ic_comparison.csv", "ic_pairwise.csv", "mac2b_m3_group_parameters.csv",
                   "mac2b_m3_posterior_trajectory.csv"]]
        for model, group in itertools.product(MODELS, GROUPS):
            fit = dr / "fits" / f"{model}_condA_{group}_final"
            files += [fit / name for name in
                      ["parameter_summary.csv", "diagnostic_summary.csv", "fit_provenance.json", "COMPLETE"]]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise RuntimeError(f"missing {len(missing)} audit inputs:\n" + "\n".join(map(str, missing[:20])))
    return sorted({p.resolve() for p in files}, key=lambda p: str(p).lower())


def hash_frame(paths: list[Path], root: Path) -> pd.DataFrame:
    return pd.DataFrame([{"relative_path": p.relative_to(root).as_posix(),
                          "bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths])


def fit_diagnostics(root: Path) -> pd.DataFrame:
    rows = []
    for draw, model, group in itertools.product(DRAWS, MODELS, GROUPS):
        fit = root / "results" / f"draw_{draw}" / "fits" / f"{model}_condA_{group}_final"
        pars = pd.read_csv(fit / "parameter_summary.csv")
        chains = pd.read_csv(fit / "diagnostic_summary.csv")
        require(pars, {"variable", "rhat", "ess_bulk"}, str(fit))
        require(chains, {"num_divergent", "num_max_treedepth", "ebfmi"}, str(fit))
        pars = pars.loc[~pars["variable"].map(family).isin(GENERATED)].copy()
        if pars.empty:
            raise RuntimeError(f"no fitted parameters: {fit}")
        rhat = pd.to_numeric(pars["rhat"], errors="coerce")
        bulk = pd.to_numeric(pars["ess_bulk"], errors="coerce")
        tail_ok = "ess_tail" in pars and pars["ess_tail"].notna().any()
        tail = pd.to_numeric(pars["ess_tail"], errors="coerce") if tail_ok else pd.Series(dtype=float)
        div = int(pd.to_numeric(chains["num_divergent"]).sum())
        depth = int(pd.to_numeric(chains["num_max_treedepth"]).sum())
        bfmi = float(pd.to_numeric(chains["ebfmi"], errors="coerce").min())
        max_rhat, min_bulk = float(rhat.max()), float(bulk.min())
        min_tail = float(tail.min()) if tail_ok else math.nan
        clean = div == 0 and depth == 0 and max_rhat <= 1.05 and min_bulk >= 400
        rows.append({"draw": draw, "model": model, "group": group,
                     "max_rhat": max_rhat, "min_ess_bulk": min_bulk,
                     "min_ess_tail": min_tail, "tail_ess_evaluable": tail_ok,
                     "n_rhat_gt_1p01": int((rhat > 1.01).sum()),
                     "n_rhat_gt_1p05": int((rhat > 1.05).sum()),
                     "n_bulk_ess_lt_400": int((bulk < 400).sum()),
                     "n_tail_ess_lt_400": int((tail < 400).sum()) if tail_ok else pd.NA,
                     "divergences": div, "treedepth_hits": depth, "ebfmi_min": bfmi,
                     "predefined_clean": clean,
                     "posthoc_rhat_gt_1p01": max_rhat > 1.01,
                     "posthoc_bulk_ess_lt_400": min_bulk < 400,
                     "posthoc_tail_ess_lt_400": min_tail < 400 if tail_ok else pd.NA,
                     "posthoc_ebfmi_lt_0p3": bfmi < 0.3,
                     "hmc_geometry_flag": div > 0 or depth > 0 or bfmi < 0.3,
                     "chain_mixing_flag": max_rhat > 1.01 or min_bulk < 400 or
                                          (tail_ok and min_tail < 400)})
    out = pd.DataFrame(rows).sort_values(["draw", "model", "group"]).reset_index(drop=True)
    if len(out) != 36 or out[["draw", "model", "group"]].duplicated().any():
        raise RuntimeError("expected exactly 36 unique fits")
    return out


def validate_diagnostics(root: Path, audit: pd.DataFrame) -> None:
    failures = set(map(tuple, audit.loc[~audit["predefined_clean"],
                                         ["draw", "model", "group"]].itertuples(index=False, name=None)))
    if int(audit["predefined_clean"].sum()) != 27 or failures != EXPECTED_FAILURES:
        raise RuntimeError(f"frozen convergence facts changed: failures={sorted(failures)}")
    old = pd.read_csv(root / "results" / "summary" / "convergence_all_fits.csv")
    require(old, {"draw", "model", "group", "max_rhat", "min_ess_bulk", "divergences",
                  "treedepth_hits", "clean"}, "convergence_all_fits.csv")
    x = audit.merge(old, on=["draw", "model", "group"], suffixes=("_audit", "_old"), validate="one_to_one")
    for name in ["max_rhat", "min_ess_bulk"]:
        if not np.allclose(x[f"{name}_audit"], x[f"{name}_old"], rtol=1e-8, atol=1e-10):
            raise RuntimeError(f"independent audit did not reproduce {name}")
    for name in ["divergences", "treedepth_hits"]:
        if not (x[f"{name}_audit"].astype(int) == x[f"{name}_old"].astype(int)).all():
            raise RuntimeError(f"independent audit did not reproduce {name}")
    if not (x["predefined_clean"].map(as_bool) == x["clean"].map(as_bool)).all():
        raise RuntimeError("independent audit did not reproduce clean flags")


def comparison_audit(root: Path) -> pd.DataFrame:
    comp = pd.read_csv(root / "results" / "summary" / "model_comparison_by_draw.csv")
    pairs = pd.read_csv(root / "results" / "summary" / "model_pairwise_by_draw.csv")
    require(comp, {"draw", "group", "model", "looic", "waic", "rank_looic", "rank_waic",
                   "n_k_gt_07", "n_k_gt_10", "n_k_inf", "max_k"}, "model comparison")
    require(pairs, {"draw", "group", "model_a", "model_b", "criterion", "delta", "se_paired"},
            "pairwise comparison")
    if len(comp) != 36 or comp[["draw", "group", "model"]].duplicated().any():
        raise RuntimeError("model comparison must have 36 unique rows")
    rows = []
    for draw, group in itertools.product(DRAWS, GROUPS):
        block = comp.loc[(comp.draw == draw) & (comp.group == group)]
        if len(block) != 3:
            raise RuntimeError(f"comparison missing models: {draw} {group}")
        winners = {c: str(block.loc[block[c.lower()].astype(float).idxmin(), "model"])
                   for c in ["LOOIC", "WAIC"]}
        for _, source in block.iterrows():
            row = source.to_dict()
            for criterion, winner in winners.items():
                prefix, model = criterion.lower(), str(source["model"])
                row[f"{prefix}_winner"] = winner
                if model == winner:
                    delta, se = 0.0, 0.0
                else:
                    hit = pairs.loc[(pairs.draw == draw) & (pairs.group == group) &
                                    (pairs.criterion == criterion) &
                                    (((pairs.model_a == model) & (pairs.model_b == winner)) |
                                     ((pairs.model_a == winner) & (pairs.model_b == model)))]
                    if len(hit) != 1:
                        raise RuntimeError(f"pairwise row missing: {draw} {group} {criterion}")
                    p = hit.iloc[0]
                    delta = float(p.delta) if p.model_a == model else -float(p.delta)
                    se = float(p.se_paired)
                row[f"{prefix}_delta_vs_winner"] = delta
                row[f"{prefix}_se_vs_winner"] = se
            vals = pd.to_numeric(pd.Series([source["n_k_gt_07"], source["n_k_gt_10"],
                                             source["n_k_inf"], source["max_k"]]), errors="coerce")
            row["pareto_evaluable"] = bool(vals.notna().all())
            if not row["pareto_evaluable"]:
                status = "not_evaluable"
            elif float(source["n_k_inf"]) > 0 or float(source["n_k_gt_10"]) > 0:
                status = "unreliable"
            elif float(source["n_k_gt_07"]) > 0:
                status = "caution"
            else:
                status = "acceptable"
            row["pareto_status"] = status
            row["ranking_interpretation"] = "descriptive_only"
            row["ranking_direction_reportable"] = status == "acceptable"
            row["looic_reportable_winner"] = (row["looic_winner"] if status == "acceptable"
                                                else "withheld_due_to_pareto")
            row["waic_reportable_winner"] = (row["waic_winner"] if status == "acceptable"
                                               else "withheld_due_to_pareto")
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(["draw", "group", "model"]).reset_index(drop=True)
    for group in GROUPS:
        b = out.loc[out.group == group]
        if b.looic_winner.nunique() != 1 or b.waic_winner.nunique() != 1:
            raise RuntimeError("frozen winner-stability fact changed")
    return out


def mac2b_audit(root: Path, diagnostics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = root / "results" / "summary"
    params = pd.read_csv(summary / "mac2b_m3_parameters_by_draw.csv")
    shifts = pd.read_csv(summary / "mac2b_m3_parameter_stability.csv")
    qual = pd.read_csv(summary / "mac2b_m3_qualitative_trajectory.csv")
    traj = pd.read_csv(summary / "mac2b_m3_trajectory_stability.csv")
    require(params, {"draw", "variable", "mean", "sd"}, "mac2B parameters")
    require(shifts, {"variable", "draw_a", "draw_b", "standardized_shift", "within_one_sd",
                     "primary_lr_parameter"}, "parameter stability")
    require(qual, {"draw", "early_pos", "early_neg", "late_pos", "late_neg", "early_order",
                   "late_order", "crossover"}, "qualitative trajectory")
    require(traj, {"draw_a", "draw_b", "trajectory", "rmse", "max_abs_difference",
                   "median_abs_z", "fraction_abs_z_le_1p96", "stable"}, "trajectory stability")
    mac = diagnostics.loc[(diagnostics.model == "M3") & (diagnostics.group == "mac2B")].copy()
    if len(mac) != 3 or mac.predefined_clean.any():
        raise RuntimeError("all three mac2B/M3 fits must be non-clean")
    mac = mac.merge(qual, on="draw", validate="one_to_one")
    for variable in LR_VARS:
        p = params.loc[params.variable == variable, ["draw", "mean", "sd"]]
        if len(p) != 3:
            raise RuntimeError(f"missing summaries for {variable}")
        mac = mac.merge(p.rename(columns={"mean": f"{variable}_mean", "sd": f"{variable}_sd"}),
                        on="draw", validate="one_to_one")
        s = shifts.loc[shifts.variable == variable]
        mac[f"{variable}_max_pairwise_shift"] = float(s.standardized_shift.max())
        mac[f"{variable}_all_within_one_sd"] = s.within_one_sd.map(as_bool).all()
    for prefix in ["lr_pos", "lr_neg"]:
        b = traj.loc[traj.trajectory == prefix]
        for draw in DRAWS:
            involved = b.loc[(b.draw_a == draw) | (b.draw_b == draw)]
            mac.loc[mac.draw == draw, f"{prefix}_worst_fraction_abs_z_le_1p96"] = float(
                involved.fraction_abs_z_le_1p96.min())
            mac.loc[mac.draw == draw, f"{prefix}_max_pairwise_rmse"] = float(involved.rmse.max())
    mac["interpretation"] = "sampling stability unsupported; confounded by MCMC non-convergence"
    primary = shifts.loc[shifts.primary_lr_parameter.map(as_bool)].copy()
    over = primary.loc[~primary.within_one_sd.map(as_bool)]
    observed = set(map(tuple, over[["draw_a", "draw_b"]].astype(int).itertuples(index=False, name=None)))
    if len(over) != 2 or set(over.variable) != {"lr_neg_mu1"} or observed != {
            (20261002, 20261003), (20261002, 20261004)}:
        raise RuntimeError("frozen lr_neg_mu1 shift pattern changed")
    cross = {int(r.draw): as_bool(r.crossover) for r in qual.itertuples()}
    if cross != {20261002: True, 20261003: False, 20261004: True}:
        raise RuntimeError(f"frozen crossover pattern changed: {cross}")
    worst = mac.sort_values(["max_rhat", "min_ess_bulk"], ascending=[False, True]).iloc[0]
    if int(worst["draw"]) != 20261003:
        raise RuntimeError("20261003 must remain the worst-mixing mac2B/M3 fit")
    return mac.sort_values("draw"), primary, traj


def make_figure(root: Path, out: Path, diag: pd.DataFrame, shifts: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
    order = pd.MultiIndex.from_tuples(list(itertools.product(MODELS, GROUPS)))
    rhat = diag.pivot(index="draw", columns=["model", "group"], values="max_rhat").reindex(DRAWS, columns=order)
    ess = diag.pivot(index="draw", columns=["model", "group"], values="min_ess_bulk").reindex(DRAWS, columns=order)
    labels = [f"{m}-{g}" for m, g in order]
    fig = plt.figure(figsize=(12, 8.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=.35, wspace=.28)
    small = grid[0, 0].subgridspec(2, 1, hspace=.48)
    a1, a2 = fig.add_subplot(small[0]), fig.add_subplot(small[1])
    im = a1.imshow(rhat.to_numpy(float), aspect="auto", cmap="viridis", vmin=1,
                    vmax=max(1.1, float(np.nanmax(rhat.to_numpy(float)))))
    a1.set_title("A  Maximum R-hat"); fig.colorbar(im, ax=a1, fraction=.03, pad=.02)
    im = a2.imshow(np.maximum(ess.to_numpy(float), 1), aspect="auto", cmap="cividis",
                    norm=LogNorm(vmin=max(1, float(np.nanmin(ess.to_numpy(float)))),
                                 vmax=max(400, float(np.nanmax(ess.to_numpy(float))))))
    a2.set_title("Minimum bulk ESS (log scale)"); fig.colorbar(im, ax=a2, fraction=.03, pad=.02)
    for ax in [a1, a2]:
        ax.set_yticks(range(3), [str(x) for x in DRAWS])
        ax.set_xticks(range(12), labels, rotation=55, ha="right")
    b = fig.add_subplot(grid[0, 1])
    for color, style, draw in zip(COLORS, ["-", "--", ":"], DRAWS):
        d = pd.read_csv(root / "results" / f"draw_{draw}" / "metrics" /
                        "mac2b_m3_posterior_trajectory.csv")
        b.plot(d.trial, d.lr_pos_median, color=color, ls=style, marker="o", markevery=12,
               markersize=2.8, label=f"{draw} win (non-clean)")
        b.plot(d.trial, d.lr_neg_median, color=color, ls=style, marker="x", markevery=12,
               markersize=3.2, alpha=.70,
               label=f"{draw} loss (non-clean)")
    b.set(title="B  mac2B/M3 posterior median trajectories", xlabel="Feedback trial",
          ylabel="Learning rate", ylim=(0, 1)); b.spines[["top", "right"]].set_visible(False)
    b.legend(frameon=False, ncol=2)
    c = fig.add_subplot(grid[1, :]); x = np.arange(4)
    for j, ((d1, d2), marker) in enumerate(zip(itertools.combinations(DRAWS, 2), ["o", "s", "^"])):
        s = shifts.loc[(shifts.draw_a == d1) & (shifts.draw_b == d2)].set_index("variable")
        c.scatter(x + (j - 1) * .14, [s.loc[v, "standardized_shift"] for v in LR_VARS],
                  color=COLORS[j], marker=marker, s=38, label=f"{str(d1)[-2:]}–{str(d2)[-2:]}")
    c.axhline(1, color="black", ls="--", lw=.9, label="1 pooled SD")
    c.axhline(1.96, color=".45", ls=":", lw=.8, label="1.96 pooled SD")
    c.set_xticks(x, LR_VARS); c.set(ylabel="Standardized posterior shift",
                                     title="C  mac2B/M3 group-parameter shifts")
    c.spines[["top", "right"]].set_visible(False); c.legend(frameon=False, ncol=5)
    fig.text(.01, .01, "All mac2B/M3 fits are non-clean; trajectory and shift panels are descriptive only.", fontsize=7)
    fig.savefig(out / "sampling_stability_audit.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "sampling_stability_audit.pdf", bbox_inches="tight")
    plt.close(fig)


def make_report(out: Path, diag: pd.DataFrame, mac: pd.DataFrame, shifts: pd.DataFrame,
                traj: pd.DataFrame, comp: pd.DataFrame) -> None:
    failed = diag.loc[~diag.predefined_clean]
    pareto = comp.pareto_status.value_counts().to_dict()
    report = f"""# Episode抽样稳定性独立审计报告

## 执行摘要

- 原预定义收敛门槛通过：**{int(diag.predefined_clean.sum())}/36**；未通过：**{len(failed)}/36**。
- 三次抽样的WAIC/LOOIC胜出模型在每组内一致，但仅作描述性报告。
- 三个mac2B/M3均未通过预定义门槛；20261003和20261004存在明显链混合失败。
- 关键后验的抽样稳定性未获支持，且受MCMC未收敛混杂；现有结果不能分离真实抽样敏感性与计算误差。
- 20261003的“不交叉”恰好来自三次中链混合最差的mac2B/M3拟合，不作为机制证据。

## 方法

原clean门槛为：零divergence、零max-treedepth hit、最大R-hat≤1.05、最小bulk ESS≥400。另报告事后解释性诊断R-hat>1.01、bulk/tail ESS<400与E-BFMI<0.3，不用它们改写原标准。tail ESS字段完整：**{bool(diag.tail_ess_evaluable.all())}**。审计未读取`fit.rds`，且审计前后核验了全部输入哈希。

## 九个未通过拟合

{md_table(failed, ['draw','model','group','max_rhat','min_ess_bulk','min_ess_tail','divergences','treedepth_hits','ebfmi_min'])}

## mac2B/M3重点审计

{md_table(mac, ['draw','max_rhat','min_ess_bulk','min_ess_tail','divergences','treedepth_hits','ebfmi_min','early_order','late_order','crossover'])}

三个拟合均非clean，以下差异仅作数值描述，不作机制解释。

### 学习率参数偏移

{md_table(shifts, ['variable','draw_a','draw_b','standardized_shift','within_one_sd'])}

`lr_neg_mu1`在20261002–20261003和20261002–20261004超过1 pooled posterior SD。由于相关拟合未可靠收敛，不能把偏移归因于随机抽样。

### 逐trial轨迹

{md_table(traj, ['draw_a','draw_b','trajectory','rmse','max_abs_difference','fraction_abs_z_le_1p96','stable'])}

## 模型比较可靠性

Pareto-k状态：acceptable={pareto.get('acceptable',0)}，caution={pareto.get('caution',0)}，unreliable={pareto.get('unreliable',0)}，not_evaluable={pareto.get('not_evaluable',0)}。胜出顺序仅作描述性结果；只有Pareto-k为acceptable的行才在审计表的`*_reportable_winner`列保留排名方向，其余行明确标为`withheld_due_to_pareto`。未收敛或Pareto-k警告存在时，不解释为强模型选择证据。

## 可引用结论

> 三次预定episode抽样产生了相同的描述性模型胜出顺序，但关键mac2B/M3拟合均未完全达到预定义收敛标准，且两次存在明显链混合失败。因此，关键学习率后验的抽样稳定性未获支持，并受到MCMC未收敛的混杂；当前结果无法区分真实抽样敏感性与计算误差。

本报告没有追加采样、参数调高、M3重参数化、选择性替换结果或修改论文主文。
"""
    (out / "SAMPLING_STABILITY_AUDIT.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / "config" / "analysis_config.json").read_text(encoding="utf-8"))
    if config.get("draws") != DRAWS or config.get("models") != MODELS or config.get("groups") != GROUPS:
        raise RuntimeError("audit is locked to the approved draws/models/groups")
    paths = input_files(root); before = hash_frame(paths, root)
    diag = fit_diagnostics(root); validate_diagnostics(root, diag)
    comp = comparison_audit(root); mac, shifts, traj = mac2b_audit(root, diag)
    results = root / "results"; target = results / "audit"; temp = results / f"audit.__tmp__.{os.getpid()}"
    if temp.exists(): shutil.rmtree(temp)
    temp.mkdir(parents=True)
    try:
        diag.to_csv(temp / "fit_diagnostic_flags.csv", index=False)
        mac.to_csv(temp / "mac2b_m3_audit.csv", index=False)
        comp.to_csv(temp / "model_comparison_reliability.csv", index=False)
        before.to_csv(temp / "input_snapshot_sha256.csv", index=False)
        make_figure(root, temp, diag, shifts)
        make_report(temp, diag, mac, shifts, traj, comp)
        if not before.equals(hash_frame(paths, root)):
            raise RuntimeError("audit inputs changed during execution")
        if target.exists(): shutil.rmtree(target)
        temp.replace(target)
    except Exception:
        if temp.exists(): shutil.rmtree(temp)
        raise
    print(f"Audit complete: {target}")
    print("Acceptance checks: 27/36 clean; nine expected failures; mac2B/M3 all non-clean")


if __name__ == "__main__":
    main()
