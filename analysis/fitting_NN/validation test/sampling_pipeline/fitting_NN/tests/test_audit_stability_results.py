from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


DRAWS = [20261002, 20261003, 20261004]
MODELS = ["M1", "M2", "M3"]
GROUPS = ["mac1A", "mac1B", "mac2A", "mac2B"]
FAILURES = {
    (20261002, "M2", "mac1B"): (1.0050, 1421.0, 2),
    (20261002, "M3", "mac2B"): (1.0223, 224.55, 0),
    (20261003, "M3", "mac1A"): (1.2882, 10.41, 0),
    (20261003, "M2", "mac1B"): (1.0025, 1436.0, 2),
    (20261003, "M1", "mac2A"): (1.0258, 237.43, 0),
    (20261003, "M3", "mac2B"): (1.1160, 23.65, 0),
    (20261004, "M3", "mac1A"): (1.5688, 6.90, 0),
    (20261004, "M3", "mac2A"): (1.5312, 7.14, 0),
    (20261004, "M3", "mac2B"): (1.0820, 44.34, 0),
}
LR_VARS = ["lr_pos_mu1", "lr_pos_mu2", "lr_neg_mu1", "lr_neg_mu2"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def trajectory(draw: int) -> pd.DataFrame:
    trial = np.arange(1, 121)
    pos = np.where(trial <= 20, .40, np.where(trial > 100, .40 if draw == 20261003 else .20, .30))
    neg = np.full(120, .30)
    return pd.DataFrame({"trial": trial, "lr_pos_median": pos, "lr_pos_sd": .08,
                         "lr_neg_median": neg, "lr_neg_sd": .08})


def create_fixture(root: Path) -> None:
    (root / "config").mkdir(parents=True)
    (root / "config" / "analysis_config.json").write_text(json.dumps(
        {"draws": DRAWS, "models": MODELS, "groups": GROUPS}), encoding="utf-8")
    convergence, comparisons, pairwise, parameters = [], [], [], []
    trajectories = {draw: trajectory(draw) for draw in DRAWS}
    means = {
        20261002: [.20, .30, .10, .40],
        20261003: [.21, .31, .40, .41],
        20261004: [.22, .32, .45, .42],
    }
    for draw, model, group in itertools.product(DRAWS, MODELS, GROUPS):
        rhat, ess, div = FAILURES.get((draw, model, group), (1.001, 1000.0, 0))
        fit = root / "results" / f"draw_{draw}" / "fits" / f"{model}_condA_{group}_final"
        write_csv(fit / "parameter_summary.csv", [
            {"variable": "theta", "mean": 0, "sd": 1, "rhat": rhat,
             "ess_bulk": ess, "ess_tail": max(5, ess * .9)},
            {"variable": "log_lik[1,1]", "mean": -1, "sd": 1, "rhat": 2,
             "ess_bulk": 1, "ess_tail": 1},
        ])
        write_csv(fit / "diagnostic_summary.csv", [
            {"chain": chain, "num_divergent": div if chain == 1 else 0,
             "num_max_treedepth": 0, "ebfmi": .55 + chain * .01}
            for chain in range(1, 5)
        ])
        (fit / "fit_provenance.json").write_text(json.dumps({"draw": draw}), encoding="utf-8")
        (fit / "COMPLETE").write_text("complete\n", encoding="utf-8")
        clean = div == 0 and rhat <= 1.05 and ess >= 400
        convergence.append({"draw": draw, "model": model, "group": group,
                            "max_rhat": rhat, "min_ess_bulk": ess,
                            "divergences": div, "treedepth_hits": 0, "clean": clean})
    for draw, group in itertools.product(DRAWS, GROUPS):
        block = []
        for rank, model in enumerate(["M3", "M2", "M1"], 1):
            value = 100 + 10 * (rank - 1)
            block.append({"group": group, "model": model, "n_obs": 120,
                          "looic": value, "se_looic": 2, "waic": value + .5,
                          "se_waic": 2, "p_loo": 5, "p_waic": 5,
                          "n_k_gt_07": 0, "n_k_gt_10": 0, "n_k_inf": 0,
                          "max_k": .4, "rank_looic": rank, "rank_waic": rank,
                          "criterion_agree": True})
        for row in block:
            comparisons.append({"draw": draw, **row})
        for a, b in itertools.combinations(MODELS, 2):
            scores = {r["model"]: r for r in block}
            for criterion in ["LOOIC", "WAIC"]:
                key = criterion.lower()
                delta = scores[a][key] - scores[b][key]
                pairwise.append({"draw": draw, "group": group, "model_a": a,
                                 "model_b": b, "criterion": criterion, "delta": delta,
                                 "se_paired": 1.5, "abs_delta_over_se": abs(delta) / 1.5,
                                 "direction": f"{a if delta < 0 else b} better"})
    for draw in DRAWS:
        metric = root / "results" / f"draw_{draw}" / "metrics"
        write_csv(metric / "ic_comparison.csv", [
            {k: v for k, v in row.items() if k != "draw"}
            for row in comparisons if row["draw"] == draw])
        write_csv(metric / "ic_pairwise.csv", [
            {k: v for k, v in row.items() if k != "draw"}
            for row in pairwise if row["draw"] == draw])
        draw_params = []
        for variable, mean in zip(LR_VARS, means[draw]):
            row = {"draw": draw, "variable": variable, "mean": mean, "sd": .10}
            parameters.append(row)
            draw_params.append({k: v for k, v in row.items() if k != "draw"})
        write_csv(metric / "mac2b_m3_group_parameters.csv", draw_params)
        trajectories[draw].to_csv(metric / "mac2b_m3_posterior_trajectory.csv", index=False)

    summary = root / "results" / "summary"
    write_csv(summary / "convergence_all_fits.csv", convergence)
    write_csv(summary / "model_comparison_by_draw.csv", comparisons)
    write_csv(summary / "model_pairwise_by_draw.csv", pairwise)
    write_csv(summary / "mac2b_m3_parameters_by_draw.csv", parameters)
    write_csv(summary / "model_stability.csv", [
        {"group": g, "waic_winners": "M3;M3;M3", "looic_winners": "M3;M3;M3",
         "waic_stable": True, "looic_stable": True} for g in GROUPS])

    shifts = []
    p = pd.DataFrame(parameters)
    for variable in LR_VARS:
        block = p.loc[p.variable == variable].set_index("draw")
        for a, b in itertools.combinations(DRAWS, 2):
            z = abs(block.loc[a, "mean"] - block.loc[b, "mean"]) / np.sqrt(.02)
            shifts.append({"variable": variable, "draw_a": a, "draw_b": b,
                           "standardized_shift": z, "within_one_sd": z <= 1,
                           "primary_lr_parameter": True})
    write_csv(summary / "mac2b_m3_parameter_stability.csv", shifts)

    trajectory_rows = []
    for a, b in itertools.combinations(DRAWS, 2):
        for prefix in ["lr_pos", "lr_neg"]:
            diff = trajectories[a][f"{prefix}_median"] - trajectories[b][f"{prefix}_median"]
            z = abs(diff) / np.sqrt(2 * .08 ** 2)
            trajectory_rows.append({"draw_a": a, "draw_b": b, "trajectory": prefix,
                                    "rmse": np.sqrt(np.mean(diff ** 2)),
                                    "max_abs_difference": abs(diff).max(),
                                    "median_abs_z": np.median(z),
                                    "fraction_abs_z_le_1p96": np.mean(z <= 1.96),
                                    "stable": np.mean(z <= 1.96) >= .9})
    write_csv(summary / "mac2b_m3_trajectory_stability.csv", trajectory_rows)

    qualitative = []
    for draw, data in trajectories.items():
        ep = data.loc[data.trial <= 20, "lr_pos_median"].mean()
        en = data.loc[data.trial <= 20, "lr_neg_median"].mean()
        lp = data.loc[data.trial > 100, "lr_pos_median"].mean()
        ln = data.loc[data.trial > 100, "lr_neg_median"].mean()
        eo, lo = ("pos>neg" if ep > en else "pos<neg"), ("pos>neg" if lp > ln else "pos<neg")
        qualitative.append({"draw": draw, "early_pos": ep, "early_neg": en,
                            "late_pos": lp, "late_neg": ln, "early_order": eo,
                            "late_order": lo, "crossover": eo != lo})
    write_csv(summary / "mac2b_m3_qualitative_trajectory.csv", qualitative)


class AuditEndToEndTest(unittest.TestCase):
    def test_frozen_audit_outputs_and_read_only_inputs(self) -> None:
        script = Path(__file__).parents[1] / "scripts" / "audit_stability_results.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root)
            watched = root / "results" / "summary" / "convergence_all_fits.csv"
            before = digest(watched)
            subprocess.run([sys.executable, str(script), "--root", str(root)], check=True)
            self.assertEqual(before, digest(watched))
            audit = root / "results" / "audit"
            expected = {"SAMPLING_STABILITY_AUDIT.md", "fit_diagnostic_flags.csv",
                        "mac2b_m3_audit.csv", "model_comparison_reliability.csv",
                        "input_snapshot_sha256.csv", "sampling_stability_audit.pdf",
                        "sampling_stability_audit.png"}
            self.assertEqual(expected, {p.name for p in audit.iterdir()})
            flags = pd.read_csv(audit / "fit_diagnostic_flags.csv")
            self.assertEqual(27, int(flags.predefined_clean.sum()))
            self.assertFalse(flags.loc[(flags.model == "M3") &
                                       (flags.group == "mac2B"), "predefined_clean"].any())
            report = (audit / "SAMPLING_STABILITY_AUDIT.md").read_text(encoding="utf-8")
            self.assertIn("关键后验的抽样稳定性未获支持，且受MCMC未收敛混杂", report)

    def test_extra_fit_directory_is_rejected(self) -> None:
        script = Path(__file__).parents[1] / "scripts" / "audit_stability_results.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root)
            (root / "results" / "draw_20261002" / "fits" / "M4_condA_mac1A_final").mkdir()
            completed = subprocess.run([sys.executable, str(script), "--root", str(root)],
                                       capture_output=True, text=True)
            self.assertNotEqual(0, completed.returncode)
            self.assertIn("exactly 12 fit directories", completed.stderr)


if __name__ == "__main__":
    unittest.main()
