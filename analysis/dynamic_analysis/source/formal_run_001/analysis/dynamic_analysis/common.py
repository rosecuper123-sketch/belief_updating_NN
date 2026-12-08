from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = FORMAL_ROOT.parent
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs" / "stage1_20261126"
RUNS = FORMAL_ROOT / "outputs/runs"
SEEDS = tuple(range(20260804, 20260834))
GROUPS = ("mac1A", "mac1B", "mac2A", "mac2B")
CONDITIONS = {"mac1A": (.3, .6), "mac1B": (.7, .4), "mac2A": (.3, .5), "mac2B": (.7, .5)}
VERSION = "autonomous_dynamics_h1_v1"
CONFIG = {
    "version": VERSION, "train_episodes": [0, 139], "eval_episodes": [140, 199],
    "seed": 20261126, "ridge_alphas": [.01, .1, 1., 10., 100.],
    "logistic_C": [.1, 1., 10.], "group_folds": 5,
    "nonlinear_leaves": [7, 15], "nonlinear_iterations": 60,
    "nonlinear_bins": 63, "nonlinear_folds": 3,
    "history_lags": 5, "temporal_windows": [[i, i+19] for i in range(1, 121, 20)],
    "bootstrap_repetitions": 10000,
    "evaluation_status": "archived_previously_inspected_exploratory",
    "count_primary_target": "pre_feedback_count_minus_condition_expected_count",
    "main_policy_updates": False, "stop_at": "H1_manual_review",
    "candidate_prior_C": 1., "candidate_history_alpha": 10.,
    "A3_linear_alpha": 10., "candidate_crossfit": "5_group_folds_fixed_hyperparameters",
    "permutation_smoke_repetitions": 1,
    "branch_action": "natural_action_fixed", "transition_trials": [1,119],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def code_hash() -> dict[str, str]:
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def checkpoint_path(seed: int) -> Path:
    return RUNS / f"arms/h16_b200/runs/formal_osla_seed{seed}/best.pt"


def cell_path(seed: int, group: str) -> Path:
    return RUNS / f"frozen_tests/h16_b200/conflict_only/formal_osla_seed{seed}/{group}"


def history_labels(outcomes: np.ndarray, cue: float, true_probability: float) -> dict[str, np.ndarray]:
    """Every pre label at t uses only outcomes strictly before t."""
    n, steps = outcomes.shape
    opposite = outcomes if cue < .5 else 1. - outcomes
    count = np.column_stack([np.zeros(n), np.cumsum(opposite[:, :-1], axis=1)])
    popp = true_probability if cue < .5 else 1. - true_probability
    expected = np.broadcast_to(np.arange(steps) * popp, (n, steps))
    recent = np.zeros((n, steps, 5), dtype=np.float32)
    valid = np.zeros_like(recent)
    for lag in range(1, 6):
        recent[:, lag:, lag-1] = outcomes[:, :-lag]
        valid[:, lag:, lag-1] = 1.
    return {"opposite_count_pre": count.astype(np.float32),
            "opposite_count_post": (count + opposite).astype(np.float32),
            "opposite_count_expected": expected.astype(np.float32),
            "opposite_count_residual": (count - expected).astype(np.float32),
            "recent_outcomes": recent, "recent_valid": valid}


def null_basis(weight: np.ndarray) -> np.ndarray:
    w = np.asarray(weight, dtype=np.float64).reshape(-1)
    if np.linalg.norm(w) < 1e-10:
        raise ValueError("actor has no identifiable decision direction")
    return np.linalg.svd(w[None], full_matrices=True)[2][1:].T
