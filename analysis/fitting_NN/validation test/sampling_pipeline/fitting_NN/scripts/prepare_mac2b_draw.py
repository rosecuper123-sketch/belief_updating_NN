"""Resolve one frozen 30-network mac2B manifest into the M3 long-table contract."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_NETWORKS = 30
EXPECTED_TRIALS = 120
CUE = 0.7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", default="h16_b200")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    if len(manifest) != EXPECTED_NETWORKS or set(manifest["group"]) != {"mac2B"}:
        raise SystemExit("manifest must contain exactly 30 mac2B rows")
    if manifest["subject_index"].tolist() != list(range(EXPECTED_NETWORKS)):
        raise SystemExit("subject_index must be ordered 0..29")
    if manifest["episode_id"].nunique() != EXPECTED_NETWORKS:
        raise SystemExit("episode IDs must be unique within draw")

    rows: list[dict] = []
    audit: list[dict] = []
    outcomes: set[bytes] = set()
    for item in manifest.itertuples(index=False):
        source = args.raw_root / f"formal_osla_seed{int(item.network_seed)}" / "mac2B" / "trials.csv"
        trials = pd.read_csv(
            source,
            usecols=["episode_id", "trial_id", "cue_probability", "action", "outcome"],
        )
        block = trials.loc[trials["episode_id"] == int(item.episode_id)].sort_values("trial_id")
        if len(block) != EXPECTED_TRIALS:
            raise SystemExit(f"{source}/episode {item.episode_id}: expected 120 trials")
        if not np.allclose(block["cue_probability"].to_numpy(float), CUE):
            raise SystemExit(f"{source}/episode {item.episode_id}: cue must equal 0.7")
        action = block["action"].to_numpy(dtype=np.int64)
        outcome = block["outcome"].to_numpy(dtype=np.int64)
        if not np.isin(action, (0, 1)).all() or not np.isin(outcome, (0, 1)).all():
            raise SystemExit(f"{source}/episode {item.episode_id}: action/outcome must be binary")
        outcomes.add(outcome.tobytes())
        for trial_index, (choice, reward) in enumerate(zip(action, outcome), start=1):
            rows.append(
                {
                    "subject_index": int(item.subject_index),
                    "trial_in_block": trial_index,
                    "choice": int(choice),
                    "reward": int(reward),
                    "p0": CUE,
                }
            )
        audit.append(
            {
                "group": "mac2B",
                "subject_index": int(item.subject_index),
                "network_seed": int(item.network_seed),
                "episode_id": int(item.episode_id),
                "source_sha256": sha256(source),
            }
        )
    if len(outcomes) != EXPECTED_NETWORKS:
        raise SystemExit("resolved draw does not contain 30 distinct outcome sequences")
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / f"formal_osla__{args.arm}__mac2B_m3_subjects.csv"
    pd.DataFrame(rows).to_csv(data_path, index=False)
    pd.DataFrame(audit).to_csv(output / "resolved_sampling_manifest.csv", index=False)
    print(f"mac2B: 30 networks x 120 trials -> {data_path}")


if __name__ == "__main__":
    main()
