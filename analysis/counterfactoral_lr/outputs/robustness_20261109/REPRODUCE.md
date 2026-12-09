# Reproduce the 2026-11-09 direct-actor robustness audit

Run from `formal_run_001` in PowerShell with the project Python environment. The commands write only to this audit directory. Set the BLAS and Torch thread environment before starting each process.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$PY = '..\.venv\Scripts\python.exe'
$ROOT = '.\analysis\counterfactoral_lr\outputs\robustness_20261109'

& $PY -B -m analysis.counterfactoral_lr.replay_gate --out-root .\outputs\runs --analysis-root "$ROOT\gate" --hidden-size 16 --budget 200 --protocol conflict_only
& $PY -B -m analysis.counterfactoral_lr.counterfactual_actor_pbet_lr --batch-runs .\outputs\runs --analysis-root "$ROOT\heldout" --hidden-size 16 --budget 200 --protocol conflict_only --denom-eps 0.01
& $PY -B -m analysis.counterfactoral_lr.counterfactual_actor_pbet_lr --batch-runs .\outputs\runs --analysis-root "$ROOT\all_episodes" --hidden-size 16 --budget 200 --protocol conflict_only --denom-eps 0.01 --all-episodes
& $PY -B -m analysis.counterfactoral_lr.robustness_audit --root $ROOT --published .\analysis\counterfactoral_lr\outputs\result\metrics --runs .\outputs\runs
```

The bootstrap draws use NumPy seed `20261109` and resample 30 network seeds 10,000 times. Individual episodes and trials remain nested within seeds. The `heldout/metrics/actor_pbet_lr_episode.csv` file is the missing row-level source for the published held-out summary; `all_episodes/` is the sample-split sensitivity run.

Observed replay-gate stdout: 120/120 cells passed; 2,856,000 transitions; maximum row and actual-outcome counterfactual hidden error both 0; deliberately corrupted input rejected.
