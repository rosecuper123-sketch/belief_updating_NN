# Episode heterogeneity audit

This analysis is read-only with respect to the frozen network data and model-fitting results. It separates the episode variation already present in `choice_probability` from the additional binary sampling variation in `action`.

Run from the `正式版网络代码` workspace with Python 3.11/3.12:

```powershell
python .\analysis\episode_heterogeneity\analyze_episode_heterogeneity.py
```

The default inputs are the 120 frozen `trials.csv` files under `formal_run_001` and the three predefined sampling manifests. Outputs are atomically regenerated under `analysis/episode_heterogeneity/results/`.

The crossed variance decomposition is descriptive. It uses the balanced design in which all 30 networks within a group face the same outcome sequence for a given episode ID. It must not be interpreted as proof that episode heterogeneity caused M3 non-convergence.
