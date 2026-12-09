# Direct-actor counterfactual p-bet update rates

The readout is the frozen network's own actor probability. No post-hoc decoder is used.
The resulting ratios are policy effective update rates, not independently identified latent-belief learning rates.

- Episodes: all episodes.
- Primary denominator threshold: `0.01`.
- Overall retained fraction: `1.0000`.
- Max actor-vs-disk p-bet error: `2.980e-08`.
- Max natural replay hidden-state error: `0.000e+00`.
- Max natural replay p-bet error: `2.980e-08`.
- Max gain identity error: `5.551e-17`.

## Trial 1-20

### mac1A
- alpha_pos: mean=+0.17745, 95% CI [+0.16152, +0.19338], n=30.
- alpha_neg: mean=+0.13177, 95% CI [+0.12173, +0.14180], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.
### mac1B
- alpha_pos: mean=+0.20053, 95% CI [+0.18849, +0.21258], n=30.
- alpha_neg: mean=+0.15564, 95% CI [+0.14689, +0.16438], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.
### mac2A
- alpha_pos: mean=+0.10485, 95% CI [+0.09036, +0.11933], n=30.
- alpha_neg: mean=+0.15752, 95% CI [+0.14587, +0.16917], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.
### mac2B
- alpha_pos: mean=+0.27522, 95% CI [+0.26329, +0.28716], n=30.
- alpha_neg: mean=+0.10879, 95% CI [+0.10077, +0.11682], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.

## Denominator sensitivity

- eps=0.005: mean retained fraction across groups=1.0000.
- eps=0.01: mean retained fraction across groups=1.0000.
- eps=0.02: mean retained fraction across groups=0.9682.
- eps=0.05: mean retained fraction across groups=0.5980.

The raw delta-p trajectories should be inspected alongside the ratios. Stable signs in delta-p with ratio changes near reduced retention indicate a denominator effect rather than a reversal in policy updating.
