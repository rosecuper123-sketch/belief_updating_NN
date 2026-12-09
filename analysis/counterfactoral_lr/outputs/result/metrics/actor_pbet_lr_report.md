# Direct-actor counterfactual p-bet update rates

The readout is the frozen network's own actor probability. No post-hoc decoder is used.
The resulting ratios are policy effective update rates, not independently identified latent-belief learning rates.

- Episodes: held-out side of the deterministic episode split.
- Primary denominator threshold: `0.01`.
- Overall retained fraction: `1.0000`.
- Max actor-vs-disk p-bet error: `2.980e-08`.
- Max natural replay hidden-state error: `0.000e+00`.
- Max natural replay p-bet error: `2.980e-08`.
- Max gain identity error: `5.551e-17`.

## Trial 1-20

### mac1A
- alpha_pos: mean=+0.16340, 95% CI [+0.14686, +0.17995], n=30.
- alpha_neg: mean=+0.13404, 95% CI [+0.12330, +0.14478], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.
### mac1B
- alpha_pos: mean=+0.19650, 95% CI [+0.18386, +0.20914], n=30.
- alpha_neg: mean=+0.15523, 95% CI [+0.14624, +0.16421], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.
### mac2A
- alpha_pos: mean=+0.11067, 95% CI [+0.09571, +0.12562], n=30.
- alpha_neg: mean=+0.15906, 95% CI [+0.14766, +0.17046], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.
### mac2B
- alpha_pos: mean=+0.27523, 95% CI [+0.26443, +0.28603], n=30.
- alpha_neg: mean=+0.10312, 95% CI [+0.09576, +0.11048], n=30.
- valid_fraction: mean=+1.00000, 95% CI [+1.00000, +1.00000], n=30.

## Denominator sensitivity

- eps=0.005: mean retained fraction across groups=1.0000.
- eps=0.01: mean retained fraction across groups=1.0000.
- eps=0.02: mean retained fraction across groups=0.9685.
- eps=0.05: mean retained fraction across groups=0.6020.

The raw delta-p trajectories should be inspected alongside the ratios. Stable signs in delta-p with ratio changes near reduced retention indicate a denominator effect rather than a reversal in policy updating.
