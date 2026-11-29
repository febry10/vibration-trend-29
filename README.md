# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

Given a series of vibration amplitudes over elapsed days, classifies the
trend as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change` or
`insufficient_data`, and estimates the onset time of a change.

## Method

All work is done in log10 amplitude space, where level shifts are additive:

- Inactive floor blocks (long runs far below the early active level) are
  removed from the active set; recurring operating levels alternate in many
  short runs instead, so they are kept.
- Isolated sensor glitches are dropped for level estimation only; their
  timestamps stay active for the insufficient-data rules.
- Rules A (<15 active readings) and B (active span < 14 days) yield
  `insufficient_data`.
- Spike: an interval where the rolling high quantile rises well above its
  low quartile and later returns toward the baseline.
- Step: best single split of the time-weighted rolling level series
  (average of the low/high rolling quantiles, immune to a mix change),
  refined to the sharpest local jump in either mode. Rise: best
  flat+linear and flat+quadratic hinge breakpoints. The two are compared
  by BIC and gated by size, abruptness, quantile shift (both distribution
  extremes must move comparably, so a mere operating-level mix change is
  not a step) and by the confirmation rules. A rise onset is refined with
  rolling slopes, unless the level is already clearly climbing at the
  hinge breakpoint.
- Rule C: a clear departure whose post-onset tail spans < 7 days (or is
  otherwise unconfirmable) is `insufficient_data`, never a change.

Deterministic, standard library only, O(N log N); ~0.26 s for 30,000 points.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Input: one UTF-8 JSON line per case in `MAKEFUN_INPUT_DIR`, with keys
`timestamps` and `values`. Output: one JSON line per case in
`MAKEFUN_OUTPUT_DIR` with the same stem, keys `label` and `onset_time`.

## Scores

- Dev set (house scorer): **8/8, score 100**
- Synthetic stress set (34 cases: every label, rules A/B/C, glitches,
  gaps, cycles, restart transients, two-stage/accelerating/slowing
  rises, bimodal levels, partial-recovery spikes): **33/34**
