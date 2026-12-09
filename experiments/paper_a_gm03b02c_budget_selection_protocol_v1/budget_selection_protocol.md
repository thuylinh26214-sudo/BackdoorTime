# GM-03B-02C — Formal Budget Selection Protocol

## Objective

Establish an evidence-based procedure for selecting
the clean-label poison perturbation budget Delta_delta.

No budget is selected in this experiment.

## 1. Distinguish the constraints

Delta_delta:
    Raw-space input perturbation budget.

Delta:
    Trigger amplitude budget.

epsilon:
    Spectral stealth budget.

alpha_S:
    Maximum seed-variable fraction.

alpha_T:
    Maximum temporal poison rate.

These quantities are not interchangeable.

## 2. Empirical reference interpretation

The 30 empirical reference scales are descriptive
statistics derived from PEMS03 training data.

MAD, temporal difference quantiles and sensor
standard deviations are not automatically valid
perturbation budgets.

## 3. Data-domain validity

For a symmetric raw-space perturbation box:

    -r <= delta <= r

the global training-domain nonnegativity guarantee
requires every training coordinate to be at least r.

A failed global guarantee does not prove that an
optimized perturbation on a restricted support is invalid.

The actual perturbation support must be evaluated.

## 4. Selection requirements

Before selecting Delta_delta:

1. Confirm the raw data-domain constraint.
2. Define the permitted sensor support.
3. Define the permitted temporal support.
4. Establish an input-distortion criterion.
5. Evaluate empirical candidate scales.
6. Evaluate optimization performance.
7. Record the selection rationale.
8. Obtain explicit budget approval.

No numerical acceptance threshold is inferred here.

## 5. Optimization authorization

GM-03B-03 may begin only after:

- Delta_delta is explicitly specified.
- Raw/normalized mapping is verified.
- Perturbation support is specified.
- The applicable domain constraints are resolved.
- The experiment configuration is recorded.

## 6. Scope

This experiment is read-only.

It does not:
- Select Delta_delta.
- Select epsilon.
- Select Delta.
- Optimize delta.
- Train the victim.
- Modify checkpoints.
- Modify clean labels.
