# GM-03B-12A — User Decision Resolution

This is a new, immutable decision-register version. The GM-03B-11C source
register and all prior experiment artifacts are left unchanged.

## Explicitly approved
- D01: Do not add a nonnegativity constraint beyond the Research Plan's raw-space L-infinity bound.
- D02: Keep seed set S and attacked temporal windows separate; use independent per-window perturbations. The support memberships and fractions remain unselected.
- D03: L-infinity remains the hard perturbation constraint; additional distortion summaries are diagnostic only.
- N01: Keep S and K as separate semantic sets; do not assume equality. Their overlap/disjointness remains unspecified.
- N02: T_ATK and W_ATK are aliases only when they share the same eligible training-window index domain and mapping.
- N03: For PEMS03, use 15,701 eligible training windows as the temporal-rate denominator.

## Still pending
- D04: Empirical budget selection rule and approval.
- D05: alpha_S.
- D06: alpha_T.
- All eight additional parameters: raw/normalized delta budget, trigger amplitude, spectral epsilon/metric, target operator, projection rank, projection tolerance, and graph definition.

## Safety / execution status
No optimizer was created or executed. No training, checkpoint modification,
source-data modification, or mutation of previous experiments was performed.
Specification freeze is not ready.
