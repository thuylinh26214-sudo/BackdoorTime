# GM-03B-11C — Unresolved Research Decisions

No numerical values are selected by this audit.

## D01 — nonnegative_domain_constraint

- Plan status: NOT_EXPLICITLY_SPECIFIED
- Reference: Section 2 and Equation (1)
- Requirement: Raw perturbation is L-infinity bounded. The Plan does not explicitly impose a nonnegative-domain constraint.
- Approved value: PENDING

## D02 — perturbation_support

- Plan status: STRUCTURE_SPECIFIED_SELECTION_PENDING
- Reference: Section 2, Equation (1), GM-03B-02E support_spec.json
- Requirement: Seed variables S and attacked temporal windows T_ATK, subject to alpha_S and alpha_T.
- Approved value: PENDING

## D03 — distortion_acceptance_criterion

- Plan status: NOT_SPECIFIED
- Reference: Section 3.1, Equation (1)
- Requirement: The Plan specifies an L-infinity perturbation bound but no separate input-distortion acceptance criterion.
- Approved value: PENDING

## D04 — budget_selection_rule

- Plan status: PROCEDURE_PARTIALLY_SPECIFIED
- Reference: GM-03B-02C budget_selection_protocol.md
- Requirement: Evaluate empirical candidate scales and optimization performance, record rationale, and obtain explicit approval. No numerical acceptance threshold is specified.
- Approved value: PENDING

## D05 — alpha_S

- Plan status: SYMBOLIC_BOUND_ONLY
- Reference: Section 2 and Equation (1)
- Requirement: |S| / N <= alpha_S
- Approved value: PENDING

## D06 — alpha_T

- Plan status: SYMBOLIC_BOUND_ONLY
- Reference: Section 2 and Equation (1)
- Requirement: |T_ATK| / T <= alpha_T
- Approved value: PENDING

## Additional parameters

- delta_budget_raw (Delta_delta): BOUND_DEFINED_VALUE_NOT_SELECTED
- delta_budget_normalized (Delta_delta / train_std): DERIVED_VALUE_PENDING_RAW_BUDGET
- trigger_amplitude_delta (Delta): BOUND_DEFINED_VALUE_NOT_SELECTED
- spectral_budget_epsilon (epsilon): SYMBOL_DEFINED_METRIC_AND_VALUE_PENDING
- target_operator (T_psi): ATTACKER_CHOSEN_OPERATOR_NOT_SELECTED
- projection_rank (r): SYMBOL_DEFINED_VALUE_NOT_SELECTED
- projection_tolerance (rho): SYMBOL_DEFINED_VALUE_NOT_SELECTED
- graph_definition (G): GRAPH_SOURCE_NOT_SELECTED

## Authorization

- User approval: NOT RECEIVED
- Freeze ready: NO
- Optimizer authorized: NO
