# Supplementary factual tables

Percent accuracy. Primary rows use three seeds; sensitivity rows use seed 11 only.

## Seed-11 supervision sensitivity

| Training | Feedback | Variant | Original depth 3 | Shortcut-inconsistent depth 3 | Two-chain depth 3 | Two-chain depth 8 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | Final only | primary | 95.6 | 84.8 | 80.5 | 49.4 |
| A | Repeated final | primary | 68.6 | 25.3 | 43.3 | 50.2 |
| A | Repeated final | early_mask | 99.7 | 100.0 | 98.2 | 51.9 |
| A | Repeated final | weak_auxiliary | 93.2 | 68.7 | 68.8 | 53.0 |
| A | Intermediate | primary | 100.0 | 100.0 | 100.0 | 22.8 |
| A | Intermediate | early_mask | 100.0 | 100.0 | 100.0 | 18.1 |
| B | Final only | primary | 100.0 | 100.0 | 100.0 | 42.4 |
| B | Repeated final | primary | 95.6 | 86.9 | 93.0 | 51.1 |
| B | Repeated final | early_mask | 100.0 | 100.0 | 100.0 | 44.1 |
| B | Repeated final | termination_mask | 98.1 | 92.9 | 96.8 | 49.4 |
| B | Repeated final | weak_auxiliary | 100.0 | 100.0 | 100.0 | 39.5 |
| B | Intermediate | primary | 100.0 | 100.0 | 100.0 | 17.9 |
| B | Intermediate | early_mask | 99.9 | 99.0 | 99.9 | 24.0 |
| B | Intermediate | termination_mask | 100.0 | 100.0 | 100.0 | 18.8 |

## Held-out linear probes on CLS

Fresh 1,024-example fit and 512-example evaluation sets. Each cell summarizes the matching target/layer across primary seeds. All targets and controls, including input bags and shuffled labels, are in `probes_by_run.csv`.

| Training | Feedback | L1 → state 1 | Untrained L1 → state 1 | L2 → state 2 | L3 → final |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Final only | 2.4 ± 0.9 | 7.0 ± 0.8 | 4.7 ± 1.4 | 92.6 ± 2.1 |
| A | Repeated final | 1.4 ± 0.3 | 7.0 ± 0.8 | 1.4 ± 0.6 | 62.6 ± 2.4 |
| A | Intermediate | 100.0 ± 0.0 | 7.0 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| B | Final only | 100.0 ± 0.0 | 7.1 ± 0.3 | 42.4 ± 49.9 | 100.0 ± 0.0 |
| B | Repeated final | 99.0 ± 1.0 | 7.1 ± 0.3 | 4.6 ± 1.0 | 98.5 ± 1.2 |
| B | Intermediate | 100.0 ± 0.0 | 7.1 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |

## Cross-context whole-CLS interchange

Percent of 128 selected recipient cases per layer/seed. All-pair means ± sample SD across three seeds. Expected changed answers are computed using recipient bindings and differ from donor answers. These are exploratory interventions, not circuit verification. Originally correct subsets and same-state controls remain in the raw tables.

| Training | Feedback | L1 changed state → recipient answer | L2 changed state → recipient answer | L1 same-state preserves answer | L2 copies donor answer |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Final only | 8.1 ± 1.6 | 0.8 ± 0.0 | 86.5 ± 0.9 | 7.3 ± 1.6 |
| A | Repeated final | 26.8 ± 3.0 | 2.3 ± 0.8 | 62.0 ± 1.8 | 52.9 ± 4.5 |
| A | Intermediate | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| B | Final only | 96.6 ± 4.6 | 9.1 ± 15.8 | 100.0 ± 0.0 | 62.0 ± 49.1 |
| B | Repeated final | 88.3 ± 6.7 | 0.0 ± 0.0 | 99.2 ± 0.8 | 95.8 ± 3.0 |
| B | Intermediate | 100.0 ± 0.0 | 32.3 ± 1.6 | 100.0 ± 0.0 | 5.5 ± 1.4 |

## Evidence inventory

- `head_ablations_by_run.csv`: every head, zero and reference-mean interventions, exact restoration control in raw JSON.
- `patching_by_run.csv`: all pairs, condition-specific eligible pairs, and common-correct pairs, with denominators and raw logit changes.
- `state_interchange_by_run.csv`: same-state preservation, recipient-derived changed-state answers, donor-answer copying, and originally correct subsets.
- `invariance_by_run.csv`: binding-order and familiar-identity transformations, accuracy and prediction equivariance.
- `paired_condition_differences.csv`: within-seed condition differences by depth.
- `marginal_target_entropy.csv`: target-class entropy, distinct from feedback information or gradient size.
- `identity_position_associations.csv`: finite-sample marginal associations and label-permutation references.
