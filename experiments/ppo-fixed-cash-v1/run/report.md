# Does the stress rule beat validation-matched fixed cash?

Each cash target was selected on the preceding validation year and frozen for the next two-year evaluation. The fixed portfolio uses the same relative risky weights as the stress rule. The signed exposure gap is rule minus fixed cash.

| Fold | Fixed cash target | Rule validation exposure | Fixed validation exposure | Gap (bp) | Rule evaluation exposure | Fixed evaluation exposure | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-2021 | 12.5111% | 88.3700% | 88.3738% | -0.376 | 86.32% | 86.82% | -0.50 |
| 2022-2023 | 11.1111% | 88.4226% | 88.4226% | +0.000 | 87.56% | 88.40% | -0.85 |
| 2024-2025 | 15.8911% | 83.8576% | 83.8531% | +0.451 | 89.17% | 84.92% | +4.24 |

## Paired effects

| Fold | Comparison | Δ daily ES (bp) | Δ annualized net return (pp) |
| --- | --- | ---: | ---: |
| 2020-2021 | Stress rule vs Fixed cash | -34.05 [-70.53, -1.67] | -0.29 [-4.42, +2.13] |
| 2022-2023 | Stress rule vs Fixed cash | -5.05 [-14.09, +1.49] | -0.71 [-2.03, +0.17] |
| 2024-2025 | Stress rule vs Fixed cash | +7.98 [+4.95, +11.82] | +1.15 [-0.15, +2.71] |
| All periods | Stress rule vs Fixed cash | -10.37 [-23.00, +1.10] | +0.05 [-1.43, +1.10] |
| 2020-2021 | Stress rule vs Feasible equal weight | -39.97 [-81.50, -4.05] | -0.59 [-5.16, +2.19] |
| 2022-2023 | Stress rule vs Feasible equal weight | -5.05 [-14.09, +1.49] | -0.71 [-2.03, +0.17] |
| 2024-2025 | Stress rule vs Feasible equal weight | -0.09 [-0.31, +0.00] | -0.51 [-1.57, +0.04] |
| All periods | Stress rule vs Feasible equal weight | -15.04 [-29.32, -2.43] | -0.60 [-2.20, +0.42] |
| 2020-2021 | Fixed cash vs Feasible equal weight | -5.92 [-11.31, -2.04] | -0.30 [-1.02, +0.30] |
| 2022-2023 | Fixed cash vs Feasible equal weight | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| 2024-2025 | Fixed cash vs Feasible equal weight | -8.07 [-11.87, -5.18] | -1.66 [-3.20, -0.50] |
| All periods | Fixed cash vs Feasible equal weight | -4.66 [-6.85, -2.83] | -0.65 [-1.24, -0.22] |

Against fixed cash, the average point estimates meet the joint 10 bp tail-loss and 2 pp return criteria. The interval verdict is **insufficient precision**.

Brackets show separate paired 95% intervals. Bootstrap draws resample historical dates within folds and hold the fitted policies and cash targets fixed.

## Realized exposure, turnover and returns

| Fold | Portfolio | Held risk | Daily turnover | Daily ES | Annualized net return |
| --- | --- | ---: | ---: | ---: | ---: |
| 2020-2021 | Stress rule | 86.32% | 0.41% | 3.43% | 17.19% |
| 2020-2021 | Fixed cash | 86.82% | 0.21% | 3.77% | 17.48% |
| 2020-2021 | Feasible equal weight | 88.11% | 0.22% | 3.83% | 17.78% |
| 2022-2023 | Stress rule | 87.56% | 0.45% | 1.79% | -1.04% |
| 2022-2023 | Fixed cash | 88.40% | 0.20% | 1.84% | -0.33% |
| 2022-2023 | Feasible equal weight | 88.40% | 0.20% | 1.84% | -0.33% |
| 2024-2025 | Stress rule | 89.17% | 0.26% | 1.45% | 29.10% |
| 2024-2025 | Fixed cash | 84.92% | 0.20% | 1.37% | 27.95% |
| 2024-2025 | Feasible equal weight | 89.60% | 0.21% | 1.45% | 29.61% |

The comparison controls the risky sleeve and matches exposure during validation. On the evaluation dates, differences can reflect timing, realized exposure drift and trading costs. Inference is conditional on these retrospective paths and fixed policies.

Evidence identity: `31f75437266e48d8`.

See [the protocol](../protocol.md), [validation targets](validation.json), [exact results](results.csv), [paired effects and block sensitivities](summary.json) and [provenance](manifest.json).

Regenerate from the frozen inputs and ledgers:

```sh
.venv/bin/python scripts/run_ppo_fixed_cash.py --output build/ppo-fixed-cash-v1
```

Verify the published run:

```sh
.venv/bin/python scripts/run_ppo_fixed_cash.py --verify experiments/ppo-fixed-cash-v1/run
```
