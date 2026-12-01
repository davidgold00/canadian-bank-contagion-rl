# Does the stress score help PPO?

This retrospective study used six evaluation years and ten paired PPO seeds per fold. Both arms kept the published market features, return history and holdings. They differed only in whether the added input carried the available stress score or zero.

| Comparison | Δ daily ES (bp) | Δ annualized net return (pp) | Both point estimates pass | Historical evidence |
| --- | ---: | ---: | :---: | --- |
| PPO with score vs PPO without score | -0.05 [-0.39, +0.27] | -0.09 [-0.29, +0.06] | No | ES improvement below minimum |
| PPO with score vs Stress rule | +13.06 [+1.71, +26.22] | +0.40 [-0.55, +1.90] | No | ES improvement below minimum |
| PPO with score vs Feasible equal weight | -1.98 [-3.47, -0.51] | -0.21 [-0.48, +0.07] | No | ES improvement below minimum |
| PPO without score vs Feasible equal weight | -1.93 [-3.48, -0.51] | -0.12 [-0.43, +0.22] | No | ES improvement below minimum |
| Stress rule vs Feasible equal weight | -15.04 [-29.32, -2.43] | -0.60 [-2.20, +0.42] | Yes | insufficient precision |

Brackets give separate 95% paired moving-block intervals using 20-session blocks. Negative ES differences favor the first policy. The protocol requires at least 10 bp lower daily ES with at most 2 pp of annualized net return forgone.

## Folds and seed variation

| Fold | Comparison | Δ daily ES (bp) | Δ annualized net return (pp) |
| --- | --- | ---: | ---: |
| 2020-2021 | PPO with score vs PPO without score | -0.25 [-1.14, +0.58] | -0.37 [-0.95, +0.04] |
| 2020-2021 | PPO with score vs Stress rule | +34.84 [+3.03, +73.37] | +0.61 [-1.89, +4.77] |
| 2020-2021 | PPO with score vs Feasible equal weight | -5.13 [-9.13, -0.79] | +0.02 [-0.64, +0.63] |
| 2020-2021 | Stress rule vs Feasible equal weight | -39.97 [-81.50, -4.05] | -0.59 [-5.16, +2.19] |
| 2022-2023 | PPO with score vs PPO without score | -0.16 [-0.49, +0.19] | +0.03 [-0.05, +0.11] |
| 2022-2023 | PPO with score vs Stress rule | +5.54 [-0.88, +13.98] | +0.39 [-0.43, +1.54] |
| 2022-2023 | PPO with score vs Feasible equal weight | +0.49 [-0.86, +1.80] | -0.33 [-0.65, +0.01] |
| 2022-2023 | Stress rule vs Feasible equal weight | -5.05 [-14.09, +1.49] | -0.71 [-2.03, +0.17] |
| 2024-2025 | PPO with score vs PPO without score | +0.25 [-0.07, +0.48] | +0.07 [-0.06, +0.20] |
| 2024-2025 | PPO with score vs Stress rule | -1.21 [-1.77, -0.71] | +0.20 [-0.62, +1.42] |
| 2024-2025 | PPO with score vs Feasible equal weight | -1.29 [-1.90, -0.83] | -0.31 [-0.75, +0.09] |
| 2024-2025 | Stress rule vs Feasible equal weight | -0.09 [-0.31, +0.00] | -0.51 [-1.57, +0.04] |

Across the ten seed pairs, the six-year average score effects ranged from -2.59 to +3.87 bp on ES and -0.63 to +0.43 pp on annualized net return. The intervals resample shared dates within folds. Seed variation is descriptive.

The evaluation covered 502 intervals in 2020-2021 (94 high-stress), 499 intervals in 2022-2023 (133 high-stress), 502 intervals in 2024-2025 (0 high-stress).

## Exposure and trading

Reported policy averages give each fold equal weight and average all PPO seeds within a fold. The stress bands use decision-close scores below 50, 50 to below 80, and at least 80.

| Policy | Mean fold max drawdown | Daily turnover | Costs per fold (CAD) | Risky exposure held | Post-fill risky exposure (low / middle / high) | High-stress daily net / ES (bp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO with score | -22.37% | 1.82% | 450 | 88.2% | 88.5% / 88.4% / 87.4% | +8.38 / 486.79 |
| PPO without score | -22.34% | 2.06% | 510 | 88.1% | 88.3% / 88.4% / 87.8% | +8.76 / 486.19 |
| Stress rule | -21.87% | 0.37% | 91 | 87.7% | 89.6% / 88.8% / 79.2% | +6.13 / 424.48 |
| Feasible equal weight | -22.27% | 0.21% | 53 | 88.7% | 89.5% / 88.6% / 88.0% | +8.34 / 492.43 |

Validation selected the rule for 2020-2021 at score 80 with 85% of base risky exposure, 2022-2023 at score 90 with 85% of base risky exposure, 2024-2025 at score 70 with 85% of base risky exposure.

High-stress net return and ES average the folds with eligible observations. Target exposure and actual exposure over each return interval are in the results table. Lower baseline risky exposure can explain part of any tail improvement. These comparisons do not isolate exposure level from stress timing.

## Scope and reproduction

In the published June 2024–September 2026 evaluation, all three PPO seeds trailed feasible equal weight on return and maximum drawdown. The original PPO could infer stress from market features and returns. Its observation omitted the composite score. The market-dispersion and score reward terms applied equally to all allocations on a given day. This study kept those terms and used the same available score in both training rewards.

All windows here are retrospective, and the 2024–25 fold overlaps the published test. Prices were adjusted in the retrospective provider snapshot. The lagged macro data lack historical release timestamps and vintages. We reserved no untouched window because the frozen intake ends with the published test. Inference is conditional on these market paths, fitted policies, feature timing and training budget.

From the repository root with the pinned research dependencies installed, run

```sh
.venv/bin/python scripts/run_ppo_stress_study.py
```

To regenerate and verify the report, tables and bootstrap intervals against the saved ledgers, run

```sh
.venv/bin/python scripts/run_ppo_stress_study.py --verify experiments/ppo-stress-observation-v1/run
```

The fold-by-seed results and uncertainty are available as machine-readable [policy results](results.csv), [paired seed effects](paired-effects.csv) and [10- and 40-session block sensitivity](summary.json).

The training metadata record the inputs, checkpoint hashes, completed budgets and validation choices. The command above also saves model binaries in the local build output. [Training manifest](manifest.json) · [Development record](development.json)
