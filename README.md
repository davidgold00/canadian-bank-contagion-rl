# Northern Signal

**[Open the live Northern Signal site](https://canadian-bank-contagion-rl.vercel.app)**

Northern Signal tracks stress across Canada's Big Six bank stocks, compares today's contagion score with its history, and tests what the score signals five sessions ahead. A separate PPO backtest compares learned allocations with simple portfolios and ZEB.

## Research question

When bank stocks fall together, how much does a portfolio that limits tail losses give up in return? A governed CVaR allocator faces an experimental reinforcement learning agent (PPO), a bank-only portfolio and Canadian equity ETFs on the same dates.

## Key findings

<!-- results:start -->
Historical backtest from 2024-06-28 to 2026-09-04. Each simulated paper portfolio started with CAD 100,000.

- CVaR returned 59.9% versus 93.4% for the selected PPO agent. Their deepest peak-to-trough losses were 11.1% and 11.8%, respectively. Daily expected shortfall was 1.63% for CVaR and 1.65% for PPO.
- PPO returns ranged from 93.4% to 100.2% across seeds 17, 42, 83. Validation selected seed 83 before the test. The equal-weight Big Six returned 135.9%.
- The feasible equal-weight portfolio returned 105.1% and lost up to 11.2% from a peak. It applied the same target caps as PPO.
- CVaR held 80.1% in risky assets during 17 high-stress windows, versus 83.0% in the remaining intervals.
- In the longest stress window (2026-03-03 to 2026-04-09), CVaR lost up to 5.4% from a local peak and regained its local peak 12 trading sessions after the trough.
- For elevated stress 5 observations ahead, final-test average precision was 0.342 for the random forest and 0.471 for carrying forward the current score.

<details>
<summary>Full historical results and metric definitions</summary>

| Simulated portfolio | Return | CAGR | Ann. vol. | Sharpe | Sortino | Max drawdown | Daily ES 95% | Avg. invested | Daily turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CVaR portfolio | 59.88% | 24.64% | 10.76% | 2.10 | 3.04 | -11.08% | 1.63% | 82.37% | 1.20% |
| PPO agent (seed 17) | 96.10% | 37.17% | 11.41% | 2.82 | 4.26 | -11.75% | 1.67% | 87.63% | 9.82% |
| PPO agent (seed 42) | 100.18% | 38.50% | 11.47% | 2.89 | 4.34 | -11.46% | 1.68% | 87.53% | 8.16% |
| PPO agent (seed 83) (selected) | 93.43% | 36.29% | 11.34% | 2.78 | 4.19 | -11.81% | 1.65% | 86.29% | 8.67% |
| Equal-weight Big Six | 135.88% | 49.59% | 13.37% | 3.08 | 4.69 | -12.68% | 1.95% | 99.52% | 0.24% |
| Equal-weight feasible | 105.11% | 40.09% | 11.53% | 2.98 | 4.51 | -11.18% | 1.68% | 89.24% | 0.20% |
| Development-fixed allocation | 30.08% | 13.14% | 5.11% | 2.44 | 3.64 | -5.38% | 0.73% | 40.95% | 0.11% |
| XFN buy and hold | 103.42% | 39.55% | 13.65% | 2.51 | 3.69 | -12.26% | 2.06% | 99.81% | 0.19% |
| XIU buy and hold | 73.20% | 29.40% | 12.94% | 2.05 | 3.01 | -12.36% | 1.89% | 99.81% | 0.19% |
| Cash | 0.00% | 0.00% | 0.00% | N/A | N/A | 0.00% | 0.00% | 0.00% | 0.00% |

Average invested is the non-cash weight held over each close-to-close interval. Turnover counts absolute purchases and sales. Daily expected shortfall (ES) is the mean loss on days at or below the fifth percentile of daily returns. Sharpe and Sortino use zero as the reference return. Sortino uses root-mean-square downside deviation across all observations. The frozen daily risk and turnover statistics include the initial cash-only observation. CAGR uses the number of elapsed trading intervals and 252 trading days per year.

</details>
<!-- results:end -->

The full-precision [results artifact](artifacts/evaluations/verified-v2.1/results.json) includes every stress window. Each figure above is generated from the matched historical evaluation.

## PPO stress-score experiment

A separate walk-forward experiment compares PPO with and without the explicit stress score, a cash-overlay rule using the same score, and feasible equal weight. It uses three historical folds and ten paired seeds per fold. [Report](experiments/ppo-stress-observation-v1/run/report.md) · [Frozen protocol](experiments/ppo-stress-observation-v1/protocol.md)

## From data to a decision

```mermaid
flowchart LR
    A[Adjusted prices and lagged macro data] --> B[Market and macro features]
    B --> C[Contagion risk score and bank network]
    C --> D[CVaR limits and model proposal]
    C --> S[Hypothetical shock scenarios]
    B --> P[Experimental PPO policy]
    B --> F[Stress classifier vs persistence]
    D --> E[Next-close paper ledger]
    P --> E
    E --> R[Matched historical evaluation]
    R --> W[Static research site]
    D --> W
    S --> W
    F --> W
```

Overview checks the data providers when you open the site. **Check for updated data** reruns the Python refresh agent on demand using Yahoo Finance and Bank of Canada Valet. The agent validates complete sessions and recomputes the stress score, bank network, scenarios and CVaR paper portfolio. Open **Learn about the refresh agent** for the check timestamp and input revision, or **Data** for the exact provider observation dates and file hashes.

**Score history** shows the past range, outcomes by stress regime and the held-out test against carrying the score forward. **PPO results** compares each frozen seed with a same-period ZEB reference and simple allocations. **CVaR lab** shows the separate downside-focused simulation and explains its cash allocations.

## Run locally

With Python 3.11, Node and Make installed, run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-research.txt
make all
```

Open the generated site with `make serve` at http://127.0.0.1:8000. The update button requires internet access for the two providers. For a quick read-only rendering of the saved case, `python3 scripts/render_release.py` uses only the standard library. `make sample` runs the model pipeline on the included synthetic data. `make reproduce` rebuilds features, trains the models and evaluates them in a separate research directory. [Owner operation](docs/owner-operation.md)

## Repository map

| Path | Role |
| --- | --- |
| `src/data`, `src/features` | Market and macro inputs, alignment, rolling indicators and contagion risk score |
| `src/graph`, `src/portfolio`, `src/rl` | Bank network, constrained CVaR allocator and experimental PPO agent |
| `src/research` | Verified intake, scenario propagation, next-close ledger, evaluation and publication |
| `src/dashboard`, `scripts/render_release.py` | Static pages and the release renderer |
| `artifacts/intake`, `artifacts/evaluations`, `artifacts/current` | Verified inputs, frozen models and ledgers, published case |
| `archive` | Earlier interface and evaluation, with a map to the original snapshot |

## Method

The model-derived contagion risk score combines historical ranks for bank volatility, bank correlation, financial-sector drawdown, global volatility and yield-curve inversion. Higher stress regimes tighten CVaR allocation limits. A scenario starts with an assumed shock and distributes it over the bank correlation network. Scenario outputs do not enter portfolio weights.

Both simulated paper portfolios start in cash. Orders use information available at the decision close and fill at the next close, with costs on traded notional. The PPO checkpoint is selected on validation reward. The held-out classifier predicts a future elevated score. Carrying the current score forward is its baseline. [Methodology](reports/methodology.md) · [Model card](reports/model_card.md)

## Limitations

The test covers one historical period. The bank network measures price co-movement and cannot identify actual counterparty losses. Historical macro release vintages and bank exposures inside ETFs are incomplete. The ledger omits taxes, slippage and interest on cash. The PPO reward includes terms tied to market conditions irrespective of portfolio weights. Educational research, not investment advice. [Limitations](reports/limitations.md)

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, NetworkX, PyTorch, Gymnasium and Stable Baselines3. The publication uses static HTML, CSS and JavaScript with a Python Vercel Function for refresh. Pytest and Node exercise the research and publication contracts.
