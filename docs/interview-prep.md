# Northern Signal interview walkthrough

## Ninety seconds

I built Northern Signal to study what happens when Canadian bank stocks move together and what a risk-constrained portfolio gives up to limit losses.

The contagion risk score ranks observable market data against its own history. Volatility and co-movement are the main contributors in the saved case. Higher stress tightens the CVaR portfolio's constraints. The current proposal passes those constraints, and the research review still holds it because cash is below editorial guidance. Dated ETF holdings would let me assess indirect bank exposure.

On matched dates, CVaR earned less than the selected PPO agent and took a shallower drawdown. It held less risky exposure when stress was high. The feasible equal-weight portfolio earned more than both with a drawdown close to CVaR's. Carrying the current score forward also beat the stress classifier on average precision. Those comparisons put a limit on the case for adding complexity. [Generated results](https://github.com/davidgold00/canadian-bank-contagion-rl/blob/main/artifacts/evaluations/verified-v2.1/results.json)

## Walk through the evidence

- **Risk.** Show the highest contributions and the pairwise return matrix. Explain expanding historical ranks, the warm-up period and tied values in the yield-curve component.
- **Decision.** Compare simulated current holdings, the last scheduled target and the indicative proposal. Explain the model cash floor, the editorial cash range and missing ETF holdings data.
- **Performance.** Use the matched table, show every PPO seed and compare recovery in the longest High or Severe window. The feasible equal-weight reference applies PPO target caps. The bank-only reference is fully invested after its first fill.
- **Models.** Explain validation selection, the held-out comparison to persistence and why some reward terms depend on market state irrespective of holdings.
- **Scenarios.** Compare the preset with equal links and no spillover. The recurrence specifies how much intensity is retained and how much peers receive. Price correlation motivates the distribution, and the magnitudes come from the assumption.
- **Research.** Check what was available at the decision close, what fills at the next close, which costs the ledger charges and which data gaps limit interpretation.

Educational research, not investment advice.
