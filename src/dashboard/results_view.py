"""Shared presentation of the verified results in Markdown and static HTML."""
from __future__ import annotations

HEADERS = ["Simulated portfolio", "Return", "CAGR", "Ann. vol.", "Sharpe", "Sortino",
           "Max drawdown", "Daily ES 95%", "Avg. invested", "Daily turnover"]
COLUMNS = ["cumulative_return", "cagr", "volatility", "sharpe", "sortino", "max_drawdown",
           "daily_cvar_95", "average_exposure", "average_turnover"]
METRIC_NOTE = (
    "Average invested is the non-cash weight held over each close-to-close interval. "
    "Turnover counts absolute purchases and sales. Daily expected shortfall (ES) is the mean "
    "loss on days at or below the fifth percentile of daily returns. Sharpe and Sortino use zero as the "
    "reference return. Sortino uses root-mean-square downside deviation across all observations. "
    "The frozen daily risk and turnover statistics include the initial cash-only observation. "
    "CAGR uses the number of elapsed trading intervals and 252 trading days per year."
)


def display_name(run: str) -> str:
    """Translate immutable historical identifiers to the portfolio names shown to readers."""
    return {"CVaR paper mandate": "CVaR portfolio", "PPO corrected comparator": "PPO agent",
            "XFN buy-and-hold (costed)": "XFN buy and hold", "XIU buy-and-hold (costed)": "XIU buy and hold",
            "Cash (zero interest)": "Cash"}.get(run, run)


def formatted_rows(results: dict) -> list[list[str]]:
    """Format exactly the same metrics for both public surfaces."""
    rows = []
    for item in results["rows"]:
        label = item["name"]
        if item["seed"] is not None and item["seed"] == results["selected_seed"]:
            label += " (selected)"
        row = [label]
        for key in COLUMNS:
            value = item[key]
            if value is None:
                row.append("N/A")
            elif key in {"sharpe", "sortino"}:
                row.append(f"{value:.2f}")
            else:
                row.append(f"{0 if value == 0 else value:.2%}")
        rows.append(row)
    return rows


def findings(results: dict) -> list[str]:
    """Describe observed outcomes using the same frozen rows as the comparison table."""
    rows = {r["name"]: r for r in results["rows"]}
    cvar = rows["CVaR portfolio"]
    banks = rows["Equal-weight Big Six"]
    seeds = [r for r in results["rows"] if r["seed"] is not None]
    bullets = []
    if seeds:
        chosen = next(r for r in seeds if r["seed"] == results["selected_seed"])
        ret, dd = "cumulative_return", "max_drawdown"
        bullets.append(f"CVaR returned {cvar[ret]:.1%} versus {chosen[ret]:.1%} for the selected PPO agent. "
                       f"Their deepest peak-to-trough losses were {abs(cvar[dd]):.1%} and {abs(chosen[dd]):.1%}, respectively. "
                       f"Daily expected shortfall was {cvar['daily_cvar_95']:.2%} for CVaR and {chosen['daily_cvar_95']:.2%} for PPO.")
        returns = [r[ret] for r in seeds]
        bullets.append(f"PPO returns ranged from {min(returns):.1%} to {max(returns):.1%} across seeds "
                       + ", ".join(str(r["seed"]) for r in seeds)
                       + f". Validation selected seed {chosen['seed']} before the test. The equal-weight Big Six returned {banks[ret]:.1%}.")
    feasible = rows["Equal-weight feasible"]
    bullets.append(f"The feasible equal-weight portfolio returned {feasible['cumulative_return']:.1%} and lost up to "
                   f"{abs(feasible['max_drawdown']):.1%} from a peak. It applied the same target caps as PPO.")
    if results["windows"] and cvar["other_exposure"] is not None:
        bullets.append(f"CVaR held {cvar['stress_exposure']:.1%} in risky assets during {len(results['windows'])} "
                       f"high-stress windows, versus {cvar['other_exposure']:.1%} in the remaining intervals.")
        i = max(range(len(results["windows"])), key=lambda j: results["windows"][j]["sessions"])
        period, observed = results["windows"][i], cvar["windows"][i]
        recovery = observed["recovery_sessions"]
        recovery_text = ("stayed below that peak through the final test date" if recovery is None
                         else f"regained its local peak {recovery} trading sessions after the trough")
        bullets.append(f"In the longest stress window ({period['start']} to {period['end']}), "
                       f"CVaR lost up to {abs(observed['max_drawdown']):.1%} from a local peak and {recovery_text}.")
    bullets.append(classifier_takeaway(results))
    return bullets


def classifier_takeaway(results: dict) -> str:
    """Explain the selected model and same-row persistence baseline in plain English."""
    classifier = results["classifier"]
    model = classifier["test"][classifier["selected"]]["average_precision"]
    baseline = classifier["test"]["Current-score persistence"]["average_precision"]
    if model is None or baseline is None:
        return "The final test lacked the positive cases needed to report average precision."
    horizon = classifier["horizon_observations"]
    return (f"For elevated stress {horizon} observations ahead, final-test average precision was {model:.3f} for the "
            f"{classifier['selected'].lower()} and {baseline:.3f} for carrying forward the current score.")


def period_text(results: dict) -> str:
    """State period, starting capital and scope beside the results."""
    return (f"Historical backtest from {results['start']} to {results['end']}. "
            f"Each simulated paper portfolio started with CAD {results['capital']:,.0f}.")


def markdown_results(results: dict) -> str:
    """Return the complete generated findings block for the repository README."""
    rows = [HEADERS, ["---"] + ["---:"] * len(COLUMNS), *formatted_rows(results)]
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return (period_text(results) + "\n\n" + "\n".join("- " + text for text in findings(results))
            + "\n\n<details>\n<summary>Full historical results and metric definitions</summary>\n\n"
            + table + "\n\n" + METRIC_NOTE + "\n\n</details>")
