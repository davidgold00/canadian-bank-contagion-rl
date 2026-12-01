import json
from pathlib import Path

import numpy as np
import pytest

from scripts.update_readme import update
from src.dashboard.results_view import formatted_rows
from src.research.results import generate_results, stress_window


def test_generated_results_match_frozen_inputs_readme_and_site():
    cfg = json.loads(Path("configs/research-case.json").read_text())
    expected = generate_results(Path(cfg["dataset"]), Path(cfg["evaluation"]))
    saved = json.loads((Path(cfg["evaluation"]) / "results.json").read_text())
    case = json.loads(Path(cfg["current_case"]).read_text())
    assert expected == saved == case["results"]
    assert {r["seed"] for r in saved["rows"] if r["seed"] is not None} == set(case["ppo"]["identity"]["seeds"])
    assert sum(w["sessions"] for w in saved["windows"]) == saved["stress_sessions"]
    update(check=True)
    from src.dashboard.case_site import performance
    html = performance(case)
    for row in formatted_rows(saved):
        assert "".join(f"<td>{value}</td>" for value in row) in html


def test_supplemental_stress_outcomes_and_zeb_use_frozen_dates():
    cfg = json.loads(Path("configs/research-case.json").read_text())
    case = json.loads(Path(cfg["current_case"]).read_text())
    result = case["results"]
    classifier = case["classifier"]
    study = case["stress_outcomes"]
    assert study["test"]["bands"]["All sessions"] == {
        "sessions": len(classifier["test_labels"]), "elevated": sum(classifier["test_labels"])}
    assert study["last_test_outcome"] == classifier["test_outcome_dates"][-1]
    assert sum(row["sessions"] for band, row in study["test"]["bands"].items() if band != "All sessions") == len(classifier["test_labels"])

    reference = case["zeb_reference"]
    ledger = reference["ledger"]
    original = case["benchmarks"]["CVaR paper mandate"]["ledger"]
    assert [row["date"] for row in ledger] == [row["date"] for row in original]
    assert reference["adjusted_price_sha256"] == result["input_hashes"]["prices"]
    assert ledger[0]["portfolio_value"] == result["capital"]
    assert reference["fill"] == ledger[1]["date"]
    assert ledger[1]["transaction_costs"] > 0
    assert all(row["transaction_costs"] == 0 for row in ledger[2:])
    assert reference["metrics"]["cumulative_return"] == pytest.approx(
        ledger[-1]["portfolio_value"] / result["capital"] - 1)


@pytest.mark.parametrize(("path", "end", "drawdown", "recovery"), [
    ([5, 10, 8, 7, 9, 10], 3, -.3, 2),
    ([10, 11, 12], 2, 0, 0),
    ([10, 8, 9, 9], 2, -.2, None),
])
def test_drawdown_and_censored_recovery(path, end, drawdown, recovery):
    dates = [str(i) for i in range(len(path))]
    observed = stress_window(np.array(path), dates, 0, end)
    assert observed["max_drawdown"] == pytest.approx(drawdown)
    assert observed["recovery_sessions"] == recovery


def test_sortino_invested_intervals_and_next_close_stress():
    from src.research.results import summarize_run
    dates = ["a", "b", "c"]
    returns = [0, -.1, .2]
    ledger = [{"date": d, "daily_return": r, "portfolio_value": n}
              for d, r, n in zip(dates, returns, [100, 90, 108])]
    metrics = dict.fromkeys(["cumulative_return", "cagr", "volatility", "sharpe", "max_drawdown",
                             "daily_cvar_95", "average_turnover", "ending_value"], 0)
    run = {"ledger": ledger, "metrics": metrics, "assets": ["stock", "cash"],
           "weights": [[0, 1], [.75, .25], [1, 0]]}
    row = summarize_run(run, np.array([False, True]), dates, [{"start_index": 1, "end_index": 2}])
    assert row["average_exposure"] == .375
    assert row["stress_exposure"] == .75
    assert row["windows"][0]["average_exposure"] == .75
    assert row["sortino"] == pytest.approx(np.mean(returns) * np.sqrt(252) / np.sqrt(.01 / 3))
