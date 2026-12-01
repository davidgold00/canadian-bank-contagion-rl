"""Refresh behavior with the verified fixture and without provider network calls."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import pytest

from src.research import live_refresh
from src.research.config import load_research_config


@pytest.fixture(scope="module")
def saved_case() -> dict:
    return json.loads(load_research_config().current_case.read_text())


@pytest.mark.parametrize(("hour", "expected_day"), [(20, 29), (22, 30), (23, 30)])
def test_partial_toronto_session_is_excluded(hour, expected_day):
    now = datetime(2026, 11, 30, hour, tzinfo=timezone.utc)
    assert live_refresh.completed_through(now).day == expected_day


def test_refresh_reuses_score_and_portfolio_on_verified_inputs(saved_case, monkeypatch):
    reference = live_refresh.RefreshReference.from_case(saved_case)
    intake = load_research_config().dataset.parent

    def copy_verified_inputs(reference, cutoff, output):
        for name in ("market.csv", "market.csv.manifest.json", "macro.csv", "macro.csv.manifest.json"):
            shutil.copyfile(intake / name, output / name)

    monkeypatch.setattr(live_refresh, "_fetch_inputs", copy_verified_inputs)
    checked = datetime(2026, 9, 5, 12, tzinfo=timezone.utc)
    view = live_refresh.update_observations(reference, checked)
    assert view["feature_date"] == "2026-09-04"
    assert view["frozen_through"] == saved_case["results"]["end"]
    assert view["score"] == pytest.approx(saved_case["score"])
    assert view["history"][-1] == {"date": view["feature_date"], "score": view["score"]}
    assert view["history"][-2]["date"] < view["feature_date"]
    actual_record, saved_record = view["score_record"], saved_case["score_record"]
    assert actual_record["prior_sessions"] == saved_record["prior_sessions"]
    assert actual_record["pct_below"] == pytest.approx(saved_record["pct_below"])
    assert [row["date"] for row in actual_record["history"]] == [row["date"] for row in saved_record["history"]]
    assert [row["score"] for row in actual_record["history"]] == pytest.approx(
        [row["score"] for row in saved_record["history"]])
    assert view["portfolio"]["value"] == pytest.approx(saved_case["paper_run"]["metrics"]["ending_value"])
    assert view["portfolio"]["max_drawdown"] == pytest.approx(saved_case["paper_run"]["metrics"]["max_drawdown"])
    for observed, saved in zip(view["portfolio"]["constraints"],
                               saved_case["proposal"]["constraint_checks"], strict=True):
        assert observed == {**saved, "Value": pytest.approx(saved["Value"], abs=1e-9)}
    assert view["scenarios"] == saved_case["scenarios"]
    assert view["macro_dates_used"]["ca_10y"] <= view["feature_date"]
    assert all(view["sources"][name]["sha256"] for name in ("market", "macro"))
    # Stretch the time horizon without adding provider observations.
    with pytest.raises(live_refresh.RefreshUnavailable, match="recent complete"):
        live_refresh.update_observations(reference, datetime(2026, 11, 30, tzinfo=timezone.utc))


def test_each_sequential_request_runs_the_agent(saved_case, monkeypatch):
    reference = live_refresh.RefreshReference.from_case(saved_case)
    calls = []

    def run(settings):
        calls.append(settings)
        return {"request": len(calls)}

    monkeypatch.setattr(live_refresh, "update_observations", run)
    agent = live_refresh.LiveRefreshAgent()
    assert agent.refresh(reference) == {"request": 1}
    assert agent.refresh(reference) == {"request": 2}
    assert calls == [reference, reference]


def test_api_returns_a_provider_error_without_an_update(saved_case, monkeypatch, tmp_path, caplog):
    from api import refresh
    import io

    class Request:
        def __init__(self):
            self.wfile = io.BytesIO()
            self.headers = {}

        def send_response(self, status):
            self.status = status

        def send_header(self, name, value):
            self.headers[name] = value

        def end_headers(self):
            pass

    class FailedAgent:
        def refresh(self, reference):
            raise live_refresh.RefreshUnavailable("The provider is temporarily unavailable.")

    monkeypatch.setattr(refresh, "_agent", FailedAgent())
    path = tmp_path / "case.json"
    path.write_text(json.dumps(saved_case))
    request = Request()
    refresh.send_refresh(request, path)
    assert request.status == 503
    assert request.headers["Cache-Control"] == "no-store"
    assert json.loads(request.wfile.getvalue()) == {"error": "The provider is temporarily unavailable."}
    assert "Refresh provider failure" in caplog.text
