import numpy as np
import pandas as pd
import pytest

from src.research.ppo_stress_study import (
    SCORE, SLOT, asof_panel, load_protocol, make_spec, policy_features, rule_policy,
)
from src.research.execution import simulate
from src.research.provenance import ASSETS, TRADABLES
from src.research.training import ppo_policy
from src.rl.env import CanadianBankContagionEnv


class CapturingModel:
    def predict(self, obs, deterministic):
        assert deterministic
        self.observation = obs.copy()
        return np.linspace(float(obs[-len(ASSETS) - 1]), 0.0, len(ASSETS)), None


@pytest.fixture
def panels():
    dates = pd.bdate_range("2019-01-01", periods=280)
    rng = np.random.default_rng(74)
    columns = TRADABLES + ["CADUSD=X", "CL=F", "^VIX"]
    market = pd.DataFrame(
        100 * np.exp(rng.normal(0, 0.02, (len(dates), len(columns))).cumsum(axis=0)),
        index=dates, columns=columns,
    )
    macro = pd.DataFrame(
        rng.normal(2, 0.5, (len(dates), 4)), index=dates,
        columns=["policy_rate", "ca_2y", "ca_5y", "ca_10y"],
    )
    return market, macro


@pytest.mark.parametrize("use_score", [False, True])
def test_future_inputs_cannot_change_observation_or_decision(panels, use_score):
    market, macro = panels
    decision = market.index[-8]
    original_p, original_f = asof_panel(market, macro)
    changed = market.copy()
    changed.loc[decision:, ["CADUSD=X", "CL=F", "^VIX"]] *= 5
    changed.loc[changed.index > decision, TRADABLES] *= 1.4
    altered_macro = macro.copy()
    altered_macro.loc[decision:, "ca_10y"] -= 10
    altered_p, altered_f = asof_panel(changed, altered_macro)
    truncated_p, truncated_f = asof_panel(market.loc[:decision], macro.loc[:decision])
    pd.testing.assert_frame_equal(original_p.loc[:decision], truncated_p)
    pd.testing.assert_frame_equal(original_f.loc[:decision], truncated_f)
    pd.testing.assert_frame_equal(original_f.loc[:decision], altered_f.loc[:decision])
    assert not original_f[SCORE].equals(altered_f[SCORE])

    spec = make_spec(load_protocol())
    expected = None
    for prices, features in [(original_p, original_f), (altered_p, altered_f), (truncated_p, truncated_f)]:
        inputs = policy_features(features, spec, use_score)
        model = CapturingModel()
        policy = ppo_policy(model, spec, prices, inputs)
        holdings = np.eye(len(ASSETS))[-1]
        target = policy(prices.loc[:decision], inputs.loc[:decision], holdings)
        rule = rule_policy(80, 0.7)(prices.loc[:decision], features.loc[:decision], holdings)
        if expected is None:
            expected = model.observation, target, rule
        for actual, earlier in zip((model.observation, target, rule), expected, strict=True):
            np.testing.assert_array_equal(actual, earlier)

    inputs = policy_features(original_f, spec, use_score)
    env = CanadianBankContagionEnv(
        original_p.loc[:market.index[-2]], inputs, spec=spec,
        start_date=decision, capital=100000,
    )
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs, expected[0])
    assert inputs.at[decision, SLOT] == (original_f.at[decision, SCORE] / 100 if use_score else 0)
    assert inputs.at[decision, SCORE] == original_f.at[decision, SCORE]

    model = CapturingModel()
    policy = ppo_policy(model, spec, original_p, inputs)
    run = simulate(original_p, inputs, decision, market.index[-2], policy)
    action, _ = model.predict(obs, deterministic=True)
    next_obs, reward, *_ = env.step(action)
    np.testing.assert_array_equal(next_obs[-len(ASSETS):], np.array(run["weights"][1], np.float32))
    assert reward < 0
    assert run["ledger"][1]["daily_pnl"] == pytest.approx(-run["ledger"][1]["transaction_costs"])


def test_fixed_cash_matches_held_validation_exposure_only():
    from src.research.ppo_fixed_cash import fixed_policy, held_exposure, validation_match
    from src.research.ppo_stress_study import equal_policy

    dates = pd.bdate_range("2023-01-02", periods=16)
    prices = pd.DataFrame(100., index=dates, columns=TRADABLES)
    features = pd.DataFrame({SCORE: [90, 30] * 8}, index=dates)
    fold = {"validation_start": dates[0], "validation_end": dates[9],
            "evaluation_start": dates[10], "evaluation_end": dates[-1]}
    parent = load_protocol()
    selected = {"threshold": 80, "multiplier": .7}
    protocol = {"cash_grid_step": .001, "exposure_gap_tie_tolerance": 1e-12}

    match, ledgers = validation_match(prices, features, fold, selected, parent, protocol)
    assert match["rule_held"] == held_exposure(ledgers["stress_rule"])
    assert match["fixed_cash_held"] == held_exposure(ledgers["fixed_cash"])
    assert abs(match["held_gap"]) < .01
    assert match["fixed_cash_held"] == pytest.approx(
        sum(1 - row[-1] for row in ledgers["fixed_cash"]["weights"][:-1]) / 9
    )
    base = equal_policy(None, None, None)
    target = fixed_policy(match["fixed_cash_target"])(None, None, None)
    assert target[-1] == match["fixed_cash_target"]
    np.testing.assert_allclose(target[:-1] / sum(target[:-1]), base[:-1] / sum(base[:-1]))

    prices.loc[dates[10]:] *= 3
    features.loc[dates[10]:, SCORE] = 100
    assert validation_match(prices, features, fold, selected, parent, protocol)[0] == match
