"""Historical reporting calculations kept for parity tests against the old release."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.portfolio.allocation_policy import BANKS
from src.features.stress_features import _pct_rank


SCENARIO_SHOCKS = {
    "Housing Crisis": {"RY.TO": 35, "TD.TO": 35, "BMO.TO": 30, "BNS.TO": 30, "CM.TO": 45, "NA.TO": 32},
    "Oil Crash": {"RY.TO": 20, "TD.TO": 18, "BMO.TO": 26, "BNS.TO": 25, "CM.TO": 22, "NA.TO": 18},
    "Liquidity Squeeze": {"RY.TO": 40, "TD.TO": 38, "BMO.TO": 36, "BNS.TO": 36, "CM.TO": 38, "NA.TO": 34},
    "Yield Curve Inversion": {"RY.TO": 24, "TD.TO": 24, "BMO.TO": 22, "BNS.TO": 22, "CM.TO": 28, "NA.TO": 20},
    "Global Risk-Off": {"RY.TO": 32, "TD.TO": 32, "BMO.TO": 30, "BNS.TO": 31, "CM.TO": 33, "NA.TO": 29},
}


_CHART_DARK = dict(
    paper_bgcolor="#16202d",
    plot_bgcolor="#0f1923",
    font=dict(family="'JetBrains Mono', 'SF Mono', monospace", color="#e8edf2", size=12),
    title_font=dict(size=14, color="#e8edf2"),
    xaxis=dict(gridcolor="#2a3a4a", linecolor="#2a3a4a", tickfont=dict(color="#7a91a6"), title_font=dict(color="#7a91a6")),
    yaxis=dict(gridcolor="#2a3a4a", linecolor="#2a3a4a", tickfont=dict(color="#7a91a6"), title_font=dict(color="#7a91a6")),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e8edf2")),
    colorway=["#1e88e5", "#00c853", "#ffb300", "#f44336", "#00bcd4", "#e040fb"],
    margin=dict(l=30, r=20, t=55, b=35),
)


def _dark_chart(fig: go.Figure, height: int = 430) -> go.Figure:
    fig.update_layout(**_CHART_DARK, height=height)
    return fig


def component_scores(features: pd.DataFrame) -> pd.DataFrame:
    candidates = {
        "Bank volatility": ("avg_bank_vol_21d", 1),
        "Bank correlation": ("avg_pairwise_corr_63d", 1),
        "Financials drawdown": ("XFN.TO_drawdown_63d", -1),
        "Global volatility": ("VIX_level", 1),
        "Volatility spike": ("VIX_chg_5d", 1),
        "Yield-curve inversion": ("slope_10y_2y", -1),
        "Oil shock": ("CL=F_ret_21d", -1),
        "CAD pressure": ("CADUSD=X_ret_21d", -1),
    }
    out = pd.DataFrame(index=features.index)
    for label, (col, sign) in candidates.items():
        if col in features:
            series = sign * features[col]
            if col == "slope_10y_2y":
                series = series.clip(lower=0)
            out[label] = 100 * _pct_rank(series)
    out["Composite score"] = features["contagion_risk_score"]
    return out.ffill().fillna(50).clip(0, 100)


COMPOSITE_COMPONENT_LABELS = {
    "avg_bank_vol_21d": (
        "Bank volatility",
        "How sharply the Big Six share prices have been swinging over the past month.",
        "the Big Six have been swinging more violently",
    ),
    "avg_pairwise_corr_63d": (
        "Bank correlation",
        "How closely the six banks have been moving together over the past quarter.",
        "the six banks have been moving together more tightly",
    ),
    "XFN.TO_drawdown_63d": (
        "Financials drawdown",
        "How far the Canadian financials ETF sits below its own recent high.",
        "the financials ETF has been sitting further below its recent high",
    ),
    "VIX_level": (
        "Global volatility",
        "How nervous global equity markets are, measured by the VIX.",
        "global equity markets have been more nervous",
    ),
    "slope_10y_2y": (
        "Yield-curve inversion",
        "How far the 10-year yield sits below the 2-year, which squeezes lending margins.",
        "the yield curve has been more inverted",
    ),
}


def composite_attribution(features: pd.DataFrame) -> pd.DataFrame:
    """Decompose the published contagion score into the parts that build it.

    This mirrors ``make_contagion_risk_score`` exactly - an equal-weighted mean of
    expanding percentile ranks - and recomputes nothing else. It is a read of the
    existing calculation, not a second definition of it.
    """
    ranks: dict[str, pd.Series] = {}
    for col in ["avg_bank_vol_21d", "avg_pairwise_corr_63d", "XFN.TO_drawdown_63d", "VIX_level"]:
        if col in features:
            ranks[col] = _pct_rank(features[col].abs() if "drawdown" in col else features[col])
    if "slope_10y_2y" in features:
        ranks["slope_10y_2y"] = _pct_rank((-features["slope_10y_2y"]).clip(lower=0))
    if not ranks:
        return pd.DataFrame(columns=["Component", "Percentile", "Weight", "Contribution", "Meaning", "Reading"])

    weight = 1.0 / len(ranks)
    rows = []
    for col, series in ranks.items():
        label, meaning, reading = COMPOSITE_COMPONENT_LABELS.get(col, (col, "", "this input has been more elevated"))
        percentile = float(series.iloc[-1] * 100)
        rows.append(
            {
                "Component": label,
                "Percentile": percentile,
                "Weight": weight,
                "Contribution": percentile * weight,
                "Meaning": meaning,
                "Reading": reading,
            }
        )
    table = pd.DataFrame(rows).sort_values("Contribution", ascending=False).reset_index(drop=True)

    # Guard against silent drift: if the scoring formula ever changes, this
    # attribution stops being a true decomposition and must be updated with it.
    published = float(features["contagion_risk_score"].dropna().iloc[-1])
    residual = abs(table["Contribution"].sum() - published)
    if residual > 0.1:
        raise RuntimeError(
            "Composite attribution no longer reconciles to contagion_risk_score "
            f"(residual {residual:.4f}). make_contagion_risk_score has changed - "
            "update COMPOSITE_COMPONENT_LABELS and composite_attribution to match."
        )
    return table


def stress_paths(
    prices: pd.DataFrame,
    scenario_name="Liquidity Squeeze",
    severity: float = 1.0,
) -> tuple[pd.DataFrame, pd.Series]:
    returns = prices[BANKS].pct_change().tail(126)
    corr = returns.corr().fillna(0).clip(lower=0)
    values = corr.to_numpy(copy=True)
    np.fill_diagonal(values, 0)
    adj = pd.DataFrame(values, index=corr.index, columns=corr.columns)
    adj = adj.div(adj.sum(axis=1).replace(0, 1), axis=0)
    stress = (severity * pd.Series(SCENARIO_SHOCKS[scenario_name], dtype=float)).clip(0, 100)
    rows = [{"Step": 0, **stress.to_dict()}]
    for step in range(1, 6):
        stress = (0.70 * stress + 0.45 * adj.T.dot(stress)).clip(0, 100)
        rows.append({"Step": step, **stress.to_dict()})
    paths = pd.DataFrame(rows).set_index("Step")
    return paths, paths.iloc[-1]


def stress_path_chart(paths: pd.DataFrame, scenario_name: str = "Liquidity Squeeze", severity: float = 1.0) -> go.Figure:
    fig = go.Figure()
    colors = ["#1e88e5", "#00c853", "#ffb300", "#f44336", "#00bcd4", "#e040fb"]
    for i, bank in enumerate(BANKS):
        if bank in paths.columns:
            fig.add_trace(go.Scatter(x=paths.index, y=paths[bank], mode="lines+markers", name=bank,
                                     line=dict(color=colors[i % len(colors)], width=2.5),
                                     marker=dict(size=7)))
    fig.add_hline(y=70, line_dash="dash", line_color="#f44336", opacity=0.5, annotation_text="Scenario severe ≥70")
    fig.add_hline(y=40, line_dash="dot", line_color="#ffb300", opacity=0.5, annotation_text="Moderate")
    fig.update_layout(title=f"{scenario_name} ({severity:.0%}): Contagion Propagation", xaxis_title="Propagation step", yaxis_title="Stress score (0–100)")
    return _dark_chart(fig, height=470)
