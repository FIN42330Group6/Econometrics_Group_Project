"""
charts.py: every Plotly chart in the app. Each function takes data and returns
a figure; nothing here fits a model, computes a score or calls Streamlit.

One colour per model, the same in every chart, so a reader only learns it once.
OLS, ARIMA and GARCH are a colour-blind-safe set.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REALISED = "#c2c2c2"                      # what actually happened
RED, NEUTRAL, GREEN = "#d03b3b", "#f2f2f2", "#1e8e3e"         # heat maps

# One colour per data series: the same as in data_checks.py (tab:blue, tab:orange...)
SERIES_COLORS = {"Albemarle Corp": "#1f77b4", "S&P 500": "#ff7f0e",
                 "Copper Futures": "#2ca02c", "VIX": "#d62728"}
TARGET_COLOR = SERIES_COLORS["Albemarle Corp"]

MODEL_COLORS = {
    "Naive": "#4d4d4d",
    "OLS": "#257de0",
    "ARIMA": "#f47230",
    "GARCH": "#00b894",
    "GARCH mean": "#00b894",
}


def _style(fig, height=320, legend=True, hover="x unified"):
    """Shared look: white background, thin grid, legend above the plot."""
    fig.update_layout(
        height=height, template="none", hovermode=hover, showlegend=legend,
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family='Inter, "Segoe UI", sans-serif', size=13, color=MUTED),
        margin=dict(l=56, r=20, t=40 if legend else 14, b=44),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=INK)),
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK)),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_xaxes(title_font_size=13)
    fig.update_yaxes(title_font_size=13)
    return fig


def _line(x, y, name, color, width=2, **kwargs):
    return go.Scatter(x=x, y=y, name=name, mode="lines",
                      line=dict(color=color, width=width), **kwargs)


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def series_panels(frame, units, eval_start):
    """One small chart per series, with the evaluation window shaded."""
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, horizontal_spacing=0.08,
                        vertical_spacing=0.13,
                        subplot_titles=[f"{c} ({units[c]})" for c in frame.columns])
    for i, column in enumerate(frame.columns):
        row, col = i // 2 + 1, i % 2 + 1
        fig.add_trace(_line(frame.index, frame[column], column, SERIES_COLORS[column], 1.2,
                            hovertemplate="%{y:,.2f}<extra></extra>"), row=row, col=col)
        fig.add_vrect(x0=eval_start, x1=frame.index[-1], fillcolor=INK, opacity=0.07,
                      line_width=0, row=row, col=col)
    _style(fig, 500, legend=False)
    fig.update_layout(margin=dict(t=34))
    fig.update_annotations(font=dict(size=14, color=INK))
    return fig


def total_returns(prices):
    """Growth of each series since the first day, in %."""
    growth = 100 * (prices / prices.iloc[0] - 1)
    fig = go.Figure()
    for column in growth.columns:
        fig.add_trace(_line(growth.index, growth[column], column, SERIES_COLORS[column], 1.6,
                            hovertemplate="%{y:+,.1f}%"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    _style(fig, 380)
    fig.update_yaxes(title_text="Total return", ticksuffix="%")
    return fig


def histogram(series, label, color, curve=None, curve_name="Normal curve"):
    """Distribution of a series against a bell curve: by default a normal curve
    with the same mean and spread. curve: another density function to draw."""
    if curve is None:
        curve = stats.norm(series.mean(), series.std()).pdf
    grid = np.linspace(series.min(), series.max(), 400)
    fig = go.Figure()
    fig.add_histogram(x=series, nbinsx=90 if len(series) > 1500 else 45,
                      histnorm="probability density", name="Actual days",
                      marker=dict(color=color, line=dict(color="white", width=1)),
                      hovertemplate="%{x}<br>density %{y:.3f}<extra></extra>")
    fig.add_trace(_line(grid, curve(grid), curve_name, INK, hoverinfo="skip"))
    _style(fig, 330, hover="closest")
    fig.update_layout(bargap=0)
    fig.update_xaxes(title_text=label)
    fig.update_yaxes(title_text="Density")
    return fig


def correlation_heatmap(corr):
    """Correlation between the four series. From white (-1) to blue (+1)."""
    labels = list(corr.columns)
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=labels, y=labels, zmin=-1, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, "#ffffff"], [1, "#1b64be"]],
        colorbar=dict(thickness=10, outlinewidth=1, outlinecolor=AXIS, tickvals=[-1, 0, 1]),
        hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>"))
    for y in labels:
        for x in labels:
            value = float(corr.loc[y, x])
            fig.add_annotation(x=x, y=y, text=f"{value:.2f}", showarrow=False,
                               font=dict(color="white" if value > 0.6 else INK))
    _style(fig, 330, legend=False, hover="closest")
    fig.update_layout(plot_bgcolor=AXIS)      # thin outline, so pale cells stand out from the card
    fig.update_xaxes(ticks="", tickangle=0, tickvals=labels,
                     ticktext=[name.replace(" ", "<br>") for name in labels])
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    return fig


def autocorrelation(series, partial=False, lags=30, color=None):
    """ACF or PACF bars with the 95% band expected from pure noise."""
    series = np.asarray(series, dtype=float)
    values = (pacf(series, nlags=lags, method="ywm") if partial
              else acf(series, nlags=lags))[1:]
    x, band = np.arange(1, lags + 1), 1.96 / np.sqrt(len(series))
    fig = go.Figure()
    fig.add_hrect(y0=-band, y1=band, fillcolor=MUTED, opacity=0.13, line_width=0)
    fig.add_bar(x=x, y=values, width=0.45, showlegend=False,
                marker=dict(color=color or TARGET_COLOR,
                            opacity=[1 if abs(v) > band else 0.35 for v in values]),
                hovertemplate="Lag %{x}: %{y:.3f}<extra></extra>")
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    _style(fig, 260, legend=False, hover="closest")
    lower = min(-0.1, float(values.min()) * 1.2, -band * 1.2)
    upper = max(0.1, float(values.max()) * 1.2, band * 1.2)
    fig.update_yaxes(range=[lower, upper], zeroline=False)
    fig.update_xaxes(title_text="Lag (trading days)")
    return fig


# --------------------------------------------------------------------------
# 2. Models
# --------------------------------------------------------------------------
def lag_correlation(table):
    """Same-day against lagged correlation with the target, per regressor."""
    fig = go.Figure()
    for column, color in zip(table.columns, [AXIS, MODEL_COLORS["OLS"]]):
        fig.add_bar(y=table.index, x=table[column], name=column, orientation="h",
                    marker=dict(color=color), width=0.32, cliponaxis=False,
                    text=[f"{v:+.2f}" for v in table[column]], textposition="outside",
                    textfont=dict(color=INK), hovertemplate="%{y}: %{x:+.2f}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=AXIS, width=1))
    _style(fig, 280, hover="closest")
    fig.update_layout(barmode="group", legend=dict(traceorder="normal"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[-0.7, 0.7], showgrid=True, gridcolor=GRID,
                     title_text="Correlation with Albemarle's daily return")
    return fig


def coefficients(table):
    """OLS estimates with 95% confidence intervals. An interval that crosses zero
    is not statistically significant. table: columns Estimate, Low and High."""
    color = MODEL_COLORS["OLS"]
    fig = go.Figure(go.Scatter(
        x=table["Estimate"], y=table.index, mode="markers",
        marker=dict(color=color, size=12, line=dict(color="white", width=2)),
        error_x=dict(type="data", symmetric=False, array=table["High"] - table["Estimate"],
                     arrayminus=table["Estimate"] - table["Low"], color=color, thickness=3, width=0),
        customdata=table[["Low", "High"]].to_numpy(),
        hovertemplate="%{y}: %{x:.3f}<br>95% interval %{customdata[0]:.3f} to "
                      "%{customdata[1]:.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK, width=1.5))
    _style(fig, 300, legend=False, hover="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    fig.update_xaxes(showgrid=True, gridcolor=GRID,
                     title_text="Change in Albemarle's return (%) when it rises by 1")
    return fig


def fitted_vs_actual(fitted, actual):
    """Each day's fitted return against the actual one. Points on the line are perfect."""
    ends = [fitted.min(), fitted.max()]
    fig = go.Figure(go.Scatter(
        x=fitted, y=actual, mode="markers", name="One day",
        marker=dict(color=MODEL_COLORS["OLS"], size=7, opacity=0.5),
        hovertemplate="Fitted %{x:+.2f}%<br>Actual %{y:+.2f}%<extra></extra>"))
    fig.add_trace(_line(ends, ends, "Perfect fit", INK, hoverinfo="skip"))
    _style(fig, 300, hover="closest")
    fig.update_xaxes(title_text="Fitted return (%)")
    fig.update_yaxes(title_text="Actual return (%)")
    return fig


def information_criteria(table, color):
    """AIC and BIC of each candidate model. Lower is better."""
    fig = go.Figure()
    for column, symbol in (("AIC", "circle-open"), ("BIC", "circle")):
        fig.add_trace(go.Scatter(
            x=table[column], y=table.index, mode="markers", name=column,
            marker=dict(color=color, size=13, symbol=symbol, line=dict(color=color, width=2)),
            hovertemplate="%{y}<br>" + column + " %{x:,.1f}<extra></extra>"))
    _style(fig, 260, hover="closest")
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK))
    fig.update_xaxes(title_text="← better (lower)", tickformat=",.0f", showgrid=True, gridcolor=GRID)
    return fig


def errors_over_time(errors, label, color):
    """What a model gets wrong each day."""
    fig = go.Figure(_line(errors.index, errors, label, color, 1,
                          hovertemplate="%{y:+.2f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    _style(fig, 330, legend=False)
    fig.update_yaxes(title_text=label)
    return fig


def qq_plot(errors, color, dist=None, dist_name="normal"):
    """Quantiles of the standardised errors against those of a distribution."""
    ordered = np.sort((errors - errors.mean()) / errors.std())
    share = (np.arange(1, len(ordered) + 1) - 0.5) / len(ordered)
    expected = (dist or stats.norm()).ppf(share)
    ends = [expected[0], expected[-1]]
    fig = go.Figure(go.Scatter(
        x=expected, y=ordered, mode="markers", name="One day", marker=dict(color=color, size=6),
        hovertemplate="Expected %{x:.2f}<br>Actual %{y:.2f}<extra></extra>"))
    fig.add_trace(_line(ends, ends, "Perfect match", INK, hoverinfo="skip"))
    _style(fig, 260, legend=False, hover="closest")
    fig.update_xaxes(title_text=f"Expected if {dist_name}")
    fig.update_yaxes(title_text="Actual")
    return fig


def conditional_volatility(returns, volatility):
    """GARCH fitted volatility over the estimation window."""
    fig = go.Figure()
    fig.add_bar(x=returns.index, y=returns.abs(), name="Size of daily move",
                marker=dict(color=REALISED, line_width=0),
                hovertemplate="%{y:.2f}%<extra>Actual move</extra>")
    fig.add_trace(_line(volatility.index, volatility, "GARCH volatility", MODEL_COLORS["GARCH"],
                        hovertemplate="%{y:.2f}%<extra>GARCH</extra>"))
    _style(fig, 300)
    fig.update_layout(bargap=0)
    fig.update_yaxes(title_text="% per day")
    return fig


# --------------------------------------------------------------------------
# 3. The races
# --------------------------------------------------------------------------
def standings(leads, colors):
    """The standings: how far ahead of the naive forecast (the line) each runner is.
    leads: Series of % lead, positive = ahead."""
    reach = max(0.5, float(leads.abs().max()) * 1.5)
    fig = go.Figure()
    for name, lead in leads.items():
        color = colors[name]
        fig.add_trace(go.Scatter(
            x=[0, lead], y=[name, name], mode="lines+markers", cliponaxis=False,
            line=dict(color=color, width=6),
            marker=dict(color=color, size=[0, 16], opacity=1, line=dict(color="white", width=2)),
            hovertemplate=f"{name}: {lead:+.2f}%<extra></extra>"))
        fig.add_annotation(x=lead, y=name, text=f"<b>{lead:+.2f}%</b>", showarrow=False,
                           xshift=40 if lead >= 0 else -40, font=dict(color=INK, size=14))
    fig.add_vline(x=0, line=dict(color=MODEL_COLORS["Naive"], width=2))
    fig.add_annotation(x=0, y=1, yref="paper", yanchor="bottom", text="Naive forecast",
                       showarrow=False, font=dict(color=INK))
    for x, anchor, text in ((-reach, "left", "← behind"), (reach, "right", "ahead →")):
        fig.add_annotation(x=x, y=1, yref="paper", yanchor="bottom", xanchor=anchor,
                           text=text, showarrow=False)
    _style(fig, 250, legend=False, hover="closest")
    fig.update_layout(margin=dict(t=32))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=14))
    fig.update_xaxes(range=[-reach, reach], showgrid=True, gridcolor=GRID, ticksuffix="%")
    return fig


def settings_grid(leads, pvalues):
    """Lead over the naive forecast for every horizon and window scheme."""
    limit = max(0.5, float(np.nanmax(np.abs(leads.to_numpy()))))
    fig = go.Figure(go.Heatmap(
        z=leads.to_numpy(), x=list(leads.columns), y=list(leads.index),
        zmin=-limit, zmax=limit, xgap=3, ygap=3, showscale=False, hoverongaps=False,
        colorscale=[[0, RED], [0.5, NEUTRAL], [1, GREEN]],
        hovertemplate="%{y}<br>%{x}<br>%{z:+.2f}% against naive<extra></extra>"))
    for y in leads.index:
        for x in leads.columns:
            lead = leads.loc[y, x]
            if pd.notna(lead):
                fig.add_annotation(
                    x=x, y=y, showarrow=False,
                    text=f"<b>{lead:+.2f}%</b><br>p = {pvalues.loc[y, x]:.2f}",
                    font=dict(color="white" if abs(lead) > 0.85 * limit else INK))
    _style(fig, 300, legend=False, hover="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    fig.update_xaxes(side="top", tickfont=dict(color=INK), showline=False, ticks="")
    fig.update_yaxes(ticks="")
    fig.update_layout(margin=dict(t=34, b=10))
    return fig


def forecasts_vs_actual(actual, forecasts):
    """Top: forecasts on the scale of real returns. Bottom: the same, zoomed in."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        row_heights=[0.5, 0.5],
                        subplot_titles=["On the scale of actual returns", "Forecasts only, zoomed in"])
    fig.add_bar(x=actual.index, y=actual, name="Actual return",
                marker=dict(color=REALISED, line_width=0),
                hovertemplate="%{y:+.2f}%", row=1, col=1)
    for name, series in forecasts.items():
        for row in (1, 2):
            fig.add_trace(_line(series.index, series, name, MODEL_COLORS[name],
                                1.6, legendgroup=name, showlegend=row == 1,
                                hovertemplate="%{y:+.3f}%"), row=row, col=1)
    _style(fig, 500)
    fig.update_layout(bargap=0, margin=dict(t=74), legend=dict(y=1.09))
    fig.update_annotations(x=0, xanchor="left", font=dict(size=13, color=MUTED))
    fig.update_yaxes(title_text="% per day")
    return fig


def volatility_vs_actual(realised_var, forecasts):
    """Variance forecasts shown as volatility (square root), against actual moves."""
    actual = np.sqrt(realised_var)
    fig = go.Figure()
    fig.add_bar(x=actual.index, y=actual, name="Size of actual move",
                marker=dict(color=REALISED, line_width=0), hovertemplate="%{y:.2f}%")
    for name, series in forecasts.items():
        fig.add_trace(_line(series.index, np.sqrt(series), name, MODEL_COLORS[name],
                            hovertemplate="%{y:.2f}%"))
    _style(fig, 380)
    fig.update_layout(bargap=0)
    fig.update_yaxes(title_text="% per day")
    return fig


# --------------------------------------------------------------------------
# 4. Dark version, for the Formula 1 theme
# --------------------------------------------------------------------------
DARK_COLORS = {"Naive": "#f5f5f7", "OLS": "#338ced", "ARIMA": "#e76624",
               "GARCH": "#00a888", "GARCH mean": "#00a888"}
DARK_INK = "#f5f5f7"

# Light colour -> its replacement on a dark background
_ON_DARK = {INK: DARK_INK, MUTED: "#a9a9b4", GRID: "#343442", AXIS: "#5b5b6b",
            "white": "#1f1f2a", NEUTRAL: "#2f2f3b",
            **{MODEL_COLORS[name]: color for name, color in DARK_COLORS.items()}}


def _swap(node):
    """Replace every colour in a figure's nested dictionaries and lists."""
    if isinstance(node, dict):
        return {key: _swap(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_swap(value) for value in node]
    return _ON_DARK.get(node, node) if isinstance(node, str) else node


def on_dark(fig):
    """The same chart, recoloured for the Formula 1 theme."""
    dark = go.Figure(_swap(fig.to_dict()))
    heatmaps = [trace for trace in fig.data if trace.type == "heatmap"]
    if heatmaps and any(color == NEUTRAL for _, color in heatmaps[0].colorscale):
        dark.update_annotations(font_color=DARK_INK)        # settings grid: dark cells
    elif heatmaps:
        dark.layout.annotations = fig.layout.annotations    # correlations: cells stay light
    return dark
