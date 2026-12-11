"""
events.py: the event overlay. Market and policy shocks marked on the charts.

Owner: Daniel Alvarez (Model Validation Lead)

Each date below is one of the largest moves in our own data (csv/log_returns.csv)
inside the longest evaluation window the app offers. The causes must be checked
against a news source before they are quoted in the report.

Usage in streamlit_app.py:
    import events
    fig = events.add_events(charts.forecasts_vs_actual(actual, mean_fc),
                            actual.index.min(), actual.index.max())
"""

import pandas as pd

from charts import MUTED

EVENTS = {
    "2024-08-05": "Global sell-off",          # yen carry-trade unwind, VIX +15
    "2024-11-06": "US election",              # copper -5.3%
    "2024-12-18": "Hawkish Fed",              # S&P -3.0%, VIX +11.8
    "2025-04-03": "Liberation Day tariffs",   # S&P -5% and -6% on 3-4 Apr
    "2025-04-09": "Tariff pause",             # S&P +10%, ALB +17.5%
    "2025-07-08": "Copper tariff announced",  # copper +12.4%
    "2025-07-31": "Refined copper exempted",  # copper -25.2%
}


def events_in(start, end, events=EVENTS):
    """The events that fall between two dates, as {Timestamp: label}."""
    return {pd.Timestamp(d): label for d, label in events.items()
            if start <= pd.Timestamp(d) <= end}


def add_events(fig, start, end, events=EVENTS):
    """Draw a dotted vertical line and a label for each event between start and end.

    Returns the same figure, so it can wrap any chart with a date x-axis.
    The line and the label are drawn separately because Plotly's built-in
    vline annotation fails on date axes.
    """
    for date, label in events_in(start, end, events).items():
        fig.add_vline(x=date, line=dict(color=MUTED, width=1, dash="dot"))
        fig.add_annotation(x=date, y=1, yref="paper", text=label, showarrow=False,
                           textangle=-90, xanchor="right", yanchor="top",
                           font=dict(size=10, color=MUTED))
    return fig
