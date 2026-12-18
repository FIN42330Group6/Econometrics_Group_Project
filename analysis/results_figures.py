"""
results_figures.py: the four figures in the Results section of the report.

It fits no model and adds no econometrics. The forecasts are the app's saved runs
(csv/Forecasts_h1.csv) and every score comes from analysis/evaluation.py, through
dashboard/components/race.py, so the figures show the same numbers as the app.

Settings: 250 evaluation days, 1 day ahead, rolling window, zero-return and
20-day benchmarks (the app's defaults).

Run from the project folder:  python analysis/results_figures.py
The figures are saved to the charts/ folder.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # analysis/
REPO = HERE.parent                              # the project folder
CHARTS = REPO / "charts"
CHARTS.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO / "Dashboard" / "components"))

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import race  # noqa: E402  (also puts analysis/ on the path)
import evaluation as ev  # noqa: E402
from charts import AXIS, GRID, INK, MODEL_COLORS, MUTED, REALISED  # noqa: E402

HORIZON, DAYS, WINDOW = 1, 250, "rolling"
WIDTH = 6.3                     # inches: the text width of an A4 page

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.7,
    "xtick.color": MUTED, "ytick.color": MUTED, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9, "axes.unicode_minus": True,
})


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def end_labels(ax, ends, gap):
    """Name each line beside its last point, moving labels apart when they would touch."""
    x, previous = ends[0][1], None
    for name, _, y in sorted(ends, key=lambda e: -e[2]):
        place = y if previous is None else min(y, previous - gap)
        previous = place
        ax.annotate(name, (x, place), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK, annotation_clip=False)


def save(fig, name):
    fig.savefig(CHARTS / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", name)


def lead_figure(curves, ylabel, gap, name):
    """Cumulative loss of the naive forecast minus the model's: above 0 = ahead."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    last = next(iter(curves.values())).index[-1]
    ax.axhline(0, color=MODEL_COLORS["Naive"], lw=1.5)
    ends = [("Naive", last, 0.0)]
    for model, curve in curves.items():
        ax.plot(curve.index, curve, color=MODEL_COLORS[model], lw=1.6)
        ends.append((model, last, curve.iloc[-1]))
    end_labels(ax, ends, gap)
    for text, y, va in (("ahead of naive ↑", 0.98, "top"), ("behind naive ↓", 0.03, "bottom")):
        ax.text(0.01, y, text, transform=ax.transAxes, va=va, fontsize=8.5, color=MUTED,
                fontfamily="DejaVu Sans",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_ylabel(ylabel)
    ax.margins(x=0.01, y=0.12)
    date_axis(ax)
    save(fig, name)


if __name__ == "__main__":
    frame = race.load_saved(HORIZON, DAYS, WINDOW)
    actual, returns_fc, mean_board = race.mean_race(frame, HORIZON, "zero")
    realised, vol_fc, vol_board = race.volatility_race(frame, HORIZON, 20)
    models = [m for m in returns_fc if m != "Naive"]

    # Stop if the scores don't match the scoreboard file that reproduce.py prints
    saved = pd.read_csv(REPO / "csv" / "Race_Scoreboards.csv")
    saved = saved[(saved["Horizon"] == HORIZON) & (saved["Window_Type"] == WINDOW)]
    for board, label, column in ((mean_board, "Mean", "RMSE ratio"), (vol_board, "Volatility", "QLIKE ratio")):
        rows = saved[saved["Race"] == label].set_index("Model")
        for model in board.index.drop("Naive"):
            assert np.isclose(board.loc[model, column], rows.loc[model, column], atol=1e-6), model
    print("scores match csv/Race_Scoreboards.csv")

    naive_loss = ev.squared_errors(actual, returns_fc["Naive"])
    lead_figure({m: pd.Series(ev.cumulative_loss_differential(
                     ev.squared_errors(actual, returns_fc[m]), naive_loss), index=actual.index)
                 for m in models},
                "Cumulative squared-error lead", 1.9, "Results Figure 1 - Return race lead")

    # Figure 2: the same forecasts on two scales
    fig, (top, low) = plt.subplots(2, 1, figsize=(WIDTH, 4.2), sharex=True,
                                   gridspec_kw={"hspace": 0.28})
    top.bar(actual.index, actual, width=1.0, color=REALISED, label="Actual return")
    for model, series in returns_fc.items():
        for ax in (top, low):
            ax.plot(series.index, series, color=MODEL_COLORS[model], lw=1.3,
                    label=model if ax is top else None)
    for ax, title in ((top, "On the scale of actual returns"), (low, "Forecasts only, zoomed in")):
        ax.set_title(title, loc="left", fontsize=9, color=MUTED, pad=4)
        ax.set_ylabel("% per day")
        ax.margins(x=0.01)
    date_axis(low)
    fig.legend(*top.get_legend_handles_labels(), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 0.99), columnspacing=1.4, handlelength=1.4)
    save(fig, "Results Figure 2 - Return forecasts vs actual")

    lead_figure({"GARCH": pd.Series(ev.cumulative_loss_differential(
                     ev.qlike_series(realised, vol_fc["GARCH"]),
                     ev.qlike_series(realised, vol_fc["Naive"])), index=realised.index)},
                "Cumulative QLIKE lead", 1.2, "Results Figure 3 - Volatility race lead")

    # Figure 4: variances shown as volatility (square root), as in the app
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.bar(realised.index, np.sqrt(realised), width=1.0, color=REALISED, label="Size of actual move")
    for model, series in vol_fc.items():
        ax.plot(series.index, np.sqrt(series), color=MODEL_COLORS[model], lw=1.6, label=model)
    ax.set_ylabel("% per day")
    ax.margins(x=0.01)
    date_axis(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.4)
    save(fig, "Results Figure 4 - Volatility forecasts vs actual")
