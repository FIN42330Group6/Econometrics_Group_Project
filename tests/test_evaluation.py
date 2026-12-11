"""
Checks for Dashboard/evaluation.py, built from tiny examples you can verify by hand.

Run from the repo root:    python tests/test_evaluation.py
(or with pytest:           pytest tests/test_evaluation.py)

Each check prints a tick when your function is right, or what went wrong.
Functions you have not written yet show "not written yet".
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Dashboard"))
import evaluation as ev  # noqa: E402

ACTUAL = [1.0, -1.0, 2.0, 0.0]
ZERO = [0.0, 0.0, 0.0, 0.0]


def close(a, b, tol=1e-4):
    return abs(a - b) < tol


def cell(board, row, col):
    """Read one number from a scoreboard as a plain float (keeps Pylance happy)."""
    values = board.to_numpy(dtype=float)
    return float(values[list(board.index).index(row), list(board.columns).index(col)])


# ---- 1. naive benchmarks --------------------------------------------------
def test_naive_zero():
    f = ev.naive_mean_forecast(pd.Series(ACTUAL), kind="zero")
    assert list(f) == ZERO, f"expected all zeros, got {list(f)}"


def test_naive_mean_no_lookahead():
    f = ev.naive_mean_forecast(pd.Series([1.0, 2.0, 3.0, 4.0]), kind="mean")
    assert np.isnan(f.iloc[0]), "day 1 has no past data, so its forecast must be NaN"
    assert np.allclose(f.iloc[1:], [1.0, 1.5, 2.0]), (
        f"expected [nan, 1, 1.5, 2], got {list(f)}. "
        "If you got [1, 1.5, 2, 2.5] you used today's return: forgot .shift(1)?")


def test_naive_variance_no_lookahead():
    f = ev.naive_variance_forecast(pd.Series(ACTUAL), window=2)
    assert f.iloc[:2].isna().all(), "the first `window` forecasts must be NaN"
    assert np.allclose(f.iloc[2:], [1.0, 2.5]), f"expected [nan, nan, 1, 2.5], got {list(f)}"

def test_naive_mean_horizon():
    # h = 2: the forecast for day t only knows returns up to day t-2
    f = ev.naive_mean_forecast(pd.Series([1.0, 2.0, 3.0, 4.0]), kind="mean", h=2)
    assert f.iloc[:2].isna().all(), "the first h forecasts must be NaN"
    assert np.allclose(f.iloc[2:], [1.0, 1.5]), f"expected [nan, nan, 1, 1.5], got {list(f)}"


def test_naive_variance_horizon():
    # window = 2, h = 2: squared [1, 1, 4, 0] -> rolling [nan, 1, 2.5, 2] -> shift(2)
    f = ev.naive_variance_forecast(pd.Series(ACTUAL), window=2, h=2)
    assert f.iloc[:3].isna().all(), "the first window + h - 1 forecasts must be NaN"
    assert np.isclose(f.iloc[3], 1.0), f"expected [nan, nan, nan, 1], got {list(f)}"


# ---- 2. losses --------------------------------------------------------------
def test_squared_errors():
    assert np.allclose(ev.squared_errors(ACTUAL, ZERO), [1, 1, 4, 0])


def test_rmse():
    # sqrt((1 + 1 + 4 + 0) / 4) = sqrt(1.5)
    assert close(ev.rmse(ACTUAL, ZERO), 1.224745)


def test_mae():
    # (1 + 1 + 2 + 0) / 4
    assert close(ev.mae(ACTUAL, ZERO), 1.0)


def test_qlike():
    # day 1: ln(1) + 1/1 = 1 ;  day 2: ln(2) + 4/2 = 2.693147  ->  mean 1.846574
    assert np.allclose(ev.qlike_series([1.0, 4.0], [1.0, 2.0]), [1.0, 2.693147])
    assert close(ev.qlike([1.0, 4.0], [1.0, 2.0]), 1.846574)


def test_qlike_zero_return_ok():
    # a day with zero return (sigma2 = 0) must not crash: ln(2) + 0/2
    assert close(ev.qlike([0.0], [2.0]), 0.693147)


def test_qlike_rejects_nonpositive_forecast():
    try:
        ev.qlike([1.0], [0.0])
    except ValueError:
        return
    raise AssertionError("a forecast variance of 0 should raise ValueError")


def test_loss_ratio():
    assert close(ev.loss_ratio(0.9, 1.0), 0.9)


def test_unequal_lengths_rejected():
    try:
        ev.rmse([1.0, 2.0], [1.0])
    except ValueError:
        return
    raise AssertionError("inputs of different length should raise ValueError (use _as_arrays)")


# ---- 3. Diebold-Mariano ----------------------------------------------------
# Hand example: d = loss_model - loss_bench = [1, 2, 3, 4, 5]
# d_bar = 3, gamma_0 = (4 + 1 + 0 + 1 + 4) / 5 = 2
LOSS_MODEL = [2.0, 3.0, 4.0, 5.0, 6.0]
LOSS_BENCH = [1.0, 1.0, 1.0, 1.0, 1.0]


def test_dm_h1():
    # h = 1: no lags, LRV = 2, DM = 3 / sqrt(2/5) = 4.743416
    dm, p = ev.diebold_mariano(LOSS_MODEL, LOSS_BENCH, h=1)
    assert close(dm, 4.743416), f"expected DM = 4.7434, got {dm}"
    assert close(p, 2.1e-06, tol=1e-6), f"expected p close to 0.0000021, got {p}"


def test_dm_h2():
    # h = 2: one lag. gamma_1 = ((-1)(-2) + 0 + 0 + (2)(1)) / 5 = 0.8
    # LRV = 2 + 2 * (1 - 1/2) * 0.8 = 2.8 ; DM = 3 / sqrt(2.8/5) = 4.008919
    dm, _ = ev.diebold_mariano(LOSS_MODEL, LOSS_BENCH, h=2)
    assert close(dm, 4.008919), f"expected DM = 4.0089, got {dm}"


def test_dm_sign():
    # swapping the two forecasts flips the sign: negative = model is better
    dm, _ = ev.diebold_mariano(LOSS_BENCH, LOSS_MODEL, h=1)
    assert dm < 0


def test_dm_identical_forecasts_do_not_crash():
    dm, p = ev.diebold_mariano([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert np.isnan(dm) and np.isnan(p), "identical losses: LRV = 0, return (nan, nan)"


# ---- 4. dashboard outputs --------------------------------------------------
def test_cumulative_loss_differential():
    # L_bench - L_model = [-1, -2, -3, -4, -5] -> running total
    out = ev.cumulative_loss_differential(LOSS_MODEL, LOSS_BENCH)
    assert np.allclose(out, [-1, -3, -6, -10, -15])


def test_mean_scoreboard():
    actual = pd.Series(ACTUAL)
    good = pd.Series([0.9, -0.8, 1.7, 0.2])
    board = ev.mean_scoreboard(actual, {"naive": pd.Series(ZERO), "model": good}, benchmark="naive")
    for col in ["RMSE", "MAE", "RMSE ratio", "MAE ratio", "DM stat", "DM p-value"]:
        assert col in board.columns, f"missing column {col}"
    assert close(cell(board, "naive", "RMSE ratio"), 1.0)
    assert np.isnan(cell(board, "naive", "DM stat"))
    assert cell(board, "model", "RMSE ratio") < 1, "the better model should have a ratio below 1"


def test_nan_rejected():
    try:
        ev.rmse([1.0, np.nan], [0.0, 0.0])
    except ValueError:
        return
    raise AssertionError("a NaN in the inputs should raise ValueError, not give a NaN score")


def test_loss_ratio_zero_benchmark():
    assert np.isnan(ev.loss_ratio(1.0, 0.0)), "a zero benchmark loss should give NaN, not crash"


def test_volatility_scoreboard():
    realised = pd.Series([1.0, 4.0, 0.25, 2.25])          # squared returns
    naive = pd.Series([2.0, 2.0, 2.0, 2.0])
    better = pd.Series([1.2, 3.5, 0.4, 2.0])
    board = ev.volatility_scoreboard(realised, {"naive": naive, "model": better}, benchmark="naive")
    for col in ["RMSE", "QLIKE", "RMSE ratio", "QLIKE ratio", "DM stat", "DM p-value"]:
        assert col in board.columns, f"missing column {col}"
    assert close(cell(board, "naive", "QLIKE ratio"), 1.0)
    assert np.isnan(cell(board, "naive", "DM stat"))
    # naive QLIKE = ln(2) + mean(realised)/2 = 0.693147 + 0.9375
    assert close(cell(board, "naive", "QLIKE"), 1.630647)
    assert cell(board, "model", "QLIKE") < cell(board, "naive", "QLIKE")


# ---- runner -------------------------------------------------------------------
if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✅ {name}")
            passed += 1
        except NotImplementedError:
            print(f"  ⬜ {name}: not written yet")
        except Exception as e:  # show the real problem, never hide it
            print(f"  ❌ {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passing")
