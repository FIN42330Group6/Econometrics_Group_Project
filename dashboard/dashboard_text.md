<!--
dashboard_text.md: the text panels of the app. Edit freely, save, and refresh the page.
Each panel starts at its "panel:" marker and runs to the next one. Keep the markers as
they are: the app finds each panel by its name.

Type prices as normal ($47): the app makes sure a $ is never read as a formula.

Numbers in {braces} are filled in by the app (learned_numbers in streamlit_app.py), so
they stay right when the data or the saved runs change. Move them around freely. A
misspelt one shows on the page as it is, braces and all.

"Settings" below means every saved run the sidebar can show: both horizons, both
estimation windows and every evaluation window length on the slider. The return race is
scored against a zero forecast, and the volatility race against the {naive_days}-day average.

  {runs}              number of settings scored
  {return_tests}      model-by-setting comparisons in the return race
  {return_wins}       ...of which a model is significantly better than naive
  {return_best_lead}  largest lead over naive in any setting (RMSE, %)
  {return_losses}     comparisons in which a model is significantly worse than naive
  {loss_models}       those models, e.g. "ARIMA and GARCH mean"
  {loss_days}         their evaluation windows, e.g. "800 to 1,000" (days)
  {loss_windows}      their estimation windows (rolling, expanding)
  {ols_r2}            OLS R-squared            } on the first estimation window,
  {ols_arch_p}        ARCH test on the OLS,    } for the sidebar's horizon and
  {arima_arch_p}      ARIMA and                } evaluation window (as on the
  {garch_arch_p}      GARCH errors, as "p = …" } Models tab)
  {sp_same_day}       Albemarle's correlation with the S&P 500 on the same day   } also on the
  {sp_lagged}         ...and with the S&P 500's move {lag_when}                  } first
  {lag_when}          "the day before", or "5 days earlier" for that horizon     } window
  {naive_days}        days in the naive volatility average
  {garch_ahead}       settings in which GARCH beats it on QLIKE
  {garch_lead_min}    GARCH's smallest and largest lead (QLIKE, %)
  {garch_lead_max}
  {base_days}         the default evaluation window (days)
  {base_runs}         settings with that window
  {base_sig}          ...in which GARCH's lead is significant
  {base_p_min}        ...and the range of its p-values
  {base_p_max}
  {split_days}        where "short" windows end and "long" ones begin (SPLIT_DAYS)
  {short_runs}        settings with a window shorter than that
  {short_sig}         ...in which GARCH's lead is significant
  {long_runs}         settings with a window of {split_days} days or more
  {long_sig}          ...in which GARCH's lead is significant
  {long_p_min}        ...and the range of its p-values
  {long_p_max}
  {long_misses}       where it is not, e.g. "all 4 settings at 850 days", or "none"
-->

<!-- panel: ols_expected -->
<!--
What we expected each OLS regressor to do: the Models tab sets this beside the estimate.
Keep the names in the first column exactly as they are (they match the data). Start an
expected effect with + or − and the app checks the estimate's sign against it.
-->
| Regressor      | Expected effect                                 |
|----------------|-------------------------------------------------|
| S&P 500        | + (market moves carry over to Albemarle)        |
| Copper Futures | + (electrification demand that also drives lithium) |
| VIX            | − (when fear rises, investors sell risky shares first) |

<!-- panel: why_albemarle -->
### Why Albemarle?

Most forecasting examples use the S&P 500. We chose **Albemarle**, one of the world's largest
lithium producers, because its share price rides the lithium cycle, one of the sharpest
commodity booms and busts of recent years.

- **The boom (2020–22).** Electric vehicle sales roughly tripled between 2020 and 2022, and
  lithium is the key metal in their batteries. The lithium price rose about tenfold, and
  Albemarle went from $47 in March 2020 to a peak of $308 on 11 November 2022.
- **The crash (2023–24).** New mines in Australia, Africa and China came online just as EV
  sales growth slowed. The lithium price fell by more than 80%, and Albemarle fell with it,
  ending 2024 at $84.
- **Since then.** The tariff turmoil of April 2025 took Albemarle to $50 on 8 April, 84% below
  its peak. It jumped 19% the next day, when the tariffs were paused. Vertical lines mark these
  and the other big shocks of 2024–25 on the "Forecasts against what happened" charts in the
  race tabs.¹

**Why it is a good test.** Albemarle's daily changes have an annualised volatility of 48%,
nearly three times the S&P 500's 18%, and calm spells alternate with violent ones. That gives
the volatility models something real to find, and makes the return a hard target for any
model.

**Why these predictors?** The OLS model forecasts Albemarle's return from earlier moves in
three series, each chosen for a different job:

- **S&P 500: a macroeconomic predictor.** It tracks the US stock market as a whole, so it
  carries news about the wider economy.
- **VIX: a volatility tracker.** It measures how much volatility investors expect in the
  stock market over the next month.
- **Copper futures: an alternative metals index.** There is no lithium tracker we could use,
  so copper, another metal driven by electrification demand, stands in for it.

Prices are adjusted for dividends, so they differ slightly from the quoted share price.

:small[¹ The lines are only visible when the evaluation window is 350 days or more. The default window of 250 days starts in November 2025, after all of these shocks.]

<!-- panel: what_we_learned -->
### What we learned

**1. Explaining is not forecasting.** Albemarle moves with the market: its correlation with
the S&P 500 on the same day is {sp_same_day}. But a forecast can only use what is already
known, and the correlation with the S&P 500's move {lag_when} is just {sp_lagged}. Together,
the lagged S&P 500, copper and VIX explain {ols_r2} of the variation in Albemarle's returns.

**2. Returns are close to unpredictable.** We scored the return race in {runs} settings:
both horizons, both estimation windows and every evaluation window length on the slider. A model beat the naive
forecast by a significant margin in {return_wins} of the {return_tests} comparisons, and the
largest lead in any of them is {return_best_lead} of RMSE. ARIMA finds no pattern in
Albemarle's own past worth using either. This is consistent with weak-form market efficiency:
if past prices showed where the next one was going, traders would already have acted on it.
It does not prove the market is efficient. A pattern our models don't look for could still
exist, and a test on a few hundred days can miss a small one.

**3. Estimating the average return can make things worse.** {return_losses} of the
{return_tests} comparisons are significant *losses*: {loss_models}, which forecast the average
past return, do worse than simply forecasting zero. All of them come from the longest
evaluation windows ({loss_days} days) with the {loss_windows} estimation window. The average
return over the estimation window did not carry over into the evaluation window, so the
estimate added error instead of removing it.

**4. Volatility is predictable, and GARCH captures it.** Big moves cluster together. OLS and
ARIMA leave this clustering in their errors (ARCH test {ols_arch_p} and {arima_arch_p}), while
GARCH removes it ({garch_arch_p}). In the volatility race, GARCH beats the {naive_days}-day
average on QLIKE in {garch_ahead} of the {runs} settings, by {garch_lead_min} to
{garch_lead_max}.
This does not contradict market efficiency. Knowing that tomorrow is likely to be a big day
doesn't tell you whether it will be up or down, so there is no easy profit to trade away.

**5. The number of days scored matters more than the horizon or the window.** At the default
{base_days} days, GARCH's lead is significant in {base_sig} of {base_runs} settings (p between
{base_p_min} and {base_p_max}). Between {base_days} and {split_days} days, it is significant in
{short_sig} of {short_runs} settings, and with {split_days} days or more, it is significant in {long_sig} of
{long_runs} (p between {long_p_min} and {long_p_max}). A small gap needs a long evaluation
window before a test can tell it apart from luck, but even a long one is no guarantee: GARCH's
lead is still not significant in {long_misses}. So read any one window length alongside its
neighbours, not on its own.

**6. What we would do next.**
- Squared daily returns are a very noisy measure of true volatility. Realised volatility from
  intraday prices would make the volatility race fairer and easier to call.
- Try an asymmetric GARCH (GJR-GARCH), in which a fall raises volatility more than a rise of
  the same size.
- Repeat the races for other lithium producers, to see whether the results hold beyond one
  stock.
