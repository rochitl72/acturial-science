# Lee-Carter mortality forecast

Pension and annuity providers lose money if people live longer than expected. The Lee-Carter model forecasts death rates by separating age from time:

> log m(x, t) = a(x) + b(x) k(t)

`a(x)` is the average pattern by age, `k(t)` is one number a year for the overall level of mortality, and `b(x)` says how strongly each age responds to it.

The data is deaths and population for males in England and Wales, ages 0-100, 1961-2011 (Human Mortality Database, 14.0 million deaths).

## Method

1. Take logs of the death rates and subtract each age's average.
2. Apply **singular value decomposition** (SVD). The first component gives the best single `b(x) k(t)` pattern in the least-squares sense.
3. Adjust each `k(t)` so that modelled deaths equal recorded deaths in that year.
4. Forecast `k(t)` as a **random walk with drift**: a steady trend plus random yearly shocks.
5. **Backtest.** Fit on 1961-2001 only, forecast 2002-2011, and compare with what happened. The benchmark assumes that 2001 rates never change.

## Results

The first component explains **90.6%** of the variation in 1961-2001. The second explains 2.4%.

| Forecast of 2002-2011 | Lee-Carter | No improvement |
|---|---|---|
| Error in log death rates (RMSE) | 0.149 | 0.193 |
| Average error in death rates | 11.0% | 16.8% |
| Life expectancy at birth in 2011, forecast minus actual | -1.4 years | -3.1 years |
| Life expectancy at 65 in 2011, forecast minus actual | -1.4 years | -2.4 years |

Lee-Carter beat the benchmark from all 17 starting points tested (last training year 1985 to 2001). It also underestimated life expectancy at birth every time, by 1.2 years on average.

![Forecast and residuals](results/lee_carter.png)

## Limits

- **The intervals are too narrow.** The 95% intervals held 58% of the outcomes for 2002-2011, and 72% on average across the 17 tests. They allow for uncertainty in `k(t)` only, not for a change of trend or for `b(x)` being wrong.
- **Mortality fell faster than the past trend.** The model extends the average pace since 1961, but improvement sped up. For a pension provider this error is in the expensive direction.
- **Generations differ.** Men born from about 1930 to 1950 had lower mortality than the model fits. Lee-Carter has no term for year of birth. The sharp spikes around 1919-20 and 1946 are probably data effects: births were very uneven in those years, which distorts the population estimates.
- The data ends in 2011, so the later slowdown in improvement and COVID-19 are not covered. Newer figures need a free account at [mortality.org](https://www.mortality.org).

## Questions to be ready for

- **Why does the model need constraints?** Doubling `b` and halving `k` gives the same rates, and a constant can be moved from `k` into `a`. Requiring `b` to sum to 1 and `k` to sum to 0 leaves one solution.
- **What does the SVD do?** It writes the matrix as a sum of simple patterns, each an age vector times a year vector, ordered by how much variation they explain.
- **Why adjust k(t) afterwards?** SVD treats all log rates equally, including ages with very few deaths. The adjustment makes total deaths correct.
- **Why not judge the model by the 90.6%?** That measures fit to the past. Only the backtest measures forecasting.
