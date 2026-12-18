# What a Stock Chart Can Tell

This repository implements the algorithms from the paper *What a Stock Chart Can Tell*. Given the daily price and volume history of a single stock, it provides:

- **Next-day forecasting:** a predictive distribution for the next closing price, from which the point forecast, confidence bands and the next day's high and low are derived.
- **Chart similarity:** distance measures between two stock charts, including charts that cover non-overlapping time periods.

Each model is estimated solely from the chart it is applied to. No external data sources are required.

## How it works

### Forecasting

`ForecastPool` averages the predictive densities of four forecasters, using Student-t components:

| Forecaster | Idea | Cost per day |
|---|---|---|
| Context model | Writes each day as one of 16 symbols and looks up what followed earlier occurrences of the recent pattern, for every pattern length at once, using a suffix automaton | O(longest matching pattern) |
| Kalman filter | Tracks latent volatility from three daily sensors: the high-low range, the overnight gap and volume | O(1) between refits |
| Wavelet regression | Regresses tomorrow's log variance on a causal Haar filter bank of range, gap and volume | O(1) between refits |
| Delay regression | Regresses tomorrow's log variance on averages of a daily variance proxy over 1 to 128 days | O(1) |

A guard treats halted trading days (no range or no volume) as missing, so a single bad day cannot wreck the forecast. One pool forecast takes a few milliseconds.

### Similarity

| Measure | Idea |
|---|---|
| `distribution_distance` | Compares the distributions of daily quantities (range, variance, volume change, overnight share, close location, swing depths) by optimal transport |
| `marginal_distance` | The recommended five-distribution version: each chart becomes a fixed vector of 245 quantiles, and two charts are compared in O(245) whatever their length |
| `hmm_divergence` | Fits a two-speed hidden Markov volatility model to each chart and measures how badly each chart is explained by the other's model |
| `spectral_distance` | Compares cross-spectral matrices of returns, range, volume and gap with a Riemannian distance |
| `grassmann_distance` | For two charts covering the same days, compares their delay-embedded return and volatility subspaces |

All measures are unchanged if prices or volumes are rescaled, and all except the HMM divergence satisfy the triangle inequality.

## Requirements

Python 3.9 or later, NumPy and SciPy.

```bash
pip install numpy scipy
```

## Input

A chart is a NumPy array of shape `(k, 5)` with columns in this order:

```
[open, close, high, low, volume]
```

Rows run from the oldest day to the newest. Use split-adjusted prices.

## Quick start

```python
import numpy as np
import pandas as pd
from forecast_pool import ForecastPool
from distribution_distance import marginal_distance

table = pd.read_csv("AAPL.csv")
chart = table[["open", "close", "high", "low", "volume"]].to_numpy(float)

pool = ForecastPool()
for t in range(2000, len(chart)):
    forecast = pool.predict(chart[:t])

print(forecast["close"], forecast[0.05], forecast[0.95])
print(forecast["high"], forecast["low"])

other = pd.read_csv("MSFT.csv")[["open", "close", "high", "low", "volume"]].to_numpy(float)
print(marginal_distance(chart[:2000], other[2000:]))
```

`pool.predict(chart[:t])` returns a dictionary with:

| Key | Meaning |
|---|---|
| `"close"` | median forecast of the next close |
| `0.05`, `0.25`, `0.50`, `0.75`, `0.95` | quantiles of the next close (`0.05` and `0.95` give a 90% band) |
| `"high"`, `"low"` | forecast of the next day's high and low |
| `"means"`, `"sigmas"` | each forecaster's predicted mean and standard deviation of the next log return |

The forecast for day `t + 1` uses only days `1..t`. Create one `ForecastPool` per chart and call it on growing prefixes of that chart; it updates incrementally instead of refitting from scratch.

Every similarity function takes two charts, which may have different lengths, and returns a non-negative number. Smaller means more similar.

## Files

```
forecast_pool.py           ForecastPool and the halted-day guard
context_model.py           suffix-automaton context model
kalman_filter.py           three-sensor Kalman filter
wavelet_regression.py      Haar filter-bank regression
delay_regression.py        delay (HAR-type) regression
drift_filter.py            shrunk drift estimate shared by two forecasters
distribution_distance.py   distribution distance, linear-time persistence
hmm_divergence.py          hidden Markov model divergence
spectral_distance.py       cross-spectral distance
grassmann_distance.py      same-period subspace distance
```

## Note

On macOS, NumPy's Accelerate backend may print `RuntimeWarning: divide by zero encountered in matmul`. These warnings are spurious and do not affect the results.
