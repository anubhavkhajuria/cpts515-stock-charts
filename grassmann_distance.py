import numpy as np

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4
PARKINSON_FACTOR = 4.0 * np.log(2.0)


def daily_observables(chart):
    chart = np.asarray(chart, dtype=float)
    open_price, close = chart[:, OPEN], chart[:, CLOSE]
    high = np.maximum(np.maximum(chart[:, HIGH], open_price), close)
    low = np.minimum(np.minimum(chart[:, LOW], open_price), close)
    log_close = np.log(close)
    gap = np.log(open_price[1:]) - log_close[:-1]
    log_range = np.log(high[1:] / low[1:])
    log_return = log_close[1:] - log_close[:-1]
    log_volatility = 0.5 * np.log(gap * gap + log_range * log_range / PARKINSON_FACTOR + 1e-10)
    return np.column_stack([log_return, log_volatility])


def delay_embedding(values, delays):
    count = len(values)
    return np.column_stack([values[delays - 1 - lag:count - lag] for lag in range(delays)])


def grassmann_distance(chart_a, chart_b, delays=2):
    days = min(len(chart_a), len(chart_b))
    embedded_a = delay_embedding(daily_observables(chart_a[-days:]), delays)
    embedded_b = delay_embedding(daily_observables(chart_b[-days:]), delays)
    basis_a, _ = np.linalg.qr(embedded_a - embedded_a.mean(0))
    basis_b, _ = np.linalg.qr(embedded_b - embedded_b.mean(0))
    cosines = np.clip(np.linalg.svd(basis_a.T @ basis_b, compute_uv=False), 0.0, 1.0)
    return float(np.sqrt(np.sum(np.arccos(cosines) ** 2)))
