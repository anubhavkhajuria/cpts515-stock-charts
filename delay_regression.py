import numpy as np

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4
PARKINSON_FACTOR = 4.0 * np.log(2.0)
PROXY_WINDOWS = (1, 2, 4, 8, 16, 32, 64, 128)
VOLUME_WINDOWS = (1, 2, 4, 8, 16)
VOLUME_BASELINE_WINDOW = 128
RETURN_SCALE_WINDOW = 22


def daily_observations(chart, first, last):
    open_price = chart[first:last, OPEN]
    close = chart[first:last, CLOSE]
    high = np.maximum(np.maximum(chart[first:last, HIGH], open_price), close)
    low = np.minimum(np.minimum(chart[first:last, LOW], open_price), close)
    if first > 0:
        previous_close = chart[first - 1:last - 1, CLOSE]
    else:
        previous_close = np.r_[open_price[0], chart[first:last - 1, CLOSE]]
    log_return = np.log(close / previous_close)
    gap = np.log(open_price / previous_close)
    log_range = np.log(high / low)
    log_proxy = np.log(gap * gap + log_range * log_range / PARKINSON_FACTOR + 1e-10)
    log_volume = np.log(np.maximum(chart[first:last, VOLUME], 1.0))
    return log_proxy, log_volume, log_return, np.exp(log_proxy)


def window_mean(cumulative, day, width):
    start = max(0, day + 1 - width)
    return (cumulative[day + 1] - cumulative[start]) / (day + 1 - start)


class DelayRegressionForecaster:
    def __init__(self, half_life=750.0, calibration_half_life=500.0, ridge=1e-6, first_day=130):
        self.decay = 0.5 ** (1.0 / half_life)
        self.calibration_rate = 1.0 - 0.5 ** (1.0 / calibration_half_life)
        self.ridge = ridge
        self.first_day = first_day
        self.feature_count = 1 + len(PROXY_WINDOWS) + len(VOLUME_WINDOWS) + 2
        self.days = None

    def features(self, day):
        row = np.empty(self.feature_count)
        row[0] = 1.0
        position = 1
        for width in PROXY_WINDOWS:
            row[position] = window_mean(self.proxy_sums, day, width)
            position += 1
        volume_baseline = window_mean(self.volume_sums, day, VOLUME_BASELINE_WINDOW)
        for width in VOLUME_WINDOWS:
            row[position] = window_mean(self.volume_sums, day, width) - volume_baseline
            position += 1
        scale = np.sqrt(window_mean(self.variance_sums, day, RETURN_SCALE_WINDOW))
        scaled_return = self.returns[day] / scale
        row[position] = min(scaled_return, 0.0)
        row[position + 1] = scaled_return
        return row

    def solve(self):
        regularized = self.gram + self.ridge * np.trace(self.gram) / self.feature_count * np.eye(self.feature_count)
        lower = np.linalg.cholesky(regularized)
        return np.linalg.solve(lower.T, np.linalg.solve(lower, self.moments))

    def rebuild(self, chart):
        days = len(chart)
        log_proxy, log_volume, log_return, proxy = daily_observations(chart, 0, days)
        log_return[0] = 0.0
        self.log_proxy = list(log_proxy)
        self.returns = list(log_return)
        self.proxy_sums = np.r_[0.0, np.cumsum(log_proxy)].tolist()
        self.volume_sums = np.r_[0.0, np.cumsum(log_volume)].tolist()
        self.variance_sums = np.r_[0.0, np.cumsum(proxy)].tolist()
        history = np.array([self.features(day) for day in range(days)])
        self.last_features = history[days - 1]
        training_days = np.arange(self.first_day, days - 1)
        weights = self.decay ** (days - 2 - training_days)
        design = history[training_days]
        targets = np.array(self.log_proxy)[training_days + 1]
        self.gram = (design * weights[:, None]).T @ design
        self.moments = (design * weights[:, None]).T @ targets
        self.coefficients = self.solve()
        ratios = np.array(self.returns)[training_days + 1] ** 2 / np.exp(design @ self.coefficients)
        calibration_weights = (1 - self.calibration_rate) ** (days - 2 - training_days)
        self.calibration = float((calibration_weights * ratios).sum() / calibration_weights.sum())
        self.days = days
        self.last_row = chart[days - 1].copy()

    def append(self, chart):
        day = self.days
        log_proxy, log_volume, log_return, proxy = (values[0] for values in daily_observations(chart, day, day + 1))
        self.log_proxy.append(log_proxy)
        self.returns.append(log_return)
        self.proxy_sums.append(self.proxy_sums[day] + log_proxy)
        self.volume_sums.append(self.volume_sums[day] + log_volume)
        self.variance_sums.append(self.variance_sums[day] + proxy)
        previous_forecast = float(self.coefficients @ self.last_features)
        ratio = log_return ** 2 / np.exp(previous_forecast)
        self.calibration = (1 - self.calibration_rate) * self.calibration + self.calibration_rate * ratio
        self.gram = self.decay * self.gram + np.outer(self.last_features, self.last_features)
        self.moments = self.decay * self.moments + self.last_features * log_proxy
        self.coefficients = self.solve()
        self.last_features = self.features(day)
        self.days = day + 1
        self.last_row = chart[day].copy()

    def predict(self, chart):
        days = len(chart)
        if self.days is None or days != self.days + 1 or not np.array_equal(chart[days - 2], self.last_row):
            self.rebuild(chart)
        else:
            self.append(chart)
        forecast = float(self.coefficients @ self.last_features)
        sigma = float(np.sqrt(self.calibration * np.exp(forecast)))
        return {"close": float(chart[-1, CLOSE]), "sigma": sigma}
