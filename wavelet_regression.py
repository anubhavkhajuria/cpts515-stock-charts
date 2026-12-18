import math
import numpy as np
from drift_filter import DriftFilter

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4


class HaarFilterBank:
    def __init__(self, levels):
        self.levels = levels
        self.window = 2 ** levels
        self.buffer = np.zeros(self.window)
        self.count = 0
        self.window_sums = np.zeros(levels + 1)

    def push(self, value):
        for level in range(self.levels + 1):
            width = 2 ** level
            oldest = self.buffer[(self.count - width) % self.window] if self.count >= width else 0.0
            self.window_sums[level] += value - oldest
        self.buffer[self.count % self.window] = value
        self.count += 1

    def coefficients(self):
        counts = np.minimum(2 ** np.arange(self.levels + 1), max(self.count, 1))
        smooths = self.window_sums / counts
        return np.r_[smooths[:-1] - smooths[1:], smooths[-1]]


def haar_history(values, levels):
    values = np.asarray(values, float)
    length = len(values)
    cumulative = np.r_[0.0, np.cumsum(values)]
    ends = np.arange(1, length + 1)
    smooths = np.empty((length, levels + 1))
    for level in range(levels + 1):
        starts = np.maximum(ends - 2 ** level, 0)
        smooths[:, level] = (cumulative[ends] - cumulative[starts]) / (ends - starts)
    return np.column_stack([smooths[:, :-1] - smooths[:, 1:], smooths[:, -1]])


def fit_log_variance(squared_returns, features, penalty, start, iterations=100, tolerance=1e-9):
    feature_count = features.shape[1]
    penalty_weights = np.full(feature_count, 2 * penalty)
    penalty_weights[0] = 0.0
    if start is None:
        coefficients = np.zeros(feature_count)
        coefficients[0] = math.log(max(float(np.sum(squared_returns)) / len(squared_returns), 1e-300))
    else:
        coefficients = np.array(start, float)

    def objective(candidate):
        linear = features @ candidate
        return float(np.sum(linear + squared_returns * np.exp(-linear)) + penalty * np.sum(candidate[1:] ** 2))

    value = objective(coefficients)
    for _ in range(iterations):
        linear = features @ coefficients
        weights = squared_returns * np.exp(-linear)
        gradient = features.T @ (1 - weights) + penalty_weights * coefficients
        hessian = (features * weights[:, None]).T @ features + np.diag(penalty_weights) + 1e-10 * np.eye(feature_count)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        step_size = 1.0
        while step_size > 1e-8:
            candidate = coefficients - step_size * step
            candidate_value = objective(candidate)
            if np.isfinite(candidate_value) and candidate_value <= value:
                break
            step_size *= 0.5
        if step_size <= 1e-8:
            break
        coefficients, value = candidate, candidate_value
        if np.max(np.abs(step_size * step)) < tolerance:
            break
    return coefficients


class WaveletRegressionForecaster:
    def __init__(self, levels=4, refit_every=20, penalty=1.0):
        self.levels = levels
        self.refit_every = refit_every
        self.penalty = penalty
        self.coefficients = None
        self.last_fit_day = -10 ** 9
        self.days_seen = 0

    def feature_row(self, last_return):
        range_bank = self.range_bank.coefficients()
        gap_bank = self.gap_bank.coefficients()
        scaled_return = last_return / math.exp(range_bank[-1])
        return np.concatenate([[1.0], range_bank, gap_bank, self.volume_bank.coefficients()[:self.levels],
                               [scaled_return, min(scaled_return, 0.0)]])

    def refit(self, chart):
        days = len(chart)
        log_open, log_close, log_high, log_low = (np.log(chart[:, column]) for column in (OPEN, CLOSE, HIGH, LOW))
        log_range = np.log(np.maximum(log_high - log_low, 1e-6))
        gaps = np.full(days, np.nan)
        gaps[1:] = log_open[1:] - log_close[:-1]
        absolute_gaps = np.abs(gaps)
        absolute_gaps[0] = np.nanmedian(absolute_gaps[1:]) if days > 1 else 0.01
        self.gap_offset = 0.1 * float(np.median(absolute_gaps))
        log_gap = np.log(absolute_gaps + self.gap_offset)
        log_volume = np.log(chart[:, VOLUME])
        returns = np.zeros(days)
        returns[1:] = log_close[1:] - log_close[:-1]
        range_history = haar_history(log_range, self.levels)
        scaled_returns = returns / np.exp(range_history[:, -1])
        features = np.column_stack([np.ones(days), range_history, haar_history(log_gap, self.levels),
                                    haar_history(log_volume, self.levels)[:, :self.levels],
                                    scaled_returns, np.minimum(scaled_returns, 0)])
        first = min(2 ** self.levels, max(days // 4, 30))
        self.coefficients = fit_log_variance(returns[first + 1:days] ** 2, features[first:days - 1], self.penalty, self.coefficients)
        self.range_bank = HaarFilterBank(self.levels)
        self.gap_bank = HaarFilterBank(self.levels)
        self.volume_bank = HaarFilterBank(self.levels)
        for day in range(max(0, days - 2 ** self.levels), days):
            self.range_bank.push(log_range[day])
            self.gap_bank.push(log_gap[day])
            self.volume_bank.push(log_volume[day])
        self.last_features = features[days - 1].copy()
        variances = np.exp(features[first:days - 1] @ self.coefficients)
        self.drift = DriftFilter()
        for day in range(len(variances)):
            self.drift.update(returns[first + 1 + day], variances[day])
        self.last_fit_day = days
        self.days_seen = days

    def read_day(self, chart, day):
        row, previous = chart[day], chart[day - 1]
        self.drift.update(math.log(row[CLOSE] / previous[CLOSE]), math.exp(float(self.last_features @ self.coefficients)))
        log_return = math.log(row[CLOSE] / previous[CLOSE])
        self.range_bank.push(math.log(max(math.log(row[HIGH] / row[LOW]), 1e-6)))
        self.gap_bank.push(math.log(abs(math.log(row[OPEN] / previous[CLOSE])) + self.gap_offset))
        self.volume_bank.push(math.log(row[VOLUME]))
        self.last_features = self.feature_row(log_return)

    def predict(self, chart):
        days = len(chart)
        if self.coefficients is None or days - self.last_fit_day >= self.refit_every or days < self.days_seen:
            self.refit(chart)
        else:
            for day in range(self.days_seen, days):
                self.read_day(chart, day)
            self.days_seen = days
        sigma = math.exp(0.5 * float(self.last_features @ self.coefficients))
        return {"close": float(chart[-1, CLOSE]) * math.exp(self.drift.mean()), "sigma": sigma}
