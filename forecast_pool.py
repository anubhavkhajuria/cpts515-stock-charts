import math
from collections import deque
import numpy as np
from scipy.stats import t as student_t
from context_model import ContextModelForecaster
from kalman_filter import KalmanVolatilityForecaster
from wavelet_regression import WaveletRegressionForecaster
from delay_regression import DelayRegressionForecaster

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4
TAIL_DEGREES = 5.0
BAND_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)


class HaltedDayGuard:
    def __init__(self, forecaster, volume_fraction=0.01, volume_window=20):
        self.forecaster = forecaster
        self.volume_fraction = volume_fraction
        self.recent_volumes = deque(maxlen=volume_window)
        self.rows_scanned = 0
        self.halted = []
        self.clean_rows = None
        self.clean_count = 0
        self.cached = None

    def is_halted(self, row):
        if not (row[HIGH] > row[LOW]) or not (row[VOLUME] > 0):
            return True
        return len(self.recent_volumes) >= 5 and row[VOLUME] < self.volume_fraction * float(np.median(self.recent_volumes))

    def scan(self, chart):
        for day in range(self.rows_scanned, len(chart)):
            row = chart[day]
            halted = self.is_halted(row)
            self.halted.append(halted)
            if halted:
                if self.clean_rows is None:
                    self.clean_rows = np.empty((len(chart) + 4096, 5))
                    self.clean_rows[:day] = chart[:day]
                    self.clean_count = day
            else:
                self.recent_volumes.append(float(row[VOLUME]))
                if self.clean_rows is not None:
                    if self.clean_count >= len(self.clean_rows):
                        bigger = np.empty((2 * len(self.clean_rows), 5))
                        bigger[:self.clean_count] = self.clean_rows[:self.clean_count]
                        self.clean_rows = bigger
                    self.clean_rows[self.clean_count] = row
                    self.clean_count += 1
        self.rows_scanned = len(chart)

    def predict(self, chart):
        self.scan(chart)
        if self.clean_rows is None:
            return self.forecaster.predict(chart)
        clean = self.clean_rows[:self.clean_count]
        if self.cached is None or self.cached[0] != self.clean_count:
            self.cached = (self.clean_count, self.forecaster.predict(clean))
        forecast = dict(self.cached[1])
        sessions = 1
        for halted in reversed(self.halted):
            if not halted:
                break
            sessions += 1
        clean_close, current_close = float(clean[-1, CLOSE]), float(chart[-1, CLOSE])
        drift = math.log(forecast["close"] / clean_close)
        forecast["close"] = current_close * math.exp(sessions * drift)
        forecast["sigma"] = forecast["sigma"] * math.sqrt(sessions)
        for key in ("high", "low"):
            if key in forecast:
                forecast[key] = current_close * forecast[key] / clean_close
        return forecast


def mixture_quantile(means, scales, level, iterations=50):
    low = (means - 12 * scales).min()
    high = (means + 12 * scales).max()
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if np.mean(student_t.cdf((middle - means) / scales, TAIL_DEGREES)) < level:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def mixture_log_density(log_return, means, sigmas):
    scales = sigmas * math.sqrt((TAIL_DEGREES - 2) / TAIL_DEGREES)
    return float(np.log(np.mean(student_t.pdf((log_return - means) / scales, TAIL_DEGREES) / scales)))


class ForecastPool:
    def __init__(self):
        self.members = [HaltedDayGuard(DelayRegressionForecaster()), HaltedDayGuard(WaveletRegressionForecaster()),
                        HaltedDayGuard(KalmanVolatilityForecaster()), HaltedDayGuard(ContextModelForecaster())]

    def predict(self, chart):
        close = float(chart[-1, CLOSE])
        forecasts = [member.predict(chart) for member in self.members]
        means = np.array([math.log(forecast["close"] / close) for forecast in forecasts])
        sigmas = np.maximum(np.array([float(forecast["sigma"]) for forecast in forecasts]), 1e-6)
        scales = sigmas * math.sqrt((TAIL_DEGREES - 2) / TAIL_DEGREES)
        result = {"means": means, "sigmas": sigmas}
        for level in BAND_LEVELS:
            result[level] = close * math.exp(mixture_quantile(means, scales, level))
        result["close"] = result[0.50]
        result["high"] = forecasts[2]["high"]
        result["low"] = forecasts[2]["low"]
        return result
