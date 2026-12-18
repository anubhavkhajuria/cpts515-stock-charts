import math
import numpy as np
import scipy.linalg
from scipy import optimize, signal
from drift_filter import DriftFilter

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4


class SteadyStateKalmanFilter:
    def __init__(self, transition, state_noise, loadings, sensor_noise, sensor_means):
        self.transition = np.atleast_2d(transition)
        self.state_noise = np.atleast_2d(state_noise)
        self.loadings = np.atleast_2d(loadings)
        self.sensor_noise = np.atleast_2d(sensor_noise)
        self.sensor_means = np.atleast_1d(sensor_means).astype(float)
        self.covariance = scipy.linalg.solve_discrete_are(self.transition.T, self.loadings.T, self.state_noise, self.sensor_noise)
        self.innovation_covariance = self.loadings @ self.covariance @ self.loadings.T + self.sensor_noise
        self.innovation_precision = np.linalg.inv(self.innovation_covariance)
        gain = self.covariance @ self.loadings.T @ self.innovation_precision
        self.propagated_gain = self.transition @ gain
        self.closed_loop = self.transition - self.propagated_gain @ self.loadings
        self.log_det_innovation = float(np.linalg.slogdet(self.innovation_covariance)[1])

    def run(self, sensors):
        sensors = np.asarray(sensors, float)
        days, sensor_count = sensors.shape
        state_size = self.transition.shape[0]
        centered = sensors - self.sensor_means
        predictions = np.zeros((days + 1, state_size))
        for sensor in range(sensor_count):
            numerator, denominator = signal.ss2tf(self.closed_loop, self.propagated_gain[:, [sensor]],
                                                  self.closed_loop, self.propagated_gain[:, [sensor]])
            for component in range(state_size):
                predictions[1:, component] += signal.lfilter(numerator[component], denominator, centered[:, sensor])
        innovations = centered - predictions[:-1] @ self.loadings.T
        return predictions, innovations

    def log_likelihood(self, sensors, burn_in=0):
        _, innovations = self.run(sensors)
        innovations = innovations[burn_in:]
        quadratic = np.einsum("ti,ij,tj->t", innovations, self.innovation_precision, innovations)
        sensor_count = innovations.shape[1]
        return float(-0.5 * (len(innovations) * (sensor_count * math.log(2 * math.pi) + self.log_det_innovation) + quadratic.sum()))

    def step(self, predicted_state, sensor_values):
        innovation = sensor_values - self.sensor_means - self.loadings @ predicted_state
        return self.transition @ predicted_state + self.propagated_gain @ innovation


def build_model(sensor_means, parameters):
    fast_shrink, slow_shrink, fast_log_noise, slow_log_noise = parameters[:4]
    log_sensor_noise = parameters[4:7]
    loadings = np.ones(3)
    loadings[1:] = parameters[7:9]
    transition = np.zeros((3, 3))
    transition[0, 0] = 1 - math.exp(fast_shrink)
    transition[1, 1] = 1 - math.exp(slow_shrink)
    transition[2, 2] = 1.0
    state_noise = np.zeros((3, 3))
    state_noise[0, 0] = math.exp(fast_log_noise)
    state_noise[1, 1] = math.exp(slow_log_noise)
    state_noise[2, 2] = math.exp(parameters[9])
    loading_matrix = np.zeros((3, 3))
    loading_matrix[:, :2] = np.outer(loadings, [1.0, 1.0])
    loading_matrix[2, 2] = 1.0
    sensor_noise = np.diag(np.exp(log_sensor_noise))
    return transition, state_noise, loading_matrix, sensor_noise


def fit_by_quasi_likelihood(sensors, start=None, burn_in=50, max_iterations=200):
    sensor_means = sensors.mean(0)
    if start is None:
        variances = sensors.var(0)
        start = np.r_[math.log(0.3), math.log(0.01), math.log(0.05 * variances[0]), math.log(0.003 * variances[0]),
                      np.log(0.5 * variances), np.ones(2), math.log(0.01 * variances[-1])]

    def negative_log_likelihood(parameters):
        try:
            transition, state_noise, loadings, sensor_noise = build_model(sensor_means, parameters)
            if transition[0, 0] >= transition[1, 1]:
                return 1e10
            value = -SteadyStateKalmanFilter(transition, state_noise, loadings, sensor_noise, sensor_means).log_likelihood(sensors, burn_in)
            return value if np.isfinite(value) else 1e10
        except Exception:
            return 1e10

    bounds = [(-8, -0.01), (-9, -0.5), (-14, 1), (-16, 1)] + [(-12, 3)] * 3 + [(-3, 3)] * 2 + [(-16, 1)]
    result = optimize.minimize(negative_log_likelihood, start, method="L-BFGS-B", bounds=bounds,
                               options=dict(maxiter=max_iterations))
    model = SteadyStateKalmanFilter(*build_model(sensor_means, result.x), sensor_means)
    return result.x, model


def sensor_history(chart):
    log_open, log_close, log_high, log_low = (np.log(chart[:, column]) for column in (OPEN, CLOSE, HIGH, LOW))
    gaps = np.full(len(chart), np.nan)
    gaps[1:] = log_open[1:] - log_close[:-1]
    returns = np.full(len(chart), np.nan)
    returns[1:] = log_close[1:] - log_close[:-1]
    log_range = np.log(np.maximum(log_high - log_low, 1e-6))
    absolute_gaps = np.abs(gaps)
    absolute_gaps[0] = np.nan
    gap_offset = 0.1 * np.nanmedian(absolute_gaps)
    log_gap = np.log(np.nan_to_num(absolute_gaps, nan=np.nanmedian(absolute_gaps)) + gap_offset)
    sensors = np.column_stack([log_range, log_gap, np.log(chart[:, VOLUME])])
    return sensors, returns, gap_offset


class KalmanVolatilityForecaster:
    def __init__(self, refit_every=250, burn_in=50):
        self.refit_every = refit_every
        self.burn_in = burn_in
        self.last_fit_day = -10 ** 9
        self.parameters = None
        self.days_seen = 0

    def refit(self, chart):
        sensors, returns, self.gap_offset = sensor_history(chart)
        sensors = sensors[1:]
        self.parameters, self.filter = fit_by_quasi_likelihood(sensors, self.parameters, burn_in=self.burn_in)
        predictions, _ = self.filter.run(sensors)
        volatility_loading = np.zeros(3)
        volatility_loading[:2] = 1.0
        self.volatility_variance = float(volatility_loading @ self.filter.covariance @ volatility_loading)
        log_sd = self.filter.sensor_means[0] + predictions @ volatility_loading
        log_variance = 2 * log_sd + 2 * self.volatility_variance
        realized = returns[2:]
        forecast = log_variance[1:len(realized) + 1]
        self.calibration = float(np.log(np.mean(realized[self.burn_in:] ** 2 / np.exp(forecast[self.burn_in:]))))
        self.state = predictions[-1].copy()
        self.drift = DriftFilter()
        variances = np.exp(self.calibration + forecast)
        for day in range(len(realized)):
            self.drift.update(realized[day], variances[day])
        self.last_fit_day = len(chart)
        self.days_seen = len(chart)
        self.range_noise = float(self.filter.innovation_covariance[0, 0])

    def read_day(self, chart, day):
        previous_close = chart[day - 1, CLOSE]
        row = chart[day]
        sensor_values = np.array([math.log(max(math.log(row[HIGH] / row[LOW]), 1e-6)),
                                  math.log(abs(math.log(row[OPEN] / previous_close)) + self.gap_offset),
                                  math.log(row[VOLUME])])
        log_return = math.log(row[CLOSE] / previous_close)
        previous_log_variance = 2 * (self.filter.sensor_means[0] + self.state[:2].sum()) + 2 * self.volatility_variance
        self.drift.update(log_return, math.exp(self.calibration + previous_log_variance))
        self.state = self.filter.step(self.state, sensor_values)

    def predict(self, chart):
        days = len(chart)
        if self.parameters is None or days - self.last_fit_day >= self.refit_every or days < self.days_seen:
            self.refit(chart)
        else:
            for day in range(self.days_seen, days):
                self.read_day(chart, day)
            self.days_seen = days
        log_sd = self.filter.sensor_means[0] + self.state[:2].sum()
        log_variance = 2 * log_sd + 2 * self.volatility_variance
        sigma = math.exp(0.5 * (self.calibration + log_variance))
        drift = self.drift.mean()
        close = float(chart[-1, CLOSE])
        expected_range = math.exp(log_sd + 0.5 * self.range_noise)
        return {"close": close * math.exp(drift), "sigma": sigma,
                "high": close * math.exp(drift + 0.5 * expected_range), "low": close * math.exp(drift - 0.5 * expected_range)}
