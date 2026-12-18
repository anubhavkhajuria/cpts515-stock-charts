import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import curve_fit, minimize
from scipy.signal import lfilter
from scipy.special import gammaln, ndtr

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4
LOWEST_LOG_SD, HIGHEST_LOG_SD = np.log(0.0015), np.log(0.25)
SLOW_STATES, FAST_STATES, FAST_SPACING = 36, 11, 2
TAIL_CHOICES = np.array([2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 20.0, 50.0])
EM_ITERATIONS = 30
VOLUME_HALF_LIFE = 30.0
GRID_MARGIN = 0.8


def volatility_grids():
    slow = np.linspace(LOWEST_LOG_SD, HIGHEST_LOG_SD, SLOW_STATES)
    spacing = slow[1] - slow[0]
    fast = FAST_SPACING * spacing * (np.arange(FAST_STATES) - (FAST_STATES - 1) / 2)
    return slow, fast


def observations(chart):
    chart = np.asarray(chart, dtype=float)
    log_open = np.log(chart[:, OPEN])
    log_close = np.log(chart[:, CLOSE])
    gap = log_open[1:] - log_close[:-1]
    intraday = log_close[1:] - log_open[1:]
    log_range = np.log(np.maximum(chart[1:, HIGH], chart[1:, LOW]) / chart[1:, LOW])
    log_volume = np.log(np.maximum(chart[:, VOLUME], 1.0))
    rate = 1 - 2 ** (-1.0 / VOLUME_HALF_LIFE)
    level = np.empty(len(log_volume))
    level[0] = log_volume[0]
    if len(log_volume) > 1:
        level[1:], _ = lfilter([rate], [1, -(1 - rate)], log_volume[1:], zi=np.array([(1 - rate) * log_volume[0]]))
    return dict(gap=gap, intraday=intraday, log_range=np.log(np.maximum(log_range, 1e-5)),
                volume_surprise=log_volume[1:] - level[:-1], returns=gap + intraday)


def ar1_transition_matrix(grid, mean, persistence, noise):
    if len(grid) == 1:
        return np.ones((1, 1))
    edges = 0.5 * (grid[1:] + grid[:-1])
    centers = mean + persistence * (grid - mean)
    cumulative = ndtr((edges[None, :] - centers[:, None]) / noise)
    matrix = np.empty((len(grid), len(grid)))
    matrix[:, 0] = cumulative[:, 0]
    matrix[:, 1:-1] = np.diff(cumulative, axis=1)
    matrix[:, -1] = 1 - cumulative[:, -1]
    matrix = np.maximum(matrix, 1e-14)
    return matrix / matrix.sum(1, keepdims=True)


def student_log_density(values, scale, degrees):
    return (gammaln((degrees + 1) / 2) - gammaln(degrees / 2) - 0.5 * np.log(degrees * np.pi)
            - np.log(scale) - (degrees + 1) / 2 * np.log1p((values / scale) ** 2 / degrees))


def normal_log_density(values, mean, scale):
    return -0.5 * np.log(2 * np.pi) - np.log(scale) - 0.5 * ((values - mean) / scale) ** 2


def stationary_distribution(matrix):
    size = matrix.shape[0]
    if size == 1:
        return np.ones(1)
    system = np.vstack([(np.eye(size) - matrix).T[:-1], np.ones(size)])
    target = np.zeros(size)
    target[-1] = 1.0
    distribution = np.maximum(np.linalg.solve(system, target), 1e-300)
    return distribution / distribution.sum()


class VolatilityModel:
    def __init__(self, slow_grid, fast_grid, parameters):
        self.slow_grid, self.fast_grid, self.parameters = slow_grid, fast_grid, parameters
        self.slow_count, self.fast_count = len(slow_grid), len(fast_grid)
        self.state_values = (slow_grid[:, None] + fast_grid[None, :]).ravel()
        spacing = slow_grid[1] - slow_grid[0] if len(slow_grid) > 1 else 1.0
        self.lattice_index = np.rint((self.state_values - self.state_values.min()) / spacing).astype(int)
        self.lattice = self.state_values.min() + spacing * np.arange(self.lattice_index.max() + 1)
        self.collapse_matrix = np.zeros((len(self.state_values), len(self.lattice)))
        self.collapse_matrix[np.arange(len(self.state_values)), self.lattice_index] = 1.0
        self.refresh()

    def refresh(self):
        p = self.parameters
        self.slow_transition = ar1_transition_matrix(self.slow_grid, p["mean"], p["slow_persistence"], p["slow_noise"])
        self.fast_transition = ar1_transition_matrix(self.fast_grid, 0.0, p["fast_persistence"], p["fast_noise"])
        self.slow_transition_t = np.ascontiguousarray(self.slow_transition.T)
        self.fast_transition_t = np.ascontiguousarray(self.fast_transition.T)

    def stationary(self):
        return np.outer(stationary_distribution(self.slow_transition), stationary_distribution(self.fast_transition))

    def emission_log_densities(self, data):
        p = self.parameters
        values = self.lattice[None, :]
        degrees = p["intraday_tail"]
        log_density = student_log_density(data["intraday"][:, None], np.exp(values) * np.sqrt((degrees - 2) / degrees), degrees)
        log_density = log_density + student_log_density(data["gap"][:, None], p["gap_scale"] * np.exp(values), p["gap_tail"])
        log_density = log_density + normal_log_density(data["log_range"][:, None], values + p["range_offset"], p["range_noise"])
        log_density = log_density + normal_log_density(data["volume_surprise"][:, None], p["volume_intercept"] + p["volume_slope"] * values, p["volume_noise"])
        return log_density[:, self.lattice_index]


def forward(model, log_densities, initial, keep_all=False):
    days = log_densities.shape[0]
    peaks = log_densities.max(1, keepdims=True)
    likelihoods = np.exp(log_densities - peaks).reshape(days, model.slow_count, model.fast_count)
    scales = np.empty(days)
    history = np.empty((days, model.slow_count, model.fast_count)) if keep_all else None
    belief = initial * likelihoods[0]
    scales[0] = belief.sum()
    belief = belief / scales[0]
    if keep_all:
        history[0] = belief
    for day in range(1, days):
        belief = np.dot(np.dot(model.slow_transition_t, belief), model.fast_transition) * likelihoods[day]
        total = belief.sum()
        scales[day] = total
        belief = belief / total
        if keep_all:
            history[day] = belief
    log_likelihood = float(np.log(scales).sum() + peaks.sum())
    return (history if keep_all else belief), scales, likelihoods, log_likelihood


def forward_backward(model, log_densities, initial):
    days = log_densities.shape[0]
    forward_beliefs, scales, likelihoods, log_likelihood = forward(model, log_densities, initial, keep_all=True)
    scaled = np.empty_like(likelihoods)
    backward = np.ones((model.slow_count, model.fast_count))
    scaled[-1] = likelihoods[-1] / scales[-1]
    posterior = np.empty_like(forward_beliefs)
    posterior[-1] = forward_beliefs[-1]
    for day in range(days - 2, -1, -1):
        backward = np.dot(np.dot(model.slow_transition, scaled[day + 1]), model.fast_transition_t)
        scaled[day] = likelihoods[day] * backward / scales[day]
        posterior[day] = forward_beliefs[day] * backward
    posterior /= posterior.sum(axis=(1, 2), keepdims=True)
    earlier, later = forward_beliefs[:-1], scaled[1:]
    slow_later = np.einsum("ik,tkj->tij", model.slow_transition, later, optimize=True)
    later_fast = np.dot(later, model.fast_transition_t)
    slow_counts = model.slow_transition * np.tensordot(earlier, later_fast, axes=([0, 2], [0, 2]))
    fast_counts = model.fast_transition * np.tensordot(earlier, slow_later, axes=([0, 1], [0, 1]))
    return posterior, slow_counts, fast_counts, log_likelihood


def fit_transition(grid, counts, mean, persistence, noise, fixed_mean=None):
    if len(grid) == 1:
        return mean, persistence, noise
    if fixed_mean is None:
        def negative_fit(theta):
            return -float((counts * np.log(ar1_transition_matrix(grid, theta[0], np.tanh(theta[1]), np.exp(theta[2])))).sum())
        start = np.array([mean, np.arctanh(min(persistence, 0.9995)), np.log(noise)])
    else:
        def negative_fit(theta):
            return -float((counts * np.log(ar1_transition_matrix(grid, fixed_mean, np.tanh(theta[0]), np.exp(theta[1])))).sum())
        start = np.array([np.arctanh(min(persistence, 0.9995)), np.log(noise)])
    theta = minimize(negative_fit, start, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-5, fatol=1e-7)).x
    if fixed_mean is None:
        return float(theta[0]), float(np.tanh(theta[1])), float(np.exp(theta[2]))
    return fixed_mean, float(np.tanh(theta[0])), float(np.exp(theta[1]))


def fit_emissions(data, values, weights, p, fit_tails):
    values = values[None, :]
    total = weights.sum()
    log_range = data["log_range"][:, None]
    p["range_offset"] = float((weights * (log_range - values)).sum() / total)
    p["range_noise"] = max(float(np.sqrt((weights * (log_range - values - p["range_offset"]) ** 2).sum() / total)), 0.05)
    surprise = data["volume_surprise"][:, None]
    s0 = total
    s1 = (weights * values).sum()
    s11 = (weights * values * values).sum()
    sy = (weights * surprise).sum()
    s1y = (weights * values * surprise).sum()
    determinant = s0 * s11 - s1 * s1
    if determinant > 1e-12:
        p["volume_slope"] = float((s0 * s1y - s1 * sy) / determinant)
        p["volume_intercept"] = float((sy - p["volume_slope"] * s1) / s0)
    p["volume_noise"] = max(float(np.sqrt((weights * (surprise - p["volume_intercept"] - p["volume_slope"] * values) ** 2).sum() / total)), 0.05)
    gap = data["gap"][:, None]
    scaled_square = gap * gap * np.exp(-2 * values)
    best = None
    for degrees in (TAIL_CHOICES if fit_tails else [p["gap_tail"]]):
        scale_square = p["gap_scale"] ** 2
        for _ in range(3):
            scale_square = float((weights * ((degrees + 1) / (degrees + scaled_square / scale_square)) * scaled_square).sum() / total)
        scale_square = max(scale_square, 1e-8)
        score = float((weights * student_log_density(gap, np.sqrt(scale_square) * np.exp(values), degrees)).sum())
        if best is None or score > best[0]:
            best = (score, degrees, np.sqrt(scale_square))
    p["gap_tail"], p["gap_scale"] = float(best[1]), float(best[2])
    if fit_tails:
        intraday = data["intraday"][:, None]
        best = None
        for degrees in TAIL_CHOICES[TAIL_CHOICES > 2.4]:
            score = float((weights * student_log_density(intraday, np.exp(values) * np.sqrt((degrees - 2) / degrees), degrees)).sum())
            if best is None or score > best[0]:
                best = (score, degrees)
        p["intraday_tail"] = float(best[1])


def starting_parameters(data):
    spread = np.std(data["intraday"]) + 1e-6
    p = dict(mean=float(np.log(spread) - 0.1), slow_persistence=0.99, slow_noise=0.06, fast_persistence=0.6,
             fast_noise=0.3, intraday_tail=6.0, gap_tail=4.0, gap_scale=float(np.std(data["gap"]) / spread * 0.7 + 1e-3),
             range_offset=0.45, range_noise=0.3, volume_intercept=0.0, volume_slope=0.3, volume_noise=0.4)
    log_range = data["log_range"] - data["log_range"].mean()
    count = len(log_range)
    max_lag = 60
    if count < 4 * max_lag:
        return p
    variance = float(log_range @ log_range / count)
    lags = np.arange(1, max_lag + 1)
    autocovariance = np.array([log_range[lag:] @ log_range[:-lag] / count for lag in lags])
    try:
        (slow_size, slow_rate, fast_size, fast_rate), _ = curve_fit(
            lambda lag, a, b, c, d: a * b ** lag + c * d ** lag, lags, autocovariance,
            p0=[0.5 * autocovariance[0], 0.98, 0.5 * autocovariance[0], 0.5],
            bounds=([1e-4, 0.8, 1e-4, 0.0], [5, 0.9995, 5, 0.8]), maxfev=2000)
    except Exception:
        return p
    p = dict(p)
    p["slow_persistence"], p["slow_noise"] = float(slow_rate), float(np.sqrt(slow_size * (1 - slow_rate ** 2)))
    p["fast_persistence"], p["fast_noise"] = float(fast_rate), float(np.sqrt(fast_size * (1 - fast_rate ** 2)))
    p["range_noise"] = float(np.sqrt(max(variance - slow_size - fast_size, 0.01)))
    p["range_offset"] = 0.5
    p["mean"] = float(data["log_range"].mean() - p["range_offset"])
    return p


def plausible_slow_states(data, slow_grid, window=20):
    centered = data["log_range"] - 0.5
    smoothed = np.median(sliding_window_view(centered, window), axis=1) if len(centered) > window else centered
    low, high = smoothed.min() - GRID_MARGIN, smoothed.max() + GRID_MARGIN
    states = np.where((slow_grid >= low) & (slow_grid <= high))[0]
    if len(states) < 8:
        center = int(np.argmin(np.abs(slow_grid - np.median(smoothed))))
        states = np.arange(max(0, center - 4), min(len(slow_grid), center + 4))
    return states


def fit_model(data, slow_grid, fast_grid, parameters, iterations=EM_ITERATIONS, tolerance=2e-5, tail_every=5):
    model = VolatilityModel(slow_grid, fast_grid, dict(parameters))
    initial = np.outer(np.full(model.slow_count, 1.0 / model.slow_count), stationary_distribution(model.fast_transition))
    previous = -np.inf
    days = len(data["intraday"])
    for iteration in range(iterations):
        posterior, slow_counts, fast_counts, log_likelihood = forward_backward(model, model.emission_log_densities(data), initial)
        p = model.parameters
        fit_emissions(data, model.lattice, np.dot(posterior.reshape(days, -1), model.collapse_matrix), p, iteration % tail_every == 0)
        p["mean"], p["slow_persistence"], p["slow_noise"] = fit_transition(slow_grid, slow_counts, p["mean"], p["slow_persistence"], p["slow_noise"])
        _, p["fast_persistence"], p["fast_noise"] = fit_transition(fast_grid, fast_counts, 0.0, p["fast_persistence"], p["fast_noise"], fixed_mean=0.0)
        initial = 0.5 * posterior[0] + 0.5 / (model.slow_count * model.fast_count)
        model.refresh()
        if abs(log_likelihood - previous) / days < tolerance:
            break
        previous = log_likelihood
    return model


def fit_chart(chart):
    data = observations(chart)
    slow_grid, fast_grid = volatility_grids()
    states = plausible_slow_states(data, slow_grid)
    fitted = fit_model(data, slow_grid[states], fast_grid, starting_parameters(data))
    return VolatilityModel(slow_grid, fast_grid, fitted.parameters), data


def log_likelihood(model, data):
    return forward(model, model.emission_log_densities(data), model.stationary())[3]


def hmm_divergence(chart_a, chart_b):
    model_a, data_a = fit_chart(chart_a)
    model_b, data_b = fit_chart(chart_b)
    days_a, days_b = len(data_a["intraday"]), len(data_b["intraday"])
    own_a, cross_a = log_likelihood(model_a, data_a) / days_a, log_likelihood(model_b, data_a) / days_a
    own_b, cross_b = log_likelihood(model_b, data_b) / days_b, log_likelihood(model_a, data_b) / days_b
    return 0.5 * ((own_a - cross_a) + (own_b - cross_b))
