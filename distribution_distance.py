import math
import numpy as np

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4
GARMAN_KLASS_FACTOR = 2 * math.log(2) - 1
QUANTILE_LEVELS = np.linspace(0.02, 0.98, 49)
SHARE_WINDOW = 63
SLICE_DIRECTIONS = 16
ALL_CHANNELS = ["price_swings", "variance_diagram", "volume_swings", "variance", "range", "volume_change",
                "overnight_share", "close_location"]
MARGINAL_CHANNELS = ["variance", "range", "volume_change", "overnight_share", "close_location"]
CHANNEL_UNITS = {"price_swings": 0.31436, "variance_diagram": 0.12746, "volume_swings": 0.14024, "variance": 0.57754,
                 "range": 0.28282, "volume_change": 0.024624, "overnight_share": 0.067033, "close_location": 0.022791}


def persistence_pairs(values):
    values = np.asarray(values, dtype=float)
    count = len(values)
    left_death = [math.inf] * count
    stack, stack_max = [], []
    for index in range(count):
        current = values[index]
        highest = current
        while stack and values[stack[-1]] > current:
            highest = max(highest, stack_max[-1])
            stack.pop()
            stack_max.pop()
        if stack:
            left_death[index] = highest
        stack.append(index)
        stack_max.append(highest)
    right_death = [math.inf] * count
    stack, stack_max = [], []
    for index in range(count - 1, -1, -1):
        current = values[index]
        highest = current
        while stack and values[stack[-1]] >= current:
            highest = max(highest, stack_max[-1])
            stack.pop()
            stack_max.pop()
        if stack:
            right_death[index] = highest
        stack.append(index)
        stack_max.append(highest)
    births, deaths = [], []
    for index in range(count):
        death = left_death[index] if left_death[index] < right_death[index] else right_death[index]
        if death != math.inf and death > values[index]:
            births.append(values[index])
            deaths.append(death)
    return np.array(births), np.array(deaths)


def swing_depths(values):
    births, deaths = persistence_pairs(values)
    upper_births, upper_deaths = persistence_pairs(-values)
    depths = np.concatenate([deaths - births, upper_deaths - upper_births])
    return depths[depths > 0]


def chart_laws(chart):
    chart = np.asarray(chart, dtype=float)
    log_close = np.log(chart[:, CLOSE])
    gap = np.log(chart[1:, OPEN] / chart[:-1, CLOSE])
    log_range = np.log(chart[1:, HIGH] / chart[1:, LOW])
    intraday = np.log(chart[1:, CLOSE] / chart[1:, OPEN])
    variance = np.maximum(gap ** 2 + 0.5 * log_range ** 2 - GARMAN_KLASS_FACTOR * intraday ** 2, 1e-12)
    log_variance = np.log(variance)
    log_volume = np.log(np.maximum(chart[:, VOLUME], 1.0))
    laws = {}
    laws["price_swings"] = np.quantile(np.log(swing_depths(log_close)), QUANTILE_LEVELS)
    births, deaths = persistence_pairs(log_variance)
    upper_births, upper_deaths = persistence_pairs(-log_variance)
    laws["variance_diagram"] = (np.concatenate([births, -upper_deaths]), np.concatenate([deaths, -upper_births]))
    laws["volume_swings"] = np.quantile(np.log(swing_depths(log_volume[1:])), QUANTILE_LEVELS)
    laws["variance"] = np.quantile(log_variance, QUANTILE_LEVELS)
    laws["range"] = np.quantile(np.log(np.maximum(log_range, 1e-6)), QUANTILE_LEVELS)
    laws["volume_change"] = np.quantile(np.diff(log_volume), QUANTILE_LEVELS)
    gap_sums = np.cumsum(np.r_[0, gap ** 2])
    variance_sums = np.cumsum(np.r_[0, np.exp(log_variance)])
    overnight_share = (gap_sums[SHARE_WINDOW:] - gap_sums[:-SHARE_WINDOW]) / (variance_sums[SHARE_WINDOW:] - variance_sums[:-SHARE_WINDOW])
    laws["overnight_share"] = np.quantile(overnight_share, QUANTILE_LEVELS)
    high, low = chart[1:, HIGH], chart[1:, LOW]
    span = np.maximum(high - low, 1e-12 * high)
    laws["close_location"] = np.quantile((chart[1:, CLOSE] - low) / span, QUANTILE_LEVELS)
    return laws


def wasserstein_on_line(points_a, weights_a, points_b, weights_b):
    points = np.concatenate([points_a, points_b])
    weights = np.concatenate([weights_a, -weights_b])
    order = np.argsort(points, kind="mergesort")
    points = points[order]
    cumulative = np.cumsum(weights[order])
    return float(np.sum(np.abs(cumulative[:-1]) * np.diff(points)))


def sliced_wasserstein(diagram_a, diagram_b):
    births_a, deaths_a = diagram_a
    births_b, deaths_b = diagram_b
    points_a = np.stack([births_a, deaths_a], 1)
    points_b = np.stack([births_b, deaths_b], 1)
    diagonal_a = np.repeat(((births_a + deaths_a) / 2)[:, None], 2, 1)
    diagonal_b = np.repeat(((births_b + deaths_b) / 2)[:, None], 2, 1)
    side_a = np.concatenate([points_a, diagonal_b])
    side_b = np.concatenate([points_b, diagonal_a])
    weights_a = np.r_[np.full(len(points_a), 1.0 / len(points_a)), np.full(len(diagonal_b), 1.0 / len(points_b))] / 2
    weights_b = np.r_[np.full(len(points_b), 1.0 / len(points_b)), np.full(len(diagonal_a), 1.0 / len(points_a))] / 2
    total = 0.0
    for angle in np.linspace(-math.pi / 2, math.pi / 2, SLICE_DIRECTIONS, endpoint=False):
        direction = np.array([math.cos(angle), math.sin(angle)])
        total += wasserstein_on_line(side_a @ direction, weights_a, side_b @ direction, weights_b)
    return total / SLICE_DIRECTIONS


def channel_distance(channel, law_a, law_b):
    if channel == "variance_diagram":
        return sliced_wasserstein(law_a, law_b)
    return float(np.abs(law_a - law_b).mean())


def distribution_distance(chart_a, chart_b, channels=ALL_CHANNELS):
    laws_a, laws_b = chart_laws(chart_a), chart_laws(chart_b)
    total = 0.0
    for channel in channels:
        total += (channel_distance(channel, laws_a[channel], laws_b[channel]) / CHANNEL_UNITS[channel]) ** 2
    return math.sqrt(total / len(channels))


def marginal_distance(chart_a, chart_b):
    return distribution_distance(chart_a, chart_b, MARGINAL_CHANNELS)
