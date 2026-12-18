import math

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4
GARMAN_KLASS_FACTOR = 2 * math.log(2) - 1


def variance_proxy(open_price, high, low, close, previous_close):
    gap = math.log(open_price / previous_close)
    log_range = math.log(high / low)
    intraday = math.log(close / open_price)
    return max(gap * gap + 0.5 * log_range * log_range - GARMAN_KLASS_FACTOR * intraday * intraday, 1e-12)


class SuffixAutomaton:
    def __init__(self, outcome_size):
        self.outcome_size = outcome_size
        self.transitions = [dict()]
        self.suffix_link = [-1]
        self.length = [0]
        self.outcome_sums = [[0.0] * outcome_size]
        self.last_state = 0

    def extend(self, symbol):
        new_state = len(self.length)
        self.length.append(self.length[self.last_state] + 1)
        self.transitions.append(dict())
        self.suffix_link.append(-1)
        self.outcome_sums.append([0.0] * self.outcome_size)
        state = self.last_state
        while state != -1 and symbol not in self.transitions[state]:
            self.transitions[state][symbol] = new_state
            state = self.suffix_link[state]
        if state == -1:
            self.suffix_link[new_state] = 0
        else:
            next_state = self.transitions[state][symbol]
            if self.length[state] + 1 == self.length[next_state]:
                self.suffix_link[new_state] = next_state
            else:
                clone = len(self.length)
                self.length.append(self.length[state] + 1)
                self.transitions.append(dict(self.transitions[next_state]))
                self.suffix_link.append(self.suffix_link[next_state])
                self.outcome_sums.append(list(self.outcome_sums[next_state]))
                while state != -1 and self.transitions[state].get(symbol) == next_state:
                    self.transitions[state][symbol] = clone
                    state = self.suffix_link[state]
                self.suffix_link[next_state] = clone
                self.suffix_link[new_state] = clone
        self.last_state = new_state

    def add_outcome(self, outcome):
        state = self.last_state
        while state != -1:
            sums = self.outcome_sums[state]
            for index, value in enumerate(outcome):
                sums[index] += value
            state = self.suffix_link[state]

    def matching_contexts(self):
        states = []
        state = self.last_state
        while state != -1:
            if self.outcome_sums[state][0] > 0:
                states.append(state)
            state = self.suffix_link[state]
        return states


class ContextModelForecaster:
    def __init__(self, half_life=8.0, slow_half_life=120.0, volume_half_life=20.0, volume_threshold=0.2,
                 shrinkage=100.0, calibration_shrinkage=50.0, scale_cap=4.5, quarter_length=63,
                 earnings_threshold=8.0, earnings_window=2, earnings_lags=(1, 2, 3, 4, 5, 6, 7, 8),
                 earnings_shrinkage=30.0):
        self.fast_decay = 0.5 ** (1.0 / half_life)
        self.slow_decay = 0.5 ** (1.0 / slow_half_life)
        self.volume_decay = 0.5 ** (1.0 / volume_half_life)
        self.volume_threshold = volume_threshold
        self.shrinkage = shrinkage
        self.calibration_shrinkage = calibration_shrinkage
        self.scale_cap = scale_cap
        self.quarter_length = quarter_length
        self.earnings_threshold = earnings_threshold
        self.earnings_window = earnings_window
        self.earnings_lags = earnings_lags
        self.earnings_shrinkage = earnings_shrinkage
        self.automaton = SuffixAutomaton(5)
        self.event_days = []
        self.earnings_table = {}
        self.next_earnings_context = None
        self.days_seen = 0
        self.fast_variance = None
        self.slow_variance = None
        self.volume_level = None

    def make_symbol(self, standardized_move, variance_ratio, volume_surprise, high_volatility):
        symbol = 1 if standardized_move >= 0.0 else 0
        symbol = symbol * 2 + (variance_ratio > 1.0)
        symbol = symbol * 2 + (volume_surprise > self.volume_threshold)
        symbol = symbol * 2 + high_volatility
        return int(symbol)

    def earnings_context(self, day):
        count = 0
        for lag in self.earnings_lags:
            center = day - lag * self.quarter_length
            first = max(center - self.earnings_window, 0)
            last = min(center + self.earnings_window, len(self.event_days) - 1)
            for other_day in range(first, last + 1):
                if self.event_days[other_day]:
                    count += 1
                    break
        return count

    def read_day(self, chart, day):
        open_price, close, high, low, volume = (chart[day, column] for column in (OPEN, CLOSE, HIGH, LOW, VOLUME))
        previous_close = chart[day - 1, CLOSE]
        variance = variance_proxy(open_price, high, low, close, previous_close)
        log_return = math.log(close / previous_close)
        log_volume = math.log(max(volume, 1.0))
        if self.fast_variance is None:
            self.fast_variance = self.slow_variance = max(variance, log_return * log_return, 1e-8)
            self.volume_level = log_volume
            return
        previous_variance = self.fast_variance
        standardized_move = log_return / math.sqrt(previous_variance)
        variance_ratio = variance / previous_variance
        self.automaton.add_outcome((1.0, standardized_move, standardized_move ** 2, variance_ratio, math.log(variance_ratio)))
        context = self.next_earnings_context if self.next_earnings_context is not None else 0
        row = self.earnings_table.setdefault(context, [0.0, 0.0, 0.0])
        row[0] += 1
        row[1] += standardized_move ** 2
        row[2] += variance_ratio
        while len(self.event_days) < day:
            self.event_days.append(0)
        self.event_days.append(1 if variance_ratio > self.earnings_threshold else 0)
        self.next_earnings_context = self.earnings_context(day + 1)
        high_volatility = 1 if previous_variance > self.slow_variance else 0
        self.automaton.extend(self.make_symbol(standardized_move, variance_ratio, log_volume - self.volume_level, high_volatility))
        capped_variance = min(variance, self.scale_cap * previous_variance)
        self.fast_variance = self.fast_decay * previous_variance + (1 - self.fast_decay) * capped_variance
        self.slow_variance = self.slow_decay * self.slow_variance + (1 - self.slow_decay) * capped_variance
        self.volume_level = self.volume_decay * self.volume_level + (1 - self.volume_decay) * log_volume

    def earnings_multiplier(self):
        if self.next_earnings_context is None:
            return 1.0
        totals = [0.0, 0.0, 0.0]
        for row in self.earnings_table.values():
            for index in range(3):
                totals[index] += row[index]
        if totals[0] == 0:
            return 1.0
        overall = totals[2] / totals[0]
        row = self.earnings_table.get(self.next_earnings_context, [0.0, 0.0, 0.0])
        shrunk = (row[2] + self.earnings_shrinkage * overall) / (row[0] + self.earnings_shrinkage)
        return shrunk / overall

    def variance_multiplier(self):
        contexts = self.automaton.matching_contexts()
        if not contexts:
            return 1.0
        root = self.automaton.outcome_sums[0]
        count = root[0]
        calibration = (root[2] + self.calibration_shrinkage) / (count + self.calibration_shrinkage)
        overall_ratio = root[3] / count
        predicted_ratio = overall_ratio
        for state in reversed(contexts[:-1]):
            state_count, _, _, ratio_sum, _ = self.automaton.outcome_sums[state]
            predicted_ratio = (ratio_sum + self.shrinkage * predicted_ratio) / (state_count + self.shrinkage)
        return calibration * predicted_ratio / overall_ratio

    def predict(self, chart):
        days = len(chart)
        if self.days_seen == 0:
            self.days_seen = 1
        for day in range(self.days_seen, days):
            self.read_day(chart, day)
        self.days_seen = days
        multiplier = self.variance_multiplier() * self.earnings_multiplier()
        sigma = math.sqrt(self.fast_variance) * math.sqrt(max(multiplier, 1e-6))
        return {"close": float(chart[-1, CLOSE]), "sigma": float(sigma)}
