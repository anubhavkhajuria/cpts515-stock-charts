import numpy as np


class DriftFilter:
    def __init__(self, prior_variance=(2e-4) ** 2):
        self.drift = 0.0
        self.variance = prior_variance

    def update(self, log_return, return_variance):
        if not (np.isfinite(log_return) and np.isfinite(return_variance)) or return_variance <= 0:
            return
        gain = self.variance / (self.variance + return_variance)
        self.drift += gain * (log_return - self.drift)
        self.variance = (1 - gain) * self.variance

    def mean(self):
        return self.drift
