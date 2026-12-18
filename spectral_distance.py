import math
import numpy as np
import scipy.linalg
from scipy import signal

OPEN, CLOSE, HIGH, LOW, VOLUME = 0, 1, 2, 3, 4


def daily_channels(chart):
    log_open, log_close, log_high, log_low = (np.log(chart[:, column]) for column in (OPEN, CLOSE, HIGH, LOW))
    return np.vstack([np.diff(log_close),
                      np.log(np.maximum(log_high - log_low, 1e-6))[1:],
                      np.log(np.maximum(chart[:, VOLUME], 1e-300))[1:],
                      log_open[1:] - log_close[:-1]])


def half_octave_bands(frequency_count, bands_per_octave=2, first_bin=1):
    edges = [first_bin]
    while edges[-1] < frequency_count:
        following = max(edges[-1] + 1, int(round(edges[-1] * 2 ** (1.0 / bands_per_octave))))
        edges.append(min(following, frequency_count))
    return [(edges[index], edges[index + 1]) for index in range(len(edges) - 1)]


def band_spectra(chart, segment_length=128, ridge=1e-6):
    channels = daily_channels(chart)
    channel_count, days = channels.shape
    segment = min(segment_length, days)
    frequencies, _ = signal.welch(channels[0], nperseg=segment)
    spectra = np.zeros((len(frequencies), channel_count, channel_count), complex)
    for first in range(channel_count):
        for second in range(first, channel_count):
            _, cross = signal.csd(channels[first], channels[second], nperseg=segment, detrend="linear", window="hann")
            spectra[:, first, second] = cross
            spectra[:, second, first] = np.conj(cross)
    matrices = []
    for low, high in half_octave_bands(len(frequencies)):
        matrix = spectra[low:high].mean(0)
        matrix = 0.5 * (matrix + matrix.conj().T)
        matrix += ridge * np.real(np.trace(matrix)) / channel_count * np.eye(channel_count)
        matrices.append(matrix)
    return np.array(matrices)


def spectral_distance(chart_a, chart_b):
    spectra_a, spectra_b = band_spectra(chart_a), band_spectra(chart_b)
    band_count = min(len(spectra_a), len(spectra_b))
    total = 0.0
    for band in range(band_count):
        eigenvalues = np.maximum(np.real(scipy.linalg.eigh(spectra_b[band], spectra_a[band], eigvals_only=True)), 1e-300)
        total += float(np.sum(np.log(eigenvalues) ** 2))
    return math.sqrt(total / band_count)
