'''The spectral shape H(f), and the notches.'''
import numpy as np
from scipy import interpolate


def spectral_index(freq, Hf_data):
    '''H(f) at the given frequencies, from a table with f and H(f). Linear in log-log.'''
    log_H = interpolate.interp1d(np.log(Hf_data[:, 0]), np.log(Hf_data[:, 1]))
    return np.exp(log_H(np.log(freq)))


def make_notch_array(frequency_array, notching, notch_list):
    '''True for the bins that are kept.

    Each line of the notch list has the lowest and highest frequency of a notch (the pygwb format).
    Every bin that touches a notch is removed.'''
    f = np.asarray(frequency_array, dtype=float)
    keep = np.ones(f.size, dtype=bool)
    if notching:
        half = abs(f[1] - f[0]) / 2
        for f_start, f_end in np.loadtxt(notch_list, delimiter=',', usecols=(0, 1), ndmin=2):
            keep &= ~((f - half <= f_end) & (f + half >= f_start))
    return keep
