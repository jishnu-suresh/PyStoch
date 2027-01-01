'''Simulate one sidereal day of folded data, with a point source in white noise.

This uses the physics only, and nothing of PyStoch, so that it can test PyStoch. It makes the time series of two detectors,
H1 and L1, and the cross-spectra of their segments in the convention of the folded data.

The segments are 192 s long, Hann-windowed and overlap by half, so one starts every segDuration = 96 s. The cross-spectrum
is one-sided, C = 2 / (T w1w2bar) conj(s1) s2, averaged over bins of deltaF. The strength of the source is S_h(f), the one-sided
power spectrum summed over its two polarizations. The point estimate of PyStoch is the strain power in a bin, deltaF S_h.
The noise has a one-sided power spectrum of 1 in each detector.'''
import os

import h5py
import numpy as np
from astropy.time import Time

STEP, LENGTH, RATE, SEGMENTS = 96, 192, 128, 898
LOW, HIGH, DELTA_F = 20.0, 60.0, 0.03125
START = 1238239176
RA, DEC = 16.33, -15.64                     # hours, degrees
# location (m) and response of H1 and L1, LIGO-P000006
DETECTORS = [
    (np.array([-2161414.92636, -3834695.17889, 4600350.22664]),
     np.array([[-0.3926141, -0.0776134, -0.2473890], [-0.0776134, 0.3195244, 0.2279981], [-0.2473890, 0.2279981, 0.0730903]])),
    (np.array([-74276.0447, -5496283.71971, 3224257.01744]),
     np.array([[0.4112809, 0.1402097, 0.2472943], [0.1402097, -0.1090056, -0.1816157], [0.2472943, -0.1816157, -0.3022755]])),
]


def polarization_tensors(kind, towards):
    '''The two polarization tensors of a wave that comes from a direction (unit vector).'''
    north = np.array([0.0, 0.0, 1.0])
    x = np.cross(north, towards)
    x /= np.linalg.norm(x)
    y, k = np.cross(towards, x), -towards
    return {
        'T': (np.outer(x, x) - np.outer(y, y), np.outer(x, y) + np.outer(y, x)),
        'V': (np.outer(x, k) + np.outer(k, x), np.outer(y, k) + np.outer(k, y)),
        'S': (np.outer(x, x) + np.outer(y, y), np.sqrt(2) * np.outer(k, k)),
    }[kind]


def folded_data(kind, strength, seed):
    '''csd (segment, frequency) and the middle of the segments.'''
    rng = np.random.default_rng(seed)
    samples, step = LENGTH * RATE, STEP * RATE
    total = STEP * RATE * (SEGMENTS + 1)
    sigma = np.sqrt(RATE / 2)                                               # white noise with a one-sided spectrum of 1
    noise = rng.normal(0, sigma, (2, total))
    wave = rng.normal(0, sigma * np.sqrt(strength / 2), (2, total))         # half of the power in each polarization
    window = np.hanning(samples + 1)[:-1]
    per_bin = round(DELTA_F * LENGTH)
    centres = np.round(np.arange(LOW, HIGH + DELTA_F / 2, DELTA_F) * LENGTH).astype(int)
    used = np.arange(centres[0] - per_bin // 2, centres[-1] + per_bin // 2 + 1)
    f = used / LENGTH
    average = np.ones(per_bin + 1)
    average[[0, -1]] = 0.5                                                  # the outer FFT bins belong to two frequency bins
    gps = START + LENGTH / 2 + STEP * np.arange(SEGMENTS)
    time = Time(gps, format='gps')
    time.delta_ut1_utc = 0.0
    longitude = np.radians(RA * 15) - time.sidereal_time('mean', 'greenwich').rad
    csd = np.empty((SEGMENTS, len(centres)), dtype=complex)
    for i in range(SEGMENTS):
        part = slice(i * step, i * step + samples)
        n, h = (np.fft.rfft(x[:, part] * window, axis=1)[:, used] / RATE for x in (noise, wave))
        dec = np.radians(DEC)
        towards = np.array([np.cos(longitude[i]) * np.cos(dec), np.sin(longitude[i]) * np.cos(dec), np.sin(dec)])
        tensors, s = polarization_tensors(kind, towards), []
        for d, (place, response) in enumerate(DETECTORS):
            arrival = -place @ towards / 299792458.0                        # earlier if the detector is nearer to the source
            s.append(n[d] + sum(np.sum(response * e) * h[a] for a, e in enumerate(tensors)) * np.exp(-2j * np.pi * f * arrival))
        cross = 2 / (LENGTH * np.mean(window**2)) * s[0].conj() * s[1]
        csd[i] = np.convolve(cross, average, 'valid')[::per_bin] / per_bin
    return csd, gps


def write_frameset(folder, kind='T', strength=0.2, seed=1, name='SIM'):
    '''Write the data and framesets.ini, as read_frames and convert_frames do for real frames.'''
    csd, gps = folded_data(kind, strength, seed)
    with h5py.File(os.path.join(folder, 'H1L1_compressed.hdf5'), 'w') as f:
        f['csd'], f['sigma_sq_inv'], f['gps_times_mid'] = csd, np.ones(csd.shape), gps[:, None]
    with open(os.path.join(folder, 'framesets.ini'), 'w') as f:
        f.write(f'[{name}]\npath: {folder}\ntotal_frames: {SEGMENTS}\nprocess: True\nifo1: H1\nifo2: L1\ndeltaF: {DELTA_F}\n'
                f'fhigh: {HIGH}\nflow: {LOW}\nwinFactor: {18 / 35}\nw1w2bar: 0.375\nbias: 1.0\nsegDuration: {STEP}\n'
                f'GPSStart: {START}\nGPSEnd: {START + STEP * SEGMENTS}\n')
