'''The overlap reduction function on the rings of a HEALPix map, as a sum of waves in the hour angle.'''
import threading

import healpy as hp
import numpy as np
from scipy import fft as sfft
from scipy import sparse

from pystoch.detectors import (
    GPS2000,
    combined_antenna_response_t_delay,
    gmst_calculate,
    light_travel_time,
)

TWO_PI = 2 * np.pi
NODES = 15      # with a phase of at most 1 rad from the middle of a block, the interpolation error is below 1e-15


def interpolation(freqs):
    '''Frequencies of the (Chebyshev) nodes, and the matrix (frequency, node) that interpolates from them.'''
    if len(freqs) <= NODES:
        return freqs, np.eye(len(freqs))
    middle, half = (freqs[-1] + freqs[0]) / 2, (freqs[-1] - freqs[0]) / 2
    nodes = np.cos(np.pi * (np.arange(NODES) + 0.5) / NODES)
    chebyshev = np.polynomial.chebyshev.chebvander
    weights = chebyshev(nodes, NODES - 1) * 2 / NODES
    weights[:, 0] /= 2
    return middle + half * nodes, chebyshev((freqs - middle) / half, NODES - 1) @ weights.T


class Rings:
    '''The rings of a map and the response of a pair of detectors on them.

    In ring r, pixel j has the right ascension phi0[r] + 2 pi j / size[r]. The wave n of a ring is the
    factor exp(-i n RA). Waves n and n + size[r] are the same in all the pixels of ring r.'''
    def __init__(self, nside, ifo1, ifo2, polarization='T'):
        self.nside = nside
        self.npix, self.nring = hp.nside2npix(nside), 4 * nside - 1
        self.start, self.size = (np.array(x, dtype=int) for x in hp.ringinfo(nside, np.arange(1, 4 * nside))[:2])
        self.theta, self.phi0 = hp.pix2ang(nside, self.start)
        self.groups = [(n, np.flatnonzero(self.size == n)) for n in np.unique(self.size)]
        self.pixels = [self.start[r][:, None] + np.arange(n) for n, r in self.groups]
        self.pair, self.polarization = (ifo1, ifo2), polarization
        self.travel_time = light_travel_time(ifo1, ifo2)
        self.cache, self.lock = {}, threading.RLock()     # make() can use the cache too

    def directions(self, pixels):
        '''Right ascension and polar angle of some pixels.'''
        theta, phi = hp.pix2ang(self.nside, pixels)
        return phi, theta

    def cached(self, name, K, make):
        '''make(K), calculated once.'''
        with self.lock:
            if (name, K) not in self.cache:
                self.cache[name, K] = make(K)
            return self.cache[name, K]

    def order(self, f):
        '''The largest n that is needed at frequency f. The waves beyond it are below the rounding error.'''
        x = TWO_PI * f * self.travel_time
        return int(np.ceil((x + 9 * np.cbrt(x) + 24) / 16)) * 16

    def _response(self, K):
        '''Antenna response and delay for at least 2K+2 hour angles, as (ring, hour angle).'''
        number = sfft.next_fast_len(2 * K + 2)
        hour = TWO_PI * np.arange(number) / number
        # at the reference time the sidereal time is a small number, which keeps the rounding error small
        return combined_antenna_response_t_delay(*self.pair, GPS2000, gmst_calculate(GPS2000) - hour,
                                                 self.theta[:, None], GW_polarization=self.polarization)

    def response(self, K):
        return self.cached('response', K, self._response)

    def waves(self, freqs, K):
        '''c_n of gamma* as (frequency, ring, n), for n from -K to K and equally spaced or any other freqs.'''
        response, delay = self.response(K)
        gamma = np.empty((len(freqs),) + response.shape, dtype=complex)
        gamma[0] = response * np.exp(-1j * TWO_PI * freqs[0] * delay)
        steps = np.diff(freqs)
        if len(steps) and np.allclose(steps, steps[0], rtol=1e-9, atol=0):
            step = np.exp(-1j * TWO_PI * steps[0] * delay)      # a product is faster than an exponential
            for i in range(len(steps)):
                np.multiply(gamma[i], step, out=gamma[i + 1])
        else:
            for i, f in enumerate(freqs):
                gamma[i] = response * np.exp(-1j * TWO_PI * f * delay)
        c = sfft.fft(gamma, axis=2, overwrite_x=True)
        c /= c.shape[2]
        return np.concatenate([c[:, :, -K:], c[:, :, :K + 1]], axis=2)

    def _shift(self, K):
        return np.exp(-1j * np.outer(self.phi0, np.arange(-K, K + 1)))

    def shift(self, K):
        '''The factor of each wave in the first pixel of each ring, as (ring, n).'''
        return self.cached('shift', K, self._shift)

    def bins(self, n):
        '''The place of the waves n among the npix Fourier bins of all the rings, as (ring, n).'''
        return self.start[:, None] + np.asarray(n) % self.size[:, None]

    def fold(self, n):
        '''Sparse matrix that adds up the waves in the same Fourier bin: (bin, ring and n).'''
        place = self.bins(n).ravel()
        return sparse.csr_matrix((np.ones(place.size), (place, np.arange(place.size))), shape=(self.npix, place.size))

    def to_pixels(self, folded, rings=slice(None)):
        '''From the Fourier bins of the rings to the pixels, along the last axis. It can have some neighbouring rings only.'''
        out = np.empty_like(folded)
        chosen = np.arange(self.nring)[rings]
        for (_, same_size), pixels in zip(self.groups, self.pixels):
            pixels = pixels[(same_size >= chosen[0]) & (same_size <= chosen[-1])] - self.start[chosen[0]]
            if pixels.size:
                out[..., pixels] = sfft.fft(folded[..., pixels], axis=-1)
        return out

    def pieces(self, rows):
        '''Ranges of neighbouring rings with at most this number of pixels (or one ring), and their ranges of pixels.'''
        edges, ends = [0], self.start + self.size
        while edges[-1] < self.nring:
            first = edges[-1]
            edges.append(max(first + 1, int(np.searchsorted(ends, self.start[first] + rows, side='right'))))
        return [(slice(a, b), slice(int(self.start[a]), int(ends[b - 1]))) for a, b in zip(edges[:-1], edges[1:])]

    def synthesis(self, a, K):
        '''sum_n a_n exp(-i n RA) in every pixel, for a as (frequency, ring, n). Overwrites a.'''
        a *= self.shift(K)
        out = np.empty((a.shape[0], self.npix), dtype=complex)
        for (size, rings), pixels in zip(self.groups, self.pixels):
            part = a[:, rings]
            if size < 2 * K + 1:
                first = -K % size
                copies = -(-(first + 2 * K + 1) // size)
                folded = np.zeros((a.shape[0], len(rings), copies * size), dtype=complex)
                folded[:, :, first:first + 2 * K + 1] = part
                part = folded.reshape(a.shape[0], len(rings), copies, size).sum(axis=2)
            else:
                part = np.concatenate([part[:, :, K:], np.zeros(part.shape[:2] + (size - 2 * K - 1,)), part[:, :, :K]], axis=2)
            out[:, pixels] = sfft.fft(part, axis=2)
        return out

    def analysis(self, sky_map, K):
        '''The sum over the pixels of each ring of map exp(-i n RA), as (ring, n).'''
        return self.to_pixels(np.asarray(sky_map, dtype=complex))[self.bins(np.arange(-K, K + 1))] * self.shift(K)
