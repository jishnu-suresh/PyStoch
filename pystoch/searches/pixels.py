'''Maps in the pixel basis.'''
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from scipy import fft as sfft
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from pystoch.detectors import combined_antenna_response_t_delay, gmst_calculate
from pystoch.rings import TWO_PI, Rings, interpolation
from pystoch.searches.base import BAR, Search

BLOCK = 1500000                         # size of the work arrays; they should fit in the cache


class PixelSearch(Search):
    '''Dirty maps, injected maps, the diagonal of the beam matrix for every frequency, and the broadband beam matrix.'''
    def __init__(self, frameset, frame_param, parameters):
        super().__init__(frameset, frame_param, parameters)
        self.gmst = np.mod(gmst_calculate(np.ravel(frameset.GPSmid)), TWO_PI)
        self.rings = Rings(parameters.nside, frame_param.ifo1, frame_param.ifo2, parameters.GW_polarization)
        self.chosen = np.unique(np.linspace(0, self.rings.npix - 1, 24).astype(int))      # pixels for direct()

    def calculate(self, open_output):
        pp, shape, out = self.pp, (len(self.freqs), self.rings.npix), open_output('Pixel', self.pp.nside)
        out['notch_array'] = self.fs.notch_array
        if pp.beam:         # before the long calculation, because it needs the most space on the disk
            matrix = out.array('fisher_full_pix', (shape[1], shape[1]), complex)
        self.maps(out.array('map_dirty_pix', shape, complex))
        self.diagonal(out.array('fisher_diag', shape, float))
        if pp.injection:
            out['map_inj'] = pp.inj_map
            self.injection(out.array('map_inj_mat_pix', shape, complex))
        if pp.beam:
            self.beam(matrix)
        return [out]

    def direct(self, f, data, H):
        response, delay = combined_antenna_response_t_delay(
            self.fp.ifo1, self.fp.ifo2, self.fs.GPSmid.reshape(-1, 1), *self.rings.directions(self.chosen), GW_polarization=self.pp.GW_polarization)
        return data @ self.gamma_star(response, delay, f).reshape(len(data), -1) * H * self.map_scale

    def sample(self, outputs, ll):
        return outputs[0]['map_dirty_pix'][ll][self.chosen]

    # ------------------------------------------------------------------ the sums
    def small_blocks(self, arrays=1):
        K = self.rings.order(self.freqs[-1])
        return self.blocks(int(np.clip(BLOCK / arrays / (self.rings.nring * 2 * K), 4, 128)))

    def times(self, K):
        '''exp(i n GMST) as (segment, n), for n from -K to K.'''
        return self.rings.cached('times', K, lambda K: np.exp(1j * np.outer(self.gmst, np.arange(-K, K + 1))))

    def maps(self, out):
        '''The dirty map for every frequency, as (frequency, pixel).'''

        def work(b):
            K = self.rings.order(self.freqs[b][-1])
            data = self.weighted_data(b) @ self.times(K)
            c = self.rings.waves(self.freqs[b], K)
            c *= data[:, None, :]
            self.put(out, 'map_dirty_pix', b, self.rings.synthesis(c, K))
        self.parallel(work, self.small_blocks(), 'Pixel maps')
        return out

    def injection(self, out):
        '''The dirty map that the injected sky would give, as (frequency, pixel).'''
        def sky(K):
            return self.rings.analysis(self.pp.inj_map, K)

        def work(b):
            K = self.rings.order(self.freqs[b][-1])
            c, times = self.rings.waves(self.freqs[b], K), self.times(K)
            signal = np.einsum('frn,rn->fn', c, self.rings.cached('sky', K, sky)) @ times.T
            # conjugated here and at the end, because the beam matrix has gamma in its rows
            c *= ((signal.conj() * self.weighted_noise(b)) @ times)[:, None, :]
            self.put(out, 'map_inj_mat_pix', b, self.rings.synthesis(c, K).conj())
        self.parallel(work, self.small_blocks(2), 'Pixel injection')
        return out

    def diagonal(self, out):
        '''Diagonal of the beam matrix for every frequency, as (frequency, pixel), without H(f).

        The squared antenna response has only waves up to n = 8, whatever the frequency.'''
        rings = self.rings
        response = rings.response(16)[0]
        n = np.arange(-8, 9)
        waves = np.zeros((rings.nring, 33), dtype=complex)
        waves[:, n + 16] = sfft.fft(response**2, axis=1)[:, n] / response.shape[1]
        sky = rings.synthesis(np.einsum('rn,nk->krn', waves, np.eye(33)[:, n + 16]), 16)            # (n, pixel)
        sky = np.vstack([sky.real, sky.imag])
        times = np.exp(1j * np.outer(self.gmst, n))
        times = np.hstack([times.real, -times.imag]) * self.fisher_scale

        def work(b):
            self.put(out, 'fisher_diag', b, ((self.fs.sigma_sq_inv[b] * self.keep[b][:, None]) @ times) @ sky)
        self.parallel(work, self.blocks(256), 'Diagonal of the beam matrix')

    def beam(self, out):
        '''The beam matrix, summed over the frequencies.

        It is built up in the Fourier bins of the rings, where each wave n has one place per ring, and goes to the pixels
        with FFTs at the end. The FFTs of the rows stay inside a ring. So a few rings can be finished and written on their
        own, and a matrix that does not fit in beam_memory is made in such pieces.'''
        npix, in_memory = self.rings.npix, isinstance(out, np.ndarray)
        pieces = self.rings.pieces(npix if in_memory else int(self.pp.beam_memory * 1e9 / (16 * npix)))
        blocks = self.smooth_blocks()
        with threadpool_limits(1, user_api='blas'), ThreadPoolExecutor(self.n_thread) as pool, \
                tqdm(total=len(pieces) * len(blocks), unit='block', leave=False, desc='Pixel beam matrix', bar_format=BAR) as bar:
            for rings, pixels in pieces:
                piece = out[pixels] if in_memory else np.zeros((pixels.stop - pixels.start, npix), dtype=complex)
                self.beam_piece(piece, rings, blocks, pool, bar)
                if not in_memory:
                    out[pixels] = piece

    def beam_piece(self, total, chosen, blocks, pool, bar):
        '''The rows of the beam matrix for the pixels of some rings. total starts with zeros.'''
        rings, npix = self.rings, self.rings.npix
        locks = [threading.Lock() for _ in range(16)]
        ring_numbers = np.arange(rings.nring)[chosen]
        first = rings.start[ring_numbers[0]]

        def prepare(b):
            '''Waves at the nodes, and the sums over the segments and frequencies of the weights.'''
            nodes, factors = interpolation(self.freqs[b])
            K = rings.order(nodes.max())
            c = rings.waves(nodes, K) * rings.shift(K)
            size = np.abs(c).max(axis=(0, 1))
            n = np.flatnonzero(size > 1e-16 * size.max())
            n = np.arange(n[0], n[-1] + 1)
            c, n = c[:, :, n], n - K
            reach = len(n) - 1
            pairs = (factors[:, :, None] * factors[:, None, :]).reshape(len(factors), -1)
            sums = (pairs.T @ self.weighted_noise(b)) @ np.exp(1j * np.outer(self.gmst, np.arange(-reach, reach + 1)))
            sums = sums.T.reshape(-1, len(nodes), len(nodes))                   # (n' - n, node, node)
            return n, c, c.transpose(2, 0, 1).copy(), sums, rings.fold(n), rings.bins(n)

        def add_row(block, i):
            '''Add all the terms with wave n[i] on the left.'''
            n, c, by_wave, sums, fold, place = block
            reach = len(n) - 1
            right = sums[reach - i:2 * reach - i + 1] @ by_wave          # (n', node, ring)
            right = (fold @ right.transpose(2, 0, 1).reshape(-1, right.shape[1])).T     # (node, Fourier bin)
            term = c[:, chosen, i].conj().T @ right
            # neighbouring rings go to neighbouring rows, so that threads seldom wait for each other
            for lock, part in zip(locks, np.array_split(ring_numbers, len(locks))):
                if part.size:
                    with lock:
                        total[place[part, i] - first] += term[part - ring_numbers[0]]

        for b in blocks:
            block = prepare(b)
            list(pool.map(partial(add_row, block), range(len(block[0]))))
            bar.update()

        def columns(part):
            total[part] = rings.to_pixels(total[part])

        def rows(part):
            total[:, part] = rings.to_pixels(total[:, part].T.conj(), chosen).T.conj()
        list(pool.map(columns, [slice(i, i + 256) for i in range(0, len(total), 256)]))
        list(pool.map(rows, [slice(i, i + 256) for i in range(0, npix, 256)]))
