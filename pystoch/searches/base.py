'''What all the searches have in common: weights, blocks of frequencies, threads, and the order of the results.'''
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from pystoch._terminal import ENDC, TCYAN
from pystoch.detectors import light_travel_time
from pystoch.folded_data import read_bin
from pystoch.rings import NODES, TWO_PI

BAR = '{l_bar}' + TCYAN + '{bar}' + ENDC + '{r_bar}'


class Search:
    '''A search fills output files: run(open_output) calls open_output(basis, label) for each of them and returns them.

    A subclass has::

        calculate(open_output)        make the outputs, and fill them with put()
        direct(f, data, H)            some values of the maps at one frequency, straight from the definition; data is
                                      csd / sigma^2 of all the segments
        sample(out, ll)               the same values from the output, for bin ll

    The order of the frequencies never depends on the threads. Nothing is appended or joined: every block carries the
    place of its bins, and put() writes the values to that place. run() then checks that every bin that is not notched
    was written exactly once, and compares a few bins with direct(), which takes its data from the file by frequency.'''
    def __init__(self, frameset, frame_param, parameters):
        self.fs, self.fp, self.pp = frameset, frame_param, parameters
        self.freqs = np.asarray(frameset.f_all, dtype=float)
        self.keep = np.asarray(frameset.notch_array, dtype=bool)
        self.n_thread = max(1, parameters.threads)
        self.travel_time = light_travel_time(frame_param.ifo1, frame_param.ifo2)
        self.map_scale = frame_param.segDuration * frameset.norm_map
        self.fisher_scale = frame_param.segDuration**2 * frameset.norm_fisher
        self.map_weight = self.map_scale * frameset.H_f * self.keep
        self.fisher_weight = self.fisher_scale * frameset.H_f**2 * self.keep
        self.written, self.lock, self.checks = {}, threading.Lock(), {}

    def run(self, open_output):
        with threadpool_limits(self.n_thread):          # healpy and the BLAS library would take all the processors
            outputs = self.calculate(open_output)
            self.check_written()
            self.check_values(outputs)
        return outputs

    # ------------------------------------------------------------------ blocks and threads
    def blocks(self, size):
        '''Ranges of neighbouring bins, without the ranges where everything is notched.'''
        out = [slice(i, min(i + size, len(self.freqs))) for i in range(0, len(self.freqs), size)]
        return [b for b in out if self.keep[b].any()]

    def smooth_blocks(self):
        '''Blocks in which gamma* can be interpolated.'''
        return self.blocks(max(NODES, int(1 / (np.pi * self.travel_time) / self.fp.deltaF)))

    def parallel(self, function, blocks, label):
        '''Run function(block) for all the blocks with n_thread threads, each with one BLAS thread.'''
        bar = tqdm(total=sum(b.stop - b.start for b in blocks), unit='f_bin(s)', leave=False, desc=label, mininterval=0.5, bar_format=BAR)
        with threadpool_limits(1, user_api='blas'), ThreadPoolExecutor(self.n_thread, initializer=self.limit_openmp) as pool, bar:
            for b, _ in zip(blocks, pool.map(function, blocks)):
                bar.update(b.stop - b.start)

    def limit_openmp(self):
        '''The OpenMP threads of healpy, which are set for each Python thread separately.'''
        threadpool_limits(self.n_thread, user_api='openmp')

    # ------------------------------------------------------------------ results and their order
    def put(self, array, name, b, values):
        '''Write the values of the bins b to their place in the array.'''
        if values.shape != (b.stop - b.start,) + array.shape[1:]:
            raise RuntimeError(f'{name}: {values.shape} does not fit the bins {b.start} to {b.stop}')
        array[b] = values
        with self.lock:
            self.written.setdefault(name, np.zeros(len(self.freqs), dtype=int))[b] += 1

    def check_written(self):
        for name, count in self.written.items():
            wrong = np.flatnonzero((count != 1) & self.keep)
            if wrong.size:
                raise RuntimeError(f'{name}: {wrong.size} frequency bins were not written exactly once, the first at {self.freqs[wrong[0]]} Hz')

    def check_values(self, outputs, number=16, limit=1e-6):
        '''Compare 16 bins, spread over the band, of the finished maps with the definition, to be sure that they are at the right frequency.'''
        kept = np.flatnonzero(self.keep)
        if kept.size:
            kept = np.unique(kept[np.linspace(0, len(kept) - 1, number).astype(int)])
        largest = 0.0
        for ll in kept:
            f = self.freqs[ll]
            csd, weight = read_bin(self.fp, f)
            direct = np.ravel(self.direct(f, csd * weight, self.fs.spectrum(np.array([f]))[0]))
            found = np.ravel(self.sample(outputs, ll))
            difference, scale = abs(found - direct).max(), abs(direct).max()
            if not difference <= limit * scale:
                raise RuntimeError(f'The map at {f} Hz does not agree with the direct calculation from the data at that frequency')
            largest = max(largest, difference / scale if scale else 0.0)
        self.checks = {'every bin written exactly once': True, 'bins compared with the direct calculation': len(kept),
                       'largest relative difference': float(largest)}

    # ------------------------------------------------------------------ helpers of the sums
    def weighted_data(self, b):
        return self.fs.csd[b] * self.fs.sigma_sq_inv[b] * self.map_weight[b][:, None]

    def weighted_noise(self, b):
        return self.fs.sigma_sq_inv[b] * self.fisher_weight[b][:, None]

    @staticmethod
    def gamma_star(response, delay, f):
        return response * np.exp(-1j * TWO_PI * f * delay)
