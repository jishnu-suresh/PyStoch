'''Maps in the spherical harmonic (SpH) basis.'''
import threading

import numpy as np
from astropy.units.si import sday

from pystoch.rings import TWO_PI, interpolation
from pystoch.searches.base import Search
from pystoch.sph import complex_getlm, complex_map2alm, parity_mask, part_alm

healpy_lock = threading.Lock()          # healpy has its own threads


class HarmonicSearch(Search):
    '''Dirty maps and injected maps as (frequency, lm), and the broadband beam matrix.'''
    def __init__(self, frameset, frame_param, parameters):
        super().__init__(frameset, frame_param, parameters)
        self.m_all = complex_getlm(parameters.lmax)[1]
        # the other segments are rotations of the first
        self.delay, self.response = (np.ravel(x) for x in frameset.seed(0))
        self.angle = TWO_PI / float(sday.si.scale) * np.ravel(frameset.GPSmid - frameset.GPSmid[0])

    def calculate(self, open_output):
        pp, shape, out = self.pp, (len(self.freqs), len(self.m_all)), open_output('SpH', self.pp.lmax)
        out['f_actual'] = self.fs.notch_array * self.fs.f_all
        dirty = out.array('map_dirty_sph', shape, complex)
        if pp.injection:
            out['map_inj'] = pp.inj_map
        beam = self.sums(dirty, out.array('map_inj_mat_sph', shape, complex) if pp.injection else None)
        if beam is not None:
            out['fisher_full_sph'] = beam
        return [out]

    def direct(self, f, data, H):
        alm = complex_map2alm(self.gamma_star(self.response, self.delay, f), self.pp.lmax)
        return part_alm(alm * (data @ np.exp(-1j * np.outer(self.angle, self.m_all))))[0] * H * self.map_scale

    def sample(self, outputs, ll):
        return outputs[0]['map_dirty_sph'][ll]

    def sums(self, dirty, injected):
        '''Fill the dirty and the injected maps, as (frequency, lm), and return the beam matrix (None if not asked).'''
        pp, lmax = self.pp, self.pp.lmax
        m_all, nlm, response, delay = self.m_all, len(self.m_all), self.response, self.delay
        ms = range(-lmax, lmax + 1)
        starts = np.searchsorted(m_all, ms)
        parts = [slice(i, j) for i, j in zip(starts, np.append(starts[1:], nlm))]       # the lm of each m
        waves = np.exp(-1j * np.outer(self.angle, np.arange(-2 * lmax, 2 * lmax + 1)))       # for all m - m'

        fisher = np.zeros((nlm, nlm), dtype=complex) if pp.beam else None
        locks = [threading.Lock() for _ in parts]
        if pp.injection:
            source = complex_map2alm(pp.inj_map, lmax)
            difference = np.subtract.outer(ms, ms) + 2 * lmax

        def work(b):
            nodes, factors = interpolation(self.freqs[b])
            node_alm = np.empty((len(nodes), nlm), dtype=complex)       # gamma* at the first segment
            for i, f in enumerate(nodes):
                gamma_star = self.gamma_star(response, delay, f)
                with healpy_lock:
                    node_alm[i] = complex_map2alm(gamma_star, lmax)
            alm = factors @ node_alm
            data = self.weighted_data(b) @ waves[:, lmax:3 * lmax + 1]
            self.put(dirty, 'map_dirty_sph', b, part_alm(alm * data[:, m_all + lmax])[0])
            if not (pp.beam or pp.injection):
                return
            sums = self.weighted_noise(b) @ waves        # (frequency, m - m')
            if pp.injection:
                source_m = np.add.reduceat(alm.conj() * source, starts, axis=1)
                signal = np.array([sums[i][difference] @ source_m[i] for i in range(len(alm))])
                self.put(injected, 'map_inj_mat_sph', b, alm * signal[:, m_all + lmax])
            if pp.beam:
                pairs = (factors[:, :, None] * factors[:, None, :]).reshape(len(factors), -1)
                sums = (pairs.T @ sums).reshape(len(nodes), len(nodes), -1)
                left, right = node_alm.T.copy(), node_alm.conj()
                for i, rows in enumerate(parts):
                    row = [(left[rows] @ sums[:, :, i - k + 2 * lmax]) @ right[:, parts[k]] for k in range(i + 1)]
                    with locks[i]:
                        fisher[rows, :rows.stop] += np.hstack(row)

        self.parallel(work, self.smooth_blocks(), 'SpH')
        if pp.beam:
            for rows in parts:
                fisher[:rows.start, rows] = fisher[rows, :rows.start].conj().T
            fisher *= parity_mask(lmax)
        return fisher
