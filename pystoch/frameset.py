'''The data of a frameset, with the normalizations and weights for the maps.'''
from functools import cached_property

import healpy as hp
import numpy as np
from astropy.units.si import sday

from pystoch.folded_data import load_frame_data
from pystoch.seeds import seed_matrices
from pystoch.spectrum import make_notch_array, spectral_index
from pystoch.sph import complex_getlm


class FramesetIntermediates:
    '''The data of a frameset, with the normalizations and weights for the maps.'''
    def __init__(self, frame_param, pystoch_param):
        self.frame_param, self.pystoch_param = frame_param, pystoch_param
        self.GPSmid, self.f_all, self.csd, self.sigma_sq_inv = load_frame_data(
            pystoch_param, frame_param, frame_param.frameset_name)

        self.norm_map = frame_param.deltaF * frame_param.winFactor * 2.0
        self.norm_fisher = frame_param.deltaF * frame_param.winFactor / frame_param.segDuration
        self.H_f = self.spectrum(np.array(self.f_all))
        self.notch_array = make_notch_array(self.f_all, pystoch_param.notching, pystoch_param.notch_list)
        self.f_size = np.size(self.f_all)
        self.sph_map_size = (pystoch_param.lmax + 1)**2
        self.pix_map_size = hp.nside2npix(pystoch_param.nside)

    def spectrum(self, freqs):
        '''H(f) at any frequencies.'''
        if self.pystoch_param.numerical_Hf:
            return spectral_index(freqs, np.loadtxt(self.pystoch_param.Hf_file))
        return np.power(freqs / self.pystoch_param.fRef, self.pystoch_param.alpha - 3)

    def seed(self, segment):
        '''Time delay and antenna response of every pixel for one segment.'''
        return seed_matrices(self.GPSmid[segment], self.pystoch_param, self.frame_param)

    # The seeds of all the segments take a lot of memory. Only the narrowband search and
    # calculate_maps() need them, so they are made when they are asked for.
    @cached_property
    def _seeds(self):
        return seed_matrices(self.GPSmid, self.pystoch_param, self.frame_param)

    @property
    def t_delay(self):
        return self._seeds[0]

    @property
    def combined_antenna_response(self):
        return self._seeds[1]

    @cached_property
    def sph_phase_neg(self):
        m_all = complex_getlm(self.pystoch_param.lmax)[1]
        return np.exp(-1j * (2 * np.pi / float(sday.si.scale)) * m_all * (self.GPSmid - self.GPSmid[0]))
