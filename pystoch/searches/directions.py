'''Narrowband search in one or more directions.'''
import numpy as np

from pystoch.rings import interpolation
from pystoch.searches.base import Search
from pystoch.seeds import seed_matrices

GROUP = 64          # sources that are calculated together


def narrowband_estimates(map_dirty, fisher_diag, deltaF, bias):
    '''Point estimate, error bar and SNR of a narrowband search for every frequency; 0 where there is no data.'''
    with np.errstate(divide='ignore', invalid='ignore'):
        estimate = np.nan_to_num(deltaF * np.real(map_dirty) / fisher_diag, nan=0.0, posinf=0.0, neginf=0.0)
        sigma = np.nan_to_num(deltaF * bias / np.sqrt(fisher_diag), nan=0.0, posinf=0.0, neginf=0.0)
        snr = np.nan_to_num(estimate / sigma, nan=0.0, posinf=0.0, neginf=0.0)
    return estimate, sigma, snr


class DirectionSearch(Search):
    '''All the sources share the data, which are loaded once. There is one output file for each source.'''
    def __init__(self, frameset, frame_param, parameters):
        super().__init__(frameset, frame_param, parameters)
        self.delay, self.response = seed_matrices(frameset.GPSmid, parameters, frame_param)     # (segment, source)

        self.second_file = parameters.output_format == 'pickle' and not parameters.source_list

    def maps(self):
        '''Dirty map and diagonal of the beam matrix as (frequency, source).'''
        number = self.response.shape[1]
        dirty, diagonal = np.zeros((len(self.freqs), number), dtype=complex), np.zeros((len(self.freqs), number))
        groups = [slice(i, min(i + GROUP, number)) for i in range(0, number, GROUP)]
        squared = self.response**2 * self.fisher_scale

        def work(b):
            nodes, factors = interpolation(self.freqs[b])
            data, parts = self.weighted_data(b), []
            for g in groups:
                gamma = np.stack([self.gamma_star(self.response[:, g], self.delay[:, g], f) for f in nodes], axis=1)    # (segment, node, source)
                sums = (data @ gamma.reshape(len(gamma), -1)).reshape(len(data), len(nodes), -1)
                parts.append(np.einsum('fks,fk->fs', sums, factors))
            self.put(dirty, 'map_dirty', b, np.hstack(parts))
            self.put(diagonal, 'fisher_diag', b, self.fs.sigma_sq_inv[b] @ squared * self.keep[b][:, None])
        self.parallel(work, self.smooth_blocks(), 'Narrowband')
        return dirty, diagonal

    def calculate(self, open_output):
        pp, fs, outputs = self.pp, self.fs, []
        dirty, diagonal = self.maps()
        for i, (name, ra, dec) in enumerate(pp.sources):
            m, d = dirty[:, i].copy(), diagonal[:, i].copy()
            estimate, sigma, snr = narrowband_estimates(m, d, self.fp.deltaF, self.fp.bias)
            data = {'ptEst': estimate, 'sig': sigma, 'map_snr': snr, 'map_dirty': m, 'fisher_diag': d, 'notch_array': fs.notch_array,
                    'f_actual': fs.notch_array * fs.f_all, 'direction': name, 'raHr': ra, 'decDeg': dec}
            out = open_output('Pixel_NBR', f'{name}_{pp.nside}' if pp.source_list else pp.nside)
            out.update(data)
            outputs.append(out)
            if self.second_file:
                # with pickle, a run for one direction has always written a second file, in the form of a map
                out = open_output('Pixel', pp.nside)
                out.update({**data, 'map_dirty_pix': m})
                outputs.append(out)
        return outputs

    def direct(self, f, data, H):
        return data @ self.gamma_star(self.response, self.delay, f) * H * self.map_scale

    def sample(self, outputs, ll):
        return [out['map_dirty'][ll] for out in outputs[::2 if self.second_file else 1]]
