'''The joint result of several baselines.

The noise of different baselines is independent for weak signals, so their log-likelihoods add up: the joint dirty map is the
sum of the dirty maps, and the joint beam matrix is the sum of the beam matrices. Each of them has its noise weights already.'''
import numpy as np

from pystoch.folded_data import band
from pystoch.output import load_results, steps
from pystoch.searches.directions import narrowband_estimates

MAPS = ('map_dirty_pix', 'map_inj_mat_pix', 'fisher_diag', 'map_dirty_sph', 'map_inj_mat_sph', 'map_dirty')     # for every frequency
MATRICES = ('fisher_full_pix', 'fisher_full_sph')


def check_baselines(frame_params, parameters):
    '''Raise an error if the framesets cannot be combined. Returns warnings.'''
    if len(frame_params) < 2:
        raise ValueError('combine_baselines needs at least two framesets')
    first, warnings, seen = frame_params[0], [], {}
    grids = []
    for fp in frame_params:
        freqs, place = band(parameters, fp)
        grids.append(freqs[place])
        if grids[-1].shape != grids[0].shape or not np.allclose(grids[-1], grids[0], rtol=0, atol=1e-6 * first.deltaF):
            raise ValueError(f'{first.frameset_name} and {fp.frameset_name} do not have the same frequencies. '
                             'Set f_min and f_max to a band that both have; deltaF must be the same')
        pair = frozenset((fp.ifo1, fp.ifo2))
        if pair in seen:
            if fp.path == seen[pair].path:
                raise ValueError(f'{seen[pair].frameset_name} and {fp.frameset_name} are the same data')
            warnings.append(f'{seen[pair].frameset_name} and {fp.frameset_name} have the same detectors. '
                            'Combine them only if they are from different times, or the same data count twice.')
        seen[pair] = fp
    return warnings


def add_matrices(file_names, name, out):
    '''Write the sum of a beam matrix over the files to the output, some rows at a time.'''
    with load_results(file_names[0]) as first:
        shape, in_file = first[name].shape, first.file is not None
    target = out.array(name, shape, complex)
    for rows in steps(shape) if in_file else [slice(None)]:
        total = 0.0
        for file_name in file_names:
            with load_results(file_name) as results:
                if results[name].shape != shape:
                    raise RuntimeError(f'{name} in {file_name} has another size than in {file_names[0]}')
                total = total + results[name][rows]
        target[rows] = total


def combine(file_names, out):
    '''Add up the result files of several baselines, one file at a time, into the output out.'''
    baselines, bias = [], 0.0
    for number, file_name in enumerate(file_names):
        with load_results(file_name) as results:
            if number == 0:
                freqs, kept = np.array(results['f_all']), np.zeros(len(results['f_all']), dtype=bool)
                for name in MAPS:
                    if name in results:
                        kind = complex if np.iscomplexobj(results[name][:1]) else float
                        out.array(name, results[name].shape, kind)
                matrices = [name for name in MATRICES if name in results]
            if not np.array_equal(freqs, results['f_all']):
                raise RuntimeError(f'{file_name} has other frequencies than {file_names[0]}')
            for name in MAPS:
                if name in results:
                    for b in steps(results[name].shape):
                        out[name][b] = out[name][b] + results[name][b]
            if 'ptEst' in results:
                bias = bias + results['bias']**2 * results['fisher_diag'][:]
            if 'notch_array' in results:
                kept |= np.array(results['notch_array'])
            else:
                kept |= np.array(results['f_actual']) > 0
            baselines.append(f"{results['ifo1']}{results['ifo2']}")
            narrowband, deltaF = 'ptEst' in results, results['deltaF']
    for name in matrices:
        add_matrices(file_names, name, out)
    out.update({'f_all': freqs, 'notch_array': kept, 'f_actual': kept * freqs, 'baselines': ', '.join(baselines), 'deltaF': deltaF})
    if narrowband:
        total = out['fisher_diag'][:]
        # the bias factors of the baselines are averaged with their weights in the variance
        with np.errstate(divide='ignore', invalid='ignore'):
            bias = np.sqrt(np.where(total > 0, bias / total, 1.0))
        out.update(narrowband_estimates(out['map_dirty'][:], total, deltaF, bias))
