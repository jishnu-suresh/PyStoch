'''pystoch_check: compare the fast sums with the direct calculation on your own data.

Run it where you run pystoch. It keeps a few frequency bins, spread over the band, and notches the others, so
that the maps, the injections and the beam matrix can all be compared. Differences up to about 1e-9 are the
rounding error of the sidereal time in the direct calculation.'''
import argparse
import sys

import numpy as np

from pystoch.frameset import FramesetIntermediates
from pystoch.output import PickleOutput
from pystoch.parameters import FramesetParam, PystochParam
from pystoch.reference import calculate_fisher_diag, calculate_maps
from pystoch.searches import make_searches

# name in the output: name in the direct calculation
MAPS = {'map_dirty_pix': 'map_dirty_f_pix', 'map_inj_mat_pix': 'map_inj_f_pix', 'map_dirty_sph': 'map_dirty_f_sph', 'map_inj_mat_sph': 'map_inj_f_sph'}
MATRICES = {'fisher_full_pix': 'fisher_f_pix', 'fisher_full_sph': 'fisher_f_sph'}


def compare(frameset, frame_param, parameters, bins=4):
    '''Largest difference divided by the largest value, for each result; and the frequencies that were used.'''
    kept = np.flatnonzero(frameset.notch_array)
    kept = np.unique(kept[np.linspace(0, len(kept) - 1, bins).astype(int)])
    frameset.notch_array = np.isin(np.arange(frameset.f_size), kept)
    direct = [calculate_maps(ll, frameset.f_all[ll], frameset, frame_param, parameters) for ll in kept]
    pairs = {}
    for search in make_searches(frameset, frame_param, parameters):
        outputs = search.run(lambda basis, label: PickleOutput())
        if parameters.nbr:
            pairs['map_dirty'] = np.array([search.sample(outputs, ll) for ll in kept]), np.array([np.atleast_1d(d.map_dirty_f_pix) for d in direct])
            continue
        fast = outputs[0]
        for name, key in MAPS.items():
            # the direct calculation makes injections only together with the beam matrix
            if name in fast and (parameters.beam or 'inj' not in name):
                pairs[name] = fast[name][kept], np.array([getattr(d, key) for d in direct])
        for name, key in MATRICES.items():
            if name in fast and parameters.beam:
                pairs[name] = fast[name], sum(getattr(d, key) for d in direct)
        if 'fisher_diag' in fast:
            pairs['fisher_diag'] = fast['fisher_diag'][kept], calculate_fisher_diag(frameset, frame_param)[kept]
    return {name: abs(new - old).max() / abs(old).max() for name, (new, old) in pairs.items()}, [float(frameset.f_all[ll]) for ll in kept]


def main():
    parser = argparse.ArgumentParser(prog='pystoch_check', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', help='name of the frameset in framesets.ini')
    parser.add_argument('--param_file', default='./parameters.ini')
    parser.add_argument('--bins', type=int, default=4, help='number of frequency bins (default: 4)')
    parser.add_argument('--limit', type=float, default=1e-9, help='largest allowed relative difference')
    args = parser.parse_args()
    try:
        parameters, frame_param = PystochParam(args.param_file), FramesetParam('./framesets.ini', args.dataset)
        differences, freqs = compare(FramesetIntermediates(frame_param, parameters), frame_param, parameters, args.bins)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f'ERROR: {e}')
    print('Frequencies (Hz):', freqs, '\nLargest difference / largest value:')
    for name, value in differences.items():
        print(f'  {name:16s} {value:.1e}')
    good = max(differences.values()) < args.limit
    print('OK' if good else 'DIFFERENT')
    sys.exit(not good)


if __name__ == '__main__':
    main()
