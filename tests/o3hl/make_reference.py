'''How the O3-HL test data and the reference results were made. The tests do not run this.

    python make_reference.py O3_HL_FOLDED_HDF5 NOTCH_LIST ORIGINAL_PYSTOCH_FOLDER

It cuts small bands (all 898 segments) out of the folded data, runs the ORIGINAL program of PyStoch-Main on
them, and keeps the arrays that it wrote. Do not make the references again with the new code.'''
import glob
import os
import pickle
import subprocess
import sys
import tempfile

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# band: lowest and highest frequency, and the spacing of the bins that are kept. 'wide' has one bin per Hz, so that a
# small file covers more than the 32 Hz over which the fast sums interpolate.
BANDS = {'low': (39.875, 40.25, 0.03125), 'mid': (394.5625, 394.8125, 0.03125), 'high': (1725.75, 1726.0, 0.03125),
         'wide': (1686.0, 1726.0, 1.0)}
CASES = {       # name: band, detectors, extra options of the original program
    'low': ('low', 'H1 L1', []), 'mid': ('mid', 'H1 L1', []), 'high': ('high', 'H1 L1', []),
    'wide': ('wide', 'H1 L1', []),
    'high_H1V1': ('high', 'H1 V1', []), 'low_L1K1': ('low', 'L1 K1', []),
    'mid_nbr': ('mid', 'H1 L1', ['nbr']),
    # other spectra: alpha = 2/3, and a curved H(f) from a file
    'low_alpha23': ('low', 'H1 L1', ['alpha23']), 'wide_alpha23': ('wide', 'H1 L1', ['alpha23']),
    'low_hf': ('low', 'H1 L1', ['hf']), 'wide_hf': ('wide', 'H1 L1', ['hf']),
    'mid_nbr_hf': ('mid', 'H1 L1', ['nbr', 'hf']),
}
SPECTRA = {'alpha23': 'alpha: 0.6666666666666666', 'hf': 'alpha: 3\nHf_file: {here}/Hf.txt'}
SKIP = ('inj_map', 'map_inj', 'f_rearrange')
PARAMETERS = '''[parameters]
nside: 4
lmax: 8
pixel: True
sph: {maps}
beam: {maps}
injection: {maps}
inj_map_path: {here}/injection.txt
nbr: {nbr}
raHr: 16.3
decDeg: -15.6
direction: ScoX1
f_min: {band[0]}
f_max: {band[1]}
{spectrum}
fRef: 25.0
multithreading: True
multi_threads: 2
output_map_location: ./out/
output_format: pickle
notching: True
notch_list: {here}/notches.txt
'''
FRAMESETS = '''[O3_HL]
path: {path}
total_frames: 898
process: True
ifo1: {ifo1}
ifo2: {ifo2}
deltaF: {band[2]}
fhigh: {band[1]}
flow: {band[0]}
winFactor: 0.5142857142857142
w1w2bar: 0.375
bias: 1.05
segDuration: 96
GPSStart: 1238239176
GPSEnd: 1238325288
'''


def write_inputs(folder, case):
    '''Make the folder that pystoch runs in. The tests use this too.'''
    band, ifos, extra = CASES[case]
    ifo1, ifo2 = ifos.split()
    frames = os.path.join(folder, 'frames')
    os.makedirs(frames)
    # the data of H1L1 are also used to test the geometry of the other detectors
    os.symlink(os.path.join(HERE, f'{band}.hdf5'), os.path.join(frames, f'{ifo1}{ifo2}_compressed.hdf5'))
    spectrum = next((SPECTRA[x] for x in extra if x in SPECTRA), 'alpha: 3').format(here=HERE)
    with open(os.path.join(folder, 'parameters.ini'), 'w') as f:
        f.write(PARAMETERS.format(spectrum=spectrum, maps='nbr' not in extra, nbr='nbr' in extra, band=BANDS[band], here=HERE))
    with open(os.path.join(folder, 'framesets.ini'), 'w') as f:
        f.write(FRAMESETS.format(path=frames, ifo1=ifo1, ifo2=ifo2, band=BANDS[band]))


def cut_data(data, notches):
    freqs = 20.0 + 0.03125 * np.arange(54593)
    with h5py.File(data, 'r') as f:
        for name, (low, high, step) in BANDS.items():
            a, b = np.searchsorted(freqs, [low, high])
            every = round(step / 0.03125)
            with h5py.File(os.path.join(HERE, f'{name}.hdf5'), 'w') as g:
                g['gps_times_mid'] = f['gps_times_mid'][:]
                for key in 'csd', 'sigma_sq_inv':
                    g.create_dataset(key, data=f[key][:, a:b + 1:every], compression='gzip', shuffle=True)
    with open(notches) as f, open(os.path.join(HERE, 'notches.txt'), 'w') as g:
        g.write(f.read())
    np.savetxt(os.path.join(HERE, 'injection.txt'), np.random.default_rng(1).random(12 * 4**2))

    # a rough table of a spectrum that rises, turns over and falls
    x = np.unique(np.append(np.geomspace(19, 1800, 57).round(2), 1800))
    H = 1e-3 * (x / 130)**(-7 / 3) * np.exp(-(x / 400)**1.2) * (1 + 0.5 * np.sin(5 * np.log(x)))
    np.savetxt(os.path.join(HERE, 'Hf.txt'), np.column_stack([x, H]))


def make_references(original, cases=CASES):
    # only os.getlogin() is replaced, because it needs a login terminal
    run = ("import os, runpy, sys; os.getlogin = lambda: 'test'; sys.path.insert(0, sys.argv[1]); "
           "p = sys.argv[1] + '/pystoch'; sys.argv = [p]; runpy.run_path(p, run_name='__main__')")
    for case in cases:
        with tempfile.TemporaryDirectory() as folder:
            write_inputs(folder, case)
            subprocess.run([sys.executable, '-c', run, original], cwd=folder, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            arrays = {}
            for file_name in glob.glob(f'{folder}/out/*.pkl'):
                basis = os.path.basename(file_name).split('_O3_HL')[0]
                with open(file_name, 'rb') as f:
                    for key, value in pickle.load(f).items():
                        if isinstance(value, (np.ndarray, list)) and key not in SKIP:
                            arrays[f'{basis}/{key}'] = np.asarray(value)
            np.savez_compressed(os.path.join(HERE, f'reference_{case}.npz'), **arrays)
            print(case, {k: v.shape for k, v in arrays.items()})


def main(data, notches, original):
    cut_data(data, notches)
    make_references(original)


if __name__ == '__main__':
    main(*sys.argv[1:])
