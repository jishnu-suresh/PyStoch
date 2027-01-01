'''Time the pystoch program on the full band of the O3-HL folded data.

    python benchmarks/o3hl.py FOLDER_WITH_H1L1_compressed.hdf5 NOTCH_LIST [THREADS]

It prints the time of each whole run (loading, calculation, writing) and the largest memory it used.
The results are written to a temporary folder (up to 4 GB) and removed.'''
import os
import subprocess
import sys
import tempfile
import time

CASES = {
    'pixel, nside 16': ['--param_nside', '16'],
    'SpH, lmax 32': ['--param_pixel', 'no', '--param_sph', 'yes', '--param_lmax', '32'],
    'SpH and beam, lmax 32': ['--param_pixel', 'no', '--param_sph', 'yes', '--param_lmax', '32', '--param_beam', 'yes'],
    'pixel and beam, nside 8': ['--param_nside', '8', '--param_beam', 'yes'],
    'pixel and beam, nside 16': ['--param_nside', '16', '--param_beam', 'yes'],
    'the same, pickle': ['--param_nside', '16', '--param_beam', 'yes', '--param_output_format', 'pickle'],
    'one direction': ['--param_nbr', 'yes', '--param_raHr', '16.33', '--param_decDeg', '-15.64', '--param_direction', 'ScoX1'],
    '100 directions': ['--param_nbr', 'yes', '--param_source_list', 'sources.txt'],
}


def main(data, notches, threads='4'):
    for name, options in CASES.items():
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, 'parameters.ini'), 'w') as f:
                f.write(f'[parameters]\nnside: 16\npixel: True\nsph: False\nbeam: False\nf_min: 20\nf_max: 1726\nalpha: 3\n'
                        f'multi_threads: {threads}\noutput_map_location: ./out/\nnotching: True\nnotch_list: {os.path.abspath(notches)}\n')
            with open(os.path.join(folder, 'framesets.ini'), 'w') as f:
                f.write(f'[O3_HL]\npath: {os.path.abspath(data)}\ntotal_frames: 898\nprocess: True\nifo1: H1\nifo2: L1\ndeltaF: 0.03125\n'
                        'fhigh: 1726.0\nflow: 20.0\nwinFactor: 0.5142857142857142\nw1w2bar: 0.375\nbias: 1.05\nsegDuration: 96\n'
                        'GPSStart: 1238239176\nGPSEnd: 1238325288\n')
            with open(os.path.join(folder, 'sources.txt'), 'w') as f:
                f.writelines(f'source{i} {0.24 * i:.2f} {1.7 * i - 85:.1f}\n' for i in range(100))
            start = time.time()
            code = ('import resource, sys; from pystoch.cli.make_maps import main; main(); '
                    'print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e9)')
            out = subprocess.run([sys.executable, '-c', code, *options], cwd=folder, check=True, capture_output=True, text=True).stdout
            print(f'{name:26s} {time.time() - start:6.1f} s   {float(out.split()[-1]):.1f} GB', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
