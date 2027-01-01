'''convert_frames: put the gwf frames of each frameset in one hdf5 file, which pystoch reads.'''
import argparse
import configparser
import os
import sys
import time

import h5py
import numpy as np
from gwpy.timeseries import TimeSeriesDict
from tqdm import tqdm

from pystoch._logging import error_logger, info_logger, setup_logging
from pystoch.cli.read_frames import find_frames


def read_ini_file(file_path):
    config = configparser.ConfigParser()
    if not config.read(file_path):
        error_logger.error(f'File not found: {file_path}')
        sys.exit(f'ERROR: file not found: {file_path}')
    return config


def frame_reader(ifo1, ifo2, parameters):
    '''Function that gives the csd, 1 / sigma^2 and the GPS time of a gwf file.'''
    def option(name, default):
        return parameters.get('parameters', name, fallback=default)
    pair, psd = ifo1 + ifo2, option('psd_channel', 'AdjacentPSD')
    real, imaginary, gps = (f'{pair}:{x}' for x in (option('csd_channel_real', 'ReCSD'), option('csd_channel_imaginary', 'ImCSD'), 'GPStime'))
    combined = parameters.getboolean('parameters', 'psd_combined', fallback=False)
    psds = [f'{pair}:{psd}'] if combined else [f'{ifo1}:{psd}', f'{ifo2}:{psd}']

    def read(file_name):
        data = TimeSeriesDict.read(file_name, [real, imaginary, *psds, gps])
        weight = data[psds[0]].value if combined else np.reciprocal(data[psds[0]].value * data[psds[1]].value)
        return data[real].value + 1j * data[imaginary].value, weight, data[gps].value
    return read


def convert(frameset, parameters):
    '''Write the hdf5 file of one frameset (a section of framesets.ini).'''
    folder = frameset.get('path')
    files, ifo1, ifo2 = find_frames(folder)
    if not files:
        print(f'WARNING: there are no frames in {folder}')
        return
    target = os.path.join(folder, f'{ifo1}{ifo2}_compressed.hdf5')
    if os.path.exists(target):
        info_logger.info(f'{target} already exists.')
        return

    start, read = time.time(), frame_reader(ifo1, ifo2, parameters)
    half = frameset.getfloat('segDuration') / 2.0
    # an interrupted run must not leave a file that looks complete
    with h5py.File(target + '.part', 'w') as out:
        for i, file_name in enumerate(tqdm(files, desc=frameset.name, unit='frame', leave=False)):
            csd, weight, gps = read(file_name)
            for key, value in (('csd', csd), ('sigma_sq_inv', weight), ('gps_times_mid', gps + half)):
                if i == 0:
                    out.create_dataset(key, shape=(len(files),) + value.shape, dtype=value.dtype)
                out[key][i] = value
    os.replace(target + '.part', target)
    info_logger.info(f'{target}: {len(files)} frames in {time.time() - start:.0f} s')


def build_parser():
    parser = argparse.ArgumentParser(prog='convert_frames', description='Convert the gwf frames of the framesets in framesets.ini to hdf5.')
    parser.add_argument('--param_file', default='./parameters.ini', help='parameter file (default: ./parameters.ini)')
    parser.add_argument('--datasets', nargs='*', default=None, help='framesets to convert (default: those with process: True)')
    parser.add_argument('--log_file', default='', help='log file (default: the screen)')
    parser.add_argument('--err_file', default='convertframe.err', help='error file')
    return parser


def main():
    args = build_parser().parse_args()
    setup_logging(args.log_file, args.err_file)
    parameters, framesets = read_ini_file(args.param_file), read_ini_file('./framesets.ini')
    names = args.datasets
    if names is None:
        names = [name for name in framesets.sections() if framesets.getboolean(name, 'process')]
    for name in names:
        if framesets.has_section(name):
            convert(framesets[name], parameters)
        else:
            print(f'WARNING: {name} is not in framesets.ini')


if __name__ == '__main__':
    main()
