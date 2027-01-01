'''read_frames: find the framesets (folders with folded gwf frames) and write their parameters to framesets.ini.'''
import argparse
import configparser
import filecmp
import glob
import os
import shutil
import sys

import numpy as np
from gwpy.timeseries import TimeSeriesDict

from pystoch._logging import error_logger, info_logger, setup_logging
from pystoch.output import free_version, part_name

FRAMESETS_FILE = './framesets.ini'

CHANNELS = ('deltaF', 'fhigh', 'flow', 'foldedSegmentDuration', 'GPStime', 'winFactor', 'w1w2bar', 'bias')


def find_frames(folder):
    '''The gwf files of a folder in the order of time, and the two detectors from the name of the first.'''
    files = sorted(glob.glob(os.path.join(glob.escape(folder), '*.gwf')))
    if not files:
        return files, None, None
    baseline = os.path.basename(files[0]).split('_')[1]
    return files, baseline[:2], baseline[2:]


def read_parameters(folder):
    '''The section of framesets.ini for one folder, or None if it has no frames.'''
    files, ifo1, ifo2 = find_frames(folder)
    if not files:
        return None
    names = [f'{ifo1}{ifo2}:{channel}' for channel in CHANNELS]
    data = TimeSeriesDict.read(files[0], names)
    # the channels are arrays with one number; NumPy no longer turns those into a number by itself
    value = {channel: np.ravel(data[name].value)[0] for channel, name in zip(CHANNELS, names)}
    start, duration = value['GPStime'], value['foldedSegmentDuration']
    return {
        'path': folder, 'total_frames': len(files), 'process': True, 'ifo1': ifo1, 'ifo2': ifo2,
        **{key: float(value[key]) for key in ('deltaF', 'fhigh', 'flow', 'winFactor', 'w1w2bar', 'bias')},
        'segDuration': int(duration), 'GPSStart': int(start), 'GPSEnd': int(start + duration * len(files)),
    }


def keep_old(file_name, new):
    '''Keep a copy of framesets.ini, which may have been edited, if the new one is different.'''
    if not os.path.exists(file_name) or filecmp.cmp(file_name, new, shallow=False):
        return
    stem, end = os.path.splitext(file_name)
    old = f"{stem}_old{free_version(lambda version: [f'{stem}_old{version}{end}'])}{end}"
    shutil.copy2(file_name, old)
    print(f'The {file_name} that was here is now {old}. Copy your changes from it if you had edited it.')


def build_parser():
    parser = argparse.ArgumentParser(prog='read_frames', description='Look for framesets under frames_location and write framesets.ini.')
    parser.add_argument('--param_file', default='./parameters.ini', help='parameter file (default: ./parameters.ini)')
    parser.add_argument('--log_file', default='', help='log file (default: the screen)')
    parser.add_argument('--err_file', default='readframe.err', help='error file')
    return parser


def main():
    args = build_parser().parse_args()
    setup_logging(args.log_file, args.err_file)
    config = configparser.ConfigParser()
    if not config.read(args.param_file):
        error_logger.error(f'Parameter file not found: {args.param_file}')
        sys.exit(f'ERROR: parameter file not found: {args.param_file}')

    with open(part_name(FRAMESETS_FILE), 'w') as out:
        for root, folders, _ in os.walk(config.get('parameters', 'frames_location'), topdown=False):
            for name in folders:
                folder = os.path.join(root, name)
                try:
                    section = read_parameters(folder)
                except Exception as e:
                    error_logger.error(f'{folder} is not in framesets.ini', exc_info=True)
                    print(f'WARNING: {folder} is not in framesets.ini: {e}')
                    continue
                if section is None:
                    info_logger.info(f'There are no frames in {folder}')
                    continue
                out.write(f'[{name}]\n' + ''.join(f'{key}: {value}\n' for key, value in section.items()) + '\n')
                info_logger.info(f'{folder}: {section}')
    keep_old(FRAMESETS_FILE, part_name(FRAMESETS_FILE))
    os.replace(part_name(FRAMESETS_FILE), FRAMESETS_FILE)
    print('Frame list prepared. Check framesets.ini (and edit it if needed) before running PyStoch.')


if __name__ == '__main__':
    main()
