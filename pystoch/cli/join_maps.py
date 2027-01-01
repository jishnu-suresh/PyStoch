'''join_maps: join the results of many jobs that had one part of the band each (part: 3/10). See pystoch.parts.'''
import argparse
import sys

from pystoch._logging import setup_logging
from pystoch.parts import join


def main():
    parser = argparse.ArgumentParser(prog='join_maps', description='Join the results of all the parts of a run, for example: '
                                     'join_maps output/*part*of10*. The order of the files does not matter.')
    parser.add_argument('files', nargs='+', help='the files of all the parts; summaries (json) and parameters (ini) are left out')
    parser.add_argument('--folder', help='folder for the result (default: that of the parts)')
    args = parser.parse_args()
    setup_logging()
    try:
        join(args.files, args.folder)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f'ERROR: {e}')


if __name__ == '__main__':
    main()
