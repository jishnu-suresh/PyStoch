'''pystoch: make the maps of all the framesets in framesets.ini. The work is done by pystoch.pipeline.run().'''
import argparse
import os
import signal
import sys

from pystoch._logging import error_logger, setup_logging
from pystoch._terminal import ascii_art
from pystoch.parameters import PystochParam
from pystoch.pipeline import run


def str2bool(v):
    '''Convert string to boolean'''
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'Boolean value expected, got {v} instead.')


def build_parser():
    parser = argparse.ArgumentParser(prog='pystoch', description='Make the maps of the framesets in framesets.ini. '
                                     'The parameters are in the parameter file; the --param options win over it.')
    parser.add_argument('--param_file', default=os.path.join('.', 'parameters.ini'), help='parameter file (default: ./parameters.ini)')
    parser.add_argument('--datasets', nargs='*', default=[], help='framesets to process (default: those with process: True)')
    parser.add_argument('--output_prefix', default='', help='prefix for the names of the output files')
    parser.add_argument('--log_file', default='', help='log file (default: the screen)')
    parser.add_argument('--err_file', default='pystoch.err', help='error file')
    for key, (_, kind, _, text) in PystochParam.FIELDS.items():
        parser.add_argument(f'--param_{key}', type=str2bool if kind is bool else kind, help=text)
    return parser


def main():
    signal.signal(signal.SIGINT, lambda *_: sys.exit('\nKeyboard interrupt received. Exiting...'))
    if '--help' in sys.argv or '-h' in sys.argv:
        ascii_art()
    args = build_parser().parse_args()
    setup_logging(args.log_file, args.err_file)

    # a parameter file among the datasets is an old way to choose it
    for item in [d for d in args.datasets if d.endswith('.ini')]:
        args.param_file = item
        args.datasets.remove(item)

    overrides = {key: getattr(args, f'param_{key}') for key in PystochParam.FIELDS if getattr(args, f'param_{key}') is not None}
    try:
        run(args.param_file, args.datasets, prefix=args.output_prefix, **overrides)
    except ValueError as e:                 # something is wrong with the input
        error_logger.error(e)
        sys.exit(f'ERROR: {e}')
    except RuntimeError as e:               # the details are in the error file
        sys.exit(f'ERROR: {e}. See {args.err_file}.')


if __name__ == '__main__':
    main()
