'''The whole calculation: from the parameters to the files with the results. run() does all of it.'''
import configparser
import getpass
import os
import time

import numpy as np

from pystoch import __version__
from pystoch._logging import error_logger, info_logger
from pystoch.combine import check_baselines, combine
from pystoch.detectors import display_time
from pystoch.frameset import FramesetIntermediates
from pystoch.output import OUTPUTS, free_version, load_results, write_summary
from pystoch.parameters import FramesetParam, PystochParam
from pystoch.searches import make_searches

FRAMESETS_FILE = os.path.join('.', 'framesets.ini')


def user_name():
    try:
        return getpass.getuser()        # os.getlogin() fails in batch jobs
    except Exception:
        return 'unknown'


def write_final_parameters(parameters, framesets, datasets):
    '''Keep the parameters of the run next to the results.'''
    config = configparser.ConfigParser(interpolation=None)
    config['Run_Parameters'] = {k: str(v) for k, v in vars(parameters).items()}
    for name in datasets:
        config[name] = dict(framesets[name])
    with open(os.path.join(parameters.output_map_path, f'run_parameters{parameters.part_label}.ini'), 'w') as f:
        config.write(f)


class OutputFiles:
    '''The output files of one frameset, or of the joint maps. They get their names only when all is well.

    A file that is already there is never replaced: if there is one from the same day, all the new ones get _v2 (or _v3 ...).'''
    def __init__(self, name, parameters, prefix=''):
        self.parameters, self.files, self.names = parameters, [], []
        self.kind, self.end = OUTPUTS[parameters.output_format]
        polarization = '' if parameters.GW_polarization == 'T' else f'_{parameters.GW_polarization}'
        self.pattern = os.path.join(parameters.output_map_path, f'{prefix}{{}}_{name}{polarization}_{{}}_{time.strftime("%d%m%Y")}{parameters.part_label}{{}}.{{}}')
        self.start, self.start_cpu = time.time(), time.process_time()

    def open(self, basis, label):
        self.names.append((basis, label, self.end))
        self.files.append(self.kind(self.pattern.format(basis, label, '', self.end), self.parameters.precision))
        return self.files[-1]

    def finish(self, info, summary):
        '''Add what all the files have in common, close them, and write the summary.'''
        parameters = {key: value for key, value in vars(self.parameters).items() if key != 'sources'}
        run = {'user': user_name(), 'computer': os.uname()[1], 'datetime': time.strftime('date: %d/%m/%Y, time: %Hhr %Mmin %Ssec'),
               'run_duration': time.time() - self.start, 'run_duration(cpu)': time.process_time() - self.start_cpu, 'pystoch_version': __version__}
        basis = 'NBR' if parameters['nbr'] else '_'.join(['Pixel'] * parameters['pixel'] + ['SpH'] * parameters['sph'])
        size = parameters['lmax'] if basis == 'SpH' else parameters['nside']

        def names(version):
            return [self.pattern.format(*name[:2], version, name[2]) for name in [*self.names, ('Summary', f'{basis}_{size}', 'json')]]
        *file_names, summary_name = names(free_version(names))
        common = {**parameters, **info, **run}
        for out, file_name in zip(self.files, file_names):
            out.update({key: value for key, value in common.items() if key not in out})
            out.close(file_name)
            info_logger.info(f'Written: {file_name}')
        parameters.pop('inj_map', None)
        write_summary(summary_name, {**run, **summary, 'files': sorted({os.path.basename(name) for name in file_names}), 'parameters': parameters})
        info_logger.info(f'Written: {summary_name}')

    def discard(self):
        for out in self.files:
            out.discard()


def loudest(outputs):
    '''The largest absolute SNR of each source, for the summary.'''
    sources = {}
    for out in outputs:
        if 'map_snr' in out:
            snr = np.asarray(out['map_snr'][:])
            i = int(np.argmax(abs(snr)))
            sources[out['direction']] = {'raHr': out['raHr'], 'decDeg': out['decDeg'], 'loudest SNR': float(snr[i]), 'at frequency': float(out['f_all'][i])}
    return sources


def process_dataset(frame_param, parameters, prefix=''):
    '''Calculate and write the maps of one frameset. Returns the names of the files.'''
    files = OutputFiles(frame_param.frameset_name, parameters, prefix)
    frameset = FramesetIntermediates(frame_param, parameters)
    kept = np.count_nonzero(frameset.notch_array)
    info_logger.info(f'*** {frame_param.frameset_name}: {frame_param.ifo1}{frame_param.ifo2}, {frame_param.total_frames} segments of {frame_param.segDuration} seconds, '
                     f'{frameset.f_size} frequency bins from {frameset.f_all[0]} Hz to {frameset.f_all[-1]} Hz, {frameset.f_size - kept} notched')
    summary = {'frameset': vars(frame_param), 'band': band_summary(frameset.f_all, kept), 'checks': {}}
    try:
        for search in make_searches(frameset, frame_param, parameters):
            search.run(files.open)
            summary['checks'][type(search).__name__] = search.checks
        duration = time.time() - files.start
        info_logger.info(f'Calculation done in {duration:.1f} s ({display_time(duration) or "under a second"}), '
                         f'{1000 * duration / max(1, kept):.2f} ms per bin. The order of the frequencies was checked.')
        frequencies = {'f_all': np.array(frameset.f_all), 'f_rearrange': list(frameset.f_all)}
        for out in files.files:
            out['f_all'] = frequencies['f_all']
        if parameters.nbr:
            summary['sources'] = loudest(files.files)
        files.finish({**vars(frame_param), **frequencies}, summary)
    except BaseException:
        files.discard()
        raise
    return [out.file_name for out in files.files]


def band_summary(freqs, kept):
    return {'lowest frequency (Hz)': float(freqs[0]), 'highest frequency (Hz)': float(freqs[-1]), 'bins': len(freqs), 'bins notched': int(len(freqs) - kept)}


def process_joint(frame_params, results, parameters, prefix=''):
    '''Write the joint maps of several framesets. results has the list of files of each frameset. Returns the names of the files.'''
    datasets = [fp.frameset_name for fp in frame_params]
    pairs = '-'.join(fp.ifo1 + fp.ifo2 for fp in frame_params)
    files = OutputFiles(f'joint_{pairs}', parameters, prefix)
    info_logger.info(f'*** Joint maps of {", ".join(datasets)}')
    try:
        for same in zip(*results):              # the files of the same kind, one for each frameset
            with load_results(same[0]) as first:
                source = {key: first[key] for key in ('direction', 'raHr', 'decDeg') if parameters.nbr}
                basis = 'Pixel_NBR' if parameters.nbr and 'map_dirty_pix' not in first else 'Pixel' if 'fisher_diag' in first else 'SpH'
            size = parameters.lmax if basis == 'SpH' else parameters.nside
            out = files.open(basis, f"{source['direction']}_{size}" if parameters.nbr and parameters.source_list else size)
            combine(same, out)
            out.update(source)
        summary = {'framesets': {fp.frameset_name: vars(fp) for fp in frame_params},
                   'band': band_summary(out['f_all'][:], np.count_nonzero(out['notch_array'][:]))}
        if parameters.nbr:
            summary['sources'] = loudest(files.files)
        files.finish({'frameset_name': ', '.join(datasets)}, summary)
    except BaseException:
        files.discard()
        raise
    return [out.file_name for out in files.files]


def select_datasets(asked, framesets):
    if not asked:
        return [name for name in framesets.sections() if framesets.getboolean(name, 'process')]
    for name in asked:
        if not framesets.has_section(name):
            info_logger.warning(f'Dataset not found: {name}')
    return [name for name in asked if framesets.has_section(name)]


def run(parameters='parameters.ini', datasets=None, framesets_file=FRAMESETS_FILE, prefix='', **overrides):
    '''Make the maps of the framesets, like the program pystoch. Returns the names of the files with the results.

    parameters       the name of a parameter file, or a PystochParam
    datasets         names of framesets; by default those with process: True
    framesets_file   the file that read_frames made
    prefix           for the names of the files
    overrides        parameters that win over the file, for example nside=16, alpha=2/3; the names are in PystochParam.FIELDS

    A problem raises an error, and then there is no result file for that frameset.'''
    if not isinstance(parameters, PystochParam):
        parameters = PystochParam(parameters, overrides, info_logger=info_logger)
    elif overrides:
        raise ValueError('Parameters can be overridden only together with a parameter file.')
    framesets = configparser.ConfigParser()
    if not framesets.read(framesets_file):
        raise ValueError(f'{framesets_file} not found. Run read_frames first.')
    datasets = select_datasets([datasets] if isinstance(datasets, str) else datasets, framesets)
    if not datasets:
        raise ValueError('No frameset to process.')
    if parameters.combine_baselines:
        for warning in check_baselines([FramesetParam(framesets_file, name) for name in datasets], parameters):
            info_logger.warning(warning)

    os.makedirs(parameters.output_map_path, exist_ok=True)
    write_final_parameters(parameters, framesets, datasets)
    info_logger.info(f'Framesets: {datasets}. Threads: {parameters.threads}.')
    info_logger.info(f'pixel = {parameters.pixel} (nside {parameters.nside}), sph = {parameters.sph} (lmax {parameters.lmax}), '
                     f'beam = {parameters.beam}, nbr = {parameters.nbr}, injection = {parameters.injection}')
    results, name = [], ''
    try:
        for name in datasets:
            results.append(process_dataset(FramesetParam(framesets_file, name), parameters, prefix))
        if parameters.combine_baselines:
            name = 'the joint maps'
            results.append(process_joint([FramesetParam(framesets_file, name) for name in datasets], results, parameters, prefix))
    except Exception as e:
        error_logger.error(f'Failed to process {name}', exc_info=True)
        raise RuntimeError(f'failed to process {name}: {e}') from e
    info_logger.info('Everything finished successfully.')
    return [file_name for names in results for file_name in names]
