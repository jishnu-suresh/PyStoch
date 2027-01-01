'''Joining the results of many jobs that had one part of the band each (the parameter part, for example part: 3/10).

The place of every frequency comes from the numbers inside the files: the number of the part and the frequencies. The names of
the files, their order and the times at which the jobs finished do not matter.'''
import os
import re

import numpy as np

from pystoch import __version__
from pystoch._logging import info_logger
from pystoch.combine import MATRICES, add_matrices
from pystoch.output import CONTENTS, OUTPUTS, free_version, load_results, steps, write_summary
from pystoch.pipeline import band_summary, loudest

PER_FREQUENCY = {name for name, (axes, _) in CONTENTS.items() if axes[0] == 'frequency'} | {'f_rearrange'}
# these may be different in each job
OF_THE_JOB = {'part', 'path', 'output_map_path', 'multi_thread', 'n_thread', 'beam_memory', 'user', 'computer', 'datetime',
              'run_duration', 'run_duration(cpu)', 'pystoch_version', 'process', 'sources'}


class Part:
    '''What is needed to know where a file belongs. The maps stay in the file.'''
    def __init__(self, file_name):
        with load_results(file_name) as results:
            if not results.data.get('part'):
                raise ValueError(f'{file_name} is not from a run with the parameter part')
            self.file_name = file_name
            self.number, self.parts = (int(x) for x in results['part'].split('/'))
            self.freqs, self.deltaF = np.array(results['f_all']), results['deltaF']
            self.format, self.precision = results['output_format'], results['precision']
            self.arrays = {name: np.shape(results[name])[int(name in PER_FREQUENCY):] for name in results if np.ndim(results[name])}
            self.numbers = {name: np.array(results[name]) for name in self.arrays if name not in PER_FREQUENCY and name not in MATRICES}
            self.values = {name: value for name, value in results.items() if name not in self.arrays and name not in OF_THE_JOB and value is not None}
            self.version, self.duration = results['pystoch_version'], results['run_duration(cpu)']
        kind = 'SpH' if 'map_dirty_sph' in self.arrays else 'NBR' if 'map_snr' in self.arrays else 'Pixel'
        self.result = (str(self.values['frameset_name']), kind, str(self.values.get('direction', '')))


def check_parts(parts):
    '''Sort the parts of one result, and raise an error if they are not one run over the whole band.'''
    parts = sorted(parts, key=lambda part: part.number)
    first, label = parts[0], ' '.join(parts[0].result).strip()
    for part in parts[1:]:
        different = [name for name in {**first.values, **part.values} if str(first.values.get(name)) != str(part.values.get(name))]
        different += [name for name in {**first.arrays, **part.arrays} if first.arrays.get(name) != part.arrays.get(name)]
        different += [name for name in first.numbers if name not in different and not np.array_equal(first.numbers[name], part.numbers[name])]
        different += ['number of parts'] * (part.parts != first.parts)
        if different:
            raise ValueError(f'{first.file_name} and {part.file_name} are not from the same run. Different: {", ".join(different)}')
    for one, two in zip(parts[:-1], parts[1:]):
        if one.number == two.number:
            raise ValueError(f'{label}: {one.file_name} and {two.file_name} are both part {one.number}. Give only one of them')
    missing = sorted(set(range(1, first.parts + 1)) - {part.number for part in parts})
    if missing:
        raise ValueError(f'{label}: of {first.parts} parts these are missing: {", ".join(map(str, missing))}')
    freqs = np.concatenate([part.freqs for part in parts])
    wrong = np.flatnonzero(abs(np.diff(freqs) - first.deltaF) > 1e-6 * first.deltaF)
    if wrong.size:
        raise ValueError(f'{label}: the frequencies have a gap or an overlap after {freqs[wrong[0]]} Hz')
    if len({part.version for part in parts}) > 1:
        info_logger.warning(f'{label}: the parts are from different versions of PyStoch')
    return parts, freqs


def join_arrays(parts, freqs, out):
    '''Write every frequency to its place, and compare some of them with the parts afterwards.'''
    first, written = parts[0], np.zeros(len(freqs), dtype=int)
    names = [name for name in first.arrays if name in PER_FREQUENCY]
    large = [name for name in names if first.arrays[name]]
    for name in large:
        with load_results(first.file_name) as results:
            out.array(name, (len(freqs),) + first.arrays[name], complex if np.iscomplexobj(results[name][:1]) else float)
    small = {name: [] for name in names if name not in large}
    for part in parts:
        start = int(round((part.freqs[0] - freqs[0]) / part.deltaF))
        with load_results(part.file_name) as results:
            for name in large:
                for b in steps(results[name].shape):
                    out[name][start + b.start:start + b.stop] = results[name][b]
            for name, values in small.items():
                values.append(np.asarray(results[name]))
        written[start:start + len(part.freqs)] += 1
    if not (written == 1).all():
        raise RuntimeError('a frequency was not written exactly once')
    out.update({name: np.concatenate(values) for name, values in small.items()})
    for name in first.numbers:
        out[name] = first.numbers[name]
    for name in first.arrays:
        if name in MATRICES:
            add_matrices([part.file_name for part in parts], name, out)
    check_order(parts, out, names)


def check_order(parts, out, names):
    '''Look up the first, middle and last frequency of each part in the finished output.'''
    found = np.array(out['f_all'])
    for part in parts:
        with load_results(part.file_name) as results:
            for i in {0, len(part.freqs) // 2, len(part.freqs) - 1}:
                place = int(np.argmin(abs(found - part.freqs[i])))
                for name in names:
                    if not np.array_equal(out[name][place], results[name][i]):
                        raise RuntimeError(f'{name} at {part.freqs[i]} Hz is not that of {part.file_name}')


def join(file_names, folder=None):
    '''Join the results of all the parts of a run. Returns the names of the new files.

    file_names   the files of all the parts, in any order. They can be of several framesets, bases and sources; each
                 gives one file. Summaries (json) and parameters (ini) are left out.
    folder       for the results; by default that of the parts. The parts are not deleted.'''
    groups, ends = {}, tuple(end for _, end in OUTPUTS.values())
    for file_name in sorted({os.path.abspath(name) for name in file_names if str(name).endswith(ends)}):
        part = Part(file_name)
        groups.setdefault(part.result, []).append(part)
    if not groups:
        raise ValueError('No files to join.')
    checked = [check_parts(parts) for parts in groups.values()]          # everything, before the first is written
    joined = []
    for parts, freqs in checked:
        first = parts[0]
        kind, end = OUTPUTS[first.format]
        where = folder or os.path.dirname(first.file_name)
        os.makedirs(where, exist_ok=True)
        name = re.sub(r'_part\d+of\d+(_v\d+)?$', '', os.path.splitext(os.path.basename(first.file_name))[0])

        def names(version, where=where, name=name, end=end):
            return [os.path.join(where, f'{name}{version}.{end}'), os.path.join(where, f'Summary_{name}{version}.json')]
        out = kind(names('')[0], first.precision)
        try:
            join_arrays(parts, freqs, out)
            run = {'joined_parts': first.parts, 'pystoch_version': __version__, 'run_duration(cpu)': float(sum(part.duration for part in parts))}
            out.update({key: value for key, value in {**first.values, **run}.items() if key not in out})
            kept = out['notch_array' if 'notch_array' in out else 'f_actual'][:]        # f_actual is 0 in notched bins
            summary = {**run, 'band': band_summary(freqs, np.count_nonzero(kept)), 'parameters': first.values,
                       'parts': [os.path.basename(part.file_name) for part in parts]}
            if first.result[1] == 'NBR':
                summary['sources'] = loudest([out])
            result, summary_name = names(free_version(names))
            out.close(result)
        except BaseException:
            out.discard()
            raise
        write_summary(summary_name, {**summary, 'files': [os.path.basename(result)]})
        info_logger.info(f'Written: {result}, {len(freqs)} bins from {freqs[0]} Hz to {freqs[-1]} Hz in {first.parts} parts')
        joined.append(result)
    return joined
