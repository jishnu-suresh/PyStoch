'''The files with the results, written as hdf5 or pickle, load_results() to read both in the same way, and the JSON summary.'''
import json
import os
import pickle
import shutil
from collections.abc import Mapping

import h5py
import numpy as np


def part_name(file_name):
    '''The name of a file that is not complete. Two runs at the same time have different ones.'''
    return f'{file_name}.{os.getpid()}.part'


def free_version(names):
    ''''' if none of the files exists, or the first of '_v2', '_v3' ... that is free for all of them. names(version) gives the files.'''
    version, number = '', 1
    while any(os.path.exists(name) for name in names(version)):
        number += 1
        version = f'_v{number}'
    return version


def steps(shape, size=2.5e8):
    '''Ranges of rows of a large array, each with about 250 MB in double precision.'''
    rows = max(1, int(size / (16 * np.prod(shape[1:], dtype=float))))
    return [slice(i, min(i + rows, shape[0])) for i in range(0, shape[0], rows)]


SINGLE = {complex: np.complex64, float: np.float32}

# name: (axes, contents)
CONTENTS = {
    'f_all': (('frequency',), 'frequencies in Hz'),
    'notch_array': (('frequency',), 'False where the bin is notched'),
    'f_actual': (('frequency',), 'frequencies in Hz, 0 where the bin is notched'),
    'map_dirty_pix': (('frequency', 'pixel'), 'dirty map'),
    'fisher_diag': (('frequency', 'pixel'), 'diagonal of the beam matrix for every frequency, without H(f)'),
    'fisher_full_pix': (('pixel', 'pixel'), 'beam matrix, summed over the frequencies'),
    'map_inj_mat_pix': (('frequency', 'pixel'), 'dirty map of the injected sky'),
    'map_dirty_sph': (('frequency', 'lm'), 'dirty map; order of l and m: complex_getlm(lmax)'),
    'fisher_full_sph': (('lm', 'lm'), 'beam matrix, summed over the frequencies'),
    'map_inj_mat_sph': (('frequency', 'lm'), 'dirty map of the injected sky'),
    'map_inj': (('pixel',), 'injected sky'),
    'ptEst': (('frequency',), 'point estimate'),
    'sig': (('frequency',), 'error bar'),
    'map_snr': (('frequency',), 'signal-to-noise ratio'),
    'map_dirty': (('frequency',), 'dirty map in the direction of the source'),
}


class ScaledArray:
    '''An array of an hdf5 file in single precision, with a factor for each frequency.

    The maps are in units of 1 / PSD^2 and reach values beyond 1e38, which single precision cannot hold. So each frequency
    is divided by a power of 2. Reading gives double precision values again, with about 7 digits.'''
    def __init__(self, data, scale):
        self.data, self.scale = data, scale
        self.shape, self.ndim, self.attrs = data.shape, data.ndim, data.attrs
        self.dtype = np.dtype(complex if data.dtype.kind == 'c' else float)

    def __len__(self):
        return self.shape[0]

    def __setitem__(self, bins, values):
        largest = abs(values).max(axis=1)
        scale = np.exp2(np.floor(np.log2(np.where(largest > 0, largest, 1.0))))
        self.data[bins], self.scale[bins] = values / scale[:, None], scale

    def __getitem__(self, key):
        rows = key[0] if isinstance(key, tuple) else key
        values, scale = self.data[key].astype(self.dtype), self.scale[rows]
        return values * (scale.reshape(scale.shape + (1,) * (values.ndim - 1)) if np.ndim(scale) else scale)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)


class PickleOutput(dict):
    '''Results that are kept in the memory, and written by close(). Without a file name they are only kept.'''
    def __init__(self, file_name=None, precision='double'):
        super().__init__()
        if precision == 'single':
            raise ValueError('precision: single needs output_format: hdf5')
        self.file_name = file_name

    def array(self, name, shape, dtype):
        '''A new array of zeros, to be filled in pieces.'''
        self[name] = np.zeros(shape, dtype=dtype)
        return self[name]

    def close(self, file_name=None):
        '''Write the file, with another name if one is given.'''
        self.file_name = file_name or self.file_name
        if self.file_name:
            part = part_name(self.file_name)
            with open(part, 'wb') as f:
                pickle.dump(dict(self), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(part, self.file_name)

    def discard(self):
        self.clear()


class Hdf5Output:
    '''Results that go to the file piece by piece, so that the large arrays are never in the memory as a whole.

    Arrays are datasets, and the rest are attributes. The file gets its name when it is complete.'''
    def __init__(self, file_name, precision='double'):
        self.file_name, self.precision, self.scaled = file_name, precision, {}
        self.part, self.planned = part_name(file_name), 0
        self.file = h5py.File(self.part, 'w')

    def array(self, name, shape, dtype):
        '''A new array of zeros, to be filled in pieces. Only maps can be in single precision, not the beam matrices.'''
        single = self.precision == 'single' and len(shape) == 2 and CONTENTS[name][0][0] == 'frequency'
        self.planned += np.prod(shape, dtype=float) * np.dtype(SINGLE[dtype] if single else dtype).itemsize
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(self.part))).free + os.path.getsize(self.part)
        if self.planned > free:
            raise ValueError(f'{self.file_name} needs {self.planned / 1e9:.1f} GB, but only {free / 1e9:.1f} GB are free on the disk')
        self.file.create_dataset(name, shape=shape, dtype=SINGLE[dtype] if single else dtype)        # zeros where nothing is written
        self._explain(name)
        if single:
            self.file.create_dataset(name + '_scale', data=np.ones(shape[0]))
            self.file[name].attrs['scale'] = f'multiply each frequency by {name}_scale'
            self.scaled[name] = ScaledArray(self.file[name], self.file[name + '_scale'])
        return self[name]

    def _explain(self, name):
        if name in CONTENTS:
            axes, text = CONTENTS[name]
            self.file[name].attrs['axes'] = ', '.join(axes[:self.file[name].ndim])
            self.file[name].attrs['contents'] = text

    def __contains__(self, name):
        return name in self.file or name in self.file.attrs

    def __getitem__(self, name):
        if name in self.scaled:
            return self.scaled[name]
        return self.file[name] if name in self.file else self.file.attrs[name]

    def __setitem__(self, name, value):
        if isinstance(value, (np.ndarray, list)):
            self.file.create_dataset(name, data=value)
            self._explain(name)
        elif value is not None:
            self.file.attrs[name] = value

    def update(self, values):
        for name, value in values.items():
            self[name] = value

    def close(self, file_name=None):
        '''Complete the file, with another name if one is given.'''
        self.file_name = file_name or self.file_name
        self.file.close()
        os.replace(self.part, self.file_name)

    def discard(self):
        self.file.close()
        if os.path.exists(self.part):
            os.remove(self.part)


OUTPUTS = {'pickle': (PickleOutput, 'pkl'), 'hdf5': (Hdf5Output, 'hdf5')}


class Results(Mapping):
    '''The contents of a result file, by name: results['map_dirty_pix'], results['nside'].

    It is the same for pickle and hdf5 files. Large arrays of an hdf5 file are read only when you take (a part of) them:
    results['map_dirty_pix'][100:200] reads 100 frequencies.'''
    def __init__(self, file_name):
        self.file_name, self.file = file_name, None
        if h5py.is_hdf5(file_name):
            self.file = h5py.File(file_name, 'r')
            self.data = dict(self.file.attrs)
            for name in self.file:
                if name + '_scale' in self.file:
                    self.data[name] = ScaledArray(self.file[name], self.file[name + '_scale'])
                elif not (name.endswith('_scale') and name[:-6] in self.file):
                    self.data[name] = self.file[name] if self.file[name].ndim > 1 else self.file[name][()]
        else:
            with open(file_name, 'rb') as f:
                self.data = pickle.load(f)

    def __getitem__(self, name):
        if name not in self.data:
            raise KeyError(f'{name} is not in {self.file_name}. It has: {", ".join(sorted(self.data))}')
        return self.data[name]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __contains__(self, name):
        return name in self.data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.file is not None:
            self.file.close()

    def broadband(self, name='map_dirty_pix', f_min=0.0, f_max=np.inf):
        '''Sum of a map over the frequencies from f_min to f_max, a few at a time.'''
        freqs, array = np.asarray(self['f_all']), self[name]
        if np.shape(array)[0] != len(freqs):
            raise ValueError(f'{name} is not a map for every frequency')
        used = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
        total = np.zeros(array.shape[1:], dtype=array.dtype)
        if used.size:
            for b in steps((used[-1] + 1 - used[0],) + np.shape(array)[1:]):
                total = total + array[used[0] + b.start:used[0] + b.stop].sum(axis=0)
        return total

    def describe(self):
        '''Print the arrays with their axes and contents.'''
        for name, (axes, text) in CONTENTS.items():
            if name in self.data:
                shape = np.shape(self.data[name])
                print(f'{name:16s} {" x ".join(f"{n} {a}" for n, a in zip(shape, axes)):28s} {text}')


def load_results(file_name):
    '''Open a result file of pystoch, pickle or hdf5. Pickle files can run code: open only those you trust.'''
    return Results(file_name)


def write_summary(file_name, summary):
    '''Write a short description of a run as JSON, to be read or searched without opening the maps.'''
    def plain(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f'{type(value)} cannot be written as JSON')
    with open(file_name, 'w') as f:
        json.dump(summary, f, indent=2, default=plain)
        f.write('\n')
