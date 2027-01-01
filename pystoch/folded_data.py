'''Reading the folded data from the hdf5 file that convert_frames makes.'''
import threading
from collections import OrderedDict

import h5py
import numpy as np

from pystoch._logging import info_logger


def frame_file(frame_param):
    return f'{frame_param.path}/{frame_param.ifo1}{frame_param.ifo2}_compressed.hdf5'


def band(parameters, frame_param):
    '''All the frequencies in the frames, and the range of bins from f_min to f_max, or of one part of it. 0 means the edge of the available band.'''
    freqs = np.arange(frame_param.flow, frame_param.fhigh + frame_param.deltaF / 2.0, frame_param.deltaF)
    f_min = frame_param.flow if parameters.f_min == 0 else parameters.f_min
    f_max = frame_param.fhigh if parameters.f_max == 0 else parameters.f_max
    used = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if used.size < 2:
        raise ValueError(f'Fewer than two frequency bins between {f_min} Hz and {f_max} Hz')
    number, parts = getattr(parameters, 'part_numbers', (1, 1))
    # the same edges in every job, so that each bin is in one part only
    edges = [int(used[0]) + used.size * i // parts for i in range(parts + 1)]
    if used.size < 2 * parts:
        raise ValueError(f'{parts} parts are too many for {used.size} frequency bins: each needs at least two')
    return freqs, slice(edges[number - 1], edges[number])


class FoldedArray:
    '''One array of the folded data as (frequency, segment). Only the part that is in use is in the memory.

    The file has (segment, frequency). array[100:200] and array[100] give the bins as NumPy arrays. CHUNK bins are read
    at a time, and the last KEEP chunks are kept, because the threads work on neighbouring blocks.'''
    CHUNK, KEEP = 4096, 2

    def __init__(self, file_name, key, place):
        self.file_name, self.key, self.first = file_name, key, place.start
        with h5py.File(file_name, 'r') as f:
            self.shape, self.dtype = (place.stop - place.start, f[key].shape[0]), f[key].dtype
        self.chunks, self.lock = OrderedDict(), threading.Lock()

    def _chunk(self, i):
        with self.lock:
            if i not in self.chunks:
                while len(self.chunks) >= self.KEEP:
                    self.chunks.popitem(last=False)
                start = i * self.CHUNK
                stop = min(start + self.CHUNK, self.shape[0])
                with h5py.File(self.file_name, 'r') as f:
                    self.chunks[i] = np.ascontiguousarray(f[self.key][:, self.first + start:self.first + stop].T)
            self.chunks.move_to_end(i)
            return self.chunks[i]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, bins):
        if not isinstance(bins, slice):
            i, place = divmod(range(self.shape[0])[bins], self.CHUNK)
            return self._chunk(i)[place]
        start, stop, step = bins.indices(self.shape[0])
        if step != 1:
            raise IndexError('only ranges without a step')
        if stop <= start:
            return np.empty((0, self.shape[1]), dtype=self.dtype)
        parts = []
        for i in range(start // self.CHUNK, (stop - 1) // self.CHUNK + 1):
            offset = i * self.CHUNK
            parts.append(self._chunk(i)[max(start - offset, 0):stop - offset])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)


def load_frame_data(parameters, frame_param, dataset):
    '''GPS times, frequencies, and the CSD and inverse variance as (frequency, segment), from f_min to f_max.

    The last two are read in pieces, when they are used.'''
    name = frame_file(frame_param)
    freqs, place = band(parameters, frame_param)
    info_logger.info(f'Data from {freqs[place][0]} Hz to {freqs[place][-1]} Hz in {name}')
    try:
        with h5py.File(name, 'r') as frames:
            if frames['csd'].shape[1] != freqs.size:
                raise ValueError(f"{name} has {frames['csd'].shape[1]} bins, but flow, fhigh and deltaF of frameset '{dataset}' give {freqs.size}")
            gps_mid = frames['gps_times_mid'][:]
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Compressed frame file not found for frameset '{dataset}': {name}. "
                                "Did you run convert_frames first?") from exc
    return gps_mid, list(freqs[place]), FoldedArray(name, 'csd', place), FoldedArray(name, 'sigma_sq_inv', place)


def read_bin(frame_param, f):
    '''CSD and inverse variance of all the segments at one frequency, straight from the file.'''
    with h5py.File(frame_file(frame_param), 'r') as frames:
        place = int(round((f - frame_param.flow) / frame_param.deltaF))
        return frames['csd'][:, place], frames['sigma_sq_inv'][:, place]
