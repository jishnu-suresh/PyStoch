'''The beam matrix in pieces, and a band that is split over many jobs.'''
import glob
import importlib.util
import json
import os
import random
import re
import shutil

import numpy as np
import pytest

import pystoch
from pystoch import output, parts
from pystoch.parts import PER_FREQUENCY
from pystoch.rings import Rings

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'o3hl')
spec = importlib.util.spec_from_file_location('make_reference', os.path.join(DATA, 'make_reference.py'))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
OFF = {'sph': False, 'injection': False, 'beam': False}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    reference.write_inputs(str(tmp_path), 'mid')
    monkeypatch.chdir(tmp_path)
    return tmp_path


def split(number, order=None, **options):
    '''Run all the parts, in any order, and return the files.'''
    files = []
    for i in order or range(1, number + 1):
        files += pystoch.run('parameters.ini', part=f'{i}/{number}', **options)
    return files


def same(one, two, limit=1e-12):
    '''Compare all the arrays of two files.'''
    with pystoch.load_results(one) as a, pystoch.load_results(two) as b:
        arrays = [name for name in a if np.ndim(a[name])]
        assert arrays and set(arrays) == {name for name in b if np.ndim(b[name])}
        for name in arrays:
            x, y = np.asarray(a[name]), np.asarray(b[name])
            assert x.shape == y.shape and x.dtype == y.dtype, name
            # each frequency by itself, because the values are very different along the band
            axis = tuple(range(1, x.ndim)) if name in PER_FREQUENCY else None
            assert (abs(x * 1.0 - y).max(axis=axis) <= limit * abs(x * 1.0).max(axis=axis)).all(), name


# ------------------------------------------------------------------ the beam matrix in pieces
def test_pieces_are_whole_rings():
    rings = Rings(8, 'H1', 'L1')
    for rows in 1, 32, 100, 400, rings.npix:
        pieces = rings.pieces(rows)
        assert [i for r, _ in pieces for i in range(r.start, r.stop)] == list(range(rings.nring))
        assert [i for _, p in pieces for i in range(p.start, p.stop)] == list(range(rings.npix))
        assert all(p.stop - p.start <= max(rows, rings.size[r].max()) for r, p in pieces)
    assert len(rings.pieces(rings.npix)) == 1


@pytest.mark.parametrize('rows', [1, 20, 77])
def test_beam_matrix_in_pieces(folder, rows):
    with np.load(os.path.join(DATA, 'reference_mid.npz')) as old:
        expected = old['Pixel/fisher_full_pix']
    npix = len(expected)
    whole = pystoch.run('parameters.ini', output_format='hdf5', sph=False)[0]
    pieces = pystoch.run('parameters.ini', output_format='hdf5', sph=False, beam_memory=rows * npix * 16 / 1e9)[0]
    same(whole, pieces, 1e-13)
    with pystoch.load_results(pieces) as results:
        assert abs(results['fisher_full_pix'][:] - expected).max() < 1e-9 * abs(expected).max()


def test_too_little_space_on_the_disk(folder, monkeypatch):
    monkeypatch.setattr(output.shutil, 'disk_usage', lambda _: shutil._ntuple_diskusage(10**6, 10**6, 1000))
    with pytest.raises(RuntimeError, match='free on the disk'):
        pystoch.run('parameters.ini', output_format='hdf5')
    assert not glob.glob('out/*.part')


# ------------------------------------------------------------------ parts of the band
@pytest.mark.parametrize('options', [{'output_format': 'hdf5'}, {'output_format': 'pickle'}, {'output_format': 'hdf5', 'precision': 'single'}])
def test_joined_parts_are_the_whole_run(folder, options):
    whole = pystoch.run('parameters.ini', **options)
    files = split(3, [2, 3, 1], **options)
    random.Random(1).shuffle(files)
    # the names must not matter: give them the wrong numbers
    renamed = []
    for name in files:
        new = re.sub(r'_part(\d)of3', lambda m: f'_part{int(m[1]) % 3 + 1}of3_x', name)
        os.rename(name, new)
        renamed.append(new)
    joined = pystoch.join(renamed + glob.glob('out/*.json') + glob.glob('out/*.ini'), 'joined')
    assert len(joined) == len(whole) == 2
    for one, two in zip(sorted(whole), sorted(joined)):
        same(one, two, 1e-6 if 'precision' in options else 1e-12)
        with pystoch.load_results(one) as a, pystoch.load_results(two) as b:
            assert b['joined_parts'] == 3 and 'part' not in b
            for name in 'nside', 'alpha', 'ifo1', 'deltaF', 'segDuration', 'frameset_name':
                assert a[name] == b[name]
    with open(glob.glob('joined/Summary_Pixel*.json')[0]) as f:
        summary = json.load(f)
    assert summary['joined_parts'] == 3 and summary['band']['bins'] == len(pystoch.load_results(whole[0])['f_all'])


def test_parts_with_notches_sources_and_baselines(folder):
    text = (folder / 'framesets.ini').read_text()
    os.symlink(os.path.join(DATA, 'mid.hdf5'), folder / 'frames' / 'H1V1_compressed.hdf5')
    (folder / 'framesets.ini').write_text(text + '\n' + text.replace('[O3_HL]', '[O3_HV]').replace('ifo2: L1', 'ifo2: V1'))
    (folder / 'sources.txt').write_text('one 16.3 -15.6\ntwo 5.5 -69.2\n')
    with pystoch.load_results(pystoch.run('parameters.ini', datasets='O3_HL', output_format='hdf5', **OFF)[0]) as results:
        freqs = results['f_all']
    # the first part is notched completely, and one notch goes over an edge
    (folder / 'notches.txt').write_text(f'{freqs[0]},{freqs[2]}\n{freqs[3]},{freqs[4]}\n')
    options = {'output_format': 'hdf5', 'notching': True, 'notch_list': 'notches.txt', 'combine_baselines': True, 'nbr': True,
               'source_list': 'sources.txt', 'alpha': 3}
    whole = pystoch.run('parameters.ini', **options)
    joined = pystoch.join(split(4, **options), 'joined')
    assert sorted(map(os.path.basename, whole)) == sorted(map(os.path.basename, joined)) and len(whole) == 6
    for name in whole:
        same(name, os.path.join('joined', os.path.basename(name)))
    # joint narrowband results in single precision stopped with an error in 1.3.0
    single = pystoch.run('parameters.ini', precision='single', **options)
    for one, two in zip(whole, single):
        same(one, two)


def test_wrong_sets_of_parts(folder):
    files = split(3, output_format='hdf5', **OFF)
    with pytest.raises(ValueError, match='missing: 2'):
        pystoch.join([files[0], files[2]])
    again = pystoch.run('parameters.ini', output_format='hdf5', part='2/3', **OFF)
    with pytest.raises(ValueError, match='both part 2'):
        pystoch.join(files + again)
    other = pystoch.run('parameters.ini', output_format='hdf5', part='2/3', **{**OFF, 'alpha': 0.5})
    with pytest.raises(ValueError, match='Different: alpha'):
        pystoch.join([files[0], other[0], files[2]])
    more = pystoch.run('parameters.ini', output_format='hdf5', part='2/4', **OFF)
    with pytest.raises(ValueError, match='number of parts'):
        pystoch.join([files[0], more[0], files[2]])
    with pytest.raises(ValueError, match='is not from a run'):
        pystoch.join(pystoch.run('parameters.ini', output_format='hdf5', **OFF))
    first = pystoch.join(files, 'joined')
    assert '_v2' not in first[0] and '_v2' in pystoch.join(files, 'joined')[0]      # never replaced
    for wrong in '0/3', '4/3', '3', 'a/b', '1/0':
        with pytest.raises(ValueError, match='part must be'):
            pystoch.run('parameters.ini', part=wrong)
    with pytest.raises(RuntimeError, match='too many'):
        pystoch.run('parameters.ini', part='1/10000')


def test_gap_between_the_parts(folder):
    files = split(3, output_format='pickle', **OFF)
    data = pystoch.load_results(files[1]).data
    data['f_all'] = data['f_all'] + data['deltaF']
    out = output.PickleOutput()
    out.update(data)
    out.close(files[1])
    with pytest.raises(ValueError, match='gap or an overlap'):
        pystoch.join(files)


def test_a_mix_up_stops_the_joining(folder, monkeypatch):
    files = split(3, output_format='hdf5', **OFF)
    get = output.Hdf5Output.__getitem__
    monkeypatch.setattr(parts, 'steps', lambda shape: [slice(0, shape[0])])
    monkeypatch.setattr(output.Hdf5Output, '__getitem__', lambda self, name: Mixed(get(self, name)) if name == 'map_dirty_pix' else get(self, name))
    with pytest.raises(RuntimeError, match='is not that of'):
        pystoch.join(files)
    assert not glob.glob('out/*.part')


class Mixed:
    '''A map in which neighbouring frequencies are exchanged when they are written.'''
    def __init__(self, array):
        self.array, self.attrs = array, array.attrs

    def __setitem__(self, bins, values):
        self.array[bins] = np.roll(values, 1, axis=0)

    def __getitem__(self, bins):
        return self.array[bins]


def test_join_maps_program(folder, monkeypatch, capsys):
    from pystoch.cli import join_maps
    files = split(2, output_format='hdf5', **OFF)
    monkeypatch.setattr('sys.argv', ['join_maps', *files, '--folder', 'joined'])
    join_maps.main()
    assert len(glob.glob('joined/*')) == 2
    monkeypatch.setattr('sys.argv', ['join_maps', files[0]])
    with pytest.raises(SystemExit, match='missing: 2'):
        join_maps.main()
