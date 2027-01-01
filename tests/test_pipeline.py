'''PyStoch from Python: run(), names of the files, and errors.'''
import glob
import importlib.util
import json
import os

import numpy as np
import pytest

import pystoch
from pystoch.cli.read_frames import keep_old

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'o3hl')
spec = importlib.util.spec_from_file_location('make_reference', os.path.join(DATA, 'make_reference.py'))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    reference.write_inputs(str(tmp_path), 'mid')
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_run_from_python(folder):
    files = pystoch.run('parameters.ini', output_format='hdf5')
    assert [os.path.basename(name).split('_')[0] for name in files] == ['Pixel', 'SpH']
    with pystoch.load_results(files[0]) as results, np.load(os.path.join(DATA, 'reference_mid.npz')) as old:
        expected = old['Pixel/map_dirty_pix']
        assert abs(results['map_dirty_pix'][:] - expected).max() < 1e-9 * abs(expected).max()


def test_results_are_never_replaced(folder):
    first = pystoch.run('parameters.ini', output_format='hdf5')
    before = [open(name, 'rb').read() for name in first]
    # only one of the files is there already, but all of this run get the same number
    os.remove(first[1])
    second = pystoch.run('parameters.ini', output_format='hdf5', alpha=2 / 3)
    third = pystoch.run('parameters.ini', output_format='hdf5')
    assert all('_v2.hdf5' in name for name in second) and all('_v3.hdf5' in name for name in third)
    assert open(first[0], 'rb').read() == before[0]
    with open(glob.glob('out/Summary*_v2.json')[0]) as f:
        summary = json.load(f)
    assert summary['parameters']['alpha'] == 2 / 3 and summary['files'] == sorted(os.path.basename(name) for name in second)
    # another basis size has other names, and needs no number
    assert not any('_v' in name for name in pystoch.run('parameters.ini', output_format='hdf5', nside=2, lmax=4, injection=False))
    assert not glob.glob('out/*.part')


def test_joint_maps_use_the_files_of_their_run(folder):
    text = (folder / 'framesets.ini').read_text()
    os.symlink(os.path.join(DATA, 'mid.hdf5'), folder / 'frames' / 'H1V1_compressed.hdf5')
    (folder / 'framesets.ini').write_text(text + '\n' + text.replace('[O3_HL]', '[O3_HV]').replace('ifo2: L1', 'ifo2: V1'))
    joint = []
    for alpha in 3, 0:
        files = pystoch.run('parameters.ini', output_format='hdf5', alpha=alpha, combine_baselines=True, sph=False, injection=False)
        maps = [pystoch.load_results(name)['map_dirty_pix'][:] for name in files]
        assert len(maps) == 3 and np.allclose(maps[0] + maps[1], maps[2], rtol=1e-12, atol=0)
        joint.append(maps[2])
    assert '_v2' in files[2] and not np.allclose(*joint)


def test_errors_do_not_end_python(folder):
    with pytest.raises(ValueError, match='Unknown detector'):
        pystoch.gwdetectors('X1')
    with pytest.raises(ValueError, match='is not in'):
        pystoch.FramesetParam('framesets.ini', 'other')
    with pytest.raises(ValueError, match='No frameset'):
        pystoch.run('parameters.ini', datasets='other')
    with pytest.raises(ValueError, match='read_frames'):
        pystoch.run('parameters.ini', framesets_file='none.ini')
    with pytest.raises(ValueError, match='Unknown parameter'):
        pystoch.run('parameters.ini', nsid=4)
    text = (folder / 'framesets.ini').read_text()
    (folder / 'framesets.ini').write_text(text.replace('ifo2: L1\n', ''))
    with pytest.raises(RuntimeError, match='ifo2'):
        pystoch.run('parameters.ini')
    os.remove(folder / 'frames' / 'H1L1_compressed.hdf5')
    (folder / 'framesets.ini').write_text(text)
    with pytest.raises(RuntimeError, match='convert_frames'):
        pystoch.run('parameters.ini')


def test_old_framesets_file_is_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for number, old in enumerate(['first', 'second', 'second']):
        (tmp_path / 'framesets.ini').write_text(old)
        (tmp_path / 'new').write_text('second')
        keep_old('framesets.ini', 'new')
        assert len(list(tmp_path.glob('framesets_old*'))) == 1, number
    assert (tmp_path / 'framesets_old.ini').read_text() == 'first'
    (tmp_path / 'framesets.ini').write_text('third')
    keep_old('framesets.ini', 'new')
    assert (tmp_path / 'framesets_old_v2.ini').read_text() == 'third' and (tmp_path / 'framesets_old.ini').read_text() == 'first'
