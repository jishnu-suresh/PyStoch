'''Joint maps of several baselines, polarizations, precision, the JSON summary, and the data that are read in pieces.'''
import configparser
import glob
import json
import os
import sys

import h5py
import numpy as np
import pytest
from test_o3hl import DATA, LIMIT, assert_same, reference, run  # noqa: F401

from pystoch import load_results
from pystoch.cli import check_maps, make_maps
from pystoch.detectors import combined_antenna_response_t_delay, gwdetectors
from pystoch.folded_data import FoldedArray
from pystoch.frameset import FramesetIntermediates
from pystoch.parameters import FramesetParam, PystochParam


def results(pattern):
    names = glob.glob(f'out/{pattern}')
    assert len(names) == 1, names
    return load_results(names[0])


@pytest.fixture
def two_baselines(tmp_path, monkeypatch):
    '''H1L1 and H1V1 in the high band, for both of which there are results of the original.'''
    sets = configparser.ConfigParser()
    sets.optionxform = str
    for case in 'high', 'high_H1V1':
        reference.write_inputs(str(tmp_path / case), case)
        part = configparser.ConfigParser()
        part.optionxform = str
        part.read(tmp_path / case / 'framesets.ini')
        sets[case] = part['O3_HL']
    monkeypatch.chdir(tmp_path / 'high')

    def go(*options, change=None):
        for (name, key), value in (change or {}).items():
            sets[name][key] = value
        with open('framesets.ini', 'w') as f:
            sets.write(f)
        monkeypatch.setattr(sys, 'argv', ['pystoch', '--param_combine_baselines', 'yes', *options])
        make_maps.main()
    return go


@pytest.mark.parametrize('output', ['hdf5', 'pickle'])
def test_joint_maps_are_the_sum_of_the_original_results(two_baselines, output):
    two_baselines('--param_output_format', output)
    for basis in 'Pixel', 'SpH':
        joint = results(f'{basis}_joint_H1L1-H1V1_*')
        assert joint['baselines'] == 'H1L1, H1V1'
        with np.load(os.path.join(DATA, 'reference_high.npz')) as a, np.load(os.path.join(DATA, 'reference_high_H1V1.npz')) as b:
            names = [n for n in a.files if n.startswith(basis + '/') and ('map_' in n or 'fisher' in n)]
            assert len(names) >= 3
            for name in names:
                assert_same(joint[name.split('/')[1]][:], a[name] + b[name], LIMIT[basis], name)


@pytest.mark.parametrize('output', [['hdf5'], ['hdf5', '--param_precision', 'single'], ['pickle']])
def test_joint_narrowband_search(two_baselines, output):
    '''The joint estimate is the average with weights 1 / sigma^2, also if the bias factors differ.'''
    two_baselines('--param_nbr', 'yes', '--param_output_format', *output, change={('high_H1V1', 'bias'): '1.2'})
    a, b, joint = results('Pixel_NBR_high_4*'), results('Pixel_NBR_high_H1V1*'), results('Pixel_NBR_joint*')
    wa, wb = a['fisher_diag'], b['fisher_diag']
    assert_same(joint['ptEst'], (a['ptEst'] * wa + b['ptEst'] * wb) / (wa + wb), 1e-12)
    assert_same(joint['sig'], np.sqrt((a['sig'] * wa)**2 + (b['sig'] * wb)**2) / (wa + wb), 1e-12)
    assert np.all(joint['sig'] < np.minimum(a['sig'], b['sig']))
    assert joint['direction'] == 'ScoX1'


def test_joint_source_list(two_baselines, tmp_path):
    (tmp_path / 'sources.txt').write_text('A 1 2\nB 3 -4\n')
    two_baselines('--param_nbr', 'yes', '--param_source_list', str(tmp_path / 'sources.txt'))
    for name in 'A', 'B':
        joint, one, two = (results(f'Pixel_NBR_{x}_{name}_*') for x in ('joint_H1L1-H1V1', 'high', 'high_H1V1'))
        assert joint['direction'] == name
        assert_same(joint['map_dirty'], one['map_dirty'] + two['map_dirty'], 1e-13)


@pytest.mark.parametrize('change, message', [
    ({('high_H1V1', 'deltaF'): '0.0625'}, 'same frequencies'),
    ({('high_H1V1', 'ifo2'): 'L1', ('high_H1V1', 'path'): 'SAME'}, 'same data'),
])
def test_baselines_that_cannot_be_combined(two_baselines, change, message, tmp_path):
    change = {k: str(tmp_path / 'high' / 'frames') if v == 'SAME' else v for k, v in change.items()}
    with pytest.raises(SystemExit, match=message):
        two_baselines(change=change)
    with pytest.raises(SystemExit, match='at least two'):
        two_baselines('--datasets', 'high')


@pytest.mark.parametrize('pair', [('H1', 'L1'), ('H1', 'V1'), ('V1', 'K1')])
def test_polarizations_are_complete(pair):
    '''The six polarization tensors are an orthogonal basis of the symmetric matrices, each with norm sqrt(2), so that
    the sum of the three responses is 2 D1:D2 for every direction and time.'''
    rng = np.random.default_rng(3)
    gps, ra, polar = 1.2e9 + 1e5 * rng.random(50), 2 * np.pi * rng.random(50), np.pi * rng.random(50)
    total = sum(combined_antenna_response_t_delay(*pair, gps, ra, polar, GW_polarization=p)[0] for p in 'TVS')
    expected = 2 * np.dot(*(np.asarray(gwdetectors(d)['Response'], dtype=float) for d in pair))
    assert np.allclose(total, expected, rtol=1e-6)


@pytest.mark.parametrize('polarization, average', [('T', 2 / 5), ('V', 2 / 5), ('S', 1 / 5)])
def test_average_over_the_sky(polarization, average):
    '''Known averages over the sky of F^2 for one detector with arms at a right angle.'''
    import healpy as hp
    polar, ra = hp.pix2ang(32, np.arange(hp.nside2npix(32)))
    response = combined_antenna_response_t_delay('H1', 'H1', 1.2e9, ra, polar, GW_polarization=polarization)[0]
    assert response.mean() == pytest.approx(average, rel=2e-3)


@pytest.mark.parametrize('polarization', ['V', 'S'])
@pytest.mark.parametrize('case', ['wide', 'low_L1K1'])
def test_maps_of_other_polarizations(tmp_path, monkeypatch, case, polarization):
    '''All the fast sums agree with the direct calculation.'''
    folder = tmp_path / 'run'
    reference.write_inputs(str(folder), case)
    monkeypatch.chdir(folder)
    parameters, frame_param = PystochParam('parameters.ini', {'GW_polarization': polarization}), FramesetParam('framesets.ini', 'O3_HL')
    differences, _ = check_maps.compare(FramesetIntermediates(frame_param, parameters), frame_param, parameters, bins=3)
    assert len(differences) == 7 and max(differences.values()) < 1e-9


def test_polarization_is_in_the_file_name(run):  # noqa: F811
    run('mid', '--param_GW_polarization', 'V', '--param_sph', 'no')
    assert results('Pixel_O3_HL_V_4_*')['GW_polarization'] == 'V'


def test_single_precision(run):  # noqa: F811
    with pytest.raises(SystemExit, match='needs output_format: hdf5'):
        run('mid', '--param_precision', 'single')
    run('mid', '--param_precision', 'single', '--param_output_format', 'hdf5')
    with np.load(os.path.join(DATA, 'reference_mid.npz')) as old:
        for basis in 'Pixel', 'SpH':
            found = results(f'{basis}_O3*')
            for name in old.files:
                if name.startswith(basis) and ('map_' in name or 'fisher' in name):
                    key = name.split('/')[1]
                    # the matrices are always double, because they are inverted later
                    small = found.file[key].dtype in (np.complex64, np.float32)
                    assert small == ('fisher_full' not in key)
                    assert np.isfinite(found.file[key][:]).all()
                    assert_same(found[key][:], old[name], 2e-7 if small else 1e-9, name)
                    assert np.array_equal(found[key][2], found[key][:][2]) and np.array_equal(found[key][2:5, 3], found[key][:][2:5, 3])
            assert not [key for key in found if key.endswith('_scale')]
            total = old[f'{basis}/map_dirty_{basis[:3].lower()}'].sum(axis=0)
            assert_same(found.broadband(f'map_dirty_{basis[:3].lower()}'), total, 1e-6)


def test_joint_maps_in_single_precision(two_baselines):
    two_baselines('--param_precision', 'single', '--param_output_format', 'hdf5')
    one, two, joint = results('Pixel_high_4*'), results('Pixel_high_H1V1*'), results('Pixel_joint*')
    assert_same(joint['map_dirty_pix'][:], one['map_dirty_pix'][:] + two['map_dirty_pix'][:], 2e-7)


def test_summary(run):  # noqa: F811
    run('low')
    with open(glob.glob('out/Summary_*.json')[0]) as f:
        summary = json.load(f)
    assert summary['band'] == {'lowest frequency (Hz)': 39.875, 'highest frequency (Hz)': 40.25, 'bins': 13, 'bins notched': 8}
    assert summary['frameset']['ifo1'] == 'H1' and summary['parameters']['nside'] == 4
    assert set(summary['checks']) == {'PixelSearch', 'HarmonicSearch'}
    assert all(0 <= c['largest relative difference'] < 1e-9 for c in summary['checks'].values())
    assert sorted(summary['files']) == sorted(os.path.basename(n) for n in glob.glob('out/*.pkl'))


def test_summary_of_sources(run):  # noqa: F811
    run('mid_nbr', '--param_output_format', 'hdf5')
    with open(glob.glob('out/Summary_*.json')[0]) as f:
        source = json.load(f)['sources']['ScoX1']
    found = results('Pixel_NBR*')
    i = np.argmax(abs(found['map_snr']))
    assert source['loudest SNR'] == found['map_snr'][i] and source['at frequency'] == found['f_all'][i]


def test_data_in_pieces(tmp_path, monkeypatch):
    values = np.random.default_rng(0).random((5, 40))
    with h5py.File(tmp_path / 'x.hdf5', 'w') as f:
        f['x'] = values
    monkeypatch.setattr(FoldedArray, 'CHUNK', 7)
    array, expected = FoldedArray(str(tmp_path / 'x.hdf5'), 'x', slice(3, 36)), values.T[3:36]
    assert array.shape == expected.shape
    for i in range(33):
        assert np.array_equal(array[i], expected[i]) and np.array_equal(array[i - 33], expected[i])
        for j in range(i, 40):
            assert np.array_equal(array[i:j], expected[i:j])
    assert np.array_equal(np.asarray(array), expected)
    assert len(array.chunks) <= array.KEEP
    with pytest.raises(IndexError):
        array[33]


@pytest.mark.parametrize('chunk', [1, 4, 16])
def test_maps_do_not_depend_on_the_pieces(run, monkeypatch, chunk):  # noqa: F811
    monkeypatch.setattr(FoldedArray, 'CHUNK', chunk)
    out = run('wide')
    with np.load(os.path.join(DATA, 'reference_wide.npz')) as old:
        for name in old.files:
            basis, key = name.split('/')
            assert_same(out[basis][key], old[name], LIMIT[basis], name)
