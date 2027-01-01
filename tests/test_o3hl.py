'''The results on O3-HL folded data must be the same as those of the original PyStoch-Main.

The folder o3hl has small bands of the folded data (all the segments, with real notches) and the results that
the original program gave for them. See o3hl/make_reference.py.

LIMIT is the allowed difference of a value, relative to the largest value of the same frequency bin. In the pixel
basis the original has rounding errors of a few 1e-10 at high frequency, from the sidereal time (about 4e4 rad).'''
import glob
import importlib.util
import os
import pickle
import sys

import h5py
import numpy as np
import pytest

from pystoch.cli import check_maps, make_maps
from pystoch.detectors import combined_antenna_response_t_delay
from pystoch.pystoch_class_and_mapping import (
    FramesetIntermediates,
    FramesetParam,
    PystochParam,
)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'o3hl')
LIMIT = {'Pixel': 1e-9, 'Pixel_NBR': 1e-9, 'SpH': 1e-12}
spec = importlib.util.spec_from_file_location('make_reference', os.path.join(DATA, 'make_reference.py'))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


@pytest.fixture
def run(tmp_path, monkeypatch):
    '''run(case, options...) runs the pystoch program and returns {file type: contents}.'''
    def run_case(case, *options):
        folder = tmp_path / f'run{len(list(tmp_path.iterdir()))}'
        folder.mkdir()
        reference.write_inputs(str(folder), case)
        monkeypatch.chdir(folder)
        monkeypatch.setattr(sys, 'argv', ['pystoch', *options])
        make_maps.main()
        out = {}
        for name in glob.glob('out/*.pkl'):
            with open(name, 'rb') as f:
                out[os.path.basename(name).split('_O3_HL')[0]] = pickle.load(f)
        return out
    return run_case


def assert_same(new, old, limit, name=''):
    new, old = np.asarray(new), np.asarray(old)
    assert new.shape == old.shape, name
    assert new.dtype == old.dtype, name
    if old.dtype == bool:
        assert np.array_equal(new, old), name
        return
    # the scale is the largest value of the bin for a map, and of everything for a matrix or a spectrum
    per_bin = old.ndim == 2 and old.shape[0] != old.shape[1]
    scale = abs(old).max(axis=-1, keepdims=True) if per_bin else abs(old).max()
    assert np.all(abs(new - old) <= limit * scale), f'{name}: {np.nanmax(abs(new - old) / np.maximum(scale, 1e-300)):.1e}'


def assert_reference(results, case):
    with np.load(os.path.join(DATA, f'reference_{case}.npz')) as old:
        assert old.files
        for name in old.files:
            basis, key = name.split('/')
            if key.startswith('fisher_full') and not old[name].any():
                assert key not in results[basis]        # the original saved zeros if there was no beam matrix
                continue
            assert_same(results[basis][key], old[name], LIMIT[basis], f'{case} {name}')


@pytest.mark.parametrize('case', list(reference.CASES))
def test_same_results_as_original(run, case):
    # the original moved the direction of a narrowband search to the centre of an nside 256 pixel
    options = ['--param_nbr_nside', '256'] if 'nbr' in case else []
    assert_reference(run(case, *options), case)


def test_spectra_differ():
    '''The references for alpha = 2/3 and for the H(f) file are really for another spectrum.'''
    maps = []
    for case in 'wide', 'wide_alpha23', 'wide_hf':
        with np.load(os.path.join(DATA, f'reference_{case}.npz')) as old:
            maps.append(abs(old['Pixel/map_dirty_pix']).max(axis=1))
    kept = maps[0] > 0
    for other in maps[1:]:
        ratio = other[kept] / maps[0][kept]
        assert ratio.max() < 0.1 and np.ptp(ratio) > 0.01 * ratio.max()


def test_reference_is_not_trivial():
    with np.load(os.path.join(DATA, 'reference_low.npz')) as old:
        assert {k.split('/')[1] for k in old.files} >= {
            'map_dirty_pix', 'map_inj_mat_pix', 'fisher_full_pix', 'fisher_diag', 'map_dirty_sph', 'map_inj_mat_sph', 'fisher_full_sph'}
        notch = old['Pixel/notch_array']
        assert 0 < notch.sum() < notch.size
        assert np.all(abs(old['Pixel/map_dirty_pix'][notch]).max(axis=1) > 0)
        assert not old['Pixel/map_dirty_pix'][~notch].any()


@pytest.mark.parametrize('threads', ['1', '3', '40'])       # 40 is more than the number of bins
def test_number_of_threads(run, threads):
    assert_reference(run('mid', '--param_n_thread', threads), 'mid')


def test_multithreading_off(run):
    assert_reference(run('mid', '--param_multi_thread', 'False'), 'mid')


def test_part_of_the_band(run):
    '''The first and last frequency may be anywhere in the data, also in a notch.'''
    out = run('low', '--param_f_min', '40.0', '--param_f_max', '40.21875')['Pixel']
    with np.load(os.path.join(DATA, 'reference_low.npz')) as old:
        assert_same(out['map_dirty_pix'], old['Pixel/map_dirty_pix'][4:12], 1e-9)
        assert_same(out['notch_array'], old['Pixel/notch_array'][4:12], 0)


def test_one_basis_at_a_time(run):
    both = run('mid')
    pixel = run('mid', '--param_sph', 'False', '--param_beam', 'False', '--param_injection', 'False')
    sph = run('mid', '--param_pixel', 'False', '--param_beam', 'False', '--param_injection', 'False')
    assert set(pixel) == {'Pixel'} and set(sph) == {'SpH'}
    assert_same(pixel['Pixel']['map_dirty_pix'], both['Pixel']['map_dirty_pix'], 1e-13)
    assert_same(sph['SpH']['map_dirty_sph'], both['SpH']['map_dirty_sph'], 1e-13)
    assert 'fisher_full_pix' not in pixel['Pixel'] and 'fisher_full_sph' not in sph['SpH']


def test_injection_without_beam(run):
    '''The original gave zeros here. The injected map does not depend on the beam option.'''
    out = run('mid', '--param_beam', 'False')
    with np.load(os.path.join(DATA, 'reference_mid.npz')) as old:
        assert_same(out['Pixel']['map_inj_mat_pix'], old['Pixel/map_inj_mat_pix'], LIMIT['Pixel'])
        assert_same(out['SpH']['map_inj_mat_sph'], old['SpH/map_inj_mat_sph'], LIMIT['SpH'])


def test_narrowband_in_the_exact_direction(run):
    '''The map is that of the definition at raHr, decDeg, and not at the centre of a pixel.'''
    exact = run('mid_nbr')['Pixel']
    with h5py.File(os.path.join(DATA, 'mid.hdf5'), 'r') as f:
        csd, weight, gps = (f[key][()] for key in ('csd', 'sigma_sq_inv', 'gps_times_mid'))
    response, delay = combined_antenna_response_t_delay('H1', 'L1', gps, np.radians(16.3 * 15), np.radians(90 + 15.6))
    gamma_star = response.reshape(-1, 1) * np.exp(-2j * np.pi * np.outer(delay, exact['f_all']))
    scale = 96 * 0.03125 * 0.5142857142857142 * 2 * exact['notch_array']
    assert_same(exact['map_dirty'], (csd * weight * gamma_star).sum(axis=0) * scale, 1e-9)
    near = run('mid_nbr', '--param_nbr_nside', str(2**24))['Pixel']
    assert_same(near['map_dirty'], exact['map_dirty'], 1e-6)


def test_hdf5_output(run):
    run('mid', '--param_output_format', 'hdf5')
    with np.load(os.path.join(DATA, 'reference_mid.npz')) as old, h5py.File(glob.glob('out/Pixel_*.hdf5')[0], 'r') as new:
        assert new.attrs['nside'] == 4 and new.attrs['ifo1'] == 'H1'
        for name in old.files:
            if name.startswith('Pixel/'):
                assert_same(new[name[6:]][()], old[name], LIMIT['Pixel'], name)


def test_hf_file_instead_of_alpha(run, tmp_path):
    '''A table of a power law must give nearly the same as alpha: interpolation is in log space.'''
    table = tmp_path / 'Hf.txt'
    freqs = np.linspace(390, 400, 200)
    np.savetxt(table, np.column_stack([freqs, (freqs / 25.0)**-3]))
    with_table = run('mid', '--param_Hf_file', str(table))['Pixel']['map_dirty_pix']
    with_alpha = run('mid', '--param_alpha', '0')['Pixel']['map_dirty_pix']
    assert_same(with_table, with_alpha, 1e-3)


@pytest.mark.parametrize('case', ['low', 'high_H1V1'])
def test_direct_calculation(tmp_path, monkeypatch, case):
    '''The fast sums agree with calculate_maps(), the direct calculation that is kept in the package.'''
    reference.write_inputs(str(tmp_path), case)
    monkeypatch.chdir(tmp_path)
    parameters, frame_param = PystochParam('parameters.ini'), FramesetParam('framesets.ini', 'O3_HL')
    frameset = FramesetIntermediates(frame_param, parameters)
    differences, freqs = check_maps.compare(frameset, frame_param, parameters, bins=2)
    assert len(freqs) == 2 and len(differences) == 7
    assert max(differences.values()) < 1e-9


def test_other_parameter_file(run, tmp_path, monkeypatch):
    '''--param_file was ignored by the original.'''
    other = tmp_path / 'other.ini'
    text = reference.PARAMETERS.format(spectrum='alpha: 3', maps=False, nbr=False, band=reference.BANDS['mid'], here=DATA)
    other.write_text(text.replace('nside: 4', 'nside: 2').replace('sph: False', 'sph: False'))
    out = run('mid', '--param_file', str(other))
    assert set(out) == {'Pixel'} and out['Pixel']['nside'] == 2 and out['Pixel']['map_dirty_pix'].shape == (9, 48)


@pytest.mark.parametrize('options, message', [
    (['--param_nside', '5'], 'power of 2'),
    (['--param_output_format', 'txt'], 'output_format'),
    (['--param_nbr', 'yes', '--param_nbr_nside', '5'], 'nbr_nside'),
    (['--param_file', 'missing.ini'], 'not found'),
    (['--datasets', 'missing'], 'No frameset'),
])
def test_wrong_input_gives_a_message(run, options, message):
    with pytest.raises(SystemExit, match=message):
        run('mid', *options)
