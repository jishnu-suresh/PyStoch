'''Lists of sources, result files and extra detectors.'''
import glob
import os

import numpy as np
import pytest
from test_o3hl import DATA, assert_same, run  # noqa: F401

from pystoch import load_results
from pystoch.detectors import gwdetectors
from pystoch.parameters import read_sources

SOURCES = '# name raHr decDeg\nScoX1 16.3319639 -15.6402222\nSN1987A, 5.591, -69.27   # commas are fine too\nGC 17.7611 -29.0078\nnorth 0 90\n'


@pytest.fixture
def source_list(tmp_path):
    path = tmp_path / 'sources.txt'
    path.write_text(SOURCES)
    return str(path)


def open_all(pattern='out/*'):
    return {os.path.basename(name): load_results(name) for name in glob.glob(pattern) if not name.endswith(('.ini', '.json'))}


@pytest.mark.parametrize('group', [64, 3])
def test_source_list_is_the_same_as_one_run_for_each(run, source_list, monkeypatch, group):  # noqa: F811
    monkeypatch.setattr('pystoch.searches.directions.GROUP', group)
    run('mid_nbr', '--param_source_list', source_list)
    together = open_all()
    assert len(together) == 4 and len(glob.glob('out/Summary*.json')) == 1
    for name, ra, dec in read_sources(source_list):
        alone = run('mid_nbr', '--param_raHr', str(ra), f'--param_decDeg={dec}', '--param_direction', name)['Pixel_NBR']
        found = next(r for file_name, r in together.items() if f'_{name}_' in file_name)
        assert (found['direction'], found['raHr'], found['decDeg']) == (name, ra, dec)
        for key in 'map_dirty', 'fisher_diag', 'ptEst', 'sig', 'map_snr':
            assert abs(alone[key]).max() > 0
            assert_same(found[key], alone[key], 1e-12, key)


@pytest.mark.parametrize('text', ['', 'a 1\n', 'a 25 0\n', 'a 1 91\n', 'a 1 2\na 3 4\n', 'a/b 1 2\n', 'a 1 2 3\n'])
def test_wrong_source_list(tmp_path, text):
    path = tmp_path / 'bad.txt'
    path.write_text(text)
    with pytest.raises(ValueError):
        read_sources(str(path))


def test_load_results_is_the_same_for_both_formats(run):  # noqa: F811
    run('wide')
    pickled = open_all()
    run('wide', '--param_output_format', 'hdf5')
    stored = open_all()
    for file_name, p in pickled.items():
        with stored[file_name.replace('.pkl', '.hdf5')] as h:
            for key in set(p) - {'run_duration', 'run_duration(cpu)', 'datetime', 'output_format', 'inj_map', 'path', 'f_rearrange'}:
                if p[key] is None:
                    assert key not in h
                elif isinstance(p[key], (np.ndarray, list)):
                    assert_same(np.asarray(h[key]), p[key], 1e-12, key)
                else:
                    assert h[key] == p[key], key
            name = 'map_dirty_pix' if 'Pixel' in file_name else 'map_dirty_sph'
            total = np.asarray(p[name])[10:21].sum(axis=0)
            for r in p, h:
                assert_same(r.broadband(name, 1696, 1706), total, 1e-12)
            assert h[name].attrs['axes'].startswith('frequency')
            h.describe()
            with pytest.raises(KeyError, match='It has'):
                h['missing']


def test_detector_file(run, tmp_path):  # noqa: F811
    '''A copy of V1 under another name gives the same maps.'''
    v1 = gwdetectors('V1')
    path = tmp_path / 'detectors.ini'
    path.write_text('[X1]\nlocation: {}\nresponse: {}\n'.format(*(', '.join(map(repr, map(float, v1[k]))) for k in ('Location', 'Response'))))
    expected = run('high_H1V1', '--param_detector_file', str(path))
    os.symlink(os.path.join(DATA, 'high.hdf5'), 'frames/H1X1_compressed.hdf5')
    with open('framesets.ini') as f:
        text = f.read()
    with open('framesets.ini', 'w') as f:
        f.write(text.replace('ifo2: V1', 'ifo2: X1'))
    from pystoch.cli import make_maps
    make_maps.main()
    found = open_all('out/Pixel*')
    assert_same(next(iter(found.values()))['map_dirty_pix'], expected['Pixel']['map_dirty_pix'], 1e-12)


def test_wrong_detector_file(run, tmp_path):  # noqa: F811
    path = tmp_path / 'detectors.ini'
    for text in '[X2]\nlocation: 1 2\nresponse: 1 2 3\n', '[H1]\nlocation: 1 2 3\nresponse: 1 2 3 4 5 6 7 8 9\n':
        path.write_text(text)
        with pytest.raises(SystemExit, match='Detector'):
            run('mid', '--param_detector_file', str(path))
