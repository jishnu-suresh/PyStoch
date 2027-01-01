'''Recover a source of known strength from simulated noise.

The other tests compare the program with the original, and would miss a mistake that both have. Here the data come from
examples/simulated_day.py, which makes them from the physics, without PyStoch.'''
import os
import sys

import healpy as hp
import numpy as np
import pytest

from pystoch import load_results
from pystoch.cli import make_maps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples'))
import simulated_day as sim

STRENGTH = 0.2


@pytest.fixture
def search(tmp_path, monkeypatch):
    '''search(kind, strength, seed, options...) simulates a day, runs pystoch, and returns the results by file name.'''
    def run(kind, strength, seed, *options):
        sim.write_frameset(str(tmp_path), kind, strength, seed)
        (tmp_path / 'sources.txt').write_text(f'source {sim.RA} {sim.DEC}\n')
        (tmp_path / 'parameters.ini').write_text(
            f'[parameters]\nnside: 8\npixel: True\nsph: False\nf_min: {sim.LOW}\nf_max: {sim.HIGH}\nalpha: 3\noutput_map_location: ./out/\n'
            f'GW_polarization: {kind}\n')
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, 'argv', ['pystoch', *options])
        make_maps.main()
        file_name, = (name for name in os.listdir('out') if name.endswith('.hdf5'))
        return load_results(os.path.join('out', file_name))
    return run


@pytest.mark.parametrize('kind, strength', [('T', STRENGTH), ('V', STRENGTH), ('S', STRENGTH), ('T', 0.0)])
def test_strength_and_error_bar(search, kind, strength):
    results = search(kind, strength, 1, '--param_nbr', 'yes', '--param_source_list', 'sources.txt')
    truth, sigma = sim.DELTA_F * strength, results['sig']
    error = sigma[0] / np.sqrt(len(sigma))                          # of the average over the band; all the bins have the same noise
    assert abs(results['ptEst'].mean() - truth) < 3.5 * error
    assert error < 0.02 * sim.DELTA_F * STRENGTH                    # so the strength is tested to a few percent
    # the scatter of the estimates is that of the error bar
    assert np.std((results['ptEst'] - truth) / sigma) == pytest.approx(1, abs=0.1)


def test_position_in_the_map(search):
    results = search('T', STRENGTH, 1)
    snr = results.broadband('map_dirty_pix').real / np.sqrt(results.broadband('fisher_diag'))
    found = hp.pix2vec(8, int(np.argmax(snr)))
    source = hp.ang2vec(np.radians(90 - sim.DEC), np.radians(15 * sim.RA))
    assert np.degrees(np.arccos(np.dot(found, source))) < 1.5 * np.degrees(hp.nside2resol(8))
    assert snr.max() > 50
