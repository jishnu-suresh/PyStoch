'''read_frames and convert_frames, with a stand-in for the gwf reader; and with real frames if you have them:
    PYSTOCH_TEST_FRAMES=/folder/with/gwf pytest'''
import configparser
import glob
import os
import shutil
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from pystoch.cli import convert_frames, make_maps, read_frames

NUMBERS = {'deltaF': 0.25, 'fhigh': 22.0, 'flow': 20.0, 'foldedSegmentDuration': 26.0, 'winFactor': 0.5, 'w1w2bar': 0.4, 'bias': 1.05}


class FakeReader:
    fail_at = None

    @classmethod
    def read(cls, file_name, channels):
        number = int(os.path.basename(file_name).split('-')[2])
        if number == cls.fail_at:
            raise OSError('broken frame')
        rng, out = np.random.default_rng(number), {}
        for channel in channels:
            key = channel.split(':')[1]
            if key == 'GPStime':
                value = np.array([1000000000.0 + 26 * number])
            elif key in NUMBERS:
                value = np.array([NUMBERS[key]])
            else:
                value = rng.random(9) + 1
            out[channel] = SimpleNamespace(value=value)
        return out


@pytest.fixture
def folder(tmp_path, monkeypatch):
    frames = tmp_path / 'frames' / 'set_1'
    frames.mkdir(parents=True)
    (tmp_path / 'frames' / 'empty').mkdir()
    for i in range(3):
        (frames / f'HL-FSID_H1L1_250mHz-{i}-26.gwf').write_text('')
    (frames / '.DS_Store').write_text('')           # the detectors were read from any file, also this one
    (tmp_path / 'parameters.ini').write_text(
        f'[parameters]\nframes_location: {tmp_path}/frames\nnside: 2\npixel: True\nsph: True\nbeam: True\n'
        'f_min: 0\nf_max: 0\nalpha: 3\noutput_map_location: ./out/\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(FakeReader, 'fail_at', None)
    for module in read_frames, convert_frames:
        monkeypatch.setattr(module, 'TimeSeriesDict', FakeReader)
    return tmp_path


def run(monkeypatch, module, *options):
    monkeypatch.setattr(sys, 'argv', ['program', *options])
    module.main()


def test_from_frames_to_maps(folder, monkeypatch):
    run(monkeypatch, read_frames)
    framesets = configparser.ConfigParser()
    framesets.read('framesets.ini')
    assert framesets.sections() == ['set_1']
    section = framesets['set_1']
    assert (section['ifo1'], section['ifo2'], section['total_frames']) == ('H1', 'L1', '3')
    assert section.getfloat('deltaF') == 0.25 and section.getint('GPSEnd') == 1000000000 + 78

    run(monkeypatch, convert_frames)
    with h5py.File('frames/set_1/H1L1_compressed.hdf5', 'r') as f:
        assert f['csd'].shape == (3, 9) and f['csd'].dtype == complex
        assert np.array_equal(f['gps_times_mid'][:, 0], 1000000013.0 + 26 * np.arange(3))
        data = FakeReader.read('x-y-1-26.gwf', ['H1L1:ReCSD', 'H1L1:ImCSD', 'H1:AdjacentPSD', 'L1:AdjacentPSD'])
        re, im, p1, p2 = (v.value for v in data.values())
        assert np.array_equal(f['csd'][1], re + 1j * im)
        assert np.array_equal(f['sigma_sq_inv'][1], np.reciprocal(p1 * p2))

    run(monkeypatch, make_maps)
    assert len(glob.glob('out/*.hdf5')) == 2


def test_interrupted_conversion_is_not_used(folder, monkeypatch):
    run(monkeypatch, read_frames)
    monkeypatch.setattr(FakeReader, 'fail_at', 2)
    with pytest.raises(OSError):
        run(monkeypatch, convert_frames)
    assert not os.path.exists('frames/set_1/H1L1_compressed.hdf5')
    monkeypatch.setattr(FakeReader, 'fail_at', None)
    run(monkeypatch, convert_frames)
    assert os.listdir('frames/set_1').count('H1L1_compressed.hdf5') == 1


def test_bad_frameset_gives_a_warning(folder, monkeypatch, capsys):
    monkeypatch.setattr(FakeReader, 'fail_at', 0)
    run(monkeypatch, read_frames)
    assert 'WARNING' in capsys.readouterr().out


@pytest.mark.skipif('PYSTOCH_TEST_FRAMES' not in os.environ, reason='PYSTOCH_TEST_FRAMES is not set')
def test_real_frames(tmp_path, monkeypatch):
    shutil.copytree(os.environ['PYSTOCH_TEST_FRAMES'], tmp_path / 'frames' / 'real', ignore=shutil.ignore_patterns('*.hdf5'))
    (tmp_path / 'parameters.ini').write_text(
        f'[parameters]\nframes_location: {tmp_path}/frames\nnside: 2\npixel: True\nsph: True\nbeam: True\n'
        'f_min: 30\nf_max: 40\nalpha: 3\noutput_map_location: ./out/\n')
    monkeypatch.chdir(tmp_path)
    for module in read_frames, convert_frames, make_maps:
        run(monkeypatch, module)
    assert len(glob.glob('out/*.hdf5')) == 2
