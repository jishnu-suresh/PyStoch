'''The documentation and the template have all the parameters.'''
import configparser
import pathlib

import pytest

from pystoch.parameters import PystochParam

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason='no docs folder')
def test_every_parameter_is_documented():
    text = (ROOT / 'docs' / 'parameters.md').read_text()
    assert [name for name, *_ in PystochParam.FIELDS.values() if f'| `{name}` |' not in text] == []


def test_every_parameter_is_in_the_template(tmp_path):
    text = (ROOT / 'pystoch' / 'data' / 'parameters.ini').read_text()
    assert [name for name, *_ in PystochParam.FIELDS.values() if f'{name}: ' not in text] == []
    config = configparser.ConfigParser()
    config.read_string(text)
    (tmp_path / 'p.ini').write_text(text)
    PystochParam(str(tmp_path / 'p.ini'))
