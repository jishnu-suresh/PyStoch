'''The code of the example notebook runs, and finds the source.'''
import json
import os

import pytest

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples')


def test_first_map(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib').use('Agg')
    monkeypatch.syspath_prepend(EXAMPLES)
    monkeypatch.chdir(tmp_path)
    with open(os.path.join(EXAMPLES, 'first_map.ipynb')) as f:
        cells = [''.join(cell['source']) for cell in json.load(f)['cells'] if cell['cell_type'] == 'code']
    values = {}
    for cell in cells:
        exec(cell, values)
    assert abs(values['search']['ptEst'].mean() - values['injected']) < 3.5 * values['error']
    assert abs(values['brightest'][0] - 15 * 16.33) < 6 and abs(values['brightest'][1] + 15.64) < 6
