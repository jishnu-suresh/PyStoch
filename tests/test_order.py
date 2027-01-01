'''Every map must be at its own frequency, whatever the threads do, and a mix-up must stop the run.'''
import glob
import os
import random
import time

import numpy as np
import pytest
from test_o3hl import DATA, LIMIT, assert_same, run  # noqa: F401

from pystoch.searches.base import Search

MAPS = {'Pixel': ['map_dirty_pix', 'map_inj_mat_pix', 'fisher_diag'], 'SpH': ['map_dirty_sph', 'map_inj_mat_sph']}


@pytest.fixture
def small_blocks(monkeypatch):
    '''Blocks of 2 bins, so that there are many of them.'''
    original = Search.blocks
    monkeypatch.setattr(Search, 'blocks', lambda self, size: original(self, 2))


def change_put(monkeypatch, change):
    '''Let put() write to the bins change(b), for the dirty maps.'''
    original = Search.put

    def put(self, array, name, b, values):
        for c in change(b) if name.startswith('map_dirty') else [b]:
            original(self, array, name, c, values)
    monkeypatch.setattr(Search, 'put', put)


@pytest.mark.parametrize('seed', range(3))
def test_blocks_that_finish_in_any_order(run, monkeypatch, small_blocks, seed):  # noqa: F811
    '''The blocks start in a random order and take a random time. The maps are the same, bit for bit.'''
    expected = run('wide', '--param_n_thread', '1', '--param_beam', 'no')
    parallel, rng = Search.parallel, random.Random(seed)

    def shuffled(self, function, blocks, label):
        def slow(b):
            time.sleep(rng.random() * 0.005)
            function(b)
        parallel(self, slow, rng.sample(blocks, len(blocks)), label)
    monkeypatch.setattr(Search, 'parallel', shuffled)
    found = run('wide', '--param_n_thread', '8', '--param_beam', 'no')
    for basis, names in MAPS.items():
        for name in names:
            assert np.array_equal(found[basis][name], expected[basis][name]), name


def test_each_frequency_alone_gives_the_same_map(run):  # noqa: F811
    '''A run of the whole band and runs of two bins agree at every frequency.'''
    whole = run('wide')
    freqs = np.array(whole['Pixel']['f_all'])
    for i in range(0, 40, 4):
        part = run('wide', '--param_f_min', str(freqs[i]), '--param_f_max', str(freqs[i + 1]), '--param_beam', 'no')
        for basis, names in MAPS.items():
            assert np.array_equal(part[basis]['f_all'], freqs[i:i + 2])
            for name in names:
                assert_same(whole[basis][name][i:i + 2], part[basis][name], 1e-12, name)


@pytest.mark.parametrize('case, options', [('wide', []), ('wide', ['--param_pixel', 'no']), ('mid_nbr', [])])
@pytest.mark.parametrize('change', [
    lambda b: [slice((b.start + 2) % 8, (b.start + 2) % 8 + 2)] if b.start < 8 else [b],   # blocks change places
    lambda b: [] if b.start == 4 else [b],                                                  # a block is lost
    lambda b: [b, b] if b.start == 4 else [b],                                              # a block is written twice
], ids=['moved', 'lost', 'twice'])
@pytest.mark.parametrize('output', ['pickle', 'hdf5'])
def test_a_mix_up_stops_the_run(run, monkeypatch, small_blocks, case, options, change, output):  # noqa: F811
    change_put(monkeypatch, change)
    with pytest.raises(SystemExit, match='frequency bins were not written|does not agree with the direct'):
        run(case, '--param_output_format', output, '--param_notching', 'no', '--param_beam', 'no', *options)
    assert not glob.glob('out/*.pkl') + glob.glob('out/*.hdf5') + glob.glob('out/*.part')


@pytest.mark.parametrize('threads', [2, 5, 8, 13])      # the original failed with more threads than about sqrt(bins)
def test_more_threads_than_the_original_could_use(run, small_blocks, threads):  # noqa: F811
    out = run('wide', '--param_n_thread', str(threads), '--param_beam', 'no')
    with np.load(os.path.join(DATA, 'reference_wide.npz')) as old:
        for basis, names in MAPS.items():
            for name in names:
                assert_same(out[basis][name], old[f'{basis}/{name}'], LIMIT[basis], name)
