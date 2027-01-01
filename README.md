<p align="center">
  <img src="https://raw.githubusercontent.com/jishnu-suresh/PyStoch/main/docs/_static/pystoch_logo.png" alt="PyStoch" width="440">
</p>

<p align="center">
  <a href="https://pypi.org/project/pystoch/"><img src="https://img.shields.io/pypi/v/pystoch.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/pystoch/"><img src="https://img.shields.io/pypi/pyversions/pystoch.svg" alt="Python versions"></a>
  <a href="https://pystoch.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/pystoch/badge/?version=latest" alt="Documentation Status"></a>
  <a href="https://github.com/jishnu-suresh/PyStoch/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/pystoch.svg" alt="License"></a>
</p>


[![](https://img.shields.io/badge/arXiv-1803.08285%20-red.svg)](https://arxiv.org/abs/1803.08285)
[![](https://img.shields.io/badge/arXiv-2011.05969%20-red.svg)](https://arxiv.org/abs/2011.05969)

# PyStoch - a Python-based code for SGWB mapping from GW interferometer data

  

Input is folded stochastic interferometric data (FSID)

authors: Anirban Ain, Jishnu Suresh, Sanjit Mitra, and Sudhagar Suyamprakasam 

email: anirban.ain@ligo.org, jishnu.suresh@ligo.org, 
sanjit.mitra@ligo.org, sudhagar.suyamprakasam@ligo.org

This code creates SGWB anisotropy maps using methods discussed in the following papers (we encourage you to cite these papers when you use PyStoch and its functionalities):

1.  "Very fast stochastic gravitational wave background map making using folded data."
```
@article{Ain:2018zvo,
author = "Ain, Anirban and Suresh, Jishnu and Mitra, Sanjit",
title = "{Very fast stochastic gravitational wave background map making using folded data}",
eprint = "1803.08285",
archivePrefix = "arXiv",
primaryClass = "gr-qc",
doi = "10.1103/PhysRevD.98.024001",
journal = "Phys. Rev. D",
volume = "98",
number = "2",
pages = "024001",
year = "2018"
}
```
2. "Unified mapmaking for an anisotropic stochastic gravitational wave background."
```
@article{Suresh:2020khz,
author = "Suresh, Jishnu and Ain, Anirban and Mitra, Sanjit",
title = "{Unified mapmaking for an anisotropic stochastic gravitational wave background}",
eprint = "2011.05969",
archivePrefix = "arXiv",
primaryClass = "gr-qc",
doi = "10.1103/PhysRevD.103.083024",
journal = "Phys. Rev. D",
volume = "103",
number = "8",
pages = "083024",
year = "2021"
}
```


## Installation

```
pip install pystoch
```

From a copy of this repository: `pip install .`

This installs the `pystoch` Python package and four command-line programs: `read_frames`, `convert_frames`, `pystoch`
and `pystoch_check`. Reading `.gwf` frames also needs a frame library (`lalframe` or `framel`).

Copy the template of `parameters.ini` to your working folder and edit it:

```
python -c "import pystoch, os; print(os.path.join(os.path.dirname(pystoch.__file__), 'data', 'parameters.ini'))"
```

## Making maps

`examples/first_map.ipynb` is a short notebook: it simulates a day of folded data, makes a map, and finds the source. Start with it.

Tutorials: https://dcc.ligo.org/LIGO-G2201754 (latest) and https://dcc.ligo.org/LIGO-G2000630 (older, with the folding).

1. Put the folded frames of each dataset in its own folder; this is a **frameset**. All its frames must have the same
   parameters. `frames_location` in `parameters.ini` is the parent of the framesets, for example `./frames` for
   `./frames/O2_H1L1` and `./frames/O2_H1V1`.
2. `read_frames` writes `framesets.ini`, with the parameters of each frameset. Check them. If there is already a
   `framesets.ini` with other contents, it is kept as `framesets_old.ini`. Framesets with
   `process: True` are used by the next programs.
3. `convert_frames` writes the frames of each frameset to one hdf5 file in its folder. This is needed only once.
4. `pystoch` makes the maps.

All the programs have `--help`. Parameters can also be given on the command line, and then win over the file:

```
pystoch --datasets O3_HL --param_nside 16 --param_f_max 500
```

The same from Python, for example in a notebook:

```python
import pystoch
files = pystoch.run('parameters.ini', nside=16, f_max=500)      # returns the names of the files with the results
results = pystoch.load_results(files[0])
```

If something is wrong, `run()` raises an error and Python goes on.

`pystoch_check O3_HL` compares the fast calculation with the direct one for a few frequency bins of your data.

The narrowband search uses the exact direction `raHr`, `decDeg`. Older versions moved it to the centre of an nside 256 pixel,
by up to 0.24 degrees; `nbr_nside: 256` gives the same results as those.

### Several sources in one run

Put them in a text file, with a name, `raHr` (hours) and `decDeg` (degrees) on each line, and give its name as `source_list`:

```
# name   raHr     decDeg
ScoX1    16.3320  -15.6402
SN1987A  5.5910   -69.2700
```

```
pystoch --datasets O3_HL --param_nbr yes --param_source_list sources.txt
```

The data are loaded once. Each source has its own file, with its name in the file name.

### Joint maps of several baselines

With `combine_baselines: True` the maps of all the processed framesets are also added up to joint maps. `process` in
`framesets.ini`, or `--datasets`, chooses the framesets:

```
pystoch --datasets O3_H1L1 O3_H1V1 O3_L1V1 --param_combine_baselines yes
```

They need the same frequency bins. The same file cannot be used twice, and two framesets with the same detectors give a warning:
this is right for two observing runs, and wrong if the data overlap. The noise weights are already in the maps, so they are added
without another weight. This assumes independent noise and a weak signal.

### Many jobs on a cluster

`part: 3/10` calculates the third of ten parts of the band. Run a job for each part with the same parameters, for example
`pystoch --param_part ${SLURM_ARRAY_TASK_ID}/10`, and join the results with

```
join_maps output/*part*of10*
```

The order of the files does not matter. Missing or double parts, different parameters and gaps in the frequencies stop it with a message.

### Polarizations

`GW_polarization` is `T` (tensor), `V` (vector) or `S` (scalar), with the definitions of arXiv:0903.0528.

### Memory and size of the files

The folded data are read, and the hdf5 maps written, a part of the band at a time. `precision: single` halves the size of the maps
(hdf5 only, about 7 digits). The calculation and the beam matrices stay in double precision.

A beam matrix that is larger than `beam_memory` (4 GB) is made and written in pieces. For nside 64 it has 39 GB.

### More detectors

Give `detector_file` the name of an ini file with a section for each new detector: `location` has the 3 coordinates in metres from
the centre of the Earth, and `response` the 9 numbers of the response matrix, row by row.

### Order of the frequencies

The threads finish in any order, but nothing is joined afterwards: every block of bins is written to its own place. At the end
of each run `pystoch` checks that every bin was written exactly once. It also reads the data of 16 frequencies from the file again
and compares those maps with the direct calculation. If something does not agree, the run stops and writes no file.

## Results

Results are never replaced. A second run on the same day gets `_v2` at the end of its file names, the next `_v3`, and so on.

One file for each basis, in `output_map_location`, and a JSON summary with the parameters, the band, the run time, the checks and
the loudest SNR of each source. In hdf5 files, which are the default, arrays are datasets and the parameters are attributes. With
`output_format: pickle` the file is a dictionary, as in older versions. Maps have the shape (frequency, pixel) or (frequency, lm).

| Name | Contents |
|---|---|
| `f_all`, `notch_array` | frequencies, and False where a bin is notched |
| `map_dirty_pix`, `map_dirty_sph` | dirty maps |
| `fisher_diag` | diagonal of the beam matrix in the pixel basis, for every frequency |
| `fisher_full_pix`, `fisher_full_sph` | beam matrix summed over the frequencies (only with `beam: True`) |
| `map_inj_mat_pix`, `map_inj_mat_sph` | dirty maps of the injected sky (`injection: True`) |
| `ptEst`, `sig`, `map_snr` | narrowband search: strain power in each bin (one-sided, both polarizations), error bar, SNR (`nbr: True`, with `alpha: 3`) |

```python
from pystoch import load_results
maps = load_results('output/Pixel_O3_HL_16_01012027.hdf5')    # or .pkl
maps.describe()                                               # arrays, axes, contents
maps['map_dirty_pix'][100:200]                                # 100 frequencies; for hdf5 only these are read
broadband = maps.broadband('map_dirty_pix', f_min=20, f_max=500).real
```

## The code

| File | Contents |
|---|---|
| `pipeline.py` | `run()`: the whole calculation, from the parameters to the files |
| `parameters.py`, `frameset.py` | parameters, and the data of a frameset with its weights |
| `folded_data.py`, `spectrum.py` | reading the folded data; `H(f)` and the notches |
| `detectors.py`, `seeds.py` | detector positions, sidereal time, antenna response; the directions of a search |
| `searches/` | the fast sums: `pixels.py`, `harmonics.py`, `directions.py`, with the common part in `base.py`. The method is explained in `__init__.py` |
| `rings.py`, `sph.py` | waves on the rings of a map; spherical harmonics |
| `parts.py`, `combine.py` | joining the parts of a band; adding baselines |
| `reference.py` | `calculate_maps()`, the direct calculation |
| `output.py` | the result files, the summary and `load_results()` |
| `pystoch_functions.py`, `pystoch_class_and_mapping.py` | the old names, for older scripts |
| `cli/` | the programs for the terminal, which only read the options |

## Tests

```
pip install pytest
pytest
```

`tests/test_o3hl.py` compares the results with those of the original PyStoch-Main, for small bands of the O3 H1L1
folded data in `tests/o3hl`. `tests/test_known_signal.py` recovers a source of known strength from
simulated noise. `tests/test_order.py` checks the order of the frequencies. Run them after every change; `.github/workflows/tests.yml`
runs them on GitHub at every push, and checks the style with `ruff`. Without `tests/o3hl` the comparison with the original is left out. With
`PYSTOCH_TEST_FRAMES=/folder/with/gwf` the frame programs are also tested with real frames. `benchmarks/o3hl.py` times the full band.
