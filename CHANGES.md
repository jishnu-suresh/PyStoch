# Changes with respect to PyStoch-Main

This version has the package layout of PyStoch 1.2.5 (`pip install .`). The commands, `parameters.ini`, `framesets.ini`
and the names of the results are the same. The results are now written as hdf5; `output_format: pickle` gives the pickle files of before.

## Speed

Full O3 H1L1 folded data, 20 to 1726 Hz, 898 segments, O3 notch list, 4 processors (Xeon, 2.1 GHz):

| Run | PyStoch-Main (estimated) | PyStoch-Main-fast | This version | Memory |
|---|---|---|---|---|
| Pixel maps, nside 16 | 26 min | 14 s | 10 s | 0.7 GB |
| SpH maps, lmax 32 | 23 min | 6 s | 6 s | 0.7 GB |
| SpH maps and beam matrix, lmax 32 | 47 min | 7 s | 7 s | 0.8 GB |
| Pixel maps and beam matrix, nside 8 | 17 min | 37 s | 25 s | 0.7 GB |
| Pixel maps and beam matrix, nside 16 | 3.2 h | 144 s | 40 s | 0.8 GB |
| One direction (`nbr`) | 7.5 min | 4 s | 3 s | 0.5 GB |
| 100 directions (`source_list`) | 12 h | | 9 s | 0.8 GB |
| Three baselines and their joint map, nside 16 | | | 51 s | 0.8 GB |

Nside 64 with the beam matrix (39 GB) from 100 to 164 Hz took 3 minutes with 6 GB of memory, and agrees with the direct formula to 1e-11.

The last two columns are for hdf5, the default. Pickle files need the whole result in the memory, about 4 GB for nside 16. The last row
uses the same O3 H1L1 data three times, with the positions of H1L1, H1V1 and L1V1: it is a test of the speed only.

The first column is the time per bin of a part of the band, times the 43160 bins that are not notched, without loading.
The others are measured for the whole run, with loading and writing. `benchmarks/o3hl.py` repeats them;
the times change by about 20% from run to run.

## Same results

The tests compare with results that the original PyStoch-Main gave for O3-HL data. The differences are below 1e-14 to 1e-13 in
the SpH basis and for one direction, and up to about 3e-10 in the pixel basis, at the highest frequencies. The latter is the
rounding error of the sidereal time in the original. This holds for `alpha` 3, 0 and 2/3 and for a curved `H(f)` file. With `PyStoch-Main-fast` the differences are below 1e-13.

Two small differences in the files: `map_inj_mat_pix` and `map_inj_mat_sph` are arrays and not lists of arrays, and there
are a few more entries for the new parameters.

## Changed on purpose: the direction of the narrowband search

The narrowband search now uses the exact direction `raHr`, `decDeg`. The original moved it to the centre of an nside 256 pixel,
which is up to 0.24 degrees away. For Sco X-1 it is 0.1 degrees, and the signal loss up to about 1% at 1726 Hz. To get the results
of the original, set `nbr_nside: 256`.

## Code

- Pixel, SpH and direction searches are separate files in `searches/` with one interface. The original formulas are kept in
  `reference.py`.
- New: `source_list`, many sources in one run.
- hdf5 is the default output, written in pieces. `output_format: pickle` gives the old files.
- New: a JSON summary of each run, with the parameters, the checks and the loudest SNR of each source.
- Without `beam: True` the files no longer have a beam matrix full of zeros.
- New: `precision: single` halves the size of the saved maps (hdf5 only). Against double precision the maps differ by 6e-8.
- New: `combine_baselines: True`, joint maps of several baselines.
- New: vector and scalar polarizations. The responses are those of the formulas that were commented out in the original.
- The folded data are read a part of the band at a time. A run without the beam matrix needs about 0.7 GB and not 1.6 GB.
- New: `load_results()` reads pickle and hdf5 files in the same way.
- New: `detector_file`, more detectors without a change of the code.
- New: every run checks the order of the frequencies (see README). In the original the order was right whenever the run
  finished. With more threads than about the square root of the number of bins its index was wrong, and it stopped with an error.
- The threads of healpy and of the BLAS library also keep to `multi_threads`, which matters for several jobs on one computer.
- The antenna response, the seeds and the SpH index functions are calculated with arrays and not with loops.
- One table (`PystochParam.FIELDS`) has the names, types, defaults and help of all the parameters. The command line options
  are made from it. To add a parameter, add one line.
- A wrong parameter name or value stops the run with a message.
- Only the frequencies between `f_min` and `f_max` are read from the file.
- New: `pystoch_check`, `multi_threads: 0` for all the processors.
- `convert_frames` writes frame by frame, so it needs little memory, and an interrupted run no longer leaves an
  incomplete file that the next run takes for a good one.
- New: `examples/first_map.ipynb`, from (simulated) folded data to a map.
- New: a test that recovers a source of known strength from simulated noise, for the three polarizations. It does not use the original.
- A narrowband run with a spectrum other than `alpha: 3` gives a warning: `H(f)` is in `ptEst` and `map_snr`, but not in `sig`.
- Python 3.9 or newer, and the licence in the form that setuptools needs from 2027 on.
- New: `pystoch.run()`, the whole calculation from Python. It is in `pipeline.py`; the program `pystoch` only reads the options.
- Result files are never replaced: a second run on the same day gets `_v2`, then `_v3`. Before, it silently replaced the first.
- `read_frames` keeps a `framesets.ini` with other contents as `framesets_old.ini`. Before, edits were lost.
- A wrong detector, polarization or frameset raises an error and no longer ends Python.
- `pystoch_functions.py` is now `folded_data.py`, `spectrum.py`, `seeds.py` and `sph.py`. The old imports still work.
- The style is checked with `ruff` at every push.
- New in 1.4: `part` and `join_maps` for many jobs and `beam_memory` for large beam matrices. See `CHANGELOG.md`.
- 160 tests, which take about a minute.

## Bugs fixed

These change results:
- A notch that is only partly inside `f_min` to `f_max` was ignored. The part inside is now notched.
- `--param_file` was ignored, and `./parameters.ini` was used instead.
- `--param_Hf_file` was ignored if the parameter file had no `Hf_file`, and `alpha` was used instead.
- `injection: True` with `beam: False` gave a map of zeros. The injection no longer needs the beam.

These stopped the run or gave no output:
- `os.getlogin()` failed without a login terminal (batch jobs), before the maps were saved.
- More `multi_threads` than about the square root of the number of bins could end in an IndexError.
- `--param_injection True` on the command line crashed, and `--param_nside` did not change the injected map.
- A notch list with a single line crashed.
- `f_min: 0` and `f_max: 0` (the whole band) gave no bins.
- With NumPy 2.4 or newer, `read_frames` wrote an empty `framesets.ini` and `pystoch` failed.
- `read_frames` and `convert_frames` could take the detector names from another file in the folder, such as
  `.DS_Store` or the hdf5 file of an earlier run.
- `read_frames` now prints a warning when it leaves out a folder; before, this was only in `readframe.err`.
