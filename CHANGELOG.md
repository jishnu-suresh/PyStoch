# Changelog

All notable changes to PyStoch are documented in this file. The format is based
on [Keep a Changelog](https://keepachangelog.com/), and the project aims to
follow semantic versioning.

## [1.4.0] - 2027-01-01

The maps and beam matrices are the same as those of 1.3.0.

### Added
- `part` and the program `join_maps` (`pystoch.join()` in Python): split the band over many jobs and join the results. The order of
  the frequencies, missing parts and different parameters are checked.
- `beam_memory`: a beam matrix that does not fit in the memory is made and written in pieces, for nside 64 and more.
- A run stops at the start if there is not enough space on the disk.

### Fixed
- `combine_baselines` with `nbr` stopped with an error for HDF5 output, the default, after the results of the single baselines
  were written. It worked with pickle.

## [1.3.0] - 2027-01-01

The results agree with 1.2.5 to rounding error, apart from the items under "Changed" and "Fixed". `CHANGES.md` has the details,
timings and the comparison.

### Added
- Much faster calculation in both bases, for the beam matrices and for single directions.
- `pystoch.run()`: the whole calculation from Python.
- `source_list`: many sources in one narrowband run.
- `combine_baselines`: joint maps of several baselines.
- Vector and scalar polarizations (`GW_polarization: V` or `S`).
- `output_format`, `precision`, a JSON summary of each run, and `load_results()`.
- `detector_file`: more detectors without a change of the code.
- `pystoch_check`: compares the fast and the direct calculation for your data.
- Every run checks the order of the frequencies.
- Tests against results of the original code for O3-HL data, and with a simulated source of known strength.
- An example notebook, `examples/first_map.ipynb`.

### Changed
- Result files are never replaced: a second run on the same day gets `_v2`, then `_v3`.
- `read_frames` keeps an edited `framesets.ini` as `framesets_old.ini`.
- Wrong detectors, polarizations and framesets raise `ValueError` and no longer end Python.
- The results are written as HDF5. `output_format: pickle` gives the files of before.
- The narrowband search uses the exact direction. `nbr_nside: 256` gives the results of before.
- Files without `beam: True` have no beam matrix; it was full of zeros.
- `threadpoolctl` is a new dependency, and Python 3.9 is the oldest version.

### Fixed
- Notches that are only partly inside the band, `--param_file`, `--param_Hf_file` without `Hf_file` in the parameter file, and
  `injection` without `beam`.

## [1.2.5] - 2026-06-30

### Fixed
- `f_min`/`f_max = 0` now correctly fall back to the full band available in the
  frames (`flow`/`fhigh`) instead of producing an empty frequency array.
- A single-row notch list no longer raises `NameError` (`desc`).
- A missing compressed HDF5 file now raises a clear, actionable error
  (`... Did you run convert_frames first?`) instead of a confusing `NameError`.

### Changed
- The ASCII-art banner uses raw strings, removing the invalid-escape-sequence
  `SyntaxWarning` (a future `SyntaxError`).

### Added
- A public top-level Python API: the main classes and functions
  (`PystochParam`, `calculate_maps`, `gwdetectors`, ...) are now importable
  directly from `pystoch`. They are loaded lazily, so `import pystoch` stays
  lightweight.
- Pinned conservative minimum dependency versions.
- A version-drift guard test (`__version__` must match `pyproject.toml`).

## [1.2.4]

### Added
- A test suite (unit tests for the pure functions, logging tests, and an
  end-to-end regression test) plus a GitHub Actions CI workflow.

### Changed
- Replaced all `from ... import *` star imports with explicit imports.
- Factored the duplicated CLI logging setup into a shared `pystoch._logging`
  helper, with cluster-safe fallback (logs to console if the log/error file
  cannot be opened) and idempotent setup.
- Decomposed the long `make_maps.main` into focused functions and made the
  overridable-parameter list a single source of truth.

### Removed
- Dead code (`make_notch_array_old`) and unused imports.

### Fixed
- `__version__` now matches the published distribution version.

## [1.2.3]

### Added
- Project logo, README status badges, and corrected project URLs
  (Homepage / Documentation / Source / Issues).

## [1.1.1]

### Fixed
- Removed `os.getlogin()`, which raised on headless / batch (cluster) runs with
  no controlling terminal.

## [1.1.0]

### Added
- First pip-installable packaging of the PyStoch pipeline, with the
  `read_frames`, `convert_frames`, and `pystoch` command-line tools.
