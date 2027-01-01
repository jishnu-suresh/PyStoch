# Outputs

Each run writes, for every frameset and for the joint maps:

- `Pixel_<dataset>_<nside>_<date>`: maps in the pixel basis
- `SpH_<dataset>_<lmax>_<date>`: maps in the spherical harmonic basis
- `Pixel_NBR_<dataset>_<nside>_<date>`: narrowband search; with a `source_list` the name of the source is added
- `Summary_<dataset>_..._<date>.json`: parameters, band, run time, checks, and the loudest SNR of each source

Results are never replaced. If a file of the same name is there from a run on the same day, all the new files get `_v2` at the end
of their names, then `_v3`, and so on. The summary lists the files that belong to it. `run_parameters.ini` is that of the last run.

The name of a joint result has `joint_H1L1-H1V1` in place of the dataset.

## Formats

`output_format: hdf5` is the default. Arrays are datasets with their axes as attributes, and the parameters are attributes.
The maps are written in pieces, so the memory stays small. `output_format: pickle` writes a Python dictionary with the same names.

`load_results` opens both:

```python
from pystoch import load_results

with load_results("output/Pixel_O3_HL_16_01012027.hdf5") as results:
    results.describe()                        # arrays, axes, contents
    some = results["map_dirty_pix"][100:200]  # only these frequencies are read
    total = results.broadband("map_dirty_pix", f_min=20, f_max=500).real
```

## Names

| Name | Axes | Contents |
|---|---|---|
| `f_all`, `notch_array` | frequency | frequencies in Hz, and `False` where a bin is notched |
| `map_dirty_pix`, `map_dirty_sph` | frequency, pixel or lm | dirty map |
| `fisher_diag` | frequency, pixel | diagonal of the beam matrix, without `H(f)` |
| `fisher_full_pix`, `fisher_full_sph` | pixel or lm, twice | beam matrix, summed over the frequencies; only with `beam: True` |
| `map_inj_mat_pix`, `map_inj_mat_sph` | frequency, pixel or lm | dirty map of the injected sky |
| `ptEst`, `sig`, `map_snr` | frequency | narrowband point estimate, error bar and SNR |
| `baselines` | | the baselines in a joint result |

## Narrowband estimates

`ptEst` is the strain power in the frequency bin, `deltaF` times the one-sided power spectrum of the source, summed over its two
polarizations. `sig` is its error bar. Use `alpha: 3`, for which `H(f)` is 1. With another spectrum `ptEst` and `map_snr` are
multiplied by `H(f)`, but `sig` is not, as in earlier versions.

## Single precision

`precision: single` (HDF5 only) halves the size of the maps and keeps about 7 digits. The calculation is always in double
precision, and so are the beam matrices, because they are inverted later. The values are larger than single precision can hold,
so every frequency is divided by a factor, which is stored as `<name>_scale`. `load_results` multiplies it back. Other programs
must do this themselves.

## Order of the frequencies

Every block of frequencies is written to its own place, whatever the order in which the threads finish. At the end PyStoch checks
that every bin was written exactly once, reads the data of 16 frequencies from the file again, and compares those maps with the
direct calculation. If they do not agree the run stops and writes no file. The largest difference is in the JSON summary.
