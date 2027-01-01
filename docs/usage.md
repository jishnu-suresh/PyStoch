# Usage

Running PyStoch is a three-step process. All commands read `parameters.ini`
(and, after step 1, `framesets.ini`) from the current working directory unless
told otherwise.

## 1. Read frames — `read_frames`

Keep the frames you want to process in **subdirectories**; each subdirectory is
a *frameset*. For example, FSID frames for the O3 run from the H1L1 baseline can
live in `./frames/O3_H1L1/`, giving a frameset named `O3_H1L1`. You can have
framesets for different baselines (e.g. `O3_H1V1`, `O3_L1V1`).

> All frames within a frameset are assumed to share the same parameters
> (duration, sampling rate, etc.).

Point the `frames_location` field in `parameters.ini` at the **parent** of the
framesets, then run:

```bash
read_frames
```

This creates (or updates) `framesets.ini` with each frameset and its parameters.
Every frameset has a `process` flag: if `True`, it is included in the map
calculation; if `False`, it is ignored. Always double-check the detected
parameters.

```text
usage: read_frames [-h] [--param_file PARAM_FILE] [--log_file LOG_FILE] [--err_file ERR_FILE]
```

## 2. Convert frames — `convert_frames`

Once `framesets.ini` is correct, convert the `.gwf` frames to a compressed HDF5
file (this only has to be done once per frameset, and speeds up reading):

```bash
convert_frames
```

```text
usage: convert_frames [-h] [--param_file PARAM_FILE] [--datasets [DATASETS ...]]
                      [--log_file LOG_FILE] [--err_file ERR_FILE]
```

## 3. Make maps — `pystoch`

Check `parameters.ini` and `framesets.ini`, then run:

```bash
pystoch
```

Framesets whose `process` flag is `True` are processed. Results are written to
`output_map_location`, along with a `run_parameters.ini` with the exact settings
and a JSON summary. See {doc}`outputs`.

Most parameters can also be overridden on the command line (these take
precedence over `parameters.ini`), for example:

```bash
pystoch --param_nside 8 --param_f_min 20 --param_f_max 100 \
        --param_sph True --param_pixel True --output_prefix run1_
```

Run `pystoch --help` for the full list of overrides.

## Example

`examples/first_map.ipynb` simulates a day of folded data with a source, makes a map, and finds the source again.

## Many sources in one run

For a narrowband search of several sources, put them in a text file, with a name,
the right ascension in hours and the declination in degrees on each line:

```text
# name   raHr     decDeg
ScoX1    16.3320  -15.6402
SN1987A  5.5910   -69.2700
```

```bash
pystoch --param_nbr yes --param_source_list sources.txt
```

The data are read once, and every source has its own output file.

## Joint maps of several baselines

With `combine_baselines: True`, PyStoch first makes the maps of each processed
frameset and then adds them up to joint maps. Use `process` in `framesets.ini`, or
`--datasets`, to choose the framesets:

```bash
pystoch --datasets O3_H1L1 O3_H1V1 O3_L1V1 --param_combine_baselines yes
```

- All of them need the same frequency bins. Use `f_min` and `f_max` for a band that
  all of them have.
- The same file cannot be used twice. Two framesets with the same detectors give a
  warning: this is right for different observing runs, and wrong if the data overlap.
- The joint dirty map is the sum of the dirty maps, and the joint beam matrix is the
  sum of the beam matrices. Both have the noise weights already, so a less sensitive
  baseline counts less. This assumes independent noise and a weak signal.
- For a narrowband search the joint estimate is the average with weights 1/sigma^2.

## Polarizations

`GW_polarization` is `T` (tensor: plus and cross), `V` (vector: x and y) or `S`
(scalar: breathing and longitudinal), with the definitions of
[Nishizawa et al.](https://arxiv.org/abs/0903.0528). Each run is for one of them.
File names have `_V` or `_S` for the last two. Ground-based detectors cannot tell
breathing from longitudinal waves, so `S` is the sum of both with equal power in each.

## Check a fast result

`pystoch_check FRAMESET` compares the fast sums with the direct calculation for a few
frequencies of your own data.

## More detectors

`detector_file` is an ini file with a section for each new detector. `location` has the
3 coordinates in metres from the centre of the Earth, and `response` the 9 numbers of
the response matrix, row by row.

## Using PyStoch as a library

The main building blocks are available directly from the top-level `pystoch`
namespace, so PyStoch can be scripted as well as run from the command line.
They are imported lazily, so `import pystoch` itself stays lightweight (it does
not pull in healpy/gwpy until you actually use a function that needs them).

```python
import pystoch

# the whole calculation, as the program pystoch does it; returns the names of the result files
files = pystoch.run("parameters.ini", nside=16)
results = pystoch.load_results(files[0])

# detector geometry and antenna response
location = pystoch.gwdetectors("H1")["Location"]
gmst = pystoch.gmst_calculate(1369056000)

# build the parameter object from a parameters.ini file
params = pystoch.PystochParam("parameters.ini")

# spherical-harmonic index table, notching, spectral index, ...
lm = pystoch.complex_getlm(params.lmax)
```

The map-making pieces (`FramesetParam`, `FramesetIntermediates`,
`make_searches`, `calculate_maps`, `load_results`) are exposed the same way. See the
{doc}`api` reference for the complete list.
