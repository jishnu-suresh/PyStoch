# API reference

Auto-generated from the in-code docstrings.


## Top-level names

These are re-exported from `pystoch` for convenience and can be imported
directly, e.g. `from pystoch import PystochParam, calculate_maps, gwdetectors`:

`PystochParam`, `FramesetParam`, `FramesetIntermediates`, `PystochResults`,
`make_searches`, `load_results`, `calculate_maps`, `calculate_fisher_diag`,
`load_frame_data`, `seed_matrices`, `make_notch_array`, `spectral_index`,
`complex_getlm`, `complex_map2alm`, `part_alm`, `fisher_zeros`,
`gwdetectors`, `gmst_calculate`, `combined_antenna_response_t_delay`,
`arrival_time`, `ehat`, `display_time`.

They are documented in full under their defining modules below.

## Detectors and antenna response

```{eval-rst}
.. automodule:: pystoch.detectors
   :members:
```

## Map-making functions

```{eval-rst}
.. automodule:: pystoch.folded_data
   :members:

.. automodule:: pystoch.spectrum
   :members:

.. automodule:: pystoch.seeds
   :members:

.. automodule:: pystoch.sph
   :members:
```

## The whole calculation

```{eval-rst}
.. automodule:: pystoch.pipeline
   :members:
```

## Parameters and data

```{eval-rst}
.. automodule:: pystoch.parameters
   :members:

.. automodule:: pystoch.frameset
   :members:
```

## Searches

```{eval-rst}
.. automodule:: pystoch.searches
   :members:

.. automodule:: pystoch.searches.base
   :members:

.. automodule:: pystoch.searches.pixels
   :members:

.. automodule:: pystoch.searches.harmonics
   :members:

.. automodule:: pystoch.searches.directions
   :members:

.. automodule:: pystoch.rings
   :members:
```

## Direct calculation

```{eval-rst}
.. automodule:: pystoch.reference
   :members:
```

## Results

```{eval-rst}
.. automodule:: pystoch.output
   :members:

.. automodule:: pystoch.combine
   :members:

.. automodule:: pystoch.parts
   :members:
```

## Command-line entry points

```{eval-rst}
.. automodule:: pystoch.cli.read_frames
   :members:

.. automodule:: pystoch.cli.convert_frames
   :members:

.. automodule:: pystoch.cli.make_maps
   :members:

.. automodule:: pystoch.cli.check_maps
   :members:

.. automodule:: pystoch.cli.join_maps
   :members:
```
