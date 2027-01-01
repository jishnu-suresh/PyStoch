"""PyStoch - a Python-based code for SGWB mapping from GW interferometer data.

Input is folded stochastic interferometric data (FSID).

Authors: Anirban Ain, Jishnu Suresh, Sudhagar Suyamprakasam and Sanjit Mitra.

Public API
----------
The main building blocks are available directly from the top level, e.g.::

    import pystoch
    files = pystoch.run("parameters.ini", nside=16)      # the same as the program pystoch
    results = pystoch.load_results(files[0])
    params = pystoch.PystochParam("parameters.ini")
    H1 = pystoch.gwdetectors("H1")

These names are imported lazily (only when first accessed), so ``import pystoch``
itself stays lightweight and does not pull in healpy/gwpy/etc.
"""

# Keep this in sync with the version in pyproject.toml.
# tests/test_version.py fails the build if the two ever drift apart.
__version__ = "1.4.0"

# name -> submodule it lives in (imported on first access; see __getattr__)
_LAZY = {
    # the whole calculation
    "run": "pystoch.pipeline",
    "join": "pystoch.parts",
    # parameters, framesets, results, and map-making
    "PystochParam": "pystoch.parameters",
    "FramesetParam": "pystoch.parameters",
    "FramesetIntermediates": "pystoch.frameset",
    "PystochResults": "pystoch.reference",
    "calculate_maps": "pystoch.reference",
    "calculate_fisher_diag": "pystoch.reference",
    "make_searches": "pystoch.searches",
    "load_results": "pystoch.output",
    # frame loading, spectral index, notching, SpH helpers
    "load_frame_data": "pystoch.folded_data",
    "seed_matrices": "pystoch.seeds",
    "make_notch_array": "pystoch.spectrum",
    "spectral_index": "pystoch.spectrum",
    "complex_getlm": "pystoch.sph",
    "complex_map2alm": "pystoch.sph",
    "part_alm": "pystoch.sph",
    "fisher_zeros": "pystoch.sph",
    # detector geometry and antenna response
    "gwdetectors": "pystoch.detectors",
    "gmst_calculate": "pystoch.detectors",
    "combined_antenna_response_t_delay": "pystoch.detectors",
    "arrival_time": "pystoch.detectors",
    "ehat": "pystoch.detectors",
    "display_time": "pystoch.detectors",
}

__all__ = ["__version__", *sorted(_LAZY)]


def __getattr__(name):
    """Lazily import and cache a public API name from its submodule (PEP 562)."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    obj = getattr(importlib.import_module(module), name)
    globals()[name] = obj  # cache so subsequent lookups skip __getattr__
    return obj


def __dir__():
    return sorted([*globals(), *_LAZY])
