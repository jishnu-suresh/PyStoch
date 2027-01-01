'''The searches: maps in the pixel basis, maps in the spherical harmonic (SpH) basis, and single directions.

Every search is a class with the same interface (see base.py), so a new one is a new file here and one more line below.

The results are those of calculate_maps() in reference.py, which evaluates the overlap reduction function gamma* for
every segment, pixel and frequency. Three facts make the searches faster:

1. The Earth only rotates. On a ring of the map gamma* depends on the sidereal time and the right ascension through the
   hour angle GMST - RA alone, and it is periodic in it:
   gamma*(t, p) = sum_n c_n(ring, f) exp(i n GMST(t)) exp(-i n RA(p)).
   c_n falls off faster than exponentially once abs(n) exceeds 2 pi f x (light travel time), so the sum is finite and exact
   to rounding. The sum over the segments is needed once per n, and not once per pixel. The pixels of a ring are equally
   spaced, so the sum over n is an FFT. See rings.py.
2. In the SpH basis the sum over the segments is needed once per m, and for the beam matrix once per m - m'.
3. gamma* changes slowly with the frequency. For the beam matrices, the harmonics and the single directions it is
   calculated at NODES frequencies in each block of 1 / (pi x light travel time), 32 Hz for H1L1, and interpolated to
   rounding error in between. The data and the noise weights are never interpolated.
'''
from pystoch.searches.directions import DirectionSearch
from pystoch.searches.harmonics import HarmonicSearch
from pystoch.searches.pixels import PixelSearch


def make_searches(frameset, frame_param, parameters):
    '''The searches that the parameters ask for.'''
    if parameters.nbr:
        kinds = [DirectionSearch]
    else:
        kinds = [PixelSearch] * parameters.pixel + [HarmonicSearch] * parameters.sph
    return [kind(frameset, frame_param, parameters) for kind in kinds]
