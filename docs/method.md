# Method

For a segment $t$, a frequency $f$ and a pixel $p$, the dirty map is

$$X_p(f) \propto H(f) \sum_t \frac{C(t, f)}{\sigma^2(t, f)}\, \gamma^*_p(t, f)$$

and the beam matrix is the sum of $H^2 \gamma_p \gamma^*_{p'} / \sigma^2$ over the segments and the frequencies. `pystoch.reference`
has this as it stands. `pystoch.searches` gives the same numbers with fewer operations:

1. **Waves in the hour angle.** The Earth only rotates, so on a ring of the HEALPix map $\gamma^*$ depends on the sidereal time and
   the right ascension through their difference alone, and it is periodic in it:
   $\gamma^*(t, p) = \sum_n c_n(f)\, e^{i n\,\mathrm{GMST}(t)}\, e^{-i n\,\mathrm{RA}(p)}$. The $c_n$ fall off faster than
   exponentially for $|n| > 2 \pi f \times$ (light travel time). The sum over the segments is then needed once for each $n$ and not
   for each pixel, and an FFT along each ring gives the pixels.
2. **Spherical harmonics.** The sum over the segments is needed once for each $m$, and for the beam matrix once for each $m - m'$.
3. **Frequencies.** $\gamma^*$ changes slowly with the frequency. For the beam matrix, the harmonics and the single directions it is
   calculated at 15 Chebyshev nodes in each 32 Hz (for H1L1) and interpolated to rounding error. Data and noise weights are never
   interpolated.
