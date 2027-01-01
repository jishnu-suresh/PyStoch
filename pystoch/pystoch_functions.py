'''The names that this module had in PyStoch 1.2.5. They are now in folded_data, spectrum, seeds, sph and _terminal.'''
from pystoch._terminal import BOLD, ENDC, TCYAN, TGREEN, TRED, TYELLOW, ascii_art  # noqa: F401
from pystoch.folded_data import load_frame_data  # noqa: F401
from pystoch.seeds import seed_matrices  # noqa: F401
from pystoch.spectrum import make_notch_array, spectral_index  # noqa: F401
from pystoch.sph import complex_getlm, complex_map2alm, fisher_zeros, part_alm  # noqa: F401
