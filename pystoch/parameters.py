'''The parameters of a run and of a frameset, from their ini files.'''
import configparser
import os
import re

import healpy as hp
import numpy as np

from pystoch.detectors import POLARIZATIONS, add_detectors


def read_sources(file_name):
    '''[(name, right ascension in hours, declination in degrees)] from a text file; # starts a comment.'''
    if not os.path.isfile(file_name):
        raise ValueError(f"source_list '{file_name}' does not exist.")
    sources = []
    with open(file_name) as f:
        for number, line in enumerate(f, 1):
            words = line.split('#')[0].replace(',', ' ').split()
            if not words:
                continue
            try:
                name, ra, dec = words[0], float(words[1]), float(words[2])
                good = len(words) == 3 and re.fullmatch(r'[\w.+-]+', name) and 0 <= ra < 24 and -90 <= dec <= 90
            except (ValueError, IndexError):
                good = False
            if not good:
                raise ValueError(f"{file_name}, line {number}: expected a name without spaces, raHr (0 to 24) and decDeg (-90 to 90).")
            sources.append((name, ra, dec))
    names = [name for name, _, _ in sources]
    if not sources or len(set(names)) < len(names):
        raise ValueError(f"{file_name} must have at least one source, and every name only once.")
    return sources


class PystochParam:
    '''The parameters of a run, from the [parameters] section of a file.

    override_params is a dictionary with the attribute names below; it wins over the file.'''

    # attribute: (name in the file, type, default, explanation)
    FIELDS = {
        'nside': ('nside', int, None, 'HEALPix nside (power of 2)'),
        'f_min': ('f_min', float, 20.0, 'lowest frequency in Hz, 0 for all that is available'),
        'f_max': ('f_max', float, None, 'highest frequency in Hz, 0 for all that is available'),
        'notching': ('notching', bool, False, 'remove the frequencies in notch_list'),
        'notch_list': ('notch_list', str, None, 'text file with the notches: lowest and highest frequency'),
        'pixel': ('pixel', bool, None, 'make maps in the pixel basis'),
        'sph': ('sph', bool, None, 'make maps in the spherical harmonic (SpH) basis'),
        'lmax': ('lmax', int, None, 'largest l (default: 2 nside)'),
        'beam': ('beam', bool, False, 'calculate the broadband beam matrix'),
        'beam_memory': ('beam_memory', float, 4.0, 'memory in GB for the pixel beam matrix; a larger one is made and written in pieces (hdf5)'),
        'output_map_path': ('output_map_location', str, None, 'folder for the results'),
        'output_format': ('output_format', str, 'hdf5', 'hdf5 or pickle'),
        'precision': ('precision', str, 'double', 'precision of the saved maps: double or single; the calculation is always double'),
        'combine_baselines': ('combine_baselines', bool, False, 'also save the joint maps of all the processed framesets'),
        'part': ('part', str, None, 'for many jobs: 3/10 is the third of ten parts of the band; join_maps joins the results'),
        'multi_thread': ('multithreading', bool, True, 'use more than one thread'),
        'n_thread': ('multi_threads', int, 4, 'number of threads, 0 for all processors'),
        'nbr': ('nbr', bool, False, 'narrowband search in the direction raHr, decDeg'),
        'source_list': ('source_list', str, None, 'text file with many sources for nbr: name, raHr, decDeg on each line'),
        'nbr_nside': ('nbr_nside', int, 0, '0: the exact direction; 256: the centre of an nside 256 pixel, as in PyStoch-Main'),
        'raHr': ('raHr', float, None, 'right ascension in hours'),
        'decDeg': ('decDeg', float, None, 'declination in degrees'),
        'direction': ('direction', str, None, 'name of the direction'),
        'alpha': ('alpha', float, None, 'spectral index'),
        'fRef': ('fRef', float, 25.0, 'reference frequency in Hz'),
        'Hf_file': ('Hf_file', str, None, 'text file with f and H(f), instead of alpha'),
        'GW_polarization': ('GW_polarization', str, 'T', 'T for tensor, V for vector, S for scalar'),
        'detector_file': ('detector_file', str, None, 'ini file with more detectors: location and response'),
        'injection': ('injection', bool, False, 'calculate the map of an injected sky'),
        'inj_map_path': ('inj_map_path', str, None, 'text file with the HEALPix map to inject'),
    }

    def __init__(self, param_file, override_params=None, info_logger=None):
        config = configparser.ConfigParser()
        if not config.read(param_file):
            raise ValueError(f"Parameter file '{param_file}' not found.")
        get = {int: config.getint, float: config.getfloat, bool: config.getboolean, str: config.get}
        for key, (name, kind, default, _) in self.FIELDS.items():
            setattr(self, key, get[kind]('parameters', name, fallback=default))

        for key, value in (override_params or {}).items():
            if key not in self.FIELDS:
                raise ValueError(f"Unknown parameter '{key}'.")
            if info_logger:
                info_logger.info(f"Overriding parameter {key}: {getattr(self, key)} -> {value}")
            setattr(self, key, value)
        self._check(info_logger)

    @property
    def threads(self):
        '''The number of threads to use.'''
        if not self.multi_thread:
            return 1
        return self.n_thread or os.cpu_count()

    @property
    def part_numbers(self):
        '''(3, 10) for part: 3/10. Without parts it is (1, 1).'''
        if not self.part:
            return 1, 1
        found = re.fullmatch(r'\s*(\d+)\s*/\s*(\d+)\s*', str(self.part))
        number, parts = (int(x) for x in found.groups()) if found else (0, 0)
        if not 1 <= number <= parts:
            raise ValueError(f"part must be like 3/10, from 1/10 to 10/10, and not '{self.part}'")
        return number, parts

    @property
    def part_label(self):
        '''_part03of10 for the names of the files, or nothing.'''
        number, parts = self.part_numbers
        return f'_part{number:0{len(str(parts))}d}of{parts}' if self.part else ''

    def _check(self, info_logger):
        for key in ('nside', 'pixel', 'sph', 'beam', 'f_max', 'output_map_path'):
            if getattr(self, key) is None:
                raise ValueError(f"Parameter '{self.FIELDS[key][0]}' must be provided in the parameter file or via command line.")
        if not hp.isnsideok(self.nside, nest=True):
            raise ValueError("nside should be power of 2")
        if self.notching and self.notch_list is None:
            raise ValueError("notch_list must be provided when notching is True")
        if self.output_format not in ('pickle', 'hdf5'):
            raise ValueError("output_format must be pickle or hdf5")
        if self.precision not in ('double', 'single'):
            raise ValueError("precision must be double or single")
        if self.precision == 'single' and self.output_format != 'hdf5':
            raise ValueError("precision: single needs output_format: hdf5")
        if self.GW_polarization not in POLARIZATIONS:
            raise ValueError("GW_polarization must be T, V or S")
        if not self.beam_memory > 0:
            raise ValueError("beam_memory must be more than 0")
        _ = self.part_numbers       # raises an error if part is wrong
        if self.lmax is None:
            self.lmax = 2 * self.nside

        if self.nbr:
            self.pixel = True
            self.sph = self.beam = self.injection = False
            if self.source_list is not None:
                self.sources = read_sources(self.source_list)
            elif self.raHr is None or self.decDeg is None or self.direction is None:
                raise ValueError("raHr, decDeg, and direction (or source_list) must be provided when nbr is True")
            else:
                self.sources = [(self.direction, self.raHr, self.decDeg)]
            if info_logger and (self.Hf_file is not None or self.alpha != 3):
                info_logger.warning('In the narrowband search H(f) multiplies ptEst and map_snr, but not sig. Use alpha: 3 for the strain power and its SNR.')
            if self.nbr_nside != 0 and not hp.isnsideok(self.nbr_nside, nest=True):
                raise ValueError("nbr_nside should be 0 or a power of 2")

        if self.detector_file is not None:
            add_detectors(self.detector_file)

        if self.injection:
            if self.inj_map_path is None:
                raise ValueError("inj_map_path must be provided when injection is True.")
            if not os.path.isfile(self.inj_map_path):
                raise ValueError(f"inj_map_path '{self.inj_map_path}' does not exist.")
            self.inj_map = np.loadtxt(self.inj_map_path)
            if self.inj_map.size != hp.nside2npix(self.nside):
                self.inj_map = hp.ud_grade(self.inj_map, self.nside)
                if info_logger:
                    info_logger.warning(f"The injected map was changed to nside {self.nside}.")

        self.numerical_Hf = self.Hf_file is not None
        if not self.numerical_Hf and self.alpha is None:
            raise ValueError("Either Hf_file or alpha must be provided.")
        if self.numerical_Hf and not os.path.isfile(self.Hf_file):
            raise ValueError(f"Hf_file '{self.Hf_file}' does not exist.")


class FramesetParam:
    '''The parameters of a set of frames, from its section of framesets.ini.'''

    FIELDS = {
        'path': str, 'total_frames': int, 'process': bool, 'ifo1': str, 'ifo2': str,
        'deltaF': float, 'fhigh': float, 'flow': float,
        'segDuration': int,             # seconds from one folded segment to the next
        'GPSStart': int, 'GPSEnd': int, # virtual for folded data
        'winFactor': float, 'w1w2bar': float, 'bias': float,
    }

    def __init__(self, framesets_file, set_name):
        config = configparser.ConfigParser()
        if not config.read(framesets_file):
            raise ValueError(f'{framesets_file} not found. Run read_frames first.')
        if not config.has_section(set_name):
            raise ValueError(f'{set_name} is not in {framesets_file}.')
        get = {int: config.getint, float: config.getfloat, bool: config.getboolean, str: config.get}
        self.frameset_name = set_name
        try:
            for key, kind in self.FIELDS.items():
                setattr(self, key, get[kind](set_name, key))
        except configparser.NoOptionError as e:
            raise ValueError(f"The parameter '{e.option}' of {set_name} is missing in {framesets_file}.") from e
