'''Detector locations and responses, sidereal time, and the response of a pair of detectors.

Authors: Anirban Ain, Jishnu Suresh, Sudhagar Suyamprakasam and Sanjit Mitra.
'''
import configparser

import numpy as np

C_SI = 299792458e0                      # speed of light in vacuum, m s^-1
EARTH_RATE = 7.292115838261945e-05      # rotation of the Earth, rad s^-1
GPS2000 = 630720013.0                   # GPS time of 1/1/2000 00:00:00 UTC
POLARIZATIONS = ('T', 'V', 'S')          # tensor, vector, scalar
GMST2000 = 1.7446930362926378           # Greenwich mean sidereal time at GPS2000, rad

# Names, precision, location (m, from the centre of the Earth) and response matrix (row by row).
# https://dcc.ligo.org/public/0072/P000006/000/P000006-D.pdf
# https://journals.aps.org/prd/pdf/10.1103/PhysRevD.63.042003
_TABLE = [
    (('GEO', 'G1', 'G'), 'float64',
     [3856309.94926, 666598.95631699, 5019641.41724999],
     [-0.096824981272, -0.365782320499, 0.12213729322,
      -0.365782320499, 0.222968116403, 0.249717414379,
      0.12213729322, 0.249717414379, -0.126143142581]),
    (('LHO', 'H1', 'H2', 'H'), 'float64',
     [-2161414.92635999, -3834695.17889, 4600350.22664],
     [-0.392614096403, -0.077613413334, -0.247389048338,
      -0.077613413334, 0.319524079561, 0.227997839451,
      -0.247389048338, 0.227997839451, 0.073090031743]),
    (('LLO', 'L1', 'L'), 'float64',
     [-74276.0447238, -5496283.71970999, 3224257.01744],
     [0.411280870438, 0.140210270882, 0.247294589877,
      0.140210270882, -0.109005689621, -0.181615635753,
      0.247294589877, -0.181615635753, -0.302275151014]),
    (('VIRGO', 'V1', 'V'), 'float64',
     [4546374.099, 842989.697626, 4378576.96241],
     [0.243874043226, -0.099083781242, -0.232576221228,
      -0.099083781242, -0.447825849056, 0.187833100557,
      -0.232576221228, 0.187833100557, 0.20395180583]),
    (('KAGRA', 'K1'), 'float32',
     [-3777336.024, 3484898.411, 3765313.697],
     [-0.18598965, 0.1531668, -0.32495147,
      0.1531668, 0.3495183, -0.1708744,
      -0.32495147, -0.1708744, -0.16352864]),
    (('LIGO-INDIA', 'LIO', 'I1'), 'float32',
     [1450526.82294155, 6011058.39047265, 1558018.27884102],
     [0.47082368, -0.12090825, 0.0279526,
      -0.12090825, -0.00105003, 0.11583696,
      0.0279526, 0.11583696, -0.46977365]),
]
_DETECTORS = {name: (np.array(location, dtype=kind), np.array(response, dtype=kind))
              for names, kind, location, response in _TABLE for name in names}


def add_detectors(file_name):
    '''Add detectors from an ini file. Each section is a name, with location (3 numbers) and response (9 numbers).'''
    config = configparser.ConfigParser()
    if not config.read(file_name):
        raise ValueError(f"detector_file '{file_name}' does not exist.")
    for name in config.sections():
        location, response = (np.array(config.get(name, key, fallback='').replace(',', ' ').split(), dtype=float)
                              for key in ('location', 'response'))
        if location.size != 3 or response.size != 9:
            raise ValueError(f"Detector {name} in {file_name} needs 3 numbers for location and 9 for response.")
        if name in _DETECTORS and not (np.allclose(location, _DETECTORS[name][0]) and np.allclose(response, _DETECTORS[name][1])):
            raise ValueError(f"Detector {name} in {file_name} has the name of a detector that PyStoch already knows.")
        _DETECTORS.setdefault(name, (location, response))


def gmst_calculate(gps_time):
    '''Greenwich mean sidereal time in rad, not reduced to one turn.

    The same as GPStoGreenwichMeanSiderealTime.m of the Matlab pipeline.'''
    return EARTH_RATE * (gps_time - GPS2000) + GMST2000


def gwdetectors(detector):
    '''Location (m) and response matrix (9 numbers) of a detector, as a dictionary.'''
    if detector not in _DETECTORS:
        raise ValueError(f'Unknown detector {detector!r}. Use one of {list(_DETECTORS)}.')
    location, response = _DETECTORS[detector]
    return {'Detector Name': detector, 'Response': response, 'Location': location}


def light_travel_time(ifo1, ifo2):
    '''Light travel time between two detectors, in seconds.'''
    return float(np.linalg.norm(gwdetectors(ifo1)['Location'] - gwdetectors(ifo2)['Location'])) / C_SI


def ehat(phi, theta):
    '''Cartesian direction for the hour angle phi and the declination theta, as (x y z, ...).'''
    cos_theta = np.cos(theta)
    return np.stack(np.broadcast_arrays(np.cos(phi) * cos_theta, -np.sin(phi) * cos_theta, np.sin(theta)))


def arrival_time(detector, gps_time, phi, theta):
    '''Arrival time at a detector with respect to the centre of the Earth, in seconds.

    phi is the right ascension and theta the polar angle (pi/2 - declination) of the source, in rad.'''
    direction = ehat(gmst_calculate(gps_time) - phi, np.pi / 2 - theta)
    return np.tensordot(gwdetectors(detector)['Location'], direction, axes=1) / C_SI


def combined_antenna_response_t_delay(ifo1, ifo2, gps_time, phi, theta, GW_polarization='T'):
    '''Combined antenna response of two detectors, and the time delay between them in seconds.

    With the unit vectors m, n perpendicular to the direction l of the source, the response is the sum over::

        'T', tensor:  plus (mm - nn) and cross (mn + nm)
        'V', vector:  x (ml + lm) and y (nl + ln)
        'S', scalar:  breathing (mm + nn) and longitudinal (sqrt(2) ll)

    of the products of the two detectors (Nishizawa et al., arXiv:0903.0528).

    gps_time, phi (right ascension, rad) and theta (polar angle, rad) are broadcast against each other, so
    gps_time of shape (segments, 1) gives (segments, pixels).'''
    if GW_polarization not in POLARIZATIONS:
        raise ValueError(f'Unknown polarization {GW_polarization!r}. Use one of {POLARIZATIONS}.')
    hour = gmst_calculate(gps_time) - phi
    sin_h, cos_h, sin_t, cos_t = np.sin(hour), np.cos(hour), np.sin(theta), np.cos(theta)
    # unit vectors perpendicular to the direction of the source
    m = np.stack(np.broadcast_arrays(-sin_h, -cos_h, 0.0 * sin_t))
    n = np.stack(np.broadcast_arrays(-cos_h * cos_t, sin_h * cos_t, sin_t))
    along = np.stack(np.broadcast_arrays(-cos_h * sin_t, sin_h * sin_t, -cos_t))

    def pattern(detector):
        response = gwdetectors(detector)['Response'].reshape(3, 3)

        def on(a, b):
            return np.sum(a * np.tensordot(response, b, axes=1), axis=0)
        if GW_polarization == 'T':
            return on(m, m) - on(n, n), on(n, m) + on(m, n)
        if GW_polarization == 'V':
            return on(m, along) + on(along, m), on(n, along) + on(along, n)
        return on(m, m) + on(n, n), np.sqrt(2) * on(along, along)

    (first1, second1), (first2, second2) = pattern(ifo1), pattern(ifo2)
    delay = arrival_time(ifo2, gps_time, phi, theta) - arrival_time(ifo1, gps_time, phi, theta)
    return np.squeeze(first1 * first2 + second1 * second2), np.squeeze(delay)


def display_time(seconds, granularity=2):
    '''A time in words, such as "1 hour, 1 minute".'''
    result = []
    for name, count in (('weeks', 604800), ('days', 86400), ('hours', 3600), ('minutes', 60), ('seconds', 1)):
        value = int(seconds // count)
        if value:
            seconds -= value * count
            result.append(f"{value} {name.rstrip('s') if value == 1 else name}")
    return ', '.join(result[:granularity])
