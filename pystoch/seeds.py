'''The directions of a search, and the seeds of the overlap reduction function: time delay and antenna response.'''
import healpy as hp
import numpy as np

from pystoch.detectors import combined_antenna_response_t_delay


def map_directions(parameters):
    '''Polar angle and right ascension of the pixels, or of the sources of a narrowband search.'''
    if not parameters.nbr:
        return hp.pix2ang(parameters.nside, np.arange(hp.nside2npix(parameters.nside)))
    ra, dec = np.array([(ra * 15, dec) for _, ra, dec in parameters.sources]).T
    if parameters.nbr_nside == 0:
        return np.radians(90 - dec), np.radians(ra)
    return hp.pix2ang(parameters.nbr_nside, hp.ang2pix(parameters.nbr_nside, ra, dec, lonlat=True))


def seed_matrices(GPSmid, parameters, frame_param, dataset=None):
    '''Time delay and antenna response as (segment, pixel), the seeds of the overlap reduction function.'''
    theta, phi = map_directions(parameters)
    response, delay = combined_antenna_response_t_delay(frame_param.ifo1, frame_param.ifo2, np.reshape(GPSmid, (-1, 1)),
                                                        phi, theta, GW_polarization=parameters.GW_polarization)
    shape = (np.size(GPSmid), np.size(theta))
    return delay.reshape(shape), response.reshape(shape)
