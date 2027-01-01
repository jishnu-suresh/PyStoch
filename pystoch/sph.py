'''Spherical harmonic (SpH) coefficients of complex maps.'''
import healpy as hp
import numpy as np


def complex_getlm(l_max):
    '''l and m in the order of our a_lm arrays: m from -l_max to l_max, and for each m all l.

    Like hp.Alm.getlm, with the negative m in addition.'''
    l_pos, m_pos = hp.Alm.getlm(l_max)
    extra = slice(l_max + 1, None)
    return np.array([np.append(l_pos[extra][::-1], l_pos), np.append(-m_pos[extra][::-1], m_pos)])


def complex_map2alm(m, lmax):
    '''a_lm of a complex HEALPix map, for positive and negative m.'''
    real, imag = hp.map2alm(np.real(m), lmax), hp.map2alm(np.imag(m), lmax)
    l_all, m_all = complex_getlm(lmax)
    i = hp.Alm.getidx(lmax, l_all, np.abs(m_all))
    return np.where(m_all < 0, (1 - 2 * (m_all % 2)) * np.conj(real[i] - 1j * imag[i]), real[i] + 1j * imag[i])


def part_alm(alm):
    '''Split a_lm into the parts of a purely real and a purely imaginary map. The last axis is lm.'''
    lmax = int(np.sqrt(np.shape(alm)[-1]) - 1)
    m_all = complex_getlm(lmax)[1]
    mirror = np.arange(m_all.size)[::-1].copy()             # the place of (l, -m)
    mirror[m_all == 0] = np.flatnonzero(m_all == 0)
    alm = np.asarray(alm)
    alm_real = 0.5 * (alm + (1 - 2 * (m_all % 2)) * np.conj(alm[..., mirror]))
    return alm_real, alm - alm_real


def parity_mask(lmax):
    '''1 where l + l\' is even, 0 where it is odd.'''
    l_all = complex_getlm(lmax)[0]
    return 1 - (l_all[:, None] + l_all[None, :]) % 2


def fisher_zeros(fisher):
    '''Set the elements of the beam matrix with odd l + l\' to zero.'''
    return fisher * parity_mask(int(np.sqrt(np.shape(fisher)[1]) - 1))
