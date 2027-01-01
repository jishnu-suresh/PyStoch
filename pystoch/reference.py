'''The direct calculation of the maps, from the definitions. It is slow, and the reference for the tests.'''
import healpy as hp
import numpy as np

from pystoch.sph import complex_map2alm, fisher_zeros, part_alm


class PystochResults:
    ''' Class to pack all the results.'''
    def __init__(self,pystoch_param):
        pix_map_size = hp.nside2npix(pystoch_param.nside)
        sph_map_size = (pystoch_param.lmax+1)**2
        self.fisher_f_pix = np.zeros((pix_map_size,pix_map_size), dtype = 'complex128')
        self.fisher_f_sph = np.zeros((sph_map_size,sph_map_size), dtype = 'complex128')

        if pystoch_param.nbr:
            self.map_dirty_f_pix = 0.0j
        else:
            self.map_dirty_f_pix = np.zeros((pix_map_size), dtype = 'complex128')
        self.map_dirty_f_sph = np.zeros((sph_map_size), dtype = 'complex128')
        self.map_inj_f_pix = np.zeros((pix_map_size), dtype = 'complex128')
        self.map_inj_f_sph = np.zeros((sph_map_size), dtype = 'complex128')
        self.f_rearrange = 0.0


def calculate_maps(ll,f,frameset,frame_param,pystoch_param):
    ''' Computing all the maps (in both pixel and sph) along with the beam function for one frequency,
    directly from the definition. The pipeline uses the faster sums in searches/; this function
    is the reference that pystoch_check and the tests compare them with.'''
    results = PystochResults(pystoch_param)
    results.f_rearrange = frameset.f_all[ll]
    if ~frameset.notch_array[ll]:
        return results

    # Overlap Reduction Function (ORF) is calculated using the ORF seed matrices
    gamma_star = frameset.combined_antenna_response * np.exp(-1j*(2*np.pi*f)*frameset.t_delay)

    if pystoch_param.pixel:
    # pixel maps
        map_dirty_f_pix = np.dot(frameset.csd[ll]*frameset.sigma_sq_inv[ll],gamma_star)*frame_param.segDuration * frameset.H_f[ll]
        results.map_dirty_f_pix = np.squeeze(map_dirty_f_pix)*frameset.norm_map

    if pystoch_param.sph:
        # ORF in SpH basis for the first segment
        gamma_star_sph_0 = complex_map2alm(gamma_star[0], pystoch_param.lmax)
        # Repeating the first SpH map by number of segments
        gamma_star_sph_0_mat = np.repeat(np.expand_dims(gamma_star_sph_0,axis=1),np.size(frameset.GPSmid),axis=1).T
        # Calculating ORF in SpH basis for all segments by multiplying np.exp(-i * m * sky_rotation * t) with the first ORF in SpH
        gamma_star_sph = gamma_star_sph_0_mat * frameset.sph_phase_neg
        # Map calculation in SpH
        map_dirty_f_sph = np.dot(frameset.csd[ll]*frameset.sigma_sq_inv[ll],gamma_star_sph)*frame_param.segDuration * frameset.H_f[ll]
        map_dirty_f_sph, _ = part_alm(np.squeeze(map_dirty_f_sph))
        results.map_dirty_f_sph = map_dirty_f_sph*frameset.norm_map


    # Full Fisher Matrix:
    if pystoch_param.beam:
        if pystoch_param.pixel:
            fisher_f_pix =  np.dot((frameset.sigma_sq_inv[ll]*gamma_star.T).conjugate(), gamma_star).squeeze() * (frame_param.segDuration ** 2) * (frameset.H_f[ll] ** 2)
            results.fisher_f_pix = fisher_f_pix * frameset.norm_fisher
            if pystoch_param.injection:
                results.map_inj_f_pix = np.dot(fisher_f_pix, pystoch_param.inj_map) * frameset.norm_fisher

        if pystoch_param.sph:
            fisher_f_sph = np.dot((frameset.sigma_sq_inv[ll]*gamma_star_sph.T), gamma_star_sph.conjugate()).squeeze()
            fisher_f_sph = fisher_f_sph * (frame_param.segDuration ** 2) * (frameset.H_f[ll] ** 2)
            results.fisher_f_sph = fisher_zeros(fisher_f_sph*frameset.norm_fisher)
            if pystoch_param.injection:
                results.map_inj_f_sph = np.dot(fisher_f_sph, complex_map2alm(pystoch_param.inj_map,pystoch_param.lmax)).squeeze() * frameset.norm_fisher

    return results


def calculate_fisher_diag(frameset,frame_param):
    ''' Calculating the fisher diagonal matrix.'''
    fisher_diag_pix = np.matmul(frameset.sigma_sq_inv,np.square(frameset.combined_antenna_response))*(frame_param.segDuration**2)

    return (fisher_diag_pix*frameset.norm_fisher)
