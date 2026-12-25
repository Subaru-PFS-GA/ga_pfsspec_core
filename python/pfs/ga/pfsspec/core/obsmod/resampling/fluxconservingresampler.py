import numpy as np
from scipy.interpolate import interp1d
from astropy import units as u

from .binning import Binning
from .resampler import Resampler

class FluxConservingResampler(Resampler):
    def __init__(self, kind=None, orig=None):
        super().__init__(orig=orig)

        if not isinstance(orig, FluxConservingResampler):
            self.kind = kind if kind is not None else 'linear'
        else:
            self.kind = orig.kind

    def resample_flux(self, wave, wave_edges, flux, flux_err=None, mask=None, mask_bits=None,
                      target_wave=None, target_wave_edges=None):

        if mask is not None and self.kind != 'linear':
            raise NotImplementedError('Masks are only supported with linear interpolation.')

        target_wave = target_wave if target_wave is not None else self.target_wave
        target_wave_edges = target_wave_edges if target_wave_edges is not None else self.target_wave_edges

        # Find wave edges if they're not provided and make sure they're 1d arrays (no gaps between bins)
        # TODO: maybe we should allow for gaps between bins and use 2d edges array
        wave_edges = wave_edges if wave_edges is not None else self.find_wave_edges(wave)
        wave_edges = Binning.get_wave_edges_1d(wave_edges)
        target_wave_edges = target_wave_edges if target_wave_edges is not None else self.find_wave_edges(target_wave)
        target_wave_edges = Binning.get_wave_edges_1d(target_wave_edges)

        if flux is None:
            ip_value = None
            ip_mask = None
        else:
            # Zero out the masked pixels, as well as nan and inf values, in the input because those would
            # compromise the running sum. Target pixels that overlap with them are masked out below.
            good = self._get_good_pixels(flux, mask, mask_bits)
            
            # (Numerically) integrate the flux density as a function of wave at the upper
            # edges of the wavelength bins. Always sum up in float64, regardless of the type
            # of flux, because the rounding errors of a float32 running sum are significant.
            cs = np.empty_like(wave_edges, dtype=np.float64)
            cs[0] = 0.0
            cs[1:] = np.cumsum(np.where(good, flux, 0.0) * np.diff(wave_edges), dtype=np.float64)
            ip = interp1d(wave_edges, cs, bounds_error=False, fill_value=(np.nan, np.nan), assume_sorted=True, kind=self.kind)
                        
            # Interpolate the integral and take the numerical differential
            if target_wave_edges.ndim == 1:
                ip_value = np.diff(ip(target_wave_edges)) / np.diff(target_wave_edges)
            elif target_wave_edges.ndim == 2:
                ip_value = (ip(target_wave_edges[1]) - ip(target_wave_edges[0])) / (target_wave_edges[1] - target_wave_edges[0])
            else:
                raise NotImplementedError()
            
            # Generate a mask if resampling outside original coverage
            ip_mask = ~np.isnan(ip_value) & (wave[0] <= target_wave_edges[:-1]) & (target_wave_edges[1:] <= wave[-1])

            # Do not use any of the target pixels that overlap with a bad pixel
            all_good = self._all_source_pixels_good(good, *self._get_overlapping_pixel_range(wave_edges, target_wave_edges))
            ip_mask &= all_good
            ip_value = np.where(all_good, ip_value, np.nan)
            
        # TODO: some time can be saved by only building the interpolator between the min and max of target_wave

        if flux_err is None:
            ip_error = None
        else:
            # For the error vector, use nearest-neighbor interpolations
            # later we can figure out how to do this correctly and add correlated noise, etc.

            # TODO: do this with correct propagation of error
            ip = interp1d(wave, flux_err, kind='nearest', assume_sorted=True)
            ip_error = ip(target_wave)

        return ip_value, ip_error, ip_mask
