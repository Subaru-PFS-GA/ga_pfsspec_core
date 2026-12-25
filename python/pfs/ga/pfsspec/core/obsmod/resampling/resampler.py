import numpy as np
from scipy.interpolate import interp1d

from pfs.ga.pfsspec.core import PfsObject
from pfs.ga.pfsspec.core.util.copy import *
from .binning import Binning

class Resampler(PfsObject):
    """
    Base class for resampling algorithms.

    Every target pixel is calculated from a set of source pixels. The set depends on the algorithm
    and it is always a contiguous range, see `get_source_pixel_range`. The same source pixels are used to
    resample the mask and to decide if a target pixel is valid:

    - A target pixel is valid only if all of its source pixels are good.
    - The resampled mask is the bitwise or of the mask of all source pixels, including the bits that
      do not make the pixel invalid.

    The mask can be boolean or integer. If it is boolean, True means that the pixel is good and
    `mask_bits` is ignored. If it is an integer, a pixel is good when none of `mask_bits` are set.
    When `mask_bits` is None, any bit makes the pixel bad.
    """

    def __init__(self, target_wave=None, target_wave_edges=None, orig=None):
        super().__init__(orig=orig)
        
        if not isinstance(orig, Resampler):
            self.target_wave = target_wave
            self.target_wave_edges = target_wave_edges
        else:
            self.target_wave = safe_deep_copy(orig.target_wave)
            self.target_wave_edges = safe_deep_copy(orig.target_wave_edges)

    def init(self, target_wave, target_wave_edges=None):
        self.target_wave = target_wave
        self.target_wave_edges = target_wave_edges if target_wave_edges is not None else self.find_wave_edges(target_wave)

    def reset(self):
        self.target_wave = None
        self.target_wave_edges = None

    def find_wave_edges(self, wave):
        return Binning.find_wave_edges(wave)

    def find_wave_centers(self, wave_edges):
        # TODO: Do not automatically assume linear binning
        return 0.5 * (wave_edges[1:] + wave_edges[:-1])

    def get_source_pixel_range(self, wave, wave_edges, target_wave, target_wave_edges):
        """
        Find the source pixels that each target pixel is calculated from.

        By default, these are the source pixels that overlap with the target pixel. Override this
        function if the algorithm uses a different set of source pixels.

        Returns
        -------
        first, last : array of int
            The source pixels of target pixel `i` are `first[i]:last[i]`. The range is empty if there
            are no source pixels.
        """

        return self._get_overlapping_pixel_range(wave_edges, target_wave_edges)

    def _get_overlapping_pixel_range(self, wave_edges, target_wave_edges):
        # Source pixels that overlap with the target pixels
        wave_edges = Binning.get_wave_edges_1d(wave_edges)
        target_wave_edges = Binning.get_wave_edges_1d(target_wave_edges)

        first = np.searchsorted(wave_edges[1:], target_wave_edges[:-1], side='right')
        last = np.searchsorted(wave_edges[:-1], target_wave_edges[1:], side='left')
        return first, np.maximum(first, last)

    def _get_neighbor_pixel_range(self, wave, target_wave):
        # Source pixels used for linear interpolation: the two neighbors or, if the centers
        # coincide, a single pixel. There are none outside the coverage of the source.
        last = np.searchsorted(wave, target_wave, side='right')
        first = np.maximum(last - 1, 0)
        last = np.where(wave[first] == target_wave, last, last + 1)

        outside = (target_wave < wave[0]) | (wave[-1] < target_wave)
        return first, np.where(outside, first, last)

    def _get_good_pixels(self, value, mask=None, mask_bits=None):
        # True for each source pixel that has a finite value and is not masked
        good = np.isfinite(value)
        if mask is None:
            return good
        elif mask.dtype == bool:
            return good & mask
        elif mask_bits is None:
            return good & (mask == 0)
        else:
            return good & ((mask & mask_bits) == 0)

    def _all_source_pixels_good(self, good, first, last):
        # True for each target pixel that has no bad source pixels
        bad_count = np.concatenate([[0], np.cumsum(~good)])
        return bad_count[last] == bad_count[first]

    def resample_flux(self, wave, wave_edges, value, error=None, mask=None, mask_bits=None,
                      target_wave=None, target_wave_edges=None):
        """
        Resample the flux and its error.

        Returns
        -------
        value, error : array
            Resampled flux and error.
        mask : array of bool
            True where the resampled flux is valid. The value is NaN in pixels with bad source pixels.
            Use `resample_mask` to resample the mask itself.
        """

        raise NotImplementedError()

    def resample_line(self, wave, wave_edges, line, line_err=None, mask=None, mask_bits=None,
                      target_wave=None, target_wave_edges=None):
        """
        Resample the normalized flux with linear interpolation. The mask is treated the same way
        as in `resample_flux`.
        """

        target_wave = target_wave if target_wave is not None else self.target_wave
        target_wave_edges = target_wave_edges if target_wave_edges is not None else self.target_wave_edges

        if line is None:
            ip_value = None
            ip_mask = None
        else:
            # Bad pixels are zeroed out because nan would affect the target pixels that do not depend on them
            good = self._get_good_pixels(line, mask, mask_bits)
            ip = interp1d(wave, np.where(good, line, 0.0), kind='linear', assume_sorted=True, bounds_error=False, fill_value=(np.nan, np.nan))
            ip_value = ip(target_wave)
            ip_mask = ~np.isnan(ip_value) & (wave[0] <= target_wave) & (target_wave <= wave[-1])

            # Do not use any of the target pixels that are interpolated from a bad pixel
            ip_mask &= self._all_source_pixels_good(good, *self._get_neighbor_pixel_range(wave, target_wave))
            ip_value = np.where(ip_mask, ip_value, np.nan)

        if line_err is None:
            ip_error = None
        else:
            ip = interp1d(wave, line_err, kind='nearest', assume_sorted=True, bounds_error=False, fill_value=(np.nan, np.nan))
            ip_error = ip(target_wave)

        return ip_value, ip_error, ip_mask

    def resample_function(self, wave, wave_edges, func, mask=None, target_wave=None, target_wave_edges=None):
        """
        Interpolate a simple function, such as the flux correction vector or the flux extinction curve.
        This is a simple 1D interpolation of the function values at the target wavelengths.
        """

        target_wave = target_wave if target_wave is not None else self.target_wave
        target_wave_edges = target_wave_edges if target_wave_edges is not None else self.target_wave_edges

        if func is None:
            ip_value = None
            ip_mask = None
        else:
            ip = interp1d(wave, func, kind='linear', assume_sorted=True, bounds_error=False, fill_value=(np.nan, np.nan))
            ip_value = ip(target_wave)
            ip_mask = ~np.isnan(ip_value) & (wave[0] <= target_wave) & (target_wave <= wave[-1])

        return ip_value, ip_mask
   
    def resample_mask(self, wave, wave_edges, mask, target_wave=None, target_wave_edges=None):
        """
        Resample the mask by combining the mask of all source pixels of each target pixel.

        If the mask is an integer, this is the bitwise or of the source pixels, including all bits.
        If the mask is boolean, where True means good, the result is True if all source pixels are good.
        """

        # If no mask is provided, return None.
        if mask is None:
            return None
        
        wave_edges = wave_edges if wave_edges is not None else self.find_wave_edges(wave)
        target_wave = target_wave if target_wave is not None else self.target_wave
        
        if target_wave_edges is not None:
            pass
        elif self.target_wave_edges is not None:
            target_wave_edges = self.target_wave_edges
        else:
            target_wave_edges = self.find_wave_edges(target_wave)

        first, last = self.get_source_pixel_range(wave, wave_edges, target_wave, target_wave_edges)

        if mask.dtype == bool:
            return self._all_source_pixels_good(mask, first, last)
        else:
            # Reduce between each pair of `first` and `last`. Add an extra item because the indices can point
            # to the end of the array. If the range is empty, `reduceat` returns an item instead of zero.
            idx = np.stack([first, last], axis=-1).ravel()
            target_mask = np.bitwise_or.reduceat(np.append(mask, np.zeros(1, dtype=mask.dtype)), idx)[::2]
            return np.where(first < last, target_mask, np.zeros(1, dtype=mask.dtype))

    def resample_weight(self, wave, wave_edges, weight, target_wave=None, target_wave_edges=None):
        target_wave = target_wave if target_wave is not None else self.target_wave

        # Weights are resampled using 1d interpolation.
        if weight is None:
            return None
        else:
            ip = interp1d(wave, weight)
            return ip(target_wave)
        