import numpy as np

from ...util.copy import *
from ...util.args import *
from ... import Spectrum
from ... import Physics
from ..resampling import Interp1dResampler, FluxConservingResampler, Binning

from ...setup_logger import logger

class SpectrumStacker():
    """
    Stack multiple exposures into a single spectrum.
    
    The input spectra are resampled to a common wavelength grid before their
    fluxes are combined. When apply_flux_corr is True, the flux correction
    is applied to the flux before stacking.

    If normalize_cont is True, the continuum-normalized flux, `line`, is stacked as well.
    When both the flux and the continuum are available, `line` is never resampled because it is not
    a physical flux. Instead, the flux and the continuum are resampled and `line` is calculated from
    those on the common grid. An already existing `line` is only resampled if either the flux or the
    continuum is missing, i.e. when the input spectra are continuum-normalized.

    The common wavelength grid is defined by `binning` and exactly one of `nbins`, `binsize`
    or `resolution`. It covers the wavelength range `wave` or, if it is not set, the range of
    the input spectra. When `binsize` or `resolution` is used, the bin edges are at the integer
    multiples of the bin size, so spectra stacked with the same settings are always aligned.
    """
    # Base class for stacking multiple observations

    # For now, we assume that the spectra are in the same velocity frame
    # but the wavelength grids may be different.

    # TODO: Convolve spectra to a common resolution
    # TODO: Correct for different epochs

    def __init__(self, trace=None, orig=None):
        
        if not isinstance(orig, SpectrumStacker):
            self.trace = trace

            self.spectrum_type = Spectrum

            self.wave = None                # Wavelength limits (min, max), None means range of the input spectra
            self.binning = None             # Binning: lin or log
            self.nbins = None               # Number of new bins
            self.binsize = None             # Spectral bin size (lambda or log lambda) after resampling
            self.resolution = None          # Pixel sampling, lambda / bin size, for log binning only

            self.normalize_cont = False     # Normalize the continuum, if continuum is available
            self.apply_flux_corr = False    # Use flux correction, if available

            self.mask_no_data_bit = 1       # Bit to set in the mask for no data
            self.mask_exclude_bits = None   # List of mask bits to exclude from coadding

            self.snr = None                 # S/N calculator object
            self.snr_mask_flags = None      # Mask bits to ignore when calculating S/N

            self.resampler = Interp1dResampler()

        else:
            self.trace = trace if trace is not None else orig.trace

            self.spectrum_type = orig.spectrum_type

            self.wave = orig.wave
            self.binning = orig.binning
            self.nbins = orig.nbins
            self.binsize = orig.binsize
            self.resolution = orig.resolution

            self.normalize_cont = orig.normalize_cont
            self.apply_flux_corr = orig.apply_flux_corr

            self.mask_no_data_bit = orig.mask_no_data_bit
            self.mask_exclude_bits = orig.mask_exclude_bits

            self.resampler = orig.resampler

    def add_args(self, config, parser):
        super().add_args(config, parser)
    
    def init_from_args(self, script, config, args):
        if self.trace is not None:
            self.trace.init_from_args(script, config, args)

        self.wave = get_arg('wave', self.wave, args)
        self.binning = get_arg('binning', self.binning, args)
        self.nbins = get_arg('nbins', self.nbins, args)
        self.binsize = get_arg('binsize', self.binsize, args)
        self.resolution = get_arg('resolution', self.resolution, args)

        self.normalize_cont = get_arg('normalize_cont', self.normalize_cont, args)
        self.apply_flux_corr = get_arg('apply_flux_corr', self.apply_flux_corr, args)

    def stack(self, 
              spectra: list,
              target_wave=None, target_wave_edges=None,
              v_corr: list = None):
        
        """
        Resample and stack the spectra to a common grid

        This function destroys the input spectra so only pass a copy of them
        to it if you want to keep the original flux.

        Parameters
        ----------
        spectra : list
            List of Spectrum objects
        target_wave : array
            Target wavelength grid, optional. If not specified, the wavelength grid is determined
            from the binning settings and, if `wave` is not set, the range of the input spectra.
        target_wave_edges : array
            Target wavelength bin edges, optional. If not specified, the wavelength bin edges are
            determined from the input spectra.
        v_corr : list
            List of velocity corrections for the input spectra, optional. If specified, spectra are
            shifted by the velocity correction before stacking.
        """

        # Call the trace hook to plot the input spectra
        if self.trace is not None:
            self.trace.on_start_stack(
                { 'any': spectra },
                self.mask_no_data_bit,
                self.mask_exclude_bits
            )

        # Common wavelength grid
        redshifts = self.__get_redshifts(spectra, v_corr=v_corr)
        target_wave, target_wave_edges = self.__get_target_wave(
            spectra,
            target_wave=target_wave, target_wave_edges=target_wave_edges,
            redshifts=redshifts)

        # Resample every spectrum and sum up flux
        # TODO: this needs a bit more work:
        #       - error is now interpolated linearly, replace
        #         it with proper quadrature of the integrated pixels
        #       - calculate full error covariance matrix


        # TODO: separate resampling and stacking into two pipeline steps?
        # TODO: how to stack up covariance?

        # Create vectors for observed quantities but never the models
        shape = target_wave.shape
        
        is_flux_calibrated = True
        has_flux = True
        has_sky = True
        has_line = True
        line_replaced = False
        mask_flags = None
        mask_dtype = None

        for i, spec in enumerate(spectra):
            # The flux correction can convert uncalibrated flux to physical units
            if self.apply_flux_corr and spec.flux_corr is not None and spec.is_flux_corr_calibrated is not None:
                is_flux_calibrated &= spec.is_flux_corr_calibrated
            else:
                is_flux_calibrated &= spec.is_flux_calibrated

            has_flux &= spec.flux is not None
            has_sky &= spec.flux_sky is not None
            has_line &= (spec.line is not None or (self.normalize_cont and self.__can_calculate_line(spec)))
            line_replaced |= spec.line is not None and self.__can_calculate_line(spec)
            mask_flags = mask_flags if mask_flags is not None else spec.mask_flags
            mask_dtype = mask_dtype if mask_dtype is not None else spec.mask.dtype

        if not has_flux and any(spec.flux is not None for spec in spectra):
            raise ValueError('Cannot stack spectra when the flux is missing from some of them.')

        if not has_flux and not has_line:
            raise ValueError('Cannot stack spectra without flux or continuum-normalized flux.')

        # There is no sky to stack with continuum-normalized spectra
        has_sky &= has_flux

        if has_line and line_replaced:
            logger.warning('The continuum-normalized flux of the input spectra is replaced by the one calculated from the flux and the continuum.')

        stacked_flux = np.zeros(shape, dtype=np.float64)
        stacked_flux_sky = np.zeros(shape, dtype=np.float64)
        stacked_line = np.zeros(shape, dtype=np.float64)
        stacked_mask = np.zeros(shape, dtype=mask_dtype)

        # Sum up in double precision because the weights are the inverse variances which can be above
        # the limits of single precision when the flux is in physical units.
        stacked_flux_weight = np.zeros(shape, dtype=np.float64)
        stacked_line_weight = np.zeros(shape, dtype=np.float64)

        # The resampler ignores every pixel that is calculated from an input pixel with any of these bits set.
        # Note, that None would mean any bit for the resampler, instead of no bits.
        mask_bits = self.mask_exclude_bits if self.mask_exclude_bits is not None else 0

        for i, spec in enumerate(spectra):
            spec = spec.copy()

            # TODO: Do we need to rescale the flux when correcting for the Doppler shift?
            # TODO: Move the redshifting to the resampler class
            if v_corr is not None:
                z = redshifts[i]
                wave = spec.wave * (1 + z)
                wave_edges = spec.wave_edges * (1 + z)
            else:
                wave = spec.wave
                wave_edges = spec.wave_edges

            # Apply the flux correction to the observed spectra. Note than when fitting the
            # templates, the flux correction is a multiplier of the templates, hence we have
            # to divide the observed spectra with it.

            if self.apply_flux_corr and spec.flux_corr is not None:
                spec.multiply(1.0 / spec.flux_corr, observed_only=True)

            # Mask the target wavelength range to the range of the input spectrum
            # so that no extrapolation happens during resampling. To resample the flux
            # we use the wave edges but the error is resampled using the wave centers
            # so we need to make sure both are properly masked.
            wave_mask = (wave[0] <= target_wave) & (target_wave <= wave[-1]) & \
                        (wave_edges[0] <= target_wave_edges[:-1]) & (target_wave_edges[1:] <= wave_edges[-1])
            wave_edges_mask = (wave_edges[0] <= target_wave_edges) & (target_wave_edges <= wave_edges[-1])
            wave_edges_mask[1:] &= wave_mask
            wave_edges_mask[:-1] &= wave_mask
            wave_mask &= wave_edges_mask[1:]
            wave_mask &= wave_edges_mask[:-1]

            # wave_mask = (wave[0] <= target_wave) & (target_wave <= wave[-1]) & \
            #             (wave_edges[0] <= target_wave_edges[:-1]) & (target_wave_edges[1:] <= wave_edges[-1])
            # wave_edges_mask = (wave_edges[0] <= target_wave_edges) & (target_wave_edges <= wave_edges[-1])

            if has_flux:
                flux, flux_err, flux_mask = self.resampler.resample_flux(
                    wave, wave_edges, spec.flux, spec.flux_err,
                    mask=spec.mask, mask_bits=mask_bits,
                    target_wave=target_wave[wave_mask],
                    target_wave_edges=target_wave_edges[wave_edges_mask])

            if has_sky:
                flux_sky, _, _ = self.resampler.resample_flux(
                    wave, wave_edges, spec.flux_sky, spec.flux_err,
                    mask=spec.mask, mask_bits=mask_bits,
                    target_wave=target_wave[wave_mask],
                    target_wave_edges=target_wave_edges[wave_edges_mask])

            # Assumes that the mask bits are the same for every spectrum
            # Mask is calculated as a bitwise OR of all bits of the input pixels used by the resampler
            spec_mask = self.resampler.resample_mask(wave, wave_edges, spec.mask,
                                                target_wave=target_wave[wave_mask],
                                                target_wave_edges=target_wave_edges[wave_edges_mask])
            
            # TODO: add trace hook

            # Pixels of the current spectrum that are used in the stack
            used = np.full(spec_mask.shape, True)

            # Stack up vectors. Errors are assumed to be absolute and summed up in quadrature.
            if has_flux:
                # Calculate the weight vector for each pixel of the current spectrum
                # TODO: use exposure time or we're happy with weighting by relative error?
                with np.errstate(divide='ignore', invalid='ignore'):
                    weight = 1.0 / flux_err.astype(np.float64) ** 2

                # Only use the pixels where the flux could be calculated and the weight is valid and non-zero.
                used &= flux_mask & np.isfinite(weight) & (weight > 0)
                stacked_flux[wave_mask] += np.where(used, weight * flux, 0.0)
                stacked_flux_weight[wave_mask] += np.where(used, weight, 0.0)
                if has_sky:
                    stacked_flux_sky[wave_mask] = stacked_flux_sky[wave_mask] + np.where(flux_mask, flux_sky, 0.0)

            # Stack the continuum normalized flux too
            if has_line:
                if self.__can_calculate_line(spec):
                    # The continuum is a model, hence the mask of the observed flux does not apply to it.
                    cont, _, cont_mask = self.resampler.resample_flux(
                        wave, wave_edges, spec.cont,
                        target_wave=target_wave[wave_mask],
                        target_wave_edges=target_wave_edges[wave_edges_mask])

                    with np.errstate(divide='ignore', invalid='ignore'):
                        line = flux / cont
                        line_err = flux_err / cont

                    line_mask = flux_mask & cont_mask & np.isfinite(line)
                else:
                    line, line_err, line_mask = self.resampler.resample_line(
                        wave, wave_edges, spec.line, spec.line_err,
                        mask=spec.mask, mask_bits=mask_bits,
                        target_wave=target_wave[wave_mask],
                        target_wave_edges=target_wave_edges[wave_edges_mask]
                    )

                with np.errstate(divide='ignore', invalid='ignore'):
                    weight = 1.0 / line_err.astype(np.float64) ** 2

                line_used = line_mask & np.isfinite(weight) & (weight > 0)
                stacked_line[wave_mask] += np.where(line_used, weight * line, 0.0)
                stacked_line_weight[wave_mask] += np.where(line_used, weight, 0.0)
                used &= line_used

                # TODO: add trace hook

            # Stack the mask. The final mask consists of
            # - the mask bits of the input pixels that were used, with the excluded bits zeroed out
            # - the no-data bit for pixels where none of the spectra could be used, see below
            
            # Zero out the excluded mask bits
            if self.mask_exclude_bits is not None and spec_mask.dtype != bool:
                mask_update = spec_mask & ~np.asarray(self.mask_exclude_bits, dtype=spec_mask.dtype)
            else:
                mask_update = spec_mask.copy()

            stacked_mask[wave_mask] |= np.where(used, mask_update, 0).astype(mask_dtype)

        # TODO: add trace hook

        with np.errstate(divide='ignore', invalid='ignore'):
            stacked_flux = stacked_flux / stacked_flux_weight
            stacked_flux_err = np.sqrt(1 / stacked_flux_weight)
            stacked_flux_err[~np.isfinite(stacked_flux_err)] = 0.0
            if has_sky:
                stacked_flux_sky = stacked_flux_sky / stacked_flux_weight

            if has_line:
                stacked_line = stacked_line / stacked_line_weight
                stacked_line_err = np.sqrt(1 / stacked_line_weight)
                stacked_line_err[~np.isfinite(stacked_line_err)] = 0.0


        # Create a new Spectrum object
        spec = self.spectrum_type()

        # TODO: 
        if self.binning == 'log':
            spec.is_wave_regular = True
            spec.is_wave_lin = False
            spec.is_wave_log = True
        elif self.binning == 'lin':
            spec.is_wave_regular = True
            spec.is_wave_lin = True
            spec.is_wave_log = False
        else:
            raise NotImplementedError()

        spec.wave = target_wave
        spec.wave_edges = target_wave_edges

        # Mask out bins where the weight is zero
        no_data = np.full(shape, False)
        if has_flux:
            no_data |= stacked_flux_weight == 0
        if has_line:
            no_data |= stacked_line_weight == 0
        if stacked_mask.dtype == bool:
            # True means that the pixel is good
            stacked_mask = stacked_mask & ~no_data
        else:
            stacked_mask = np.where(no_data, stacked_mask | self.mask_no_data_bit, stacked_mask)
        spec.mask_flags = mask_flags

        spec.is_flux_calibrated = is_flux_calibrated
        spec.mask = stacked_mask
        if has_flux:
            spec.flux = stacked_flux
            spec.flux_err = stacked_flux_err
        if has_sky:
            spec.flux_sky = stacked_flux_sky

        # TODO: sky? covar? covar2? - these are required for a valid PfsFiberArray
        # TODO: these should go into the stacker class
        if has_flux:
            spec.covar = np.zeros((3,) + spec.wave.shape)
            spec.covar[1, :] = spec.flux_err**2
            spec.covar2 = np.zeros((1, 1), dtype=np.float32)

        if has_line:
            spec.line = stacked_line
            spec.line_err = stacked_line_err

        # Calculate S/N of the stacked spectrum
        if self.snr is not None:
            mask_bits = spec.get_mask_bits(self.snr_mask_flags)
            if has_flux:
                spec.calculate_snr(self.snr, mask_bits=mask_bits)
            else:
                mask = spec.mask_as_bool(bits=mask_bits)
                spec.snr = self.snr.get_snr(spec.line, spec.line_err, mask) if np.any(mask) else np.nan

        if self.trace is not None:
            self.trace.on_finish_stack(
                { 'any': [spec] },
                self.mask_no_data_bit,
                self.mask_exclude_bits)

        return spec

    def __can_calculate_line(self, spec):
        # The continuum-normalized flux can be calculated and does not need to be resampled
        return spec.flux is not None and spec.cont is not None

    def __get_target_wave(self, spectra, target_wave=None, target_wave_edges=None, redshifts=None):
        # Get the common wavelength grid for the spectra

        # If not specified, determine the wavelength bin edges
        if target_wave is None and target_wave_edges is None:
            nbins, binsize = self.__get_nbins_binsize()

            if self.wave is not None:
                wmin, wmax = self.wave
                if not wmin < wmax:
                    raise ValueError(f'Invalid wavelength limits for stacking: {self.wave}.')
            else:
                wmin, wmax = self.__get_wave_min_max(spectra, redshifts)

            # If the bin size is specified, extend the range to integer multiples of the bin size
            # and calculate the number of bins from it because that is not sensitive to rounding errors
            if binsize is not None:
                wmin, wmax = Binning.round_wave_min_max(wmin, wmax, binsize, binning=self.binning)
                if self.binning == 'log':
                    nbins = int(np.round(np.log(wmax / wmin) / binsize))
                else:
                    nbins = int(np.round((wmax - wmin) / binsize))

            target_wave, target_wave_edges = Binning.generate_wave_bins(wmin, wmax, nbins=nbins, binning=self.binning)
        elif target_wave_edges is None:
            # TODO: Do not automatically assume linear binning of the input spectra
            target_wave_edges = Binning.find_wave_edges(target_wave, binning='lin')
            
        return target_wave, target_wave_edges
    
    def __get_nbins_binsize(self):
        # Validate the binning settings and return the number of bins and the bin size,
        # one of which is always None

        if sum(v is not None for v in [ self.nbins, self.binsize, self.resolution ]) != 1:
            raise ValueError('Exactly one of `nbins`, `binsize` and `resolution` must be specified for stacking, '
                             f'got nbins={self.nbins}, binsize={self.binsize}, resolution={self.resolution}.')

        if self.resolution is not None:
            if self.binning != 'log':
                raise ValueError(f'`resolution` can only be used with `log` binning, not with `{self.binning}`.')

            # Bin size in log lambda
            return None, 1.0 / self.resolution
        else:
            return self.nbins, self.binsize

    def __get_redshifts(self, spectra, v_corr=None):
        # Calculate the redshifts from the velocity corrections
        if v_corr is not None:
            return [ Physics.vel_to_z(v) for v in v_corr ]
        else:
            return [ 0.0 for s in spectra ]
    
    def __get_wave_min_max(self, spectra: list, redshifts: list):
        # Determine minimum and maximum wavelengths
        wmin, wmax = None, None
        for s, z in zip(spectra, redshifts):
            if s.wave_edges is None:
                we = Binning.find_wave_edges(s.wave) * (1 + z)
            else:
                we = s.wave_edges * (1 + z)

            if wmin is None or we[0] < wmin:
                wmin = we[0]
            if wmax is None or wmax < we[-1]:
                wmax = we[-1]

        return wmin, wmax
    