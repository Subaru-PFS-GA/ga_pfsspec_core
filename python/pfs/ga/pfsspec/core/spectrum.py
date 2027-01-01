import numpy as np
import numbers
import collections
import matplotlib.pyplot as plt
import logging
import extinction

from pfs.ga.pfsspec.core.history import History
from pfs.ga.pfsspec.core.util.copy import *
from pfs.ga.pfsspec.core.pfsobject import PfsObject
from pfs.ga.pfsspec.core.obsmod.psf import *
from .setup_logger import logger
from .physics import Physics
from .constants import Constants

class Spectrum(PfsObject):

    # Internal mask bits
    
    # TODO: verify if these match the actual mask bits used in the PFS spectra
    #       if not, update them accordingly, possibly in the loader although
    #       we have mask_flags too which we could rely on

    MASK_DEFAULT = 0x1                      # Default lowest bit mask
    MASK_NOWAVE = 0x10000                   # Wavelength of pixel is not calibrated
    MASK_NOSKY = 0x20000                    # No sky model available
    MASK_SKYLINE = 0x30000                  # Strong sky line
    MASK_EXTRAPOLATED = 0x40000             # Values are extrapolated
    MASK_ANY = 0xEFFFFFFF                   # All bits (signed int)

    # Data vectors

    WAVE_VECTORS = [ 'wave', 'wave_edges' ]                         # wavelength vectors
    PIXEL_VECTORS = [ 'mask', 'weight' ]                            # per-pixel vectors

    OBSERVED_VECTORS = [ ('flux', 'flux_err'), 'flux_sky' ]         # scaled with brightness
    MODEL_VECTORS = [ 'flux_model', 'cont' ]                        # scaled with brightness
    FLUX_VECTORS = OBSERVED_VECTORS + MODEL_VECTORS
    
    LINE_VECTORS = [ ('line', 'line_err'), 'line_model' ]           # continuum normalized, never scaled
    FUNCTION_VECTORS = [ 'flux_corr', 'flux_ext', 'cont_corr' ]     # smooth function vectors, never scaled

    ALL_VECTORS = FLUX_VECTORS + LINE_VECTORS + FUNCTION_VECTORS + PIXEL_VECTORS

    def __init__(self, orig=None):
        super().__init__(orig=orig)
        
        if not isinstance(orig, Spectrum):
            self.index = None
            self.id = 0
            self.name = None

            self.redshift = 0.0
            self.redshift_err = 0.0

            # TODO: these should go elsewhere, they apply to simulated spectra only
            self.exp_count = None
            self.exp_time = None
            self.seeing = None
            self.ext = None
            self.target_zenith_angle = None
            self.target_field_angle = None
            self.moon_zenith_angle = None
            self.moon_target_angle = None
            self.moon_phase = None
            self.snr = None
            self.mag = None
            ###

            self.spectrograph = None
            self.fiberid = None

            self.wave = None
            self.wave_edges = None
            self.flux = None                    # Flux (+noise when frozen)
            self.flux_err = None                # Flux error (sigma, not squared)
            self.flux_sky = None                # Background flux (sky + moon, no detector)
            self.flux_corr = None               # Flux correction vector, flux_corrected = flux / flux_corr
            self.flux_model = None              # Flux (model, when noise is frozen)
            self.flux_ext = None                # Extinction model
            self.covar = None
            self.mask = None
            self.weight = None
            self.cont = None                    # Continuum model
            self.cont_corr = None               # Continuum correction
            self.line = None                    # Continuum normalized flux
            self.line_err = None                # Error of the continuum normalized flux (sigma, not squared
            self.line_model = None              # Model of the continuum normalized flux

            self.mask_bits = None               # Default mask bits for masking wrong pixels
            self.mask_flags = None              # Dict with meaning of mask bits
            self.is_good = None                 # True if the spectrum has any usable pixels, None means not determined yet

            self.cont_fit = None                # Continuum model parameters

            self.params_fit = None              # Dict of the best fit parameters, with the names used by the model grid
            self.params_err = None              # Dict of the errors of the best fit parameters, free parameters only
            self.params_flags = None            # Dict of the lists of the names of the flags raised for each parameter
            self.fit_flags = None               # List of the names of the flags raised by the fit, empty if there were none

            self.resolution = None
            self.is_wave_regular = None
            self.is_wave_lin = None
            self.is_wave_log = None
            self.is_wave_vacuum = None

            self.is_flux_calibrated = None      # Flux is in physical units
            self.is_flux_corr_calibrated = None # flux / flux_corr and flux_model are in physical units, None means same as flux

            self.aux_params = {}
            self.history = History()
        else:
            self.index = orig.index
            self.id = orig.id
            self.name = orig.name

            # TODO: move these from the base class to a mixin
            self.redshift = orig.redshift
            self.redshift_err = orig.redshift_err
            self.exp_count = orig.exp_count
            self.exp_time = orig.exp_time
            self.seeing = orig.seeing
            self.ext = orig.ext
            self.target_zenith_angle = orig.target_zenith_angle
            self.target_field_angle = orig.target_field_angle
            self.moon_zenith_angle = orig.moon_zenith_angle
            self.moon_target_angle = orig.moon_target_angle
            self.moon_phase = orig.moon_phase
            self.snr = orig.snr
            self.mag = orig.mag
            ###

            self.spectrograph = safe_deep_copy(orig.spectrograph)
            self.fiberid = safe_deep_copy(orig.fiberid)
            
            self.wave = safe_deep_copy(orig.wave)
            self.wave_edges = safe_deep_copy(orig.wave_edges)
            self.flux = safe_deep_copy(orig.flux)
            self.flux_err = safe_deep_copy(orig.flux_err)
            self.flux_sky = safe_deep_copy(orig.flux_sky)
            self.flux_corr = safe_deep_copy(orig.flux_corr)
            self.flux_model = safe_deep_copy(orig.flux_model)
            self.flux_ext = safe_deep_copy(orig.flux_ext)
            self.covar = safe_deep_copy(orig.covar)
            self.mask = safe_deep_copy(orig.mask)
            self.weight = safe_deep_copy(orig.weight)
            self.cont = safe_deep_copy(orig.cont)
            self.cont_corr = safe_deep_copy(orig.cont_corr)
            self.line = safe_deep_copy(orig.line)
            self.line_err = safe_deep_copy(orig.line_err)
            self.line_model = safe_deep_copy(orig.line_model)

            self.mask_bits = orig.mask_bits
            self.mask_flags = orig.mask_flags
            self.is_good = orig.is_good

            self.cont_fit = safe_deep_copy(orig.cont_fit)

            self.params_fit = safe_deep_copy(orig.params_fit)
            self.params_err = safe_deep_copy(orig.params_err)
            self.params_flags = safe_deep_copy(orig.params_flags)
            self.fit_flags = safe_deep_copy(orig.fit_flags)

            self.resolution = orig.resolution
            self.is_wave_regular = orig.is_wave_regular
            self.is_wave_lin = orig.is_wave_lin
            self.is_wave_log = orig.is_wave_log
            self.is_wave_vacuum = orig.is_wave_vacuum

            self.is_flux_calibrated = orig.is_flux_calibrated
            self.is_flux_corr_calibrated = orig.is_flux_corr_calibrated

            self.aux_params = safe_deep_copy(orig.aux_params)
            self.history = safe_deep_copy(orig.history)

    def copy(self):
        s = super().copy()
        s.append_history('A copy of a spectrum is created.')
        return s

    def append_history(self, msg, log_level=None):
        # Save message to the history and write to the log

        if log_level is None and hasattr(logging, 'TRACE'):
            log_level = logging.TRACE
        else:
            log_level = logging.DEBUG

        self.history.append(msg)
        logger.log(log_level, msg)

    def get_param_names(self):
        return ['id',
                'redshift',
                'redshift_err',
                'exp_count',
                'exp_time',
                'seeing',
                'ext',
                'target_zenith_angle',
                'target_field_angle',
                'moon_zenith_angle',
                'moon_target_angle',
                'moon_phase',
                'snr',
                'mag',
                'spectrograph',
                'fiberid',
                'random_seed'] + list(self.aux_params.keys())

    def get_params(self):
        params = {}
        for p in self.get_param_names():
            params[p] = getattr(self, p)
        for p, v in self.aux_params.items():
            params[p] = self.aux_params[p]
        return params

    def set_params(self, params):
        for p in self.get_param_names():
            if p in params:
                setattr(self, p, params[p])

    def get_params_as_datarow(self):
        row = {}
        for p in self.get_param_names():
            if p in self.aux_params:
                v = self.aux_params[p]
            else:
                v = getattr(self, p)

            # If parameter is an array, assume it's equal length and copy to
            # pandas as a set of columns instead of a single column
            if v is None:
                row[p] = np.nan
            elif isinstance(v, np.ndarray):
                if len(v.shape) > 1:
                    raise Exception('Can only serialize one-dimensional arrays')
                for i in range(v.shape[0]):
                    row['{}_{}'.format(p, i)] = v[i]
            else:
                row[p] = v

        return row
        
    #region Mask manipulation
    
    def merge_mask(self, mask, bits=MASK_DEFAULT):
        self.mask = self.get_mask_merged(self.wave, self.mask, mask, bits2=bits)
        self.is_good = None

    def mask_as_bool(self, bits=None):
        """
        Return array which is True if the pixel is not masked.
        """
        bits = bits if bits is not None else self.mask_bits
        return self.get_mask_as_bool(self.wave, self.mask, bits=bits)
    
    def mask_as_int(self):
        return self.get_mask_as_int(self.wave, self.mask)
    
    def mask_from_wave(self):
        return ~np.isnan(self.wave)

    @staticmethod
    def get_mask_as_bool(wave, mask, bits=None):
        """
        Return array which is True if the pixel is not masked.
        """

        if mask is None:
            return None
        elif isinstance(mask, slice):
            m = np.full_like(wave, False)
            m[mask] = True
            return m
        elif isinstance(mask, np.ndarray) and mask.dtype == bool:
            return mask.copy()
        elif isinstance(mask, np.ndarray) and mask.dtype != bool:
            if bits is not None:
                return (np.bitwise_and(mask, bits) == 0)
            else:
                return mask == 0
        else:
            return mask
        
    @staticmethod
    def get_mask_as_int(wave, mask, bits=None):
        """
        Convert any type of mask into an integer mask.
        If the mask is already integer, keep it as is. If it's a boolean
        mask, True means valid values so it has to be inverted before
        converting into an integer where 0 means valid. If it is a slice,
        do similarly as with boolean.
        """

        bits = bits if bits is not None else Spectrum.MASK_ANY

        if mask is None:
            return None
        elif isinstance(mask, slice):
            m = np.full_like(wave, bits, dtype=int)
            m[mask] = 0
            return m
        elif mask.dtype == bool:
            m = np.full_like(wave, bits, dtype=int)
            m[mask] = 0
            return m
        elif mask.dtype in [ int, np.int32, np.int64, np.uint32, np.uint64 ]:
            return mask.copy()
        else:
            raise NotImplementedError("Unknown mask format")
        
    @staticmethod
    def get_mask_merged(wave, mask1, mask2, bits1=MASK_DEFAULT, bits2=MASK_DEFAULT):

        # When the mask is boolean, True means the pixel is good. Two mask should
        # be combined using logical AND.

        # When the mask is integer, bits correspond to flags and masks should be
        # combined with bitwise OR.

        # The returned mask is always bool when both masks are boolean, otherwise
        # it is an integer mask.

        if mask1 is None and mask2 is None:
            return None
        elif mask1 is not None and mask2 is None:
            return Spectrum.get_mask_as_int(wave, mask1, bits=bits1)
        elif mask1 is None and mask2 is not None:
            return Spectrum.get_mask_as_int(wave, mask2, bits=bits2)
        else:
            if mask1.dtype == bool and mask2.dtype == bool:
                return mask1 & mask2
            else:
                mask1 = Spectrum.get_mask_as_int(wave, mask1, bits=bits1)
                mask2 = Spectrum.get_mask_as_int(wave, mask2, bits=bits2)
                return np.bitwise_or(mask1, mask2)

    def append_mask(self, mask, mask_bits=MASK_DEFAULT):
        """
        Append mask bits to the spectrum mask

        Parameters:
        -----------
        mask: array of bool
            Mask to append. True means valid values.
        mask_bits: int
            Bit to set in the mask.
        """

        if self.mask is None:
            self.mask = mask
        elif self.mask.dtype == bool:
            self.mask &= mask
        else:                           
            # self.mask is a bit mask
            # mask is True where the bit must be flipped to 1
            self.mask = np.where(mask, self.mask, self.mask | mask_bits)

        self.is_good = None

    def reset_mask(self, mask_bits=MASK_DEFAULT):
        """
        Reset mask bits in the spectrum mask

        Parameters:
        -----------
        mask_bits: int
            Bit to reset in the mask.
        """

        if self.mask is None:
            return
        elif self.mask.dtype == bool:
            self.mask[:] = True
        else:
            # self.mask is a bit mask
            # mask is True where the bits must be flipped to 0
            self.mask = self.mask & ~np.asarray(mask_bits, dtype=self.mask.dtype)

        self.is_good = None

    #endregion

    @staticmethod
    def get_vector_names(vectors=ALL_VECTORS):
        # Flat list of names, with the pairs unpacked
        return [
            name
            for key in vectors
            for name in (
                key if isinstance(key, tuple) else (key,)
            )
        ]

    def apply_to_vectors(self, func, vectors=ALL_VECTORS):
        for key in vectors:
            if isinstance(key, tuple):
                # The vector comes with an error
                value, value_err = getattr(self, key[0]), getattr(self, key[1])
                if value is not None:
                    value, value_err = func(value, value_err)
                    setattr(self, key[0], value)
                    setattr(self, key[1], value_err)
            else:
                # The vector comes as a single array
                value = getattr(self, key)
                if value is not None:
                    value, _ = func(value, None)
                    setattr(self, key, value)
        
    def apply_redshift(self, z):
        """
        Apply redshift shift by chaning the wave grid only, but not the flux density.
        """

        if self.redshift is not None and self.redshift != 0.0:
            raise ValueError("Initial redshift is not zero, not shifting to z.")

        # Assume zero redshift at start
        self.wave = (1 + z) * self.wave
        if self.wave_edges is not None:
            self.wave_edges = (1 + z) * self.wave_edges
        
        self.redshift = z

        self.append_history(f'Redshift changed from {0.0} to {self.redshift}.')

    def apply_v_corr(self, v_corr=None, z=None):
        """
        Apply a velocity correction by chaning the wave grid only, but not the flux density.
        """
        if v_corr is not None and z is not None:
            raise ValueError("Cannot specify both v_corr and z.")
        elif v_corr is None and z is None:
            raise ValueError("Either v_corr or z must be specified.")
        elif v_corr is not None:
            z = Physics.vel_to_z(v_corr)
        else:
            v_corr = Physics.z_to_vel(z)
            pass

        self.wave = (1 + z) * self.wave
        if self.wave_edges is not None:
            self.wave_edges = (1 + z) * self.wave_edges

        self.append_history(f'Velocity correction of {v_corr:.3f} km/s applied.')
        
    def set_restframe(self):
        """
        Correct for Doppler shift by chaning the wave grid only, but not the flux density.
        """

        if self.redshift is None or np.isnan(self.redshift):
            raise ValueError("Unknown redshift, cannot convert to rest-frame.")
        
        self.append_history(f'Redshift changed from {self.redshift} to {0.0}.')

        self.wave = self.wave / (1 + self.redshift)
        if self.wave_edges is not None:
            self.wave_edges = self.wave_edges / (1 + self.redshift)

        self.redshift = 0.0

    #region Air/Vacuum conversion

    def vac_to_air(self):
        if self.is_wave_vacuum is not None and not self.is_wave_vacuum:
            logger.warning("Wavelengths are already in air, not converting.")

        self.wave = Physics.vac_to_air(self.wave)
        if self.wave_edges is not None:
            self.wave_edges = Physics.vac_to_air(self.wave_edges)

        self.is_wave_vacuum = False

        self.append_history(f'Wavelengths converted from vacuum to air.')

    def air_to_vac(self):
        if self.is_wave_vacuum is not None and self.is_wave_vacuum:
            logger.warning("Wavelengths are already in vacuum, not converting.")

        self.wave = Physics.air_to_vac(self.wave)
        if self.wave_edges is not None:
            self.wave_edges = Physics.air_to_vac(self.wave_edges)

        self.is_wave_vacuum = True

        self.append_history(f'Wavelengths converted from air to vacuum.')

    #endregion
    #region Resampling

    def apply_resampler_impl(self, resampler):
        # TODO: use MASK_NOWAVE but also look for nan values in wave inside resampler

        wave, wave_edges = self.wave, self.wave_edges

        self.flux, self.flux_err, mask = resampler.resample_flux(wave, wave_edges, self.flux, self.flux_err)

        # TODO: resample flux covariance matrix if present

        self.apply_to_vectors(
            lambda v, e: resampler.resample_flux(wave, wave_edges, v, e)[:2],
            [ 'flux_sky' ] + self.MODEL_VECTORS
        )
        self.apply_to_vectors(
            lambda v, e: resampler.resample_line(wave, wave_edges, v, e)[:2],
            self.LINE_VECTORS
        )
        self.apply_to_vectors(
            lambda v, _: (resampler.resample_function(wave, wave_edges, v)[0], None),
            self.FUNCTION_VECTORS
        )
        
        self.mask = resampler.resample_mask(wave, wave_edges, self.mask)
        self.weight = resampler.resample_weight(wave, wave_edges, self.weight)

        return mask

    def apply_resampler(self, resampler, target_wave, target_wave_edges):
        resampler.init(target_wave, target_wave_edges)
        mask = self.apply_resampler_impl(resampler)
        resampler.reset()
        
        self.wave = target_wave
        self.wave_edges = target_wave_edges

        self.merge_mask(mask, Spectrum.MASK_EXTRAPOLATED)

        self.append_history(f'Resampled using a resampler of type `{type(resampler).__name__}`.')

    #endregion

    def apply_extinction(self, curve=None, ebv=None, observed_only=False, model_only=False):
        """
        Apply an extinction curve to the spectrum.
        The curve is in units of magnitudes per unit E(B-V).
        """
        
        ebv = self.ext if ebv is None else ebv
        curve = self.flux_ext if curve is None else curve

        if ebv is None or curve is None:
            raise ValueError("Both extinction curve and E(B-V) must be provided.")

        ext = 10 ** (-0.4 * curve * ebv)

        self.multiply(ext, observed_only=observed_only, model_only=model_only)

        self.append_history(f'Applied extinction with E(B-V)={ebv}.')

    def correct_extinction(self, curve=None, ebv=None, observed_only=False, model_only=False):
        """
        Correct the spectrum for extinction using the given curve and E(B-V) value.
        """

        ebv = self.ext if ebv is None else ebv
        curve = self.flux_ext if curve is None else curve

        if ebv is None or curve is None:
            raise ValueError("Both extinction curve and E(B-V) must be provided.")

        ext = 10 ** (-0.4 * curve * ebv)

        self.multiply(1.0 / ext, observed_only=observed_only, model_only=model_only)
        self.append_history(f'Corrected extinction with E(B-V)={ebv}.')

    def trim_wave(self, wlim):
        """
        Trim the spectrum to be between wavelength limits.

        If the wavelength edges are available, only those pixels are kept which are entirely
        within the limits. Otherwise, pixels are kept based on their central wavelength.

        Parameters
        ----------
        wlim : tuple
            Lower and upper wavelength limits, inclusive.
        """

        if self.wave_edges is not None:
            if np.ndim(self.wave_edges) == 2:
                mask = (wlim[0] <= self.wave_edges[0, :]) & (self.wave_edges[1, :] <= wlim[1])
                self.wave_edges = self.wave_edges[:, mask]
            elif np.ndim(self.wave_edges) == 1:
                mask = (wlim[0] <= self.wave_edges[:-1]) & (self.wave_edges[1:] <= wlim[1])
                self.wave_edges = self.wave_edges[np.append(mask, False) | np.append(False, mask)]
            else:
                raise NotImplementedError("Unsupported wave_edges dimension.")
        else:
            mask = (wlim[0] <= self.wave) & (self.wave <= wlim[1])

        self.wave = self.wave[mask]
        self.apply_to_vectors(
            lambda v, _: (v[mask], None),
            self.get_vector_names()
        )

        self.is_good = None
       
    def zero_mask(self):
        # Zero out data vectors where the mask is non-zero (or False).

        if self.mask is None:
            return

        good = self.get_mask_as_bool(self.wave, self.mask)

        self.apply_to_vectors(
            lambda v, _: (np.where(good, v, 0), None),
            self.get_vector_names(self.OBSERVED_VECTORS)
        )
        
    def multiply(self, a, observed_only=False, model_only=False, silent=True, exclude=()):
        
        vectors = []
        if not model_only:
            vectors += self.OBSERVED_VECTORS
        if not observed_only:
            vectors += self.MODEL_VECTORS

        names = [ name for name in self.get_vector_names(vectors) if name not in exclude ]
        self.apply_to_vectors(
            lambda v, _: (a * v, None),
            names
        )

        # TODO: what if the multiplier is a vector that contains NaNs?
        #       should we update the mask in that case?

        self.append_history(f'Multiplied by {a} with observed_only={observed_only} and model_only={model_only}.')
        
    def normalize(self, model, observed_only=False, model_only=False, silent=True):
        """
        Normalize the spectrum flux values and errors by a vector.
        """

        self.multiply(1.0 / model, observed_only=observed_only, model_only=model_only, silent=silent)

    def denormalize(self, model, observed_only=False, model_only=False, silent=True):
        """
        Denormalize the spectrum flux values and errors by a vector.
        """

        self.multiply(model, observed_only=observed_only, model_only=model_only, silent=silent)

    def normalize_at(self, lam, value=1.0, observed_only=False, model_only=False):
        idx = np.digitize(lam, self.wave)
        flux = self.flux[idx]
        self.multiply(value / flux, observed_only=observed_only, model_only=model_only)

    def normalize_in(self, lam, func=np.median, value=1.0, observed_only=False, model_only=False):
        if type(lam[0]) is float:
            # single range
            idx = np.digitize(lam, self.wave)
            fl = self.flux[idx[0]:idx[1]]
        else:
            # list of ranges
            fl = []
            for rlam in lam:
                idx = np.digitize(rlam, self.wave)
                fl += list(self.flux[idx[0]:idx[1]])
            fl = np.array(fl)
        if fl.shape[0] < 2:
            raise Exception('Cannot get wavelength interval')
        fl = func(fl)
        self.multiply(value / fl, observed_only=observed_only, model_only=model_only)

        self.append_history(f'Normalized to unit flux within {lam} using {func.__name__}.')

    def normalize_to_mag(self, filt, mag, observed_only=False, model_only=False):
        try:
            m = self.synth_mag(filt)
        except Exception as ex:
            print('flux max', np.max(self.flux))
            print('mag', mag)
            raise ex
        DM = mag - m
        D = 10 ** (DM / 5)

        self.multiply(1 / D**2, observed_only=observed_only, model_only=model_only)
        self.mag = mag

    def normalize_by_continuum(self, observed_only=False, model_only=False):
        self.multiply(1.0 / self.cont, observed_only=observed_only, model_only=model_only, exclude=[ 'cont' ])

        self.append_history('Normalized by continuum vector.')

    def apply_noise(self, noise_model, noise_level=None, random_state=None):
        """
        Generate the noise based on a noise model and add to the flux.
        """

        noise = noise_model.generate_noise(self.wave, self.flux, self.flux_err, mag=self.mag, noise_level=noise_level, random_state=random_state)
        self.flux = noise_model.apply_noise(self.wave, self.flux, noise)

        self.append_history(f'Applied noise model of type `{type(noise_model).__name__}`.')

    def calculate_snr(self, snr, mask_bits=None):
        mask = self.mask_as_bool(bits=mask_bits)

        if mask is not None and mask.sum() == 0:
            self.snr = np.nan
            self.append_history(f'S/N cannot be calculated using method `{type(snr).__name__}` because number of unmasked pixels is zero.', logging.WARNING)
        else:
            self.snr = snr.get_snr(self.flux, self.flux_err, mask)
            self.append_history(f'S/N calculated to be {self.snr} using method `{type(snr).__name__}`')

        return self.snr

    def redden(self, extval=None, R_V=3.1, observed_only=False, model_only=False):
        extval = extval or self.ext
        self.ext = extval

        if extval is None:
            return

        # Use Cardelli, Clayton, & Mathis (1989)
        A_V = extval * R_V  # extinction.ccm89 expects A(V)
        A_lambda = extinction.ccm89(self.wave, A_V, R_V)

        factor = 10.0 ** (-0.4 * A_lambda)

        self.multiply(factor, observed_only=observed_only, model_only=model_only)

        self.append_history(f'Applied reddening of {extval} using `mwavg`.')
        
    def deredden(self, extval=None):
        extval = extval or self.ext
        self.redden(-extval)

    def synth_flux(self, filter):
        wave, wave_edges = self.wave_in_unit('AA')
        flux, flux_err = self.flux_in_unit('flam')
        synth_flux, synth_flux_err = filter.synth_flux(wave, flux, flux_err=flux_err, wave_edges=wave_edges)
        return synth_flux, synth_flux_err

    def synth_mag(self, filter, norm=1.0):
        # TODO: calculate error
        fnu, fnu_err = self.synth_flux(filter)
        mag = Physics.fnu_to_abmag(norm * fnu)
        return mag

    def get_wlim_slice(self, wlim, buffer=None):
        if wlim is not None:
            if buffer is not None:
                wlim = (wlim[0] - buffer, wlim[1] + buffer)

            if self.mask is not None:
                # NOTE: Here we assume that wave masks can only appear at the beginning
                #       and end of the grid, otherwise this won't work properly

                mask = self.mask_as_bool(bits=Spectrum.MASK_NOWAVE)
                idx = np.digitize(wlim, self.wave[mask])
                
                # Slice must refer to original wave grid
                return slice(*np.arange(self.wave.size + 1, dtype=int)[idx])
            else:
                return slice(*np.digitize(wlim, self.wave))
        else:
            return slice(None)

    def convolve_gaussian(self, dlambda=None, vdisp=None, wlim=None):
        """
        Convolve with (a potentially wavelength dependent) Gaussian kernel)
        :param dlam: dispersion in units of Angstrom
        :param wave: wavelength in Ansgstroms
        :param wlim: limit convolution between wavelengths
        :return:
        """

        if dlambda is not None:
            psf = GaussPsf(np.array([self.wave[0], self.wave[-1]]), None, np.array([dlambda, dlambda]))
        elif vdisp is not None:
            psf = VelocityDispersion(vdisp)
        else:
            raise Exception('dlambda or vdisp must be specified')

        idx = self.get_wlim_slice(wlim)
        s = psf.get_optimal_size(self.wave[idx])
        self.convolve_psf(psf, size=s, wlim=wlim)

    def convolve_psf(self, psf, size=None, wlim=None):

        vectors = self.FLUX_VECTORS + self.LINE_VECTORS
        errors = [ key[1] for key in vectors if isinstance(key, tuple) ]
        names = [ name for name in self.get_vector_names(vectors) if getattr(self, name) is not None ]
        value_names = [ name for name in names if name not in errors ]
        error_names = [ name for name in names if name in errors ]

        # Determine kernel width and buffer convolution wavelength range
        width = psf.get_width(self.wave)
        idx = self.get_wlim_slice(wlim, buffer=width)
        wave = self.wave[idx]

        if isinstance(psf, Psf):
            _, values, errors, shift = psf.convolve(
                wave,
                values=[ getattr(self, name)[idx] for name in value_names ],
                errors=[ getattr(self, name)[idx] for name in error_names ],
                size=size, normalize=True)
            s = np.s_[shift:wave.shape[0] - shift]
        else:
            raise NotImplementedError()

        def set_array(a, b):
            r = a.copy()
            r[idx][s] = b
            return r

        for name, value in zip(value_names + error_names, values + errors):
            setattr(self, name, set_array(getattr(self, name), value))

        # TODO: try to estimate the resolution or give name to PSF to be able to distinguish
        
        self.append_history(f'Convolved with PSF of type `{type(psf).__name__}` with width of {2 * shift + 1}.')
           
    # TODO: Move to spectrum tools
    @staticmethod
    def running_filter(wave, data, func, dlambda=None, vdisp=None):
        # TODO: use get_dispersion
        # Don't care much about edges here, they'll be trimmed when rebinning
        if dlambda is not None and vdisp is not None:
            raise Exception('Only one of dlambda and vdisp can be specified')
        elif dlambda is None and vdisp is None:
            vdisp = Constants.DEFAULT_FILTER_VDISP

        if vdisp is not None:
            z = vdisp * 1e3 / Physics.c

        ndata = np.empty(data.shape)
        for i in range(len(wave)):
            if isinstance(dlambda, collections.abc.Iterable):
                mask = (wave[i] - dlambda[0] <= wave) & (wave < wave[i] + dlambda[1])
            elif dlambda is not None:
                mask = (wave[i] - dlambda <= wave) & (wave < wave[i] + dlambda)
            else:
                mask = ((1 - z) * wave[i] < wave) & (wave < (1 + z) * wave[i])

            if len(data.shape) == 1:
                if mask.size < 2:
                    ndata[i] = data[i]
                else:
                    ndata[i] = func(data[mask])
            elif len(data.shape) == 2:
                if mask.size < 2:
                    ndata[:, i] = data[:, i]
                else:
                    ndata[:, i] = func(data[:, mask], axis=1)
            else:
                raise NotImplementedError()

        return ndata

    def high_pass_filter(self, func=np.median, dlambda=None, vdisp=None):
        self.apply_to_vectors(
            lambda v, _: (v - Spectrum.running_filter(self.wave, v, func, dlambda=dlambda, vdisp=vdisp), None),
            [ 'flux', 'flux_sky' ]
        )

    # TODO: Move to stellarmod mixin
    def fit_envelope_chebyshev(self, wlim=None, iter=10, order=4, clip_top=3.0, clip_bottom=0.1):
        # TODO: use mask from spectrum
        wave = self.wave
        flux = np.copy(self.flux)
        if self.flux_err is not None:
            # TODO: maybe do some smoothing or filter out 0
            weight = 1 / self.flux_err
        else:
            weight = np.full(self.flux.shape, 1)

        mask = np.full(flux.shape, False)
        if wlim is not None and wlim[0] is not None and wlim[1] is not None:
            widx = np.digitize(wlim, wave)
            mask[:widx[0]] = True
            mask[widx[1]:] = True

        # Early stop if we have lost too many bins to do a meaningful fit
        while iter > 0 and np.sum(~mask) > 100:
            p = np.polynomial.chebyshev.chebfit(wave[~mask], flux[~mask], order, w=weight[~mask])
            c = np.polynomial.chebyshev.chebval(wave, p)
            s = np.sqrt(np.var(flux[~mask] - c[~mask]))
            mask |= ((flux > c + clip_top * s) | (flux < c - clip_bottom * s))

            iter -= 1

        return p, c

    def apply_calibration(self, calibration):
        calibration.apply_calibration(self)

        self.append_history(f'Applied flux calibration of type `{type(calibration).__name__}`.')

    def load(self, filename):
        raise NotImplementedError()

    def plot(self, ax=None, xlim=Constants.DEFAULT_PLOT_WAVE_RANGE, ylim=None, labels=True):
        ax = self.plot_getax(ax, xlim, ylim)
        ax.plot(self.wave, self.flux)
        if labels:
            ax.set_xlabel(r'$\lambda$ [A]')
            ax.set_ylabel(r'$F_\lambda$ [erg s-1 cm-2 A-1]')

        return ax

    def print_info(self):
        for p in self.get_param_names():
            print(p, getattr(self, p))

    @staticmethod
    def _wave_in_unit(wave, unit):
        if wave is None:
            return None
        elif unit == 'AA':
            return wave
        elif unit == 'nm':
            return Physics.angstrom_to_nm(wave)
        else:
            raise NotImplementedError()

    def wave_in_unit(self, unit):
        return self._wave_in_unit(self.wave, unit), self._wave_in_unit(self.wave_edges, unit)
        
    @staticmethod
    def _flux_in_unit(wave, flux, unit):
        def conv(factor, vector):
            return factor * vector if vector is not None else None

        if flux is None:
            return None
        elif unit in [ 'flam', 'erg s-1 cm-2 A-1', 'cgs_A' ]:
            return flux
        elif unit in [ 'fnu', 'nJy', 'Jy', 'erg s-1 cm-2 Hz-1']:
            flux = Physics.flam_to_fnu(wave, flux)
            if unit == 'nJy':
                return conv(1e32, flux)
            elif unit == 'Jy':
                return conv(1e23, flux)
            elif unit == 'fnu' or unit == 'erg s-1 cm-2 Hz-1':
                return flux
        elif unit in [ 'ADU' ]:
            return flux
        else:
            raise NotImplementedError()
        
    def flux_in_unit(self, unit):
        return self._flux_in_unit(self.wave, self.flux, unit), self._flux_in_unit(self.wave, self.flux_err, unit)
        
    def cont_in_unit(self, unit):
        return self._flux_in_unit(self.wave, self.cont, unit)
    
    def sky_in_unit(self, unit):
        return self._flux_in_unit(self.wave, self.flux_sky, unit)

    def model_in_unit(self, unit):
        return self._flux_in_unit(self.wave, self.flux_model, unit)

    def get_name(self):
        return f'{self.name}'