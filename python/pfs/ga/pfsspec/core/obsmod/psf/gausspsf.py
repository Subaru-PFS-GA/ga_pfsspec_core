import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

from ...physics import Physics
from ...util.copy import safe_deep_copy
from ...util.math import *
from .psf import Psf

class GaussPsf(Psf):
    """
    Implements a point spread function with a Gaussian kernel where sigma
    is tabulated as a function of wavelength.

    The interpolator of sigma is created when it is first used and it is reset, together
    with the cached kernel, whenever `wave` or `sigma` is assigned. Call `reset_ip` after
    modifying the elements of these arrays in place.
    """

    def __init__(self, wave=None, wave_edges=None, sigma=None, reuse_kernel=False, orig=None):
        super().__init__(reuse_kernel=reuse_kernel, orig=orig)

        if isinstance(orig, GaussPsf):
            self.wave = wave if wave is not None else safe_deep_copy(orig.wave)
            self.wave_edges = wave_edges if wave_edges is not None else safe_deep_copy(orig.wave_edges)
            self.sigma = sigma if sigma is not None else safe_deep_copy(orig.sigma)
        else:
            self.wave = wave            # Wavelength grid on which sigma is defined
            self.wave_edges = wave_edges
            self.sigma = sigma          # Sigma of Gaussian PSF

    @property
    def wave(self):
        return self._wave

    @wave.setter
    def wave(self, value):
        self._wave = value
        self.reset_ip()

    @property
    def sigma(self):
        return self._sigma

    @sigma.setter
    def sigma(self, value):
        self._sigma = value
        self.reset_ip()

    @property
    def sigma_ip(self):
        """
        Interpolator of sigma as a function of wavelength, None if `wave` or `sigma` is not set.
        """

        if self._sigma_ip is None and self.wave is not None and self.sigma is not None:
            self._sigma_ip = interp1d(
                self.wave, self.sigma,
                bounds_error=False, fill_value=(self.sigma[0], self.sigma[-1]))

        return self._sigma_ip

    def reset_ip(self):
        """
        Drop the interpolator and the cached kernel, which are both derived from `wave` and `sigma`.
        """

        self._sigma_ip = None

        self.cached_wave = None
        self.cached_dwave = None
        self.cached_kernel = None
        self.cached_idx = None
        self.cached_shift = None

    def save_items(self):
        self.save_item('wave', self.wave)
        self.save_item('wave_edges', self.wave_edges)
        self.save_item('sigma', self.sigma)

    def load_items(self, s=None):
        self.wave = self.load_item('wave', np.ndarray, None)
        self.wave_edges = self.load_item('wave_edges', np.ndarray, None)
        self.sigma = self.load_item('sigma', np.ndarray, None)

    @staticmethod
    def from_psf(source_psf, wave, dwave=None, size=None, s=slice(None), normalize=True, free_mean=True):
        """
        Evaluates the kernel as a function of wavelength on the provided grid
        and fits with a Gaussian function. While fitting, mean and amplitude can
        be used as free parameters but are not used when evaluating the kernel
        at arbitrary wavelengths.
        """

        w, dw, k, idx, shift = source_psf.eval_kernel(wave, dwave=dwave, size=size, s=s, normalize=normalize)

        # Fitting formula
        if not free_mean:
            g = lambda x, sig: gauss(x, m=0.0, s=sig, A=1.0)
            p0 = [1.5]          # default sigma
        else:
            g = lambda x, A, m, sig: gauss(x, m=m, s=sig, A=A)
            p0 = [1, 0, 1.5]    # A, m, s

        # Fit kernel at each wavelength
        sigma = np.zeros_like(w)
        for i in range(0, sigma.shape[0]):
            p, _ = curve_fit(g, dw[i, :], k[i, :], p0=p0)
            sigma[i] = p[-1]

        psf = GaussPsf()
        psf.wave = w
        psf.wave_edges = None
        psf.sigma = sigma

        return psf

    def eval_kernel_at(self, lam, dwave, normalize=True):
        """
        Calculate the kernel around `lam` at `dwave` offsets.
        """

        if not isinstance(lam, np.ndarray):
            lam = np.array([lam])

        sigma = self.sigma_ip(lam[:, np.newaxis] + dwave)
        k = gauss(dwave, s=sigma)

        if normalize:
            k = self.normalize(k)
        
        return k
    
    def apply_template_resolution(self, R):
        """
        Reduce the width of the kernel by the resolution of the templates used for fitting.
        """

        fwhm_template = self.wave / R
        sigma_template = fwhm_template / (2 * np.sqrt(2 * np.log(2)))

        self.sigma = np.sqrt(self.sigma**2 - sigma_template**2)
