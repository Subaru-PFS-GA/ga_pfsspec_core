import numpy as np

from ...util.math import gauss
from .psf import Psf

class LogWaveGaussPsf(Psf):
    """
    Implements a Gaussian kernel of constant resolution for spectra that are sampled
    on a uniform logarithmic wavelength grid.

    When the wavelength grid is uniform in log lambda, a kernel of constant resolution
    has the same shape, in pixels, at every wavelength. Hence, the convolution can be
    evaluated with a single fixed kernel. The wavelength grid is assumed to be uniform
    in log lambda, this is not verified.
    """

    def __init__(self, R=None, reuse_kernel=False, orig=None):
        super().__init__(reuse_kernel=reuse_kernel, orig=orig)

        if not isinstance(orig, LogWaveGaussPsf):
            self.R = R                  # Resolution, defined as lambda / FWHM
        else:
            self.R = R if R is not None else orig.R

    def save_items(self):
        self.save_item('R', self.R)

    def load_items(self, s=None):
        self.R = self.load_item('R', float)

    def get_sigma(self):
        """
        Return the sigma of the kernel in units of the natural logarithm of wavelength.
        """

        return 1 / (self.R * 2 * np.sqrt(2 * np.log(2)))

    def get_sigma_pixels(self, wave):
        """
        Return the sigma of the kernel in units of the pixels of the wavelength grid.
        """

        dlogw = np.log(wave[-1] / wave[0]) / (wave.size - 1)
        return self.get_sigma() / dlogw

    def eval_kernel_at(self, lam, dwave, normalize=True):
        """
        Calculate the kernel around `lam` at `dwave` offsets.
        """

        if not isinstance(lam, np.ndarray):
            lam = np.array([lam])

        lam = lam[:, np.newaxis]
        k = gauss(np.log1p(dwave / lam), s=self.get_sigma()) / lam

        if normalize:
            k = self.normalize(k)

        return k

    def get_optimal_size(self, wave, tol=1e-7):
        """
        Return the kernel size that is necessary to include all pixels where the
        normalized kernel is above `tol`. The tolerance is stricter than in the base class
        because the size of the kernel has little effect on the speed of the convolution.
        """

        # Solve gauss(x, s=sigma) == tol for x, in pixels
        sigma = self.get_sigma_pixels(wave)
        peak = gauss(0, s=sigma)
        x = sigma * np.sqrt(2 * np.log(max(1.0, peak / tol)))

        return 2 * max(1, int(np.ceil(x))) + 1

    def get_width(self, wave, tol=1e-7):
        """
        Return the optimal width of the kernel, in physical units.
        """

        # The kernel is the widest at the red end
        size = self.get_optimal_size(wave, tol=tol)
        dlogw = np.log(wave[-1] / wave[0]) / (wave.size - 1)
        return wave[-1] * (1 - np.exp(-size * dlogw))

    def convolve(self, wave, values, errors=None, size=None, normalize=None):
        """
        Convolve the vectors of the `values` list with the fixed kernel. Works as numpy
        convolve with the option `valid`, i.e. the results will be shorter. The kernel
        is always normalized, regardless of the value of `normalize`.
        """

        if isinstance(values, np.ndarray):
            vv = [ values ]
        else:
            vv = values

        if isinstance(errors, np.ndarray):
            ee = [ errors ]
        else:
            ee = errors

        size = size if size is not None else self.get_optimal_size(wave)
        if wave.size < size:
            raise ValueError(f'The wavelength grid is shorter than the kernel of size {size}.')

        shift = size // 2
        k = gauss(np.arange(-shift, shift + 1), s=self.get_sigma_pixels(wave))
        k = self.normalize(k)

        w = wave[shift:wave.size - shift]
        rv = [ np.convolve(v, k, mode='valid') for v in vv ]

        # Also convolve the error vector assuming it contains uncorrelated sigmas
        if ee is not None:
            re = [ np.sqrt(np.convolve(e**2, k**2, mode='valid')) for e in ee ]
        else:
            re = None

        if isinstance(values, np.ndarray):
            rv = rv[0]

        if isinstance(errors, np.ndarray):
            re = re[0]

        return w, rv, re, shift
