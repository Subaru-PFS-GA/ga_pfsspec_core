import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.decomposition import TruncatedSVD

from ...setup_logger import logger
from .psf import Psf

class PcaPsf(Psf):
    """
    Computes the convolution of a data vector with a kernel expressed as
    a linear combination of basis function (derived from PCA) and the expansion
    coefficients are tabulated and interpolated as a function of wavelength.

    This kind of PSF representation uses a fixed kernel size with a fixed
    wavelength grid and fixed kernel wavelength steps.
    """

    __SUPPRESS_WARNING_DWAVE = False
    __SUPPRESS_WARNING_NORM = False
    __SUPPRESS_WARNING_SIZE = False

    def __init__(self, orig=None):
        super().__init__(orig=orig)

        if not isinstance(orig, PcaPsf):
            self.wave = None            # wavelength grid
            self.wave_edges = None
            self.dwave = None
            self.mean = None            # mean kernel
            self.eigs = None            # eigenvalues
            self.eigv = None            # eigenvectors
            self.pc = None              # coeffs as functions of wavelength
        else:
            self.wave = orig.wave
            self.wave_edges = orig.wave_edges
            self.dwave = orig.dwave
            self.mean = orig.mean
            self.eigs = orig.eigs
            self.eigv = orig.eigv
            self.pc = orig.pc

        # Cache of the PC coefficients interpolated to the last wavelength vector
        self._pc_cache_wave = None
        self._pc_cache_value = None

        if self.wave is not None and self.pc is not None:
            self.init_ip()
        else:
            self.pc_ip = None

    def save_items(self):
        self.save_item('wave', self.wave)
        self.save_item('wave_edges', self.wave_edges)
        self.save_item('dwave', self.dwave)
        self.save_item('mean', self.mean)
        self.save_item('eigs', self.eigs)
        self.save_item('eigv', self.eigv)
        self.save_item('pc', self.pc)

    def load_items(self, s=None):
        self.wave = self.load_item('wave', np.ndarray, None)
        self.wave_edges = self.load_item('wave_edges', np.ndarray, None)
        self.dwave = self.load_item('dwave', np.ndarray, None)
        self.mean = self.load_item('mean', np.ndarray, None)
        self.eigs = self.load_item('eigs', np.ndarray, None)
        self.eigv = self.load_item('eigv', np.ndarray, None)
        self.pc = self.load_item('pc', np.ndarray, None)

        self.init_ip()

    def init_ip(self):
        # Interpolate PCs
        self.pc_ip = interp1d(self.wave, self.pc.T, bounds_error=False, fill_value=(self.pc[0], self.pc[-1]), assume_sorted=True)

        # The interpolator changed, invalidate the cached coefficients
        self._pc_cache_wave = None
        self._pc_cache_value = None

    def get_pc(self, w):
        """
        Return the principal component coefficients interpolated to the wavelength
        vector `w`, with shape (len(w), n_pc).

        The PSF is normally evaluated on the same wavelength vector over and over,
        so the result for the last vector is cached. The returned array is read-only
        because it is shared between calls.
        """

        cw = self._pc_cache_wave
        if cw is None or cw.shape != w.shape or not np.array_equal(cw, w):
            pc = self.pc_ip(w).T
            pc.flags.writeable = False
            self._pc_cache_wave = np.array(w, copy=True)
            self._pc_cache_value = pc

        return self._pc_cache_value

    @staticmethod
    def from_psf(source_psf, wave, dwave=None, size=None, s=slice(None), normalize=True, truncate=None):
        """
        Precomputes the kernel as a function of wavelength on the provided grid
        using truncated PCA.
        """
        
        tr = np.s_[:truncate] if truncate is not None else np.s_[:]

        w, dw, k, idx, shift = source_psf.eval_kernel(wave, dwave=dwave, size=size, s=s, normalize=normalize)
        
        M = np.mean(k, axis=0)
        X = k - M

        if X.shape[0] > 1000:
            C = np.matmul(X.T, X)
            U, S, Vt = np.linalg.svd(C)
            S = np.sqrt(S)
        elif truncate is not None and truncate > 100 and truncate < size // 4:
            svd = TruncatedSVD(n_components=truncate * 2)
            svd.fit(X)
            Vt = svd.components_
            S = svd.singular_values_
        else:
            U, S, Vt = np.linalg.svd(X)
            
        PC = np.matmul(X, Vt[tr].T)

        pca_psf = PcaPsf()
        pca_psf.wave = w
        pca_psf.dwave = dw
        pca_psf.mean = M
        pca_psf.eigs = S[tr]
        pca_psf.eigv = Vt[tr]
        pca_psf.pc = PC

        pca_psf.init_ip()
        
        return pca_psf

    def eval_kernel_impl(self, wave, dwave=None, size=None, s=slice(None), normalize=True):
        """
        Return the matrix necessary to calculate the convolution with a varying kernel 
        using the direct matrix product method. This function is for compatibility with the
        base class and not used by the `convolve` implementation itself.
        """

        if not np.array_equal(wave, self.wave):
            raise ValueError("Wave grid doesn't match tabulated grid.")

        if dwave is not None:
            self.warn('DWAVE')

        if normalize is not None:
            self.warn('NORM')

        shift = self.eigv.shape[-1] // 2

        # idx will hold negative values because the tabulated kernels are usually
        # computed beyond the wave grid.
        idx = (np.arange(self.eigv.shape[-1]) - shift) + np.arange(wave.size)[:, np.newaxis]
        
        w = self.wave[s]
        dw = None if self.dwave is None else self.dwave[s]
        pc = self.get_pc(w)
        k = self.mean + np.matmul(pc, self.eigv)
        
        if normalize:
            k = self.normalize(k)

        # Return 0 for shift since we have the kernel for the entire wavelength range
        return w, dw, k, idx[s], 0
    
    def has_size(self):
        return True
    
    def get_size(self):
        return self.eigv.shape[-1]
    
    def has_optimal_size(self):
        return False

    def get_optimal_size(self, wave, tol=1e-5):
        raise NotImplementedError()
    
    def get_width(self, wave, tol=1e-5):
        # Ignore the supplied wave vector and work from the internal wave grid
        return max(np.abs(self.dwave[0, 0]), np.abs(self.dwave[-1, -1]))

    def convolve(self, wave, values, errors=None, size=None, normalize=None, mode='valid'):
        if size is not None:
            self.warn('SIZE')

        if normalize is not None:
            self.warn('NORM')

        # Convolve value vector with each eigenfunction, than take linear combination with
        # the wave-dependent principal components

        if isinstance(values, np.ndarray):
            vv = [ values ]
        else:
            vv = values
        
        if isinstance(errors, np.ndarray):
            ee = [ errors ]
        else:
            ee = errors

        if mode == 'valid':
            shift = (self.eigv.shape[1] // 2)
            w = wave[shift:-shift]
        elif mode == 'same':
            shift = 0
            w = wave
        else:
            raise ValueError(f'Unsupported mode: {mode}')

        pc = self.get_pc(w)

        # TODO: optimization options
        # * stack eigv into a (ncomp, size) matrix and use
        #   scipy.signal.correlate(v, eigv, mode=..., axes=-1)-style batched convolution,
        # * a single matmul against a sliding_window_view(v, size) block:
        #   windows @ eigv.T — one BLAS call instead of 5 convolutions.

        # np.convolve flips the kernel, reverse it here to cancel that
        mean, eigv = self.mean[::-1], self.eigv[:, ::-1]

        rv = []
        for v in vv:
            m = np.convolve(v, mean, mode=mode)
            c = np.empty((m.shape[0], eigv.shape[0]))
            for i in range(eigv.shape[0]):
                c[..., i] = np.convolve(v, eigv[i], mode=mode)
            rv.append(m + np.sum(pc * c, axis=-1))

        if ee is not None:
            # The errors of the input pixels are uncorrelated so the variance has to be convolved
            # with the square of the kernel. The kernel is the sum of the mean and the components,
            # hence its square contains the products of all pairs.
            basis = np.vstack([mean, eigv])
            coeffs = np.hstack([np.ones((pc.shape[0], 1)), pc])

            re = []
            for e in ee:
                ee2 = e**2
                var = np.zeros(pc.shape[0])
                for i in range(basis.shape[0]):
                    for j in range(i, basis.shape[0]):
                        f = 1 if i == j else 2
                        var += f * coeffs[:, i] * coeffs[:, j] * np.convolve(ee2, basis[i] * basis[j], mode=mode)
                re.append(np.sqrt(var))
        else:
            re = None

        # TODO: the code above returns the correct errors for each pixel but
        #       convolution makes the errors correlated, which is not accounted for here.

        if isinstance(values, np.ndarray):
            rv = rv[0]

        if isinstance(errors, np.ndarray):
            re = re[0]

        # wave, convolved values, convolved errors, shift with respect to input
        return w, rv, re, shift

    def warn(self, id):
        if id == 'DWAVE' and not PcaPsf.__SUPPRESS_WARNING_DWAVE:
            logger.warning('PCA PSF does not support overriding dwave.')
            PcaPsf.__SUPPRESS_WARNING_DWAVE = True
        elif id == 'NORM' and not PcaPsf.__SUPPRESS_WARNING_NORM:
            logger.warning('PCA PSF does not support renormalizing the precomputed kernel.')
            PcaPsf.__SUPPRESS_WARNING_NORM = True
        elif id == 'SIZE' and not PcaPsf.__SUPPRESS_WARNING_SIZE:
            logger.warning('PCA PSF does not support overriding kernel size.')
            PcaPsf.__SUPPRESS_WARNING_SIZE = True