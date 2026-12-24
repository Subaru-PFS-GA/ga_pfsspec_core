import numpy as np

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.psf import GaussPsf, LogWaveGaussPsf, PcaPsf

from ...test_base import TestBase

class TestLogWaveGaussPsf(TestBase):
    R = 15000

    def get_wave(self, size=5000):
        # Same sampling as the full resolution GK2025 grid
        return 5000 * np.exp(np.arange(size) * np.log(1 + 1 / 300000))

    def get_flux(self, wave):
        # Narrow absorption lines and a continuum jump
        rng = np.random.default_rng(0)
        flux = np.ones_like(wave)
        for i in rng.integers(0, wave.size, size=200):
            flux *= 1 - rng.uniform(0, 1) * np.exp(-0.5 * ((np.arange(wave.size) - i) / 3)**2)
        flux[wave.size // 2:] *= 5
        return flux

    def get_gauss_psf(self, wave):
        return GaussPsf(wave=wave, sigma=wave / self.R / (2 * np.sqrt(2 * np.log(2))))

    def test_get_optimal_size(self):
        wave = self.get_wave()
        psf = LogWaveGaussPsf(R=self.R)

        # FWHM is 20 pixels
        self.assertAlmostEqual(20 / (2 * np.sqrt(2 * np.log(2))), psf.get_sigma_pixels(wave), places=3)
        self.assertEqual(89, psf.get_optimal_size(wave))
        self.assertEqual(71, psf.get_optimal_size(wave, tol=1e-5))
        self.assertGreater(psf.get_width(wave), 44 * (wave[-1] - wave[-2]))

    def test_convolve(self):
        wave = self.get_wave()
        flux = self.get_flux(wave)
        error = np.full_like(flux, 0.1)
        psf = LogWaveGaussPsf(R=self.R)

        w, v, e, shift = psf.convolve(wave, flux, error)
        self.assertIsInstance(v, np.ndarray)
        self.assertIsInstance(e, np.ndarray)
        self.assertEqual(44, shift)
        self.assertEqual((wave.size - 2 * shift,), v.shape)
        self.assertEqual(v.shape, e.shape)
        np.testing.assert_array_equal(wave[shift:-shift], w)

        w, v, e, shift = psf.convolve(wave, [ flux, flux ])
        self.assertIsInstance(v, list)
        self.assertEqual(2, len(v))
        self.assertIsNone(e)

        # The kernel is normalized
        _, v, _, _ = psf.convolve(wave, np.ones_like(wave))
        np.testing.assert_allclose(v, 1.0, rtol=1e-12)

        with self.assertRaises(ValueError):
            psf.convolve(wave[:50], flux[:50])

    def test_convolve_width(self):
        # Convolving a Gaussian line must add up the variances
        wave = self.get_wave()
        x = np.arange(wave.size) - wave.size // 2
        line = np.exp(-0.5 * (x / 10)**2)

        psf = LogWaveGaussPsf(R=self.R)
        _, v, _, shift = psf.convolve(wave, line)
        x = x[shift:-shift]

        self.assertAlmostEqual(0.0, np.sum(x * v) / np.sum(v), places=6)
        self.assertAlmostEqual(np.sqrt(10**2 + psf.get_sigma_pixels(wave)**2),
                               np.sqrt(np.sum(x**2 * v) / np.sum(v)), places=3)

    def test_convolve_direct(self):
        # Compare with the direct evaluation of the same kernel at each wavelength
        wave = self.get_wave()
        flux = self.get_flux(wave)
        error = np.random.default_rng(1).uniform(0.1, 0.2, size=wave.size)
        psf = LogWaveGaussPsf(R=self.R)
        size = psf.get_optimal_size(wave)

        w1, v1, e1, s1 = psf.convolve(wave, flux, error)
        w2, v2, e2, s2 = super(LogWaveGaussPsf, psf).convolve(wave, flux, error, size=size, normalize=True)

        self.assertEqual(s2, s1)
        np.testing.assert_array_equal(w2, w1)
        np.testing.assert_allclose(v1, v2, rtol=1e-8)
        np.testing.assert_allclose(e1, e2, rtol=1e-8)

    def test_convolve_gauss_pca(self):
        # Compare with the general methods that don't rely on the binning. These define the
        # kernel in linear wavelength units, hence the small difference.
        wave = self.get_wave()
        flux = self.get_flux(wave)
        size = 89

        _, v1, _, s1 = LogWaveGaussPsf(R=self.R).convolve(wave, flux, size=size)

        gauss_psf = self.get_gauss_psf(wave)
        _, v2, _, s2 = gauss_psf.convolve(wave, flux, size=size, normalize=True)
        self.assertEqual(s1, s2)
        np.testing.assert_allclose(v1, v2, atol=2e-5 * np.max(flux))

        pca_psf = PcaPsf.from_psf(gauss_psf, wave, size=size, truncate=5)
        _, v3, _, s3 = pca_psf.convolve(wave, flux)
        self.assertEqual(s1, s3)
        np.testing.assert_allclose(v1, v3, atol=2e-5 * np.max(flux))

    def test_convolve_spectrum(self):
        spec = Spectrum()
        spec.wave = self.get_wave()
        spec.flux = self.get_flux(spec.wave)
        spec.cont = np.full_like(spec.flux, 2.0)
        flux = spec.flux.copy()

        psf = LogWaveGaussPsf(R=self.R)
        _, v, _, s = psf.convolve(spec.wave, flux)
        spec.convolve_psf(psf)

        self.assertEqual(flux.shape, spec.flux.shape)
        np.testing.assert_array_equal(v, spec.flux[s:-s])
        np.testing.assert_allclose(spec.cont, 2.0, rtol=1e-12)
