import numpy as np

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler

from ...test_base import TestBase

class TestFluxConservingResampler(TestBase):

    def test_resample(self):
        spec = Spectrum()
        spec.wave_edges = np.linspace(3000, 9000, 6001)
        spec.wave = 0.5 * (spec.wave_edges[1:] + spec.wave_edges[:-1])
        spec.flux = np.random.uniform(0, 1, size=spec.wave.shape)
        spec.flux_err = np.linspace(3, 5, spec.wave.shape[0])
        
        nwave_edges = spec.wave_edges[::5]
        nwave = 0.5 * (nwave_edges[1:] + nwave_edges[:-1])

        res = FluxConservingResampler()
        spec.apply_resampler(res, nwave, nwave_edges)

    def test_resample_flux(self):
        wave_edges = np.linspace(3000, 9000, 6001)
        wave = 0.5 * (wave_edges[1:] + wave_edges[:-1])

        nwave_edges = wave_edges[::5]
        nwave = 0.5 * (nwave_edges[1:] + nwave_edges[:-1])

        value = np.random.uniform(0, 1, size=wave.shape)
        sigma = np.linspace(3, 5, wave.shape[0])

        res = FluxConservingResampler()
        res.init(nwave, nwave_edges)
        nvalue, nsigma, _ = res.resample_flux(wave, wave_edges, value, sigma)
        res.reset()

        self.assertEqual(nvalue.shape, nwave.shape)
        self.assertEqual(nsigma.shape, nwave.shape)
        
    def test_resample_error(self):
        pass

    def test_resample_mask(self):
        pass

    def test_resample_flux_float32(self):
        # The running sum must not lose precision when the flux is float32
        wave_edges = np.linspace(3000, 9000, 60001)
        wave = 0.5 * (wave_edges[1:] + wave_edges[:-1])
        nwave_edges = wave_edges[::5]
        nwave = 0.5 * (nwave_edges[1:] + nwave_edges[:-1])

        flux = np.random.uniform(1, 2, size=wave.shape)

        res = FluxConservingResampler()
        a, _, _ = res.resample_flux(wave, wave_edges, flux, target_wave=nwave, target_wave_edges=nwave_edges)
        b, _, _ = res.resample_flux(wave, wave_edges, flux.astype(np.float32), target_wave=nwave, target_wave_edges=nwave_edges)
        np.testing.assert_allclose(b, a, rtol=1e-6)
