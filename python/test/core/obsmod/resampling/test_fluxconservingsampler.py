import numpy as np

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler

from ...test_base import TestBase

class TestFluxConservingResampler(TestBase):
    BAD = 1
    REFLINE = 16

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

    def get_masked_data(self):
        # The pixel between 3 and 4 is bad, the one between 5 and 6 has a flag that is not excluded
        wave_edges = np.arange(0.0, 11.0)
        wave = 0.5 * (wave_edges[1:] + wave_edges[:-1])
        flux = np.full(10, 2.0)
        flux[3] = 1e6
        mask = np.zeros(10, dtype=np.uint32)
        mask[3] = self.BAD
        mask[5] = self.REFLINE

        nwave_edges = np.array([ 1.0, 2.5, 3.5, 4.5, 5.25, 7.0, 9.0 ])
        nwave = 0.5 * (nwave_edges[1:] + nwave_edges[:-1])
        return wave, wave_edges, flux, mask, nwave, nwave_edges

    def test_resample_mask(self):
        # Bitwise or of all overlapping pixels, including all bits
        wave, wave_edges, _, mask, nwave, nwave_edges = self.get_masked_data()

        nmask = FluxConservingResampler().resample_mask(wave, wave_edges, mask, target_wave=nwave, target_wave_edges=nwave_edges)
        np.testing.assert_array_equal(nmask, [ 0, self.BAD, self.BAD, self.REFLINE, self.REFLINE, 0 ])

    def test_resample_flux_mask(self):
        wave, wave_edges, flux, mask, nwave, nwave_edges = self.get_masked_data()
        nan_flux = np.where(mask == self.BAD, np.nan, flux)
        good = mask != self.BAD
        res = FluxConservingResampler()

        for f, m, mask_bits, expected in [
            (flux, mask, self.BAD, [ True, False, False, True, True, True ]),
            (flux, mask, None, [ True, False, False, False, False, True ]),             # any bit
            (flux, good, None, [ True, False, False, True, True, True ]),               # True means good
            (nan_flux, None, None, [ True, False, False, True, True, True ]),           # invalid values
            (nan_flux, mask, 0, [ True, False, False, True, True, True ]),
        ]:
            value, _, valid = res.resample_flux(wave, wave_edges, f, mask=m, mask_bits=mask_bits,
                                                target_wave=nwave, target_wave_edges=nwave_edges)
            np.testing.assert_array_equal(valid, expected)

            # No flux is lost next to the bad pixel
            np.testing.assert_allclose(value, np.where(valid, 2.0, np.nan))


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
