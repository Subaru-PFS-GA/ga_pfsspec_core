import numpy as np

from pfs.ga.pfsspec.core.obsmod.resampling import Interp1dResampler

from ...test_base import TestBase

class TestInterp1dResampler(TestBase):
    BAD = 1
    REFLINE = 16

    def test_resample_flux(self):
        wave_edges = np.linspace(3000, 9000, 6001)
        wave = 0.5 * (wave_edges[1:] + wave_edges[:-1])

        nwave_edges = wave_edges[::5]
        nwave = 0.5 * (nwave_edges[1:] + nwave_edges[:-1])

        value = np.random.uniform(0, 1, size=wave.shape)
        sigma = np.linspace(3, 5, wave.shape[0])

        res = Interp1dResampler()
        res.init(nwave, nwave_edges)
        nvalue, nsigma, _ = res.resample_flux(wave, wave_edges, value, sigma)
        res.reset()

        self.assertEqual(nvalue.shape, nwave.shape)
        self.assertEqual(nsigma.shape, nwave.shape)
        
    def test_resample_error(self):
        pass

    def get_masked_data(self):
        # The target pixels are between the source pixels, except for the last two which are
        # exactly at a source pixel, next to the bad one
        wave = np.arange(6.0)
        flux = np.array([ 2.0, 1e6, 2.0, 2.0, 2.0, 2.0 ])
        mask = np.array([ 0, self.BAD, self.REFLINE, 0, 0, 0 ], dtype=np.uint32)
        nwave = np.array([ 0.5, 1.5, 2.5, 3.5, 0.0, 2.0 ])
        return wave, flux, mask, nwave

    def test_resample_mask(self):
        # Bitwise or of the two neighbors, including all bits
        wave, flux, mask, nwave = self.get_masked_data()
        res = Interp1dResampler()

        nmask = res.resample_mask(wave, None, mask, target_wave=nwave, target_wave_edges=np.zeros(7))
        self.assertEqual(mask.dtype, nmask.dtype)
        np.testing.assert_array_equal(nmask, [ self.BAD, self.BAD | self.REFLINE, self.REFLINE, 0, 0, self.REFLINE ])

        nmask = res.resample_mask(wave, None, mask == 0, target_wave=nwave, target_wave_edges=np.zeros(7))
        np.testing.assert_array_equal(nmask, [ False, False, False, True, True, False ])

    def test_resample_flux_mask(self):
        wave, flux, mask, nwave = self.get_masked_data()
        res = Interp1dResampler()

        for m, mask_bits, expected in [
            (mask, self.BAD, [ False, False, True, True, True, True ]),
            (mask, None, [ False, False, False, True, True, False ]),                       # any bit
            (mask != self.BAD, None, [ False, False, True, True, True, True ]),             # True means good
            (mask != self.BAD, self.REFLINE, [ False, False, True, True, True, True ]),     # mask_bits is ignored
        ]:
            value, _, valid = res.resample_flux(wave, None, flux, mask=m, mask_bits=mask_bits, target_wave=nwave)
            np.testing.assert_array_equal(valid, expected)
            np.testing.assert_array_equal(value, np.where(valid, 2.0, np.nan))

        # No bits to exclude or no mask
        for kwargs in [ dict(mask=mask, mask_bits=0), dict() ]:
            value, _, valid = res.resample_flux(wave, None, flux, target_wave=nwave, **kwargs)
            self.assertTrue(np.all(valid))
            self.assertTrue(value[0] > 1e5)

    def test_resample_flux_nan(self):
        # Invalid values are treated the same way as masked pixels
        wave, flux, mask, nwave = self.get_masked_data()
        flux[1] = np.nan

        value, _, valid = Interp1dResampler().resample_flux(wave, None, flux, target_wave=nwave)
        np.testing.assert_array_equal(valid, [ False, False, True, True, True, True ])
        np.testing.assert_array_equal(value, np.where(valid, 2.0, np.nan))

    def test_resample_flux_mask_kind(self):
        wave, flux, mask, nwave = self.get_masked_data()
        with self.assertRaises(NotImplementedError):
            Interp1dResampler(kind='cubic').resample_flux(wave, None, flux, mask=mask, target_wave=nwave)
