import numpy as np
import numpy.testing as npt

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler

from .test_base import TestBase

class TestSpectrum(TestBase):
    # TODO: implement stellar library agnostic tests of basic function

    def test_get_mask_as_bool(self):
        wave = np.linspace(3000, 9000, 6000)
        
        # None
        m = Spectrum.get_mask_as_bool(wave, None)
        self.assertIsNone(m)

        # Slice
        mask = np.s_[100:-100]
        m = Spectrum.get_mask_as_bool(wave, mask)
        self.assertEqual(m.sum(), 5800)

        # Boolean
        mask = np.random.normal(size=wave.shape) > 0
        m = Spectrum.get_mask_as_bool(wave, mask)
        npt.assert_equal(mask, m)

        # Integer
        mask = np.random.randint(0, 1, size=wave.shape)
        m = Spectrum.get_mask_as_bool(wave, mask)

    def test_get_mask_as_int(self):
        wave = np.linspace(3000, 9000, 6000)

        # None
        m = Spectrum.get_mask_as_int(wave, None)
        self.assertIsNone(m)

        # Slice
        mask = np.s_[100:-100]
        m = Spectrum.get_mask_as_int(wave, mask, bits=1)
        self.assertEqual(m.sum(), 200)

        # Boolean
        mask = np.random.normal(size=wave.shape) > 0
        m = Spectrum.get_mask_as_int(wave, mask, bits=1)
        self.assertEqual(mask.sum(), 6000 - m.sum())

        # Integer
        mask = np.full(wave.shape, 1, dtype=int)
        m = Spectrum.get_mask_as_int(wave, mask, bits=1)
        npt.assert_equal(mask, m)

    def test_is_good(self):
        def get_spectrum(mask):
            spec = Spectrum()
            spec.wave = np.linspace(3000, 9000, 6000)
            spec.flux = np.ones_like(spec.wave)
            spec.mask = mask
            spec.is_good = True
            return spec

        self.assertIsNone(Spectrum().is_good)

        good = np.full((6000,), True)
        for mask in [ None, good, np.zeros((6000,), dtype=int) ]:
            # The value is copied with the spectrum
            spec = get_spectrum(mask)
            self.assertIs(True, spec.copy().is_good)

            # Anything that changes the mask or the pixels resets the value
            for func in [
                lambda s: s.append_mask(good.copy()),
                lambda s: s.merge_mask(good.copy()),
                lambda s: s.apply_resampler(FluxConservingResampler(), np.linspace(4000, 8000, 1000), None),
            ]:
                s = spec.copy()
                func(s)
                self.assertIsNone(s.is_good)

            # Without a mask, there is nothing to reset
            s = spec.copy()
            s.reset_mask()
            self.assertIs(True if mask is None else None, s.is_good)
