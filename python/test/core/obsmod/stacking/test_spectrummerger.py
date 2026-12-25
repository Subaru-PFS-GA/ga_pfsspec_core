import numpy as np

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import Binning
from pfs.ga.pfsspec.core.obsmod.stacking import SpectrumMerger

from ...test_base import TestBase

class TestSpectrumMerger(TestBase):

    def get_test_spectrum(self, wmin, wmax, npix, flux=1.0):
        spec = Spectrum()
        spec.wave = np.linspace(wmin, wmax, npix)
        spec.wave_edges = Binning.find_wave_edges(spec.wave)
        spec.flux = np.full(npix, flux)
        spec.flux_err = np.full(npix, 0.1)
        spec.line = np.full(npix, 1.0)
        spec.mask = np.zeros(npix, dtype=np.uint32)
        spec.is_flux_calibrated = True
        return spec

    def test_merge(self):
        # The order of the arms in the dictionary does not matter
        b = self.get_test_spectrum(3700, 6600, 1000, flux=1.0)
        m = self.get_test_spectrum(7000, 9000, 800, flux=2.0)
        spec = SpectrumMerger().merge({ 'm': [ m ], 'b': [ b ] })

        np.testing.assert_array_equal(np.concatenate([ b.wave, m.wave ]), spec.wave)
        np.testing.assert_array_equal(np.concatenate([ b.flux, m.flux ]), spec.flux)
        self.assertEqual(spec.wave.shape, spec.flux_err.shape)
        self.assertEqual(spec.wave.shape, spec.mask.shape)

        # Pixels are not adjacent at the gap
        self.assertIsNone(spec.wave_edges)

        # The input is not modified
        self.assertEqual(1001, b.wave_edges.size)

    def test_merge_single_arm(self):
        m = self.get_test_spectrum(7000, 9000, 800)
        spec = SpectrumMerger().merge({ 'm': [ m ] })

        np.testing.assert_array_equal(m.wave, spec.wave)
        self.assertIsNone(spec.wave_edges)

    def test_merge_overlap(self):
        b = self.get_test_spectrum(3700, 6610, 1000)
        r = self.get_test_spectrum(6170, 9830, 1000)
        m = self.get_test_spectrum(7000, 9000, 800)
        n = self.get_test_spectrum(9900, 12700, 800)

        # Partial overlap, one arm entirely inside the other, overlap between the last two of three
        for arms in [ dict(b=[ b ], r=[ r ]), dict(m=[ m ], r=[ r ]), dict(b=[ b ], m=[ m ], r=[ r ]) ]:
            with self.assertRaises(NotImplementedError):
                SpectrumMerger().merge(arms)

        # No overlap
        spec = SpectrumMerger().merge(dict(n=[ n ], b=[ b ], m=[ m ]))
        self.assertTrue(np.all(np.diff(spec.wave) > 0))
