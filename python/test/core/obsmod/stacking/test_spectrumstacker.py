import numpy as np

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import Binning
from pfs.ga.pfsspec.core.obsmod.stacking import SpectrumStacker

from ...test_base import TestBase

class TestSpectrumStacker(TestBase):
    NO_DATA = 256

    def get_test_spectrum(self, wmin=7007.3, wmax=8970.1, npix=4176):
        spec = Spectrum()
        spec.wave = np.linspace(wmin, wmax, npix)
        spec.wave_edges = Binning.find_wave_edges(spec.wave)
        spec.flux = np.full(npix, 2.0)
        spec.flux_err = np.full(npix, 0.1)
        spec.mask = np.zeros(npix, dtype=np.uint32)
        spec.is_flux_calibrated = True
        return spec

    def stack(self, spectra=None, **kwargs):
        stacker = SpectrumStacker()
        stacker.mask_no_data_bit = self.NO_DATA
        stacker.init_from_args(None, None, kwargs)
        return stacker.stack(spectra if spectra is not None else [ self.get_test_spectrum() ])

    def test_wave_grid_from_spectra(self):
        # Without limits, the grid covers all input spectra
        spectra = [ self.get_test_spectrum(), self.get_test_spectrum(wmin=7000.1, wmax=8980.4) ]
        spec = self.stack(spectra, binning='lin', binsize=0.5)

        self.assertEqual(spec.wave.size + 1, spec.wave_edges.size)
        self.assertAlmostEqual(6999.5, spec.wave_edges[0])
        self.assertAlmostEqual(8981.0, spec.wave_edges[-1])
        np.testing.assert_allclose(np.diff(spec.wave_edges), 0.5, rtol=1e-8)

    def test_wave_grid_limits_lin(self):
        # Number of bins is (ceil(wmax / binsize) - floor(wmin / binsize)), without any extra bins
        for wave, binsize, first, nbins in [
            ([ 3700, 6200 ], 0.7, 5285, 3573),
            ([ 6600, 9300 ], 0.9, 7333, 3001),
            ([ 7050, 8850 ], 0.5, 14100, 3600),
            ([ 9900, 12600 ], 0.85, 11647, 3177),
        ]:
            spec = self.stack(wave=wave, binning='lin', binsize=binsize)

            self.assertEqual(nbins, spec.wave.size)
            np.testing.assert_allclose(spec.wave_edges / binsize, first + np.arange(nbins + 1), rtol=0, atol=1e-6)
            self.assertTrue(spec.is_wave_lin)

    def test_wave_grid_limits_no_data(self):
        # Pixels outside the input spectra are flagged, the rest is not
        spec = self.stack(wave=[ 6900, 9100 ], binning='lin', binsize=0.5)

        outside = (spec.wave_edges[1:] < 7007) | (8971 < spec.wave_edges[:-1])
        inside = (7008 < spec.wave_edges[:-1]) & (spec.wave_edges[1:] < 8969)

        self.assertTrue(np.all((spec.mask[outside] & self.NO_DATA) != 0))
        self.assertTrue(np.all(spec.mask[inside] == 0))
        np.testing.assert_allclose(spec.flux[inside], 2.0)

    def test_wave_grid_resolution(self):
        spec = self.stack(wave=[ 7050, 8850 ], binning='log', resolution=15000)

        # Bin edges are integer multiples of the bin size in log lambda
        k = np.log(spec.wave_edges) * 15000
        np.testing.assert_allclose(k, np.round(k[0]) + np.arange(k.size), rtol=0, atol=1e-6)
        self.assertTrue(spec.wave_edges[0] <= 7050 and 8850 <= spec.wave_edges[-1])
        self.assertTrue(spec.is_wave_log)

        # Same as specifying the bin size
        spec2 = self.stack(wave=[ 7050, 8850 ], binning='log', binsize=1 / 15000)
        np.testing.assert_array_equal(spec.wave, spec2.wave)

    def test_wave_grid_nbins(self):
        spec = self.stack(wave=[ 7050, 8850 ], binning='lin', nbins=1000)

        self.assertEqual(1000, spec.wave.size)
        self.assertAlmostEqual(7050, spec.wave_edges[0])
        self.assertAlmostEqual(8850, spec.wave_edges[-1])

    def test_wave_grid_invalid(self):
        # Neither or more than one of the bin size options
        self.assertRaises(ValueError, self.stack, binning='lin')
        self.assertRaises(ValueError, self.stack, binning='log', binsize=1e-4, resolution=10000)
        self.assertRaises(ValueError, self.stack, binning='lin', binsize=0.5, nbins=1000)

        # Resolution requires log binning
        self.assertRaises(ValueError, self.stack, binning='lin', resolution=10000)

        # Reversed limits
        self.assertRaises(ValueError, self.stack, wave=[ 8850, 7050 ], binning='lin', binsize=0.5)

    def test_copy(self):
        stacker = SpectrumStacker()
        stacker.init_from_args(None, None, dict(wave=[ 7050, 8850 ], binning='log', resolution=15000))
        copy = SpectrumStacker(orig=stacker)

        self.assertEqual([ 7050, 8850 ], copy.wave)
        self.assertEqual(15000, copy.resolution)
