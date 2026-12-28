import numpy as np

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import Binning, RESAMPLERS
from pfs.ga.pfsspec.core.obsmod.snr import MeanSnr
from pfs.ga.pfsspec.core.obsmod.stacking import SpectrumStacker

from ...test_base import TestBase

class FlaggedSpectrum(Spectrum):
    # The stacker needs `get_mask_bits` to calculate S/N, which is only defined in derived classes
    def get_mask_bits(self, flags):
        return 0xFFFF

class TestSpectrumStacker(TestBase):
    BAD = 1
    REFLINE = 16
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
        stacker.mask_exclude_bits = self.BAD | self.NO_DATA
        stacker.init_from_args(None, None, kwargs)
        return stacker.stack(spectra if spectra is not None else [ self.get_test_spectrum() ])

    def test_is_flux_calibrated(self):
        def get_spectra(calibrated, corr_calibrated):
            spectra = [ self.get_test_spectrum(), self.get_test_spectrum() ]
            for spec in spectra:
                spec.flux_corr = np.full(spec.wave.shape, 2.0)
                spec.is_flux_calibrated = calibrated
                spec.is_flux_corr_calibrated = corr_calibrated
            return spectra

        # Uncalibrated flux is only converted to physical units when the correction is applied
        self.assertTrue(self.stack(get_spectra(False, True), binning='lin', binsize=0.5, apply_flux_corr=True).is_flux_calibrated)
        self.assertFalse(self.stack(get_spectra(False, True), binning='lin', binsize=0.5, apply_flux_corr=False).is_flux_calibrated)
        self.assertFalse(self.stack(get_spectra(False, None), binning='lin', binsize=0.5, apply_flux_corr=True).is_flux_calibrated)
        self.assertTrue(self.stack(get_spectra(True, None), binning='lin', binsize=0.5, apply_flux_corr=True).is_flux_calibrated)

        # A single uncalibrated exposure makes the stack uncalibrated
        spectra = get_spectra(False, True)
        spectra[1].is_flux_corr_calibrated = False
        self.assertFalse(self.stack(spectra, binning='lin', binsize=0.5, apply_flux_corr=True).is_flux_calibrated)

    def test_single_precision_physical_units(self):
        # Inverse variance is above the limits of single precision
        spectra = [ self.get_test_spectrum(), self.get_test_spectrum() ]
        for spec in spectra:
            spec.flux = (1e-19 * spec.flux).astype(np.float32)
            spec.flux_err = (1e-19 * spec.flux_err).astype(np.float32)

        spec = self.stack(spectra, wave=[ 7050, 8850 ], binning='lin', binsize=0.5)
        self.assertTrue(np.all(spec.mask == 0))
        np.testing.assert_allclose(spec.flux, 2e-19, rtol=1e-5)
        self.assertTrue(np.all(np.isfinite(spec.flux_err) & (spec.flux_err > 0)))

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

    def stack_masked(self, spectra):
        # The output pixels are smaller than the input pixels so some of them don't overlap
        # with a bad pixel but are still interpolated from it
        return self.stack(spectra, wave=[ 7050, 8850 ], binning='lin', binsize=0.445, normalize_cont=True)

    def get_masked_spectra(self, count=3):
        # Identical spectra, except for the noise level
        spectra = []
        for i in range(count):
            spec = self.get_test_spectrum()
            spec.flux_err = spec.flux_err * (i + 1)
            spec.cont = np.full(spec.wave.shape, 4.0)
            spectra.append(spec)
        return spectra

    def get_neighbors(self, spec, wave, idx):
        # Output pixels that are interpolated from the input pixel `idx`
        return (wave[idx - 1] < spec.wave) & (spec.wave < wave[idx + 1])

    def test_mask_no_leak(self):
        # Extreme values in the excluded pixels must not have any effect on the stack
        spectra = self.get_masked_spectra()
        for idx in range(500, 3500, 50):
            spectra[0].flux[idx] = 1e6
            spectra[0].mask[idx] = self.BAD

        spec = self.stack_masked(spectra)

        np.testing.assert_allclose(spec.flux, 2.0)
        np.testing.assert_allclose(spec.line, 0.5)

        # The pixels are available from the other spectra
        self.assertTrue(np.all(spec.mask == 0))

    def test_mask_weight(self):
        # The error is calculated from the spectra that are used
        spectra = self.get_masked_spectra()
        spectra[0].mask[2000] = self.BAD

        spec = self.stack_masked(spectra)
        affected = self.get_neighbors(spec, spectra[0].wave, 2000)

        self.assertTrue(np.any(affected))
        np.testing.assert_allclose(spec.flux_err[affected], (1 / 0.2**2 + 1 / 0.3**2)**-0.5)
        np.testing.assert_allclose(spec.flux_err[~affected], (1 / 0.1**2 + 1 / 0.2**2 + 1 / 0.3**2)**-0.5)
        np.testing.assert_allclose(spec.line_err, spec.flux_err / 4.0)

    def test_mask_all_excluded(self):
        # No data only where all spectra are masked
        spectra = self.get_masked_spectra()
        for s in spectra:
            s.flux[2000] = 1e6
            s.mask[2000] = self.BAD

        spec = self.stack_masked(spectra)
        affected = self.get_neighbors(spec, spectra[0].wave, 2000)

        np.testing.assert_array_equal(spec.mask, np.where(affected, self.NO_DATA, 0))
        np.testing.assert_allclose(spec.flux[~affected], 2.0)
        np.testing.assert_allclose(spec.line[~affected], 0.5)

    def test_mask_flags(self):
        # Flags that are not excluded are kept but only from the pixels that are used
        spectra = self.get_masked_spectra()
        spectra[0].mask[1000] = self.REFLINE
        spectra[0].mask[2000] = self.REFLINE | self.BAD

        spec = self.stack_masked(spectra)

        self.assertTrue(np.any(spec.mask[self.get_neighbors(spec, spectra[0].wave, 1000)] == self.REFLINE))
        self.assertTrue(np.all(spec.mask[self.get_neighbors(spec, spectra[0].wave, 2000)] == 0))

    def test_mask_invalid_input(self):
        # Invalid values that are not masked in one spectrum don't invalidate the stack
        spectra = self.get_masked_spectra()
        spectra[0].flux[1000] = np.nan
        spectra[0].flux_err[1500] = np.nan
        spectra[0].flux_err[2000] = 0.0
        spectra[0].cont[2500] = np.nan

        spec = self.stack_masked(spectra)

        np.testing.assert_allclose(spec.flux, 2.0)
        np.testing.assert_allclose(spec.line, 0.5)
        self.assertTrue(np.all(np.isfinite(spec.flux_err) & (spec.flux_err > 0)))
        self.assertTrue(np.all(spec.mask == 0))

    def test_mask_input_unchanged(self):
        spectra = self.get_masked_spectra()
        spectra[0].mask[2000] = self.BAD

        self.stack_masked(spectra)

        self.assertTrue(np.all(spectra[0].flux == 2.0))
        self.assertEqual(self.BAD, spectra[0].mask[2000])

    def test_mask_bool(self):
        # True means that the pixel is good, both in the input and the output
        spectra = self.get_masked_spectra()
        for s in spectra:
            s.mask = np.full(s.wave.shape, True)
            s.flux[2000] = 1e6
            s.mask[2000] = False
        spectra[0].flux[1000] = 1e6
        spectra[0].mask[1000] = False

        spec = self.stack_masked(spectra)
        affected = self.get_neighbors(spec, spectra[0].wave, 2000)

        self.assertTrue(spec.mask.dtype == bool)
        np.testing.assert_array_equal(spec.mask, ~affected)
        np.testing.assert_allclose(spec.flux[spec.mask], 2.0)
        np.testing.assert_allclose(spec.line[spec.mask], 0.5)

    def test_mask_no_exclude_bits(self):
        # Without any bits to exclude, the masked pixels are used and all flags are kept
        spectra = self.get_masked_spectra(count=1)
        spectra[0].mask[2000] = self.BAD | self.REFLINE

        stacker = SpectrumStacker()
        stacker.mask_no_data_bit = self.NO_DATA
        stacker.init_from_args(None, None, dict(wave=[ 7050, 8850 ], binning='lin', binsize=0.445))
        spec = stacker.stack(spectra)
        affected = self.get_neighbors(spec, spectra[0].wave, 2000)

        np.testing.assert_allclose(spec.flux, 2.0)
        np.testing.assert_array_equal(spec.mask, np.where(affected, self.BAD | self.REFLINE, 0))

    def stack_resampler(self, spectra, resampler, normalize_cont=True, snr=None):
        stacker = SpectrumStacker()
        stacker.resampler = RESAMPLERS[resampler]()
        stacker.mask_no_data_bit = self.NO_DATA
        stacker.mask_exclude_bits = self.BAD | self.NO_DATA
        stacker.snr = snr
        stacker.spectrum_type = FlaggedSpectrum
        stacker.init_from_args(None, None, dict(wave=[ 7050, 8850 ], binning='lin', binsize=0.445, normalize_cont=normalize_cont))
        return stacker.stack(spectra)

    def get_line_spectra(self, absorption=True):
        # Spectra with a sloped continuum and an absorption line
        spectra = self.get_masked_spectra()
        for s in spectra:
            s.cont = 4.0 + 1e-3 * (s.wave - 8000)
            s.flux = s.cont * (1 - (0.5 * np.exp(-0.5 * (s.wave - 8000)**2) if absorption else 0.0))
        return spectra

    def test_line_calculated(self):
        for resampler in RESAMPLERS:
            # The resampled continuum follows the original one but only approximately, because it is
            # assumed to be constant within the input pixels by the flux-conserving resampler
            spec = self.stack_resampler(self.get_line_spectra(), resampler)
            cont = 4.0 + 1e-3 * (spec.wave - 8000)

            self.assertTrue(np.all(spec.mask == 0))
            self.assertTrue(np.min(spec.line) < 0.6)
            np.testing.assert_allclose(spec.line, spec.flux / cont, rtol=1e-4)
            np.testing.assert_allclose(spec.line_err, spec.flux_err / cont, rtol=1e-4)

            # The normalized flux is one if there is no absorption
            spec = self.stack_resampler(self.get_line_spectra(absorption=False), resampler)
            np.testing.assert_allclose(spec.line, 1.0, rtol=1e-12)

    def test_line_replaced(self):
        # An already existing line is replaced if it can be calculated, regardless of `normalize_cont`
        expected = self.stack_resampler(self.get_line_spectra(), 'fluxcons')

        for normalize_cont in [ True, False ]:
            spectra = self.get_line_spectra()
            for s in spectra:
                s.line = np.full(s.wave.shape, 123.0)
                s.line_err = np.full(s.wave.shape, 1.0)

            with self.assertLogs(level='WARNING') as log:
                spec = self.stack_resampler(spectra, 'fluxcons', normalize_cont=normalize_cont)

            self.assertEqual(1, sum('replaced' in m for m in log.output))
            np.testing.assert_array_equal(spec.line, expected.line)

    def test_line_not_requested(self):
        spec = self.stack_resampler(self.get_line_spectra(), 'fluxcons', normalize_cont=False)
        self.assertIsNone(spec.line)

    def test_line_no_cont(self):
        # The line is interpolated and masked pixels do not have any effect
        for resampler in RESAMPLERS:
            spectra = self.get_masked_spectra()
            for s in spectra:
                s.cont = None
                s.line = np.full(s.wave.shape, 0.5)
                s.line_err = s.flux_err / 4.0
            spectra[0].line[2000] = 1e6
            spectra[0].mask[2000] = self.BAD

            spec = self.stack_resampler(spectra, resampler)
            np.testing.assert_allclose(spec.flux, 2.0)
            np.testing.assert_allclose(spec.line, 0.5)
            self.assertTrue(np.all(spec.mask == 0))

    def test_line_no_flux(self):
        # Only the line is stacked if the input is continuum-normalized
        for resampler in RESAMPLERS:
            spectra = self.get_masked_spectra()
            for s in spectra:
                s.line = np.full(s.wave.shape, 0.5)
                s.line_err = s.flux_err / 4.0
                s.flux, s.flux_err, s.cont = None, None, None
                s.mask[2000] = self.BAD

            spec = self.stack_resampler(spectra, resampler, snr=MeanSnr())
            affected = self.get_neighbors(spec, spectra[0].wave, 2000)

            self.assertIsNone(spec.flux)
            self.assertIsNone(spec.flux_err)
            np.testing.assert_allclose(spec.line[~affected], 0.5)
            np.testing.assert_array_equal(spec.mask, np.where(affected, self.NO_DATA, 0))

            # Same as the S/N of the flux, which is four times the line in these spectra
            expected = self.stack_resampler(self.get_masked_spectra(), resampler, snr=MeanSnr())
            np.testing.assert_allclose(spec.snr, expected.snr, rtol=1e-2)

    def test_line_missing(self):
        # Neither flux nor line, or flux is missing from some of the spectra
        spectra = self.get_masked_spectra()
        for s in spectra:
            s.flux = None
        self.assertRaises(ValueError, self.stack_resampler, spectra, 'fluxcons')

        spectra = self.get_masked_spectra()
        spectra[0].flux = None
        spectra[0].line = np.full(spectra[0].wave.shape, 0.5)
        self.assertRaises(ValueError, self.stack_resampler, spectra, 'fluxcons')

    def test_line_mask(self):
        for resampler in RESAMPLERS:
            # Masked in the first spectrum only
            spectra = self.get_line_spectra(absorption=False)
            spectra[0].flux[2000] = 1e6
            spectra[0].mask[2000] = self.BAD

            # The continuum is invalid in all spectra
            for s in spectra:
                s.cont[3000] = np.nan

            spec = self.stack_resampler(spectra, resampler)
            no_line = (spec.mask & self.NO_DATA) != 0

            self.assertTrue(0 < no_line.sum() <= 4)
            self.assertTrue(np.all(np.abs(spec.wave[no_line] - spectra[0].wave[3000]) < 1.0))
            np.testing.assert_allclose(spec.line[~no_line], 1.0)
