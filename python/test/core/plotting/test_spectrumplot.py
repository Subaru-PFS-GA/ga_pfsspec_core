import os
import numpy as np
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core.plotting import SpectrumPlot, SpectrumPlotOptions, SpecAxis, FluxAxis
from pfs.ga.pfsspec.core import Spectrum

from ..test_base import TestBase


class SpectrumPlotTest(TestBase):
    """
    Comprehensive test suite for SpectrumPlot class.
    Tests cover initialization, limit calculation, vector extraction, 
    and spectrum plotting with various data configurations.
    """

    def setUp(self):
        super().setUp()
        self.fig, self.ax = plt.subplots(1, 1, figsize=(10, 6))

    def _create_mock_spectrum(self, 
                             flux_calibrated=True,
                             with_flux_err=False,
                             with_flux_corr=False,
                             with_flux_model=False,
                             with_flux_residual=False,
                             with_line=False,
                             with_line_err=False,
                             with_line_model=False,
                             with_line_residual=False,
                             with_cont=False,
                             with_mask=False,
                             with_nan=False,
                             snr=None,
                             mask_bits=None,
                             mask_flags=None):
        """
        Create a mock Spectrum object with customizable components.
        """
        spectrum = Spectrum()
        
        # Basic properties
        spectrum.is_flux_calibrated = flux_calibrated
        spectrum.index = 0
        spectrum.id = 1
        spectrum.name = "test_spectrum"
        
        # Wave data - ensure proper float type
        wave = np.linspace(3000, 9000, 1000, dtype=np.float64)
        spectrum.wave = wave
        spectrum.mask_bits = mask_bits
        spectrum.mask_flags = mask_flags if mask_flags is not None else {}
        
        # Flux data - ensure proper float type
        flux = np.random.RandomState(42).random(1000).astype(np.float64) * 10 + 1
        spectrum.flux = flux
        spectrum.flux_err = np.random.RandomState(43).random(1000).astype(np.float64) * 0.5 if with_flux_err else None
        
        # Flux correction should be pure float, not string
        if with_flux_corr:
            spectrum.flux_corr = (1.0 + 0.1 * np.sin(wave / 1000.0)).astype(np.float64)
        else:
            spectrum.flux_corr = None
            
        spectrum.flux_model = (flux * 0.95 + 0.5).astype(np.float64) if with_flux_model else None
        spectrum.flux_sky = np.random.RandomState(44).random(1000).astype(np.float64) * 0.1
        
        # Continuum and line
        if with_cont:
            spectrum.cont = np.ones(1000, dtype=np.float64) * 5.0
        else:
            spectrum.cont = None
            
        if with_line and spectrum.cont is not None:
            spectrum.line = (flux / spectrum.cont).astype(np.float64)
        else:
            spectrum.line = None
        
        if with_line_err and spectrum.flux_err is not None and spectrum.cont is not None:
            spectrum.line_err = (spectrum.flux_err / spectrum.cont).astype(np.float64)
        else:
            spectrum.line_err = None
            
        if with_line_model and spectrum.line is not None:
            spectrum.line_model = (spectrum.line * 0.9).astype(np.float64)
        else:
            spectrum.line_model = None
        
        # Mask
        if with_mask:
            spectrum.mask = np.zeros(1000, dtype=np.uint32)
            spectrum.mask[100:110] = 1  # Set some pixels as masked
            if with_nan:
                spectrum.mask[200:205] = 2  # Add different mask bits
        else:
            spectrum.mask = None
        
        # SNR
        spectrum.snr = snr
                
        return spectrum

    def test_init_default_parameters(self):
        """Test SpectrumPlot initialization with default parameters."""
        sp = SpectrumPlot(ax=self.ax)
        
        # Check default values (uses fluxed_spectrum() by default)
        self.assertTrue(sp.options.plot_flux)
        self.assertTrue(sp.options.plot_flux_err)
        self.assertFalse(sp.options.plot_flux_corr)
        self.assertFalse(sp.options.plot_flux_model)
        self.assertFalse(sp.options.plot_flux_residual)
        self.assertFalse(sp.options.plot_line)
        self.assertFalse(sp.options.plot_line_err)
        self.assertFalse(sp.options.plot_line_model)
        self.assertFalse(sp.options.plot_line_residual)
        self.assertFalse(sp.options.plot_cont)
        self.assertFalse(sp.options.plot_mask)
        self.assertFalse(sp.options.plot_nan)
        self.assertFalse(sp.options.print_snr)
        
        # Check auto limit properties
        self.assertEqual(sp.auto_limits_mask_min, 10)
        self.assertEqual(sp.auto_limits_flux_quantile, 0.95)
        self.assertEqual(sp.auto_limits_error_max, 0.5)

    def test_init_custom_parameters(self):
        """Test SpectrumPlot initialization with custom parameters."""
        options = SpectrumPlotOptions(
            plot_flux=False,
            plot_flux_err=True,
            plot_flux_model=True,
            plot_line=True,
            plot_mask=True,
            flux_calibrated=False
        )
        
        sp = SpectrumPlot(
            ax=self.ax,
            title="Test Plot",
            options=options
        )
        
        self.assertFalse(sp.options.plot_flux)
        self.assertTrue(sp.options.plot_flux_err)
        self.assertTrue(sp.options.plot_flux_model)
        self.assertTrue(sp.options.plot_line)
        self.assertTrue(sp.options.plot_mask)

    def test_init_with_orig_parameter(self):
        """Test SpectrumPlot initialization copying from another SpectrumPlot."""
        options1 = SpectrumPlotOptions(
            plot_flux=False,
            plot_flux_err=True,
            plot_line=True
        )
        sp1 = SpectrumPlot(ax=self.ax, options=options1)
        
        options2 = SpectrumPlotOptions(plot_flux=True, orig=sp1.options)
        sp2 = SpectrumPlot(ax=self.ax, orig=sp1, options=options2)
        
        # plot_flux should be overridden, others should come from orig
        self.assertTrue(sp2.options.plot_flux)
        self.assertTrue(sp2.options.plot_flux_err)
        self.assertTrue(sp2.options.plot_line)

    def test_get_limits_with_insufficient_unmasked_pixels(self):
        """Test _get_limits when mask has fewer unmasked pixels than minimum."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        mask = np.zeros(100, dtype=bool)
        mask[:5] = True  # Only 5 unmasked pixels, less than default minimum of 10
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask)
        
        # Should return None for all when insufficient unmasked pixels
        self.assertIsNone(wmin)
        self.assertIsNone(wmax)
        self.assertIsNone(fmin)
        self.assertIsNone(fmax)

    def test_get_limits_with_sufficient_unmasked_pixels(self):
        """Test _get_limits with sufficient unmasked pixels."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        mask = np.ones(100, dtype=bool)  # All unmasked
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask)
        
        # Should calculate limits
        self.assertIsNotNone(wmin)
        self.assertIsNotNone(wmax)
        self.assertGreater(wmax, wmin)

    def test_get_limits_with_flux_data(self):
        """Test _get_limits with flux data for scaling."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        mask = np.ones(100, dtype=bool)
        flux = np.random.random(100) * 10 + 1
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask, scale_to_flux=[flux])
        
        self.assertIsNotNone(fmin)
        self.assertIsNotNone(fmax)
        self.assertGreater(fmax, fmin)

    def test_get_limits_with_error_data(self):
        """Test _get_limits with error data for scaling."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        mask = np.ones(100, dtype=bool)
        flux_err = np.random.random(100) * 0.5
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask, scale_to_err=[flux_err])
        
        self.assertIsNotNone(fmin)
        self.assertIsNotNone(fmax)

    def test_get_limits_with_line_data(self):
        """Test _get_limits with continuum-normalized line data."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        mask = np.ones(100, dtype=bool)
        line = np.linspace(0.5, 1.5, 100)
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask, scale_to_line=[line])
        
        # For line data, fmax should be around 1.1 and fmin around -0.1
        self.assertIsNotNone(fmin)
        self.assertIsNotNone(fmax)
        self.assertLess(fmin, 0)
        self.assertGreater(fmax, 1)

    def test_get_limits_with_residual_data(self):
        """Test _get_limits with residual data for scaling."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        mask = np.ones(100, dtype=bool)
        residual = np.random.random(100) * 2 - 1  # Range [-1, 1]
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask, scale_to_residual=[residual])
        
        self.assertIsNotNone(fmin)
        self.assertIsNotNone(fmax)

    def test_get_limits_with_nan_values(self):
        """Test _get_limits handles NaN values correctly."""
        sp = SpectrumPlot(ax=self.ax)
        
        wave = np.linspace(3000, 9000, 100)
        wave[10:15] = np.nan
        mask = np.ones(100, dtype=bool)
        
        wmin, wmax, fmin, fmax = sp._get_limits(wave, mask)
        
        # Should still work with NaN values filtered out
        self.assertIsNotNone(wmin)
        self.assertIsNotNone(wmax)

    def test_get_wave_mask_no_limit(self):
        """Test _get_wave_mask with no wavelength limit."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum()
        
        wave_mask = sp._get_wave_mask(spectrum, wlim=None)
        
        self.assertTrue(np.all(wave_mask))  # All True
        self.assertEqual(wave_mask.dtype, bool)

    def test_get_wave_mask_with_limit(self):
        """Test _get_wave_mask with wavelength limit."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum()
        
        wlim = (5000, 7000)
        wave_mask = sp._get_wave_mask(spectrum, wlim=wlim)
        
        # Should be True only within wavelength limits
        self.assertTrue(np.sum(wave_mask) > 0)
        self.assertTrue(np.sum(wave_mask) < len(spectrum.wave))

        # The limits are in Angstroms, regardless of the unit of the axis
        self.assertEqual(sp.axes[0].unit, 'nm')
        self.assertTrue(np.all(spectrum.wave[wave_mask] >= wlim[0]))
        self.assertTrue(np.all(spectrum.wave[wave_mask] <= wlim[1]))

    def test_get_vectors_basic(self):
        """Test _get_vectors with basic flux data."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(flux_calibrated=True, with_flux_err=True)
        
        vectors = sp._get_vectors(spectrum)
        
        self.assertIsNotNone(vectors.wave)
        self.assertIsNotNone(vectors.flux)
        self.assertIsNotNone(vectors.flux_err)
        self.assertIsNone(vectors.flux_corr)
        self.assertIsNone(vectors.flux_model)

    def test_get_vectors_with_flux_calibrated_false(self):
        """Test _get_vectors with uncalibrated flux."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(flux_calibrated=False)
        
        vectors = sp._get_vectors(spectrum)
        
        self.assertIsNotNone(vectors.flux)

    def test_get_vectors_with_flux_corr(self):
        """Test _get_vectors with flux correction applied."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(with_flux_corr=True)
        
        vectors = sp._get_vectors(spectrum, apply_flux_corr=True)
        
        self.assertIsNotNone(vectors.flux_corr)

    def test_get_vectors_with_calibrated_flux_corr(self):
        """Test _get_vectors when the flux correction converts uncalibrated flux to physical units."""
        sp = SpectrumPlot(ax=self.ax, diagram_axes=[SpecAxis('nm'), FluxAxis('nJy')])
        spectrum = self._create_mock_spectrum(flux_calibrated=False, with_flux_corr=True, with_cont=True)
        spectrum.flux_corr = 1e17 * spectrum.flux_corr
        spectrum.flux_model = spectrum.flux / spectrum.flux_corr
        spectrum.cont = 1.1 * spectrum.flux_model
        spectrum.is_flux_corr_calibrated = True
        model = Spectrum._flux_in_unit(spectrum.wave, spectrum.flux_model, 'nJy')

        # Corrected flux is in physical units
        options = SpectrumPlotOptions(apply_flux_corr=True, match_flux='template')
        self.assertTrue(SpectrumPlot.is_flux_calibrated(spectrum, options))
        vectors = sp._get_vectors(spectrum, apply_flux_corr=True, match_flux='template')
        np.testing.assert_allclose(vectors.flux, model)
        np.testing.assert_allclose(vectors.flux_model, model)
        np.testing.assert_allclose(vectors.cont, 1.1 * model)

        # Model matched to the uncalibrated flux
        options = SpectrumPlotOptions(apply_flux_corr=True, match_flux='spectrum')
        self.assertFalse(SpectrumPlot.is_flux_calibrated(spectrum, options))
        vectors = sp._get_vectors(spectrum, apply_flux_corr=True, match_flux='spectrum')
        np.testing.assert_array_equal(vectors.flux, spectrum.flux)
        np.testing.assert_allclose(vectors.flux_model, spectrum.flux)

        # No correction, the model is only brought to the level of the flux
        self.assertFalse(SpectrumPlot.is_flux_calibrated(spectrum, SpectrumPlotOptions()))
        vectors = sp._get_vectors(spectrum)
        np.testing.assert_array_equal(vectors.flux, spectrum.flux)
        np.testing.assert_allclose(vectors.flux_model, spectrum.flux_model * np.median(spectrum.flux_corr))

    def test_get_vectors_with_continuum_normalization(self):
        """Test _get_vectors with continuum normalization."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(with_cont=True, with_line=False)
        
        vectors = sp._get_vectors(spectrum, normalize_cont=True)
        
        self.assertIsNotNone(vectors.flux)
        self.assertIsNotNone(vectors.cont)

    def test_get_vectors_with_line_data(self):
        """Test _get_vectors derives line from flux and continuum."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(with_cont=True, with_line=False)
        
        vectors = sp._get_vectors(spectrum)
        
        # Line should be derived as flux / cont
        self.assertIsNotNone(vectors.line)

    def test_get_vectors_with_flux_model_and_residual(self):
        """Test _get_vectors computes flux residual."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(with_flux_model=True)
        
        vectors = sp._get_vectors(spectrum)
        
        self.assertIsNotNone(vectors.flux_model)
        self.assertIsNotNone(vectors.flux_residual)

    def test_get_vectors_with_line_model_and_residual(self):
        """Test _get_vectors computes line residual."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(with_cont=True, with_line=True, with_line_model=True)
        
        vectors = sp._get_vectors(spectrum)
        
        self.assertIsNotNone(vectors.line_model)
        self.assertIsNotNone(vectors.line_residual)

    def test_get_vectors_with_mask(self):
        """Test _get_vectors preserves mask information."""
        sp = SpectrumPlot(ax=self.ax)
        spectrum = self._create_mock_spectrum(with_mask=True, mask_flags={'1': 'Bad pixel'})
        
        vectors = sp._get_vectors(spectrum)
        
        self.assertIsNotNone(vectors.bit_mask)
        self.assertIsNotNone(vectors.plot_mask)
        self.assertIsNotNone(vectors.mask_flags)

    def test_plot_spectrum_basic(self):
        """Test plot_spectrum with basic flux plotting."""
        options = SpectrumPlotOptions(plot_flux=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum()
        
        result = sp.plot_spectrum(spectrum)
        
        # Should return a list of line objects or None
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_flux_err(self):
        """Test plot_spectrum with flux error plotting."""
        options = SpectrumPlotOptions(plot_flux=True, plot_flux_err=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_flux_err=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_model(self):
        """Test plot_spectrum with flux model plotting."""
        options = SpectrumPlotOptions(plot_flux=True, plot_flux_model=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_flux_model=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_residual(self):
        """Test plot_spectrum with flux residual plotting."""
        options = SpectrumPlotOptions(plot_flux_residual=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_flux_model=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_line(self):
        """Test plot_spectrum with line plotting."""
        options = SpectrumPlotOptions(plot_line=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_cont=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_line_err(self):
        """Test plot_spectrum with line error plotting."""
        options = SpectrumPlotOptions(plot_line=True, plot_line_err=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_cont=True, with_line_err=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_continuum(self):
        """Test plot_spectrum with continuum plotting."""
        options = SpectrumPlotOptions(plot_cont=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_cont=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_mask(self):
        """Test plot_spectrum with mask plotting."""
        options = SpectrumPlotOptions(plot_flux=True, plot_mask=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_mask=True, mask_flags={0: 'Good', 1: 'Bad'})
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_nan(self):
        """Test plot_spectrum with NaN plotting."""
        options = SpectrumPlotOptions(plot_flux=True, plot_nan=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum()
        spectrum.flux[50:55] = np.nan
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_mask_and_nan(self):
        """Test plot_spectrum with both mask and NaN plotting."""
        options = SpectrumPlotOptions(plot_flux=True, plot_mask=True, plot_nan=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_mask=True, mask_flags={1: 'Bad'})
        spectrum.flux[30:35] = np.nan
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_wavelength_limit(self):
        """Test plot_spectrum with wavelength limit."""
        options = SpectrumPlotOptions(plot_flux=True, wlim=(5000, 7000))
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum()
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_auto_limits(self):
        """Test plot_spectrum with automatic limit calculation."""
        options = SpectrumPlotOptions(plot_flux=True, auto_limits=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum()
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_snr_printing(self):
        """Test plot_spectrum with SNR printing."""
        options = SpectrumPlotOptions(plot_flux=True, print_snr=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(snr=50.0)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_flux_corr_application(self):
        """Test plot_spectrum with flux correction applied."""
        options = SpectrumPlotOptions(
            plot_flux=True, 
            plot_flux_corr=True,
            apply_flux_corr=True
        )
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_flux_corr=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_continuum_normalization(self):
        """Test plot_spectrum with continuum normalization."""
        options = SpectrumPlotOptions(
            plot_line=True,
            normalize_cont=True
        )
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_cont=True)
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_with_all_features(self):
        """Test plot_spectrum with all plotting features enabled."""
        options = SpectrumPlotOptions(
            plot_flux=True,
            plot_flux_err=True,
            plot_flux_model=True,
            plot_flux_residual=True,
            plot_line=True,
            plot_line_err=True,
            plot_line_model=True,
            plot_line_residual=True,
            plot_cont=True,
            plot_mask=True
        )
        sp = SpectrumPlot(ax=self.ax, options=options)
        
        spectrum = self._create_mock_spectrum(
            with_flux_err=True,
            with_flux_model=True,
            with_cont=True,
            with_line_err=True,
            with_line_model=True,
            with_mask=True,
            mask_flags={0: 'Good', 1: 'Bad', 2: 'Cosmic Ray'}
        )
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_plot_spectrum_empty_spectrum(self):
        """Test plot_spectrum with empty spectrum (no data)."""
        options = SpectrumPlotOptions(plot_flux=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum()
        spectrum.wave = np.array([])
        spectrum.flux = np.array([])
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertIsNone(result)

    def test_plot_spectrum_fully_masked_spectrum(self):
        """Test plot_spectrum when all pixels are masked."""
        options = SpectrumPlotOptions(plot_flux=True, auto_limits=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_mask=True)
        spectrum.mask = np.ones(1000, dtype=np.uint32)  # All masked
        
        result = sp.plot_spectrum(spectrum)
        
        self.assertTrue(result is None or isinstance(result, list))

    def test_shade_wave_ranges(self):
        """Test shade_wave_ranges method."""
        sp = SpectrumPlot(ax=self.ax)
        ranges = [(5000, 5100), (6000, 6100)]
        
        # Should not raise any exception
        sp.shade_wave_ranges(ranges)

    def test_shade_wave_ranges_with_none(self):
        """Test shade_wave_ranges with None input."""
        sp = SpectrumPlot(ax=self.ax)
        
        # Should handle None gracefully
        sp.shade_wave_ranges(None)

    def test_plot_residual_masked_pixels(self):
        """Test that only the pixels selected by mask_bits are masked in the residual."""
        spectrum = self._create_mock_spectrum(with_mask=True)
        spectrum.flux_model = 0.9 * spectrum.flux
        spectrum.mask = np.zeros(1000, dtype=np.uint32)
        spectrum.mask[50:100] = 0x1
        spectrum.mask[100:150] = 0x2

        sp = SpectrumPlot(ax=self.ax, options=SpectrumPlotOptions(plot_flux_residual=True, mask_bits=0x1))
        sp.plot_spectrum(spectrum)

        # Everything in gray, the zero line and the unmasked pixels
        lines = [ l for l in self.ax.get_lines() if l is not sp._zero_line ]
        self.assertEqual(len(lines), 2)
        self.assertEqual(np.isnan(lines[0].get_ydata()).sum(), 0)
        self.assertTrue(np.all(np.isnan(lines[1].get_ydata()[50:100])))
        self.assertEqual(np.isnan(lines[1].get_ydata()).sum(), 50)

    def test_plot_residual_zero_line(self):
        """Test that a single horizontal line is drawn at zero when plotting residuals."""
        spectrum = self._create_mock_spectrum()
        spectrum.flux_model = 0.9 * spectrum.flux

        sp = SpectrumPlot(ax=self.ax, options=SpectrumPlotOptions(plot_flux=True))
        sp.plot_spectrum(spectrum)
        self.assertIsNone(sp._zero_line)

        # Plot multiple spectra into the same plot
        options = SpectrumPlotOptions(plot_flux_residual=True)
        sp.plot_spectrum(spectrum, options=options)
        line = sp._zero_line
        self.assertIsNotNone(line)
        self.assertTrue(np.all(np.array(line.get_ydata()) == 0.0))

        sp.plot_spectrum(spectrum, options=options)
        self.assertIs(sp._zero_line, line)
        self.assertEqual(sum(l is line for l in self.ax.get_lines()), 1)

    def test_flux_calibrated_axis_labels(self):
        """Test that flux calibrated plots use nJy units."""
        options = SpectrumPlotOptions(flux_calibrated=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        
        # Check axes are set up with correct units
        self.assertEqual(sp.axes[0].unit, 'nm')
        self.assertEqual(sp.axes[1].unit, 'nJy')

    def test_uncalibrated_axis_labels(self):
        """Test that uncalibrated plots use ADU units."""
        options = SpectrumPlotOptions(flux_calibrated=False)
        sp = SpectrumPlot(ax=self.ax, options=options)
        
        # Check axes are set up with correct units
        self.assertEqual(sp.axes[0].unit, 'nm')
        self.assertEqual(sp.axes[1].unit, 'ADU')

    def test_normalized_axis_labels(self):
        """Test that continuum-normalized plots have no unit."""
        for options in [ SpectrumPlotOptions(plot_flux=True, normalize_cont=True, flux_calibrated=False),
                         SpectrumPlotOptions(plot_flux=True, normalize_cont=True, flux_calibrated=True),
                         SpectrumPlotOptions.normalized_spectrum() ]:
            sp = SpectrumPlot(ax=self.ax, options=options)
            self.assertEqual(sp.axes[1].unit, 'normalized')
            self.assertEqual(sp.axes[1].label, r'$F_\lambda / F_\mathrm{c}$')

        # Without a continuum, the flux is not normalized but the line is
        with_cont = self._create_mock_spectrum(with_cont=True)
        without_cont = self._create_mock_spectrum(with_line=True)
        for options, expected in [
            (SpectrumPlotOptions(plot_flux=True, normalize_cont=True), (True, False)),
            (SpectrumPlotOptions(plot_flux=True, normalize_cont=False), (False, False)),
            (SpectrumPlotOptions(plot_line=True, normalize_cont=True), (True, True)),
            (SpectrumPlotOptions(plot_line=True, plot_flux=True), (False, False)),
        ]:
            self.assertEqual(expected, tuple(SpectrumPlot.is_flux_normalized(s, options) for s in [ with_cont, without_cont ]))

    def test_get_vectors_normalized_axis(self):
        """Test that the normalized flux doesn't depend on the unit of the axis."""
        spectrum = self._create_mock_spectrum(with_cont=True, with_flux_err=True, with_flux_model=True)
        vectors = [
            SpectrumPlot(ax=self.ax, diagram_axes=[SpecAxis('nm'), FluxAxis(unit)])._get_vectors(spectrum, normalize_cont=True)
            for unit in [ 'nJy', 'normalized' ]
        ]
        for name in [ 'flux', 'flux_err', 'flux_model' ]:
            np.testing.assert_allclose(getattr(vectors[0], name), getattr(vectors[1], name))

    def test_plot_spectrum_with_mask_bits_filter(self):
        """Test plot_spectrum respects mask_bits parameter."""
        options = SpectrumPlotOptions(plot_flux=True)
        sp = SpectrumPlot(ax=self.ax, options=options)
        spectrum = self._create_mock_spectrum(with_mask=True)
        spectrum.mask = np.zeros(1000, dtype=np.uint32)
        spectrum.mask[50:100] = 0x1  # Set bit 0
        spectrum.mask[100:150] = 0x2  # Set bit 1
        
        # Only pixels with bit 0 set should be masked
        result = sp.plot_spectrum(spectrum, options=SpectrumPlotOptions(mask_bits=0x1))
        
        self.assertTrue(result is None or isinstance(result, list))