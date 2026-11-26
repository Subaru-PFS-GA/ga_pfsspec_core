import os
import numpy as np
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core.plotting import SpectrumPlot, SpectrumPlotOptions
from pfs.ga.pfsspec.core import Spectrum

from ..test_base import TestBase


class SpectrumPlotOptionsTest(TestBase):
    """Test suite for SpectrumPlotOptions class."""
    
    def test_fluxed_spectrum_preset(self):
        """Test the fluxed_spectrum preset."""
        opts = SpectrumPlotOptions.fluxed_spectrum()
        
        self.assertTrue(opts.plot_flux)
        self.assertTrue(opts.plot_flux_err)
        self.assertFalse(opts.plot_flux_corr)
        self.assertFalse(opts.plot_flux_model)
        self.assertFalse(opts.plot_line)
    
    def test_normalized_spectrum_preset(self):
        """Test the normalized_spectrum preset."""
        opts = SpectrumPlotOptions.normalized_spectrum()
        
        self.assertFalse(opts.plot_flux)
        self.assertFalse(opts.plot_flux_err)
        self.assertTrue(opts.plot_line)
        self.assertTrue(opts.plot_line_err)
    
    def test_options_merge(self):
        """Test merging options with defaults."""
        opts1 = SpectrumPlotOptions.fluxed_spectrum()
        opts2 = SpectrumPlotOptions(plot_flux_model=True)
        opts2.merge(opts1)
        
        # opts2 should keep its explicit values and inherit from opts1
        self.assertFalse(opts2.plot_flux_model)
        self.assertTrue(opts2.plot_flux)