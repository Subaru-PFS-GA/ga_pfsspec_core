import os
import numpy as np

from pfs.ga.pfsspec.core.plotting import SpectrumPlotOptions
from pfs.ga.pfsspec.core import Trace, SpectrumTrace
from pfs.ga.pfsspec.core.util.args import *

class SpectrumStackerTrace(Trace, SpectrumTrace):

    def __init__(self,
                 id=None,
                 figdir='.', logdir='.',
                 plot_inline=False, 
                 plot_level=Trace.PLOT_LEVEL_NONE, 
                 log_level=Trace.LOG_LEVEL_NONE):

        Trace.__init__(
            self,
            id=id,
            figdir=figdir, logdir=logdir,
            plot_inline=plot_inline, 
            plot_level=plot_level,
            log_level=log_level)
        
        SpectrumTrace.__init__(self)

        self.__id = id                          # Identity represented as string

        self.plot_input = None
        self.plot_stack = None
        self.plot_merged = None
        self.plot_input_spec = {}
        self.plot_stack_spec = {}
        self.plot_merged_spec = {}

        self.reset()

    #region Properties

    def __get_id(self):
        return self.__id
    
    def __set_id(self, value):
        self.__id = value

    id = property(__get_id, __set_id)

    #endregion

    def reset(self):
        pass

    def update(self, figdir=None, logdir=None, id=None):
        super().update(figdir=figdir, logdir=logdir)
        
        self.__id = id if id is not None else self.__id

    def add_args(self, config, parser):
        super().add_args(config, parser)
    
    def init_from_args(self, script, config, args):
        super().init_from_args(script, config, args)

        self.plot_input = get_arg('plot_input', self.plot_input, args)
        self.plot_stack = get_arg('plot_stack', self.plot_stack, args)
        self.plot_merged = get_arg('plot_merged', self.plot_merged, args)
        self.plot_input_spec = get_arg('plot_input_spec', self.plot_input_spec, args)
        self.plot_stack_spec = get_arg('plot_stack_spec', self.plot_stack_spec, args)
        self.plot_merged_spec = get_arg('plot_merged_spec', self.plot_merged_spec, args)

    def on_coadd_start_stack(self, spectra, no_continuum_bit, exclude_bits):
        """
        Fired when the coaddition process starts.
        
        Parameters
        ----------
        spectra : dict
            The dictionary of spectra, the continuum model or the flux correction attached
            but not applied yet.
        no_continuum_bit : int
            The bit mask for the no continuum flag.
        exclude_bits : list
            The list of bit masks to exclude from coadding.
        """

        if self.plot_input is None and self.plot_level >= Trace.PLOT_LEVEL_DEBUG \
            or self.plot_input:

            for key, options in self.plot_input_spec.items():
                self._plot_spectra(key, spectra,
                                   title='Coadd input spectra - {id}',
                                   options=SpectrumPlotOptions(**options),
                                   nrows=6, ncols=1,
                                   page_options=dict(
                                       page_size=(8.0, 11.0),
                                       margins=(0.5, 0.5, 1.0, 0.5),
                                       gutters=(1.0, 1.0),
                                   ))

            self.flush_figures()

    def on_coadd_finish_stack(self, coadd_spectra, no_continuum_bit, exclude_bits):
        """
        Fired when the coaddition process finishes.
        
        Parameters
        ----------
        spectra : dict
            The dictionary of spectra, the continuum model or the flux correction attached
            but not applied yet.
        no_continuum_bit : int
            The bit mask for the no continuum flag.
        exclude_bits : list
            The list of bit masks to exclude from coadding.
        """

        if self.plot_stack is None and self.plot_level >= Trace.PLOT_LEVEL_INFO \
            or self.plot_stack:

            # Plot the final results based on the configuration settings
            for key, options in self.plot_stack_spec.items():
                self._plot_spectra(key, coadd_spectra,
                                   title='Coadd stacked spectrum - {id}',
                                   options=SpectrumPlotOptions(**options),
                                   nrows=1, ncols=1)

        self.flush_figures()
    
    def on_coadd_finish_merged(self, merged_spectrum):
        """
        Fired when the coaddition process finishes and the merged spectrum is created.
        
        Parameters
        ----------
        merged_spectrum : PfsSpectrum
            The merged spectrum.
        """

        if self.plot_merged is None and self.plot_level >= Trace.PLOT_LEVEL_DEBUG \
            or self.plot_merged:

            for key, options in self.plot_merged_spec.items():
                self._plot_spectrum(key,
                                    arm='all',
                                    spectrum=merged_spectrum,
                                    options=SpectrumPlotOptions(**options),
                                    title='Coadd merged spectrum - {id}')

        self.flush_figures()