import os
import numpy as np

from pfs.ga.pfsspec.core.plotting import SpectrumPlotOptions
from pfs.ga.pfsspec.core import Trace, SpectrumTrace
from pfs.ga.pfsspec.core.util.args import *

class SpectrumMergerTrace(Trace, SpectrumTrace):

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
        self.plot_merged = get_arg('plot_merged', self.plot_merged, args)
        self.plot_input_spec = get_arg('plot_input_spec', self.plot_input_spec, args)
        self.plot_stack_spec = get_arg('plot_stack_spec', self.plot_stack_spec, args)
        self.plot_merged_spec = get_arg('plot_merged_spec', self.plot_merged_spec, args)

    def on_start_merge(self, spectra):
        pass
    
    def on_finish_merge(self, merged_spectrum):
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