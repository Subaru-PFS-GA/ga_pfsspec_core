from .binning import Binning
from .fluxconservingresampler import FluxConservingResampler
from .interp1dresampler import Interp1dResampler
from .specutilsresampler import SpecutilsResampler
from .pysynphotresampler import PysynphotResampler

RESAMPLERS = {
    'interp': Interp1dResampler,
    'fluxcons': FluxConservingResampler,
}