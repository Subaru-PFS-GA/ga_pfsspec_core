from .binning import Binning
from .fluxconservingresampler import FluxConservingResampler
from .interp1dresampler import Interp1dResampler

RESAMPLERS = {
    'interp': Interp1dResampler,
    'fluxcons': FluxConservingResampler,
}