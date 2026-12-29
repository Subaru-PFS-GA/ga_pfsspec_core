import numpy as np
from scipy.stats import lognorm

from .scipydistribution import ScipyDistribution

class LogNormalDistribution(ScipyDistribution):
    def __init__(self, shape=None, loc=None, scale=None, min=None, max=None, random_state=None, orig=None):
        super().__init__(min=min, max=max, random_state=random_state, orig=orig)

        if not isinstance(orig, LogNormalDistribution):
            self.shape = shape
        else:
            self.shape = shape if shape is not None else orig.shape

    def init_from_args(self, args):
        if len(args) == 0:
            pass
        elif len(args) == 1:
            [self.shape] = [float(a) for a in args]
        elif len(args) == 3:
            [self.shape, self.loc, self.scale] = [float(a) for a in args]
        elif len(args) == 5:
            [self.shape, self.loc, self.scale, self.min, self.max] = [float(a) for a in args]
        else:
            raise Exception("Invalid number of arguments for log-normal distribution.")

    def sample_impl(self, shape=None, loc=None, scale=None, min=None, max=None, size=None, random_state=None):
        kw = {}
        
        if loc is not None:
            kw['loc'] = loc

        if scale is not None:
            kw['scale'] = scale

        shape = shape if shape is not None else self.shape

        if min is None and max is None:
            return lognorm.rvs(shape, size=size, random_state=random_state, **kw)
        elif min is None:
            raise NotImplementedError()
        elif max is None:
            raise NotImplementedError()
        else:
            a, b = lognorm.cdf([min, max], shape, **kw)
            return lognorm.ppf(random_state.uniform(a, b, size=size), shape, **kw)
    
    def pdf_impl(self, x, shape=None, loc=None, scale=None, min=None, max=None):
        kw = {}
        
        if loc is not None:
            kw['loc'] = loc

        if scale is not None:
            kw['scale'] = scale

        shape = shape if shape is not None else self.shape

        if min is None and max is None:
            return lognorm.pdf(x, shape, **kw)
        elif min is None:
            raise NotImplementedError()
        elif max is None:
            raise NotImplementedError()
        else:
            a, b = lognorm.cdf([min, max], shape, **kw)
            p = lognorm.pdf(x, shape, **kw) / (b - a)
            return self.mask_pdf(x, p, min, max)

    def _get_log_args(self, x, shape, loc, scale):
        # Distance from the lower end of the distribution, nan where the pdf is zero, and
        # the logarithm of its ratio to the scale
        shape = shape if shape is not None else self.shape
        y = x - (loc if loc is not None else 0.0)
        y = np.where(y > 0, y, np.nan)
        t = np.log(y / (scale if scale is not None else 1.0))
        return y, t, shape

    def d_log_pdf_impl(self, x, shape=None, loc=None, scale=None, min=None, max=None):
        y, t, shape = self._get_log_args(x, shape, loc, scale)
        return self.mask_d_log_pdf(x, -(1.0 + t / shape ** 2) / y, min, max)

    def dd_log_pdf_impl(self, x, shape=None, loc=None, scale=None, min=None, max=None):
        y, t, shape = self._get_log_args(x, shape, loc, scale)
        return self.mask_d_log_pdf(x, (1.0 + (t - 1.0) / shape ** 2) / y ** 2, min, max)
