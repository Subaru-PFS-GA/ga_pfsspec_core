import numpy as np
from scipy.stats import beta

from .scipydistribution import ScipyDistribution

class BetaDistribution(ScipyDistribution):
    def __init__(self, a=None, b=None, loc=None, scale=None, min=None, max=None, random_state=None, orig=None):
        super().__init__(min=min, max=max, random_state=random_state, orig=orig)

        if not isinstance(orig, BetaDistribution):
            self.a = a
            self.b = b
        else:
            self.a = a if a is not None else orig.a
            self.b = b if b is not None else orig.b

    def init_from_args(self, args):
        if len(args) == 0:
            pass
        elif len(args) == 2:
            [self.a, self.b] = [float(v) for v in args]
        elif len(args) == 4:
            [self.a, self.b, self.loc, self.scale] = [float(v) for v in args]
        elif len(args) == 6:
            [self.a, self.b, self.loc, self.scale, self.min, self.max] = [float(v) for v in args]
        else:
            raise Exception("Invalid number of arguments for log-normal distribution.")

    def sample_impl(self, a=None, b=None, loc=None, scale=None, min=None, max=None, size=None, random_state=None):
        kw = {}
        
        if loc is not None:
            kw['loc'] = loc

        if scale is not None:
            kw['scale'] = scale

        a = a if a is not None else self.a
        b = b if b is not None else self.b

        if min is None and max is None:
            return beta.rvs(a, b, size=size, random_state=random_state, **kw)
        elif min is None:
            raise NotImplementedError()
        elif max is None:
            raise NotImplementedError()
        else:
            p_min, p_max = beta.cdf([min, max], a, b, **kw)
            return beta.ppf(random_state.uniform(p_min, p_max, size=size), a, b, **kw)
    
    def pdf_impl(self, x, a=None, b=None, loc=None, scale=None, min=None, max=None):
        kw = {}
        
        if loc is not None:
            kw['loc'] = loc

        if scale is not None:
            kw['scale'] = scale

        a = a if a is not None else self.a
        b = b if b is not None else self.b

        if min is None and max is None:
            return beta.pdf(x, a, b, **kw)
        elif min is None:
            raise NotImplementedError()
        elif max is None:
            raise NotImplementedError()
        else:
            p_min, p_max = beta.cdf([min, max], a, b, **kw)
            p = beta.pdf(x, a, b, **kw) / (p_max - p_min)
            return self.mask_pdf(x, p, min, max)

    def _get_unit_args(self, x, a, b, loc, scale):
        # Position within the unit interval, nan where the pdf is zero
        a = a if a is not None else self.a
        b = b if b is not None else self.b
        scale = scale if scale is not None else 1.0
        u = (x - (loc if loc is not None else 0.0)) / scale
        u = np.where((0 < u) & (u < 1), u, np.nan)
        return u, a, b, scale

    def d_log_pdf_impl(self, x, a=None, b=None, loc=None, scale=None, min=None, max=None):
        u, a, b, scale = self._get_unit_args(x, a, b, loc, scale)
        return self.mask_d_log_pdf(x, ((a - 1.0) / u - (b - 1.0) / (1.0 - u)) / scale, min, max)

    def dd_log_pdf_impl(self, x, a=None, b=None, loc=None, scale=None, min=None, max=None):
        u, a, b, scale = self._get_unit_args(x, a, b, loc, scale)
        return self.mask_d_log_pdf(x, -((a - 1.0) / u ** 2 + (b - 1.0) / (1.0 - u) ** 2) / scale ** 2, min, max)
