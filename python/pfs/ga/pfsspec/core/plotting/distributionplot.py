import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from typing import Callable

from pfs.ga.pfsspec.core.sampling import Parameter, Distribution
from .diagram import Diagram
from .diagramaxis import DiagramAxis
from . import styles

class DistributionPlot(Diagram):
    def __init__(self, ax: plt.Axes = None, diagram_axes=None, title=None, orig=None):
        if diagram_axes is None:
            diagram_axes = [ DiagramAxis(label='x'), DiagramAxis(label='p(x)') ]

        super().__init__(ax, title=title, diagram_axes=diagram_axes, orig=orig)

        self._validate()

    def _validate(self):
        pass

    def get_limits(self, param_bounds=None, param_0=None, param_step=None):
        # Figure out the plotting range
        if param_bounds is not None:
            pmin = param_bounds[0]
            pmax = param_bounds[1]
        elif param_step is not None:
            if param_0 is not None:
                pmin = param_0 - 5 * param_step
                pmax = param_0 + 5 * param_step
            else:
                pmin = -5 * param_step
                pmax = 5 * param_step
        else:
            pmin = -5
            pmax = 5

        # Make sure param_0 is within the plotting range
        if param_0 is not None:
            pmin = min(pmin, param_0)
            pmax = max(pmax, param_0)

        return pmin, pmax

    def plot_prior(self, param_prior, param_bounds=None, param_0=None, param_step=None, 
                   normalize=True, auto_limits=False, **kwargs):
        
        xmin, xmax = self.get_limits(param_bounds, param_0, param_step)

        # TODO: move auto_limits to class level
        #       add parameter to plot differences instead of absolute values

        # Evaluate and plot the distribution
        if param_prior is not None:
            x = np.linspace(xmin, xmax, 300)

            if isinstance(param_prior, Distribution):
                y = param_prior.pdf(x)
            elif isinstance(param_prior, Callable):
                y = param_prior(x)
            else:
                raise NotImplementedError()
            
            if normalize:
                with np.errstate(divide='ignore', invalid='ignore'):
                    y /= np.nanmax(y)
            
            s = styles.solid_line(**kwargs)
            self._ax.plot(x, y, **s)

        # Plot param_0
        if param_0 is not None:
            s = styles.red_line(**styles.thin_line(**kwargs))
            self._ax.axvline(param_0, **s)

        if auto_limits:
            # Buffer the range
            xmin -= (xmax - xmin) * 0.05
            xmax += (xmax - xmin) * 0.05

            self.update_limits(0, [xmin, xmax])

        if normalize:
            self.update_limits(1, [-0.05, 1.05])

        self.apply()