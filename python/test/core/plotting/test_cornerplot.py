import os
import numpy as np
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core.plotting import DiagramPage, DiagramAxis, CornerPlot

from ..test_base import TestBase

class CornerPlotTest(TestBase):

    def test_errorbar(self):
        f = DiagramPage(3, 3)
        cc = CornerPlot(f, 
                        [
                            DiagramAxis(label='x'),
                            DiagramAxis(label='y'),
                            DiagramAxis(label='z'),
                        ])

        cc.errorbar(([1], [1], [0.5]), ([2], [1], [0.5]), ([3], [0.5]), fmt='o')

        for i in range(3):
            cc.update_limits(i, (-5, 5))
        cc.apply()

        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.png'))))

    def test_covariance(self):
        f = DiagramPage(3, 3)
        cc = CornerPlot(f, 
                        [
                            DiagramAxis(label='x'),
                            DiagramAxis(label='y'),
                            DiagramAxis(label='z'),
                        ])

        mu = np.array([0, 1, 2])
        s = np.array([1.0, 1.5, 2.0])
        corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.2], [0.3, 0.2, 1.0]])
        cov = corr * np.einsum('i,j->ij', s, s)
        
        cc.plot_covariance(mu, cov, sigma=1)
        cc.plot_covariance(mu, cov, sigma=2, ls='--')
        cc.plot_covariance(mu, cov, sigma=3, ls=':')

        cc.errorbar((0, 1.0), (1, 1.5), (2, 2.0), fmt='o')

        for i in range(3):
            cc.update_limits(i, (-5, 5))
        cc.apply()

        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.png'))))

    def test_shade_limits(self):
        f = DiagramPage(2, 2)
        cc = CornerPlot(f, [ DiagramAxis([0, 10], label='x'), DiagramAxis([-1, 1], label='y') ])
        cc.errorbar((5, 1.0), (0, 0.1), fmt='o')

        n = { k: len(ax.patches) for k, ax in f.ax.items() }
        cc.shade_limits((1, None), (-2, 0.5))
        n = { k: len(ax.patches) - n[k] for k, ax in f.ax.items() }

        # Keys are page, (row, column). Only limits inside the range of the axes are shaded
        self.assertEqual({ (0, (0, 0)): 1, (0, (1, 0)): 2, (0, (1, 1)): 1 }, n)

        cc.print_parameters([ 'x = 1', [ ('y = 2', 'red') ] ])
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.png'))))
