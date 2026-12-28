import os
import numpy as np

from pfs.ga.pfsspec.core.plotting import DiagramPage, Diagram

from ..test_base import TestBase

class DiagramPageTest(TestBase):

    def test_init_11(self):
        f = DiagramPage(1, 1)
        f.add_diagram((0, 0), Diagram())
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.pdf'))))

    def test_init_12(self):
        f = DiagramPage(1, 2)
        f.add_diagram((0, 0), Diagram())
        f.add_diagram((0, 1), Diagram())
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.pdf'))))

    def test_init_21(self):
        f = DiagramPage(2, 1)
        f.add_diagram((0, 0), Diagram())
        f.add_diagram((1, 0), Diagram())
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.pdf'))))

    def test_init_22(self):
        f = DiagramPage(2, 2)
        f.add_diagram((0, 0), Diagram())
        f.add_diagram((1, 0), Diagram())
        f.add_diagram((0, 1), Diagram())
        f.add_diagram((1, 1), Diagram())
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.pdf'))))

    def test_init_multipage(self):
        f = DiagramPage(2, 1, 1)
        f.add_diagram((0, 0, 0), Diagram())
        f.add_diagram((1, 0, 0), Diagram())
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.pdf'))))
        f.save(os.path.expandvars(os.path.join('{$PFSSPEC_TEST}', self.get_test_filename(ext='.png'))))

    def test_match_limits_multipage(self):
        # Two pages with two rows each, the last page is not full
        f = DiagramPage(2, 2, 1)
        axs = []
        for key in [(0, 0, 0), (0, 1, 0), (1, 0, 0)]:
            ax = f.add_diagram(key, Diagram())
            ax.plot([0, 1], [0, 1])
            ax.set_xlabel('x')
            axs.append(ax)

        f.match_limits()

        # Only the last plot of each page has a label on the x axis
        self.assertEqual(['', 'x', 'x'], [ ax.get_xlabel() for ax in axs ])
        self.assertEqual([False, True, True], [ ax.xaxis.get_tick_params()['labelbottom'] for ax in axs ])
