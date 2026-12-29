import numpy as np

from pfs.ga.pfsspec.core.sampling import BetaDistribution

from .distributiontestbase import DistributionTestBase

class BetaDistributionTest(DistributionTestBase):

    def test_init_from_args(self):
        d = BetaDistribution()
        d.init_from_args([0.9, 0.8])

        d = BetaDistribution()
        d.init_from_args([0.9, 0.8, 1, 2])

        d = BetaDistribution()
        d.init_from_args([1, 1, 0.5, 0.6, -1, 1])

    def test_sample(self):
        d = BetaDistribution()
        d.init_from_args([0.9, 0.8])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

        d = BetaDistribution()
        d.init_from_args([1, 1, 0.5, 0.6, -1, 1])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

    def test_pdf(self):
        d = BetaDistribution()
        d.init_from_args([0.9, 0.8])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

        d = BetaDistribution()
        d.init_from_args([1, 1, 0.5, 0.6, -1, 1])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

    def test_pdf_norm(self):
        d = BetaDistribution()
        d.init_from_args([2, 3])
        self.check_pdf_norm(d, 0, 1)

        d = BetaDistribution()
        d.init_from_args([2, 3, 1, 2])
        self.check_pdf_norm(d, 1, 3)

        d = BetaDistribution()
        d.init_from_args([2, 3, 1, 2, 1.4, 2.6])
        self.check_pdf_norm(d, 1.4, 2.6)

    def test_derivatives(self):
        d = BetaDistribution()
        d.init_from_args([2, 3])
        self.check_derivatives(d, [0.2, 0.5, 0.9], outside=[-0.5, 1.5])

        d = BetaDistribution()
        d.init_from_args([2, 3, 1, 2])
        self.check_derivatives(d, [1.2, 2.0, 2.8], outside=[0.5, 3.5])

        d = BetaDistribution()
        d.init_from_args([2, 3, 1, 2, 1.4, 2.6])
        self.check_derivatives(d, [1.5, 2.0, 2.5], outside=[1.2, 2.8])
