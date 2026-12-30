import numpy as np

from pfs.ga.pfsspec.core.sampling import UniformDistribution

from .distributiontestbase import DistributionTestBase

class UniformDistributionTest(DistributionTestBase):

    def test_init_from_args(self):
        d = UniformDistribution()
        d.init_from_args([0, 1])

    def test_sample(self):
        d = UniformDistribution()
        d.init_from_args([0, 1])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

    def test_pdf(self):
        d = UniformDistribution()
        d.init_from_args([0, 1])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

    def test_pdf_norm(self):
        d = UniformDistribution()
        d.init_from_args([-1, 2])
        self.check_pdf_norm(d, -1, 2)

    def test_derivatives(self):
        d = UniformDistribution()
        d.init_from_args([-1, 2])
        self.check_derivatives(d, [-0.5, 1.0, 1.5], outside=[-1.5, 2.5])
        self.check_limits(d, -1, 2)
