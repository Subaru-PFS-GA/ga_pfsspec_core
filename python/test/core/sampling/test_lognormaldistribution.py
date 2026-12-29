import numpy as np

from pfs.ga.pfsspec.core.sampling import LogNormalDistribution

from .distributiontestbase import DistributionTestBase

class LogNormalDistributionTest(DistributionTestBase):

    def test_init_from_args(self):
        d = LogNormalDistribution()
        d.init_from_args([1])

        d = LogNormalDistribution()
        d.init_from_args([1, -1, 1])

        d = LogNormalDistribution()
        d.init_from_args([1, 1, 2, -1, 1])

    def test_sample(self):
        d = LogNormalDistribution()
        d.init_from_args([0.9])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

        d = LogNormalDistribution()
        d.init_from_args([0.9, -1, 2, 1.2, 1.5])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

    def test_pdf(self):
        d = LogNormalDistribution()
        d.init_from_args([0.9])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

        d = LogNormalDistribution()
        d.init_from_args([0.9, -1, 2, 1.2, 1.5])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

    def test_pdf_norm(self):
        d = LogNormalDistribution()
        d.init_from_args([0.5])
        self.check_pdf_norm(d, 0, 50)

        d = LogNormalDistribution()
        d.init_from_args([0.9, -1, 2, 1.2, 1.5])
        self.check_pdf_norm(d, 1.2, 1.5)

    def test_derivatives(self):
        d = LogNormalDistribution()
        d.init_from_args([0.5])
        self.check_derivatives(d, [0.5, 1.0, 3.0], outside=[-0.5])

        d = LogNormalDistribution()
        d.init_from_args([0.9, -1, 2, 1.2, 1.5])
        self.check_derivatives(d, [1.25, 1.35, 1.45], outside=[-2.0, 1.0, 1.6])
