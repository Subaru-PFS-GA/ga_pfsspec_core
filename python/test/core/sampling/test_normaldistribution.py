import numpy as np

from pfs.ga.pfsspec.core.sampling import NormalDistribution

from .distributiontestbase import DistributionTestBase

class NormalDistributionTest(DistributionTestBase):

    def test_init_from_args(self):
        d = NormalDistribution()
        d.init_from_args([0, 1])

        d = NormalDistribution()
        d.init_from_args([0, 1, -1, 1])

    def test_sample(self):
        d = NormalDistribution()
        d.init_from_args([0, 1])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

        d = NormalDistribution()
        d.init_from_args([0, 1, -1, 1])
        s = d.sample(size=(10,))
        self.assertEqual((10,), s.shape)

    def test_pdf(self):
        d = NormalDistribution()
        d.init_from_args([0, 1])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

        d = NormalDistribution()
        d.init_from_args([0, 1, -1, 1])
        s = d.sample(size=(10,))
        p = d.pdf(s)
        self.assertEqual((10,), p.shape)

    def test_pdf_norm(self):
        d = NormalDistribution()
        d.init_from_args([1, 2])
        self.check_pdf_norm(d, -19, 21)

        d = NormalDistribution()
        d.init_from_args([1, 2, -1, 2])
        self.check_pdf_norm(d, -1, 2)

    def test_derivatives(self):
        d = NormalDistribution()
        d.init_from_args([1, 2])
        self.check_derivatives(d, [-2.0, 1.0, 4.0])

        d = NormalDistribution()
        d.init_from_args([1, 2, -1, 2])
        self.check_derivatives(d, [-0.5, 1.0, 1.5], outside=[-1.5, 2.5])
        self.check_limits(d, -1, 2)

        # No underflow far from the center, only a single limit
        d = NormalDistribution(loc=0, scale=1, min=-100)
        self.assertEqual(-50.0, d.d_log_pdf(50.0))
        self.assertEqual(-1.0, d.dd_log_pdf(50.0))
        self.assertTrue(np.isnan(d.d_log_pdf(-101.0)))
