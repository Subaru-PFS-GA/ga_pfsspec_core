import numpy as np
import numpy.testing as npt
import numdifftools as nd

from ..test_base import TestBase

class DistributionTestBase(TestBase):
    def check_pdf_norm(self, d, min, max):
        """
        Check if the pdf integrates to one and the samples are between the limits.
        """

        x = np.linspace(min, max, 100001)
        x = 0.5 * (x[1:] + x[:-1])
        npt.assert_allclose(np.sum(d.pdf(x)) * (max - min) / x.size, 1.0, rtol=1e-3)

        s = d.sample(size=(1000,))
        self.assertTrue(np.all((min <= s) & (s <= max)))

    def check_derivatives(self, d, x, outside=None):
        """
        Compare the derivatives to numerical differentiation at `x`, which must not be
        close to the limits. The pdf is zero at `outside`.
        """

        x = np.array(x)
        for f, df, n in [
            (d.log_pdf, d.d_log_pdf, 1),
            (d.log_pdf, d.dd_log_pdf, 2),
            (d.pdf, d.d_pdf, 1),
            (d.pdf, d.dd_pdf, 2)
        ]:
            self.assertEqual(x.shape, df(x).shape)
            self.assertEqual((), np.shape(df(x[0])))
            npt.assert_allclose(df(x), nd.Derivative(f, n=n, step=1e-3)(x), rtol=1e-4, atol=1e-6)

        if outside is not None:
            outside = np.array(outside)
            npt.assert_array_equal(d.pdf(outside), 0.0)
            npt.assert_array_equal(d.d_log_pdf(outside), np.nan)
            npt.assert_array_equal(d.dd_log_pdf(outside), np.nan)
            npt.assert_array_equal(d.d_pdf(outside), 0.0)
            npt.assert_array_equal(d.dd_pdf(outside), 0.0)

    def check_limits(self, d, min, max):
        """
        Check that the pdf and the derivatives are defined exactly at both limits.
        """

        limits = np.array([min, max])
        inside = limits + np.array([1e-9, -1e-9]) * (max - min)
        self.assertTrue(np.all(np.isfinite(d.log_pdf(limits))))
        for f in [ d.pdf, d.log_pdf, d.d_log_pdf, d.dd_log_pdf ]:
            npt.assert_allclose(f(limits), f(inside), rtol=1e-6)
