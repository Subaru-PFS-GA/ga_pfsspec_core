import numpy as np

from pfs.ga.pfsspec.core.util.math import round_mantissa

from ..test_base import TestBase

class TestMath(TestBase):
    def test_round_mantissa(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, size=1000) * 10.0**rng.uniform(-3, 7, size=1000)

        for dtype in [np.float32, np.float64]:
            y = x.astype(dtype)
            r = round_mantissa(y, 16)

            self.assertEqual(dtype, r.dtype)
            self.assertTrue(np.all(np.abs(r / y - 1) <= 2.0**-17 * 1.01))

        # The last 23 - 16 bits of the float32 mantissa must be zero
        r = round_mantissa(x.astype(np.float32), 16)
        self.assertTrue(np.all(r.view(np.uint32) & 0x7F == 0))

        # Rounding in float64 first gives numbers that can be represented in float32
        r = round_mantissa(x, 16)
        np.testing.assert_array_equal(r, r.astype(np.float32))

    def test_round_mantissa_special(self):
        x = np.array([0.0, 1.0, np.nan, np.inf, -np.inf])
        np.testing.assert_array_equal(x, round_mantissa(x, 16))
