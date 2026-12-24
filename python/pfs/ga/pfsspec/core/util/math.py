import numpy as np

SQRT2PI = np.sqrt(2 * np.pi)

def gauss(x, m=0, s=1, A=1):
    return A / s / SQRT2PI * np.exp(-0.5 * ((x - m) / s)**2)

def round_mantissa(x, bits):
    """
    Round floating point numbers to a given number of mantissa bits. The type of the
    array doesn't change but the trailing bits become zero, hence it compresses better.

    The relative error is at most 2**-(bits + 1). Zeros, NaNs and infs are preserved.

    Parameters
    ----------
    x : np.ndarray
        Floating point array.
    bits : int
        Number of mantissa bits to keep, not counting the implicit leading bit. The
        mantissa is 23 bits long for float32 and 52 bits long for float64.
    """

    # The implicit leading bit is an additional significant bit
    m, e = np.frexp(x)
    return np.ldexp(np.round(m * 2.0**(bits + 1)), e - (bits + 1))
