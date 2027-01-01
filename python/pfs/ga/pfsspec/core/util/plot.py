import numpy as np

def find_plot_limits(data, vmin=None, vmax=None):
    mask = np.isfinite(data)
    if mask.sum() > 0:
        vmin = vmin if vmin is not None else np.min(data[mask])
        vmax = vmax if vmax is not None else np.max(data[mask])

    return vmin, vmax

def get_plot_normalized_color(cmap, data, vmin=None, vmax=None):
    if vmin is None or vmax is None:
        return cmap(data)
    else:
        return cmap((data - vmin) / (vmax - vmin))

def format_value_error(value, err=None):
    """
    Format a value and its error for printing on a plot, without the enclosing $ signs. The number
    of decimals is determined from the error, which is printed with two significant digits.

    Parameters
    ----------
    value : float
        Value to format
    err : float
        Error of the value. When None, only the value is printed.
    """

    if err is None:
        return f'{value:g}'
    elif not np.isfinite(err) or err <= 0:
        return f'{value:0.2f} \\pm {err:0.2f}'
    else:
        digits = max(0, 1 - int(np.floor(np.log10(err))))
        return f'{value:0.{digits}f} \\pm {err:0.{digits}f}'
