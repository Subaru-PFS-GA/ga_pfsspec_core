import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker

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
        return f'{round(value, 3):g}'
    elif not np.isfinite(err) or err <= 0:
        return f'{value:0.2f} \\pm {err:0.2f}'
    else:
        digits = max(0, 1 - int(np.floor(np.log10(err))))
        return f'{value:0.{digits}f} \\pm {err:0.{digits}f}'

def create_text_box(lines, loc, position, transform, align='center', font_size=8):
    """
    Create a box with multiple lines of text, where parts of the lines can have different colors.

    Parameters
    ----------
    lines : list
        Each line is either a string or a list of (text, color) tuples.
    loc : str
        The corner or side of the box which is at `position`, such as 'upper center'.
    position : tuple
        Position of the box, in the coordinates of `transform`.
    align : str
        Alignment of the lines within the box, 'left', 'center' or 'right'.
    """

    rows = []
    for line in lines:
        if isinstance(line, str):
            line = [ (line, 'black') ]
        rows.append(HPacker(
            children=[ TextArea(text, textprops=dict(color=color, fontsize=font_size)) for text, color in line ],
            align='baseline', pad=0, sep=0))

    return AnchoredOffsetbox(
        loc,
        child=VPacker(children=rows, align=align, pad=0, sep=0.2 * font_size),
        bbox_to_anchor=position, bbox_transform=transform,
        frameon=False, pad=0, borderpad=0)
