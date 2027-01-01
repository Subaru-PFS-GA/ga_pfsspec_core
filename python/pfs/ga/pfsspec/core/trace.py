import os
import gc
import numpy as np

from pfs.ga.pfsspec.core.util.args import *
from pfs.ga.pfsspec.core.plotting import DiagramPage

from .figurebuffer import FigureBuffer

class Trace():
    PLOT_LEVEL_NONE = 0
    PLOT_LEVEL_INFO = 1
    PLOT_LEVEL_DEBUG = 2
    PLOT_LEVEL_TRACE = 3

    LOG_LEVEL_NONE = 0
    LOG_LEVEL_INFO = 1
    LOG_LEVEL_DEBUG = 2

    FIGURE_OUTPUT_FILES = 'files'       # Save each figure into a separate file in figdir
    FIGURE_OUTPUT_MEMORY = 'memory'     # Keep the rendered figure files in figure_buffer
    FIGURE_OUTPUT_ZIP = 'zip'           # Same as memory, but written to a zip file at the end

    def __init__(self, id=None,
                 figdir='.', logdir='.',
                 plot_inline=False,
                 plot_level=PLOT_LEVEL_NONE,
                 log_level=LOG_LEVEL_NONE):
        
        # TODO: add inline (notebook) and file option

        self.figdir = figdir                    # Directory where figures are saved
        self.logdir = logdir                    # Directory where logs are saved
        self.create_outdir = True               # Create output directories if they do not exist
        self.plot_inline = plot_inline          # Show plots inline in the notebook
        self.plot_level = plot_level            # Level of plot output
        self.log_level = log_level              # Level of log output

        self.diagram_pages = {}                 
        self.figure_formats = [ '.png' ]
        self.figure_output = Trace.FIGURE_OUTPUT_FILES      # Where to save the figures
        self.figure_buffer = FigureBuffer()                 # Rendered figures, unless saved to files

        self.id = id if id is not None else ''  # Unique identifier of the object being processed

        self.reset()

    def reset(self):
        self.counters = {}

    def update(self, figdir=None, logdir=None):
        self.figdir = figdir if figdir is not None else self.figdir
        self.logdir = logdir if logdir is not None else self.logdir

    def add_args(self, config, parser):
        pass

    def init_from_args(self, script, config, args):
        # TODO: handle more arguments here if necessary
        self.plot_level = get_arg('plot_level', self.plot_level, args)
        self.figure_output = get_arg('figure_output', self.figure_output, args)

        if self.figure_output not in (Trace.FIGURE_OUTPUT_FILES, Trace.FIGURE_OUTPUT_MEMORY, Trace.FIGURE_OUTPUT_ZIP):
            raise ValueError(f'Invalid value for figure_output: `{self.figure_output}`.')

    def copy_figure_output(self, other):
        """
        Save figures the same way as another trace does, into the same (shared) buffer.
        """

        self.figure_formats = other.figure_formats
        self.figure_output = other.figure_output
        self.figure_buffer = other.figure_buffer

    def inc_counter(self, key):
        if key not in self.counters:
            self.counters[key] = 0
        self.counters[key] += 1

    def get_counter(self, key):
        if key not in self.counters:
            return None
        else:
            return self.counters[key]

    def make_outdir(self, fn):
        dir = os.path.dirname(fn)
        if self.create_outdir and not os.path.isdir(dir):
            os.makedirs(dir, exist_ok=True)

    def get_diagram_page(self, key, npages=1, nrows=1, ncols=1, 
                         title=None, subtitle=None,
                         page_options=None):
        
        # Normalize page options
        if page_options is None:
            page_options = {}
            
        page_options['page_size'] = page_options.get('page_size', (6.6, 4.0))
        page_options['diagram_size'] = page_options.get('diagram_size', (5.0, 3.0))
        # Leave space for the axis labels on the left and the mask flags on the right
        page_options['margins'] = page_options.get('margins', (0.7, 0.9, 0.5, 0.5))
        page_options['gutters'] = page_options.get('gutters', (0.25, 0.25))

        # Substitute tokens
        key = key.format(id=self.id)
        title = title.format(id=self.id) if title is not None else None
        
        if key is not None and key in self.diagram_pages:
            return self.diagram_pages[key]
        else:
            f = DiagramPage(npages, nrows, ncols,
                            title=title, subtitle=subtitle,
                            **page_options)
            self.diagram_pages[key] = f
            return f
        
    def format_figures(self):
        for k, fig in self.diagram_pages.items():
            fig.format()

    def show_figures(self):
        for k, fig in self.diagram_pages.items():
            fig.show()

    def save_figures(self):
        for k, fig in self.diagram_pages.items():
            for format in self.figure_formats:
                if self.figure_output == Trace.FIGURE_OUTPUT_FILES:
                    fn = os.path.join(self.figdir, k + format)
                    self.make_outdir(fn)
                    fig.save(fn)
                else:
                    fig.save(k + format, opener=self.figure_buffer.open)

    def save_figure_archive(self, filename):
        """
        Write the buffered figures into a zip file in the figure directory and empty the
        buffer. Returns the path to the file or None if there were no figures to save.
        """

        if len(self.figure_buffer) == 0:
            return None

        fn = os.path.join(self.figdir, filename)
        self.make_outdir(fn)
        self.figure_buffer.save_zip(fn)
        self.figure_buffer.clear()

        return fn

    def close_figures(self):
        if len(self.diagram_pages) > 0:
            self.diagram_pages = {}

            # Matplotlib figures contain circular references so dropping them is not
            # enough to release the memory, it requires running the garbage collector.
            gc.collect()

    def flush_figures(self):
        self.format_figures()
        if self.plot_inline:
            self.show_figures()
        else:
            self.save_figures()
        self.close_figures()