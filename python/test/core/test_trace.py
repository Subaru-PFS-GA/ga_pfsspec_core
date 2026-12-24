import gc
import io
import os
import weakref
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from pfs.ga.pfsspec.core import Trace
from pfs.ga.pfsspec.core.plotting import DiagramPage

class TraceTest(TestCase):

    def setUp(self):
        tempdir = TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.figdir = os.path.join(tempdir.name, 'fig')

    def create_trace(self, figure_output, figure_formats=('.png',)):
        trace = Trace(id='obj', figdir=self.figdir)
        trace.init_from_args(None, None, dict(figure_output=figure_output))
        trace.figure_formats = figure_formats
        return trace

    def plot(self, trace, key, npages=1):
        page = trace.get_diagram_page(key, npages, 1, 1)
        for i in range(npages):
            page.add_axes((i, 0, 0)).plot([1, i + 2])
        return page

    def test_init_from_args(self):
        trace = Trace()
        trace.init_from_args(None, None, {})
        self.assertEqual(Trace.FIGURE_OUTPUT_FILES, trace.figure_output)

        with self.assertRaises(ValueError):
            trace.init_from_args(None, None, dict(figure_output='tar'))

    def test_zip_matches_files(self):
        for figure_output in ['files', 'zip']:
            trace = self.create_trace(figure_output, figure_formats=['.png', '.pdf'])
            self.plot(trace, 'one-{id}')
            self.plot(trace, 'multi-{id}', npages=2)
            trace.flush_figures()
            if figure_output == 'files':
                files = sorted(os.listdir(self.figdir))

        self.assertEqual(['multi-obj.pdf', 'multi-obj_00.png', 'multi-obj_01.png', 'one-obj.pdf', 'one-obj.png'], files)

        # Nothing is written until the archive is saved
        self.assertEqual(files, sorted(os.listdir(self.figdir)))

        path = trace.save_figure_archive('figures.zip')
        self.assertEqual(os.path.join(self.figdir, 'figures.zip'), path)
        self.assertEqual(0, len(trace.figure_buffer))
        self.assertEqual(sorted(files + ['figures.zip']), sorted(os.listdir(self.figdir)))

        with ZipFile(path) as zip:
            self.assertIsNone(zip.testzip())
            self.assertEqual(files, sorted(zip.namelist()))
            for fn in files:
                if fn.endswith('.png'):         # PDFs contain a timestamp
                    with open(os.path.join(self.figdir, fn), 'rb') as f:
                        self.assertEqual(f.read(), zip.read(fn))

    def test_memory(self):
        trace = self.create_trace('memory')
        self.plot(trace, 'one-{id}')
        trace.flush_figures()

        self.assertFalse(os.path.exists(self.figdir))
        self.assertTrue(trace.figure_buffer.files['one-obj.png'].startswith(b'\x89PNG'))

    def test_overwrite(self):
        # The same key is plotted twice, the last one is kept
        trace = self.create_trace('zip')
        self.plot(trace, 'one')
        trace.flush_figures()
        first = trace.figure_buffer.files['one.png']
        self.plot(trace, 'one').add_axes((0, 0, 0)).plot([5, 1])
        trace.flush_figures()

        with ZipFile(trace.save_figure_archive('figures.zip')) as zip:
            self.assertEqual(['one.png'], zip.namelist())
            self.assertNotEqual(first, zip.read('one.png'))

    def test_empty_archive(self):
        trace = self.create_trace('zip')
        self.assertIsNone(trace.save_figure_archive('figures.zip'))
        self.assertFalse(os.path.exists(self.figdir))

    def test_failed_write(self):
        trace = self.create_trace('zip')
        with self.assertRaises(RuntimeError):
            with trace.figure_buffer.open('bad.png') as f:
                f.write(b'partial')
                raise RuntimeError()
        self.assertEqual(0, len(trace.figure_buffer))

    def test_copy_figure_output(self):
        parent = self.create_trace('zip', figure_formats=['.svg'])
        child = Trace(id='child')
        child.copy_figure_output(parent)
        self.plot(child, 'one-{id}')
        child.flush_figures()
        self.assertEqual(['one-child.svg'], list(parent.figure_buffer.files))

    def test_flush_releases_figures(self):
        # Make sure it's not the automatic garbage collection that frees the figures
        gc.disable()
        self.addCleanup(gc.enable)

        for figure_output in ['files', 'zip']:
            trace = self.create_trace(figure_output)
            refs = [ weakref.ref(f) for f in self.plot(trace, 'multi', npages=2).pages ]
            trace.flush_figures()
            self.assertEqual([None, None], [ r() for r in refs ])

    def test_diagrampage_save_stream(self):
        f = io.BytesIO()
        DiagramPage(1, 1, 1).save(f)
        self.assertTrue(f.getvalue().startswith(b'\x89PNG'))
