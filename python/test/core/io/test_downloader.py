import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from tempfile import TemporaryDirectory
from threading import Thread

from pfs.ga.pfsspec.core.io import Downloader

from ..test_base import TestBase

class DummyHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        # The first element of the path is the list of the status codes to be returned one after the other
        self.server.count += 1
        codes = self.path.strip('/').split(',')
        code = int(codes[min(self.server.count, len(codes)) - 1])

        self.send_response(code)
        self.end_headers()
        self.wfile.write(b'content')

    def log_message(self, *args):
        pass

class TestDownloader(TestBase):
    def setUp(self):
        super().setUp()

        self.server = HTTPServer(('127.0.0.1', 0), DummyHandler)
        self.server.count = 0
        self.thread = Thread(target=self.server.serve_forever)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

        super().tearDown()

    def download(self, codes, outfile, **kwargs):
        self.server.count = 0
        return Downloader().wget_download_strict(f'http://127.0.0.1:{self.server.server_port}/{codes}', outfile, **kwargs)

    def test_wget_download_strict(self):
        with TemporaryDirectory() as outdir:
            outfile = os.path.join(outdir, 'test', 'file.txt')

            # Missing file
            self.assertFalse(self.download('404', outfile))
            self.assertEqual([], os.listdir(os.path.dirname(outfile)))

            # Too many requests, try again
            self.assertTrue(self.download('429,429,200', outfile, max_wait=1))
            self.assertEqual(3, self.server.count)
            self.assertEqual(['file.txt'], os.listdir(os.path.dirname(outfile)))
            with open(outfile) as f:
                self.assertEqual('content', f.read())

    def test_wget_download_strict_errors(self):
        with TemporaryDirectory() as outdir:
            outfile = os.path.join(outdir, 'file.txt')

            # Too many tries, no access
            for codes in [ '429', '403' ]:
                with self.assertRaisesRegex(Exception, codes):
                    self.download(codes, outfile, tries=2, max_wait=1)
                self.assertEqual([], os.listdir(outdir))
