import os
import re
import certifi
import requests
from requests.utils import requote_uri
import subprocess

from pfs.ga.pfsspec.core.scripts import Plugin

class Downloader(Plugin):
    def __init__(self, orig=None):
        super().__init__(orig=orig)

        if not isinstance(orig, Downloader):
            self.outdir = None
        else:
            self.outdir = orig.outdir

    def add_subparsers(self, configurations, parser):
        return []

    def add_args(self, parser, config):
        super().add_args(parser, config)

    def init_from_args(self, script, config, args):
        super().init_from_args(script, config, args)

    def execute_notebooks(self, script):
        pass

    def wget_download(self, url, outfile, headers=None, resume=False, create_dir=True):
        # Download a file with wget

        outdir, _ = os.path.split(outfile)
        if create_dir and not os.path.isdir(outdir):
            os.makedirs(outdir, exist_ok=True)
        
        cmd = [ 'wget', url ]
        cmd.extend(['--tries=3', '--timeout=1', '--wait=1'])
        cmd.extend(['--no-verbose'])
        cmd.extend(['-O', outfile])
        
        if resume:
            cmd.append('--continue')

        if isinstance(headers, list):
            for h in headers:
                cmd.extend(['--header', h])
        elif isinstance(headers, dict):
            for k, v in headers.items():
                cmd.extend(['--header', f'{k}: {v}'])
        elif headers is not None:
            raise ValueError('Invalid headers type')

        subprocess.run(cmd, stdout=subprocess.DEVNULL)
        if os.path.getsize(outfile) == 0:
            os.remove(outfile)
            return False
        else:
            return True

    def wget_download_strict(self, url, outfile, create_dir=True, tries=20, timeout=60, max_wait=60):
        """
        Download a file with wget and raise an exception if it fails.

        Parameters
        ----------
        url : str
            URL of the file.
        outfile : str
            Output file name. The file is downloaded under a temporary name and renamed when
            it is complete.
        create_dir : bool
            Create the output directory if it doesn't exist.
        tries : int
            Number of tries when the server is busy or limits the number of requests.
        timeout : int
            Network timeout, in seconds.
        max_wait : int
            Maximum time to wait between two tries, in seconds. The time is increased by
            one second after each try.

        Returns
        -------
        bool
            True if the file is downloaded, False if it doesn't exist on the server.
        """

        outdir, _ = os.path.split(outfile)
        if create_dir and outdir != '':
            os.makedirs(outdir, exist_ok=True)

        tempfile = outfile + '.part'
        
        # Use the CA certificates of the python environment in addition to those of the system
        # because the latter can be outdated
        cmd = [ 'wget', url ]
        cmd.extend([f'--tries={tries}', f'--timeout={timeout}', f'--waitretry={max_wait}'])
        cmd.extend(['--retry-connrefused', '--retry-on-http-error=429,500,502,503,504'])
        cmd.extend([f'--ca-certificate={certifi.where()}'])
        cmd.extend(['--no-verbose'])
        cmd.extend(['-O', tempfile])

        # The error messages are parsed so they must not be translated
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                             env={ **os.environ, 'LC_ALL': 'C' })

        if res.returncode == 0:
            os.replace(tempfile, outfile)
            return True

        if os.path.isfile(tempfile):
            os.remove(tempfile)

        if re.search(r'ERROR 404|No such file|No such directory', res.stderr):
            return False
        else:
            raise Exception(f'Cannot download `{url}`, wget failed with exit code {res.returncode}:\n{res.stderr}')
        
    def http_get(self, url, headers=None):
        # Read a file from an URL using requests, pass in auth token
        return requests.get(requote_uri(url), headers=headers, verify=False)
    
    def parse_href(self, html):
        # Parse all URLs in href attributes from an HTML page
        return re.findall(r'href=[\'"]?([^\'" >]+)', html)
        