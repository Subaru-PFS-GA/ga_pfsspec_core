import io
import os
import time
from contextlib import contextmanager
from zipfile import ZipFile, ZipInfo

class FigureBuffer():
    """
    Collects rendered figure files in memory. Only the encoded files (e.g. PNG) are
    kept, by filename, and not the matplotlib figures. Writing a file again replaces
    the previous version, just like on the disk.
    """

    def __init__(self):
        self.__files = {}

    def __len__(self):
        return len(self.__files)

    def __get_files(self):
        return self.__files

    files = property(__get_files)

    @contextmanager
    def open(self, filename):
        """
        Open a stream to write a file into the buffer. The file is only stored
        when writing it finishes without an error.
        """

        with io.BytesIO() as f:
            yield f
            self.__files[filename] = f.getvalue()

    def clear(self):
        self.__files.clear()

    def save_zip(self, path):
        """
        Write all files into a zip archive, replacing any existing one.
        """

        # Write to a temporary file first so that an interrupted write never leaves
        # a truncated archive behind.
        temp_path = path + '.tmp'
        try:
            # Figures are already compressed so just store them, which is the default
            with ZipFile(temp_path, 'w') as zip:
                for filename, data in self.__files.items():
                    info = ZipInfo(filename, date_time=time.localtime()[:6])
                    info.external_attr = 0o644 << 16        # Default would be 0600 when extracted
                    zip.writestr(info, data)
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
