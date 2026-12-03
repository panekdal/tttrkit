import os

import numpy as np

from .decoder import T3OverflowCorrector
from .file import Header


class TTTRReader:
    """Events of a .ptu file, read in chunks.

    Raises on opening a file whose records decode_t3 cannot read (see
    Header.check_t3).
    """

    def __init__(self, path):
        self.path = path
        self._header = Header(path)  # parse ONCE
        self._header.check_t3()
        self.offset = self._header.data_offset
        self.bits = self._header.bits_per_record
        self.dtype = np.uint32

    @property
    def header(self):
        return self._header

    @property
    def n_records(self) -> int:
        """Number of records in the file, from its size (the header's
        TTResult_NumberOfRecords can be missing or wrong when an acquisition
        was interrupted)."""
        record_bytes = np.dtype(self.dtype).itemsize
        return (os.path.getsize(self.path) - self.offset) // record_bytes

    def iter_events(self, chunk_size=1_000_000):
        """Yield decoded, overflow-corrected events (``event_dtype``) in
        chunks of up to ``chunk_size`` records.

        Every call reads from the start of the data, as the overflow
        correction needs all records before a chunk.
        """
        corrector = T3OverflowCorrector()
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            while len(records := np.fromfile(f, dtype=self.dtype, count=chunk_size)):
                yield corrector.correct(records)
