"""Acquisition values come from the file header, never from assumed defaults."""

import struct
from types import SimpleNamespace

import numpy as np
import pytest

from tttrkit.ptuio.decoder import DTIME_CHANNELS, T3_WRAPAROUND, TTTRType, event_dtype
from tttrkit.ptuio.file import Header, TagTypes
from tttrkit.ptuio.reader import TTTRReader
from tttrkit.ptuio.reconstructor import TraceReconstructor
from tttrkit.ptuio.diagnostics import photons_per_sync_period

T3_TAGS = {
    "TTResultFormat_TTTRRecType": (TagTypes.tyInt8, TTTRType.HydraHarp2T3),
    "TTResultFormat_BitsPerRecord": (TagTypes.tyInt8, 32),
    "TTResult_SyncRate": (TagTypes.tyInt8, 80_000_000),
    "MeasDesc_Resolution": (TagTypes.tyFloat8, 32e-12),
}


def write_ptu(path, tags):
    """A minimal .ptu file: the given tags (name: (type, value)), no records."""
    with open(path, "wb") as f:
        f.write(b"PQTTTR\0\0" + b"1.0\0\0\0\0\0")
        for name, (typecode, value) in tags.items():
            f.write(struct.pack("<32siI", name.encode(), -1, typecode))
            fmt = "d" if typecode == TagTypes.tyFloat8 else "q"
            f.write(struct.pack(fmt, value))
        f.write(struct.pack("<32siI", b"Header_End", -1, TagTypes.tyEmpty8))
        f.write(struct.pack("q", 0))
    return str(path)


def test_record_count_from_the_file_size(tmp_path):
    path = write_ptu(tmp_path / "records.ptu", T3_TAGS)
    assert TTTRReader(path).n_records == 0
    with open(path, "ab") as f:
        np.zeros(7, dtype=np.uint32).tofile(f)
    assert TTTRReader(path).n_records == 7


def test_acquisition_values_from_the_header(tmp_path):
    header = TTTRReader(write_ptu(tmp_path / "ok.ptu", T3_TAGS)).header
    assert header.sync_rate == 80e6
    assert header.tcspc_resolution == 32e-12


@pytest.mark.parametrize("tag", ["TTResult_SyncRate", "MeasDesc_Resolution"])
def test_missing_acquisition_tag_raises(tmp_path, tag):
    tags = {k: v for k, v in T3_TAGS.items() if k != tag}
    header = Header(write_ptu(tmp_path / "missing.ptu", tags))
    with pytest.raises(ValueError, match=tag):
        getattr(header, "sync_rate" if tag == "TTResult_SyncRate" else "tcspc_resolution")


@pytest.mark.parametrize(
    "tag, value, match",
    [
        ("TTResultFormat_TTTRRecType", 0x00010303, "unsupported record type"),  # PicoHarp T3
        ("TTResultFormat_TTTRRecType", 0x00010207, "unsupported record type"),  # Generic T2
        ("TTResultFormat_BitsPerRecord", 64, "bits per record"),
        ("TTResultFormat_WrapAround", 65536, "wrap every 1024"),
    ],
)
def test_reader_refuses_records_it_cannot_decode(tmp_path, tag, value, match):
    tags = {**T3_TAGS, tag: (TagTypes.tyInt8, value)}
    path = write_ptu(tmp_path / "bad.ptu", tags)
    Header(path)  # the header itself can still be read
    with pytest.raises(ValueError, match=match):
        TTTRReader(path)


def test_wraparound_tag_is_optional_and_checked(tmp_path):
    tags = {**T3_TAGS, "TTResultFormat_WrapAround": (TagTypes.tyInt8, T3_WRAPAROUND)}
    TTTRReader(write_ptu(tmp_path / "wrap.ptu", tags))


class _FakeReader:
    """header and iter_events of a TTTRReader, over the given chunks."""

    def __init__(self, chunks, sync_rate, tcspc_resolution):
        self.chunks = chunks
        self.header = SimpleNamespace(sync_rate=sync_rate, tcspc_resolution=tcspc_resolution)

    def iter_events(self, chunk_size):
        yield from self.chunks


def test_photons_per_sync_period():
    # 80 MHz at 32 ps: 390.625 channels per period, 84 periods up to 2**15
    events = np.zeros(6, dtype=event_dtype)
    events["dtime"] = [0, 390, 391, 1000, DTIME_CHANNELS - 1, 500]
    events["special"] = [0, 0, 0, 0, 0, 1]  # the last is a marker
    reader = _FakeReader([events, events], 80e6, 32e-12)
    counts = photons_per_sync_period(reader)
    assert len(counts) == 84
    assert counts[:3].tolist() == [4, 2, 2]
    assert counts[83] == 2 and counts.sum() == 10
    assert photons_per_sync_period(reader, max_chunks=1).sum() == 5


def test_trace_reconstructor_uses_the_given_marker_channels():
    events = np.zeros(3, dtype=event_dtype)
    events["nsync"] = [10, 20, 30]
    events["special"] = 1
    events["channel"] = [8, 2, 1]  # frame, line start, line stop (rewired)
    rec = TraceReconstructor(
        stop_nsync=100,
        bin_width_nsync=10,
        outputs=["markers"],
        frame_start_marker_channel=8,
        line_start_marker_channel=2,
        line_stop_marker_channel=1,
    )
    rec.update(events)
    ds = rec.finalize()
    assert ds["frame_start_marker_nsync"].values.tolist() == [10]
    assert ds["line_start_marker_nsync"].values.tolist() == [20]
    assert ds["line_stop_marker_nsync"].values.tolist() == [30]


def test_trace_reconstructor_requires_window_and_bin_width():
    with pytest.raises(TypeError):
        TraceReconstructor(stop_nsync=100)
    with pytest.raises(TypeError):
        TraceReconstructor(bin_width_nsync=10)


def test_trace_reconstructor_bins_in_nsync():
    events = np.zeros(4, dtype=event_dtype)
    events["nsync"] = [5, 14, 15, 34]  # 34: past the window
    rec = TraceReconstructor(
        start_nsync=5, stop_nsync=30, bin_width_nsync=10,
        outputs=["photon_count"],
    )
    rec.update(events)
    ds = rec.finalize()
    # [5, 15), [15, 25), [25, 35): the last bin reaches past the window
    assert ds["time"].values.tolist() == [10.0, 20.0, 30.0]
    assert ds["time"].attrs["units"] == "nsync"
    assert ds["photon_count"].values[:, 0].tolist() == [2, 1, 1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stop_nsync": 100, "bin_width_nsync": 2.5},
        {"stop_nsync": 100, "bin_width_nsync": 0},
        {"start_nsync": 100, "stop_nsync": 100, "bin_width_nsync": 1},
        {"start_nsync": -1, "stop_nsync": 100, "bin_width_nsync": 1},
    ],
)
def test_trace_reconstructor_rejects_bad_windows(kwargs):
    with pytest.raises(ValueError):
        TraceReconstructor(**kwargs)
