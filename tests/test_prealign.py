"""estimate_bidirectional_prealign on synthetic probe chunks."""

from types import SimpleNamespace

import numpy as np
import pytest

from tttrkit.ptuio import workflow
from tttrkit.ptuio.config import ScanConfig

from test_frame_sync import PERIOD, make_stream


def prealign(events, monkeypatch):
    # The probe chunk comes from the reader; hand over the events instead.
    # line_duration is set, so no pre-scan reads the reader, which only
    # supplies the sync rate.
    monkeypatch.setattr(
        workflow, "_read_probe_chunk", lambda *args, **kwargs: (events, 0)
    )
    config = ScanConfig(
        lines=40, pixels=4, bidirectional=True, line_duration=PERIOD * 8 // 10
    )
    reader = SimpleNamespace(header=SimpleNamespace(sync_rate=40e6))
    return workflow.estimate_bidirectional_prealign(
        reader, config, verbose=False
    )


def test_line_without_stop_marker(monkeypatch):
    events = make_stream(frames=1, lines=40)
    stops = np.flatnonzero((events["special"] == 1) & (events["channel"] == 2))
    events = np.delete(events, stops[5])
    ds = prealign(events, monkeypatch)
    # 39 lines with a stop: each paired with its own interval
    assert ds.sizes["paired_interval"] == 39 - 1  # the last line has no next start
    np.testing.assert_array_equal(ds["periods"], PERIOD)
    np.testing.assert_array_equal(ds["durations"], PERIOD * 8 // 10)


def test_results_are_in_nsync_units(monkeypatch):
    ds = prealign(make_stream(frames=1, lines=40), monkeypatch)
    assert not any(name.endswith("_s") for name in ds.variables)
    # The probe window opens half the pause (PERIOD - duration) before the
    # start marker; probe pixels are whole nsync counts wide
    pause = PERIOD - PERIOD * 8 // 10
    time_axis = ds["time_axis"].values
    assert time_axis[0] == -pause / 2
    step = np.diff(time_axis)
    np.testing.assert_array_equal(step, step[0])
    assert ds["time_shift"].item() == ds["pixel_shift"].item() * step[0]


def test_no_stop_markers(monkeypatch):
    events = make_stream(frames=1, lines=40)
    events = events[~((events["special"] == 1) & (events["channel"] == 2))]
    with pytest.raises(ValueError, match="needs line stop markers"):
        prealign(events, monkeypatch)
