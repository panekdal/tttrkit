"""Whole-file steps of tttrkit.ptuio.workflow on synthetic event streams."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_frame_sync import LINES, PERIOD, PIXELS, make_stream

from tttrkit.ptuio import (
    DataQualityWarning,
    ScanConfig,
    TraceReconstructor,
    analyze_markers,
    bidirectional_profiles,
    estimate_bidirectional_shift,
    format_marker_analysis,
    reconstruct_image,
    reconstruct_trace,
    workflow,
)

SYNC_RATE = 40e6


class FakeReader:
    """Serves an event array as TTTRReader serves a file."""

    def __init__(self, events):
        self.events = events
        self.header = SimpleNamespace(sync_rate=SYNC_RATE, tcspc_resolution=5e-12)

    @property
    def n_records(self):
        return len(self.events)

    def iter_events(self, chunk_size=1_000_000):
        for i in range(0, len(self.events), chunk_size):
            yield self.events[i : i + chunk_size]


def config(**kw):
    return ScanConfig(**{"lines": LINES, "pixels": PIXELS, **kw})


# ----------------------------------------------------------------------
# reconstruct_image
# ----------------------------------------------------------------------

def test_reconstruct_image_reports_progress_and_line_duration_source():
    reader = FakeReader(make_stream(frames=3))
    calls = []
    ds = reconstruct_image(
        reader, config(frames=3), chunk_size=20,
        progress=lambda done, total: calls.append((done, total)),
    )
    done = [c[0] for c in calls]
    assert done == sorted(done) and done[-1] == reader.n_records
    assert {c[1] for c in calls} == {reader.n_records}
    assert ds.attrs["line_duration_source"] == "stop_markers"
    assert ds.attrs["line_duration"] == PERIOD * 8 // 10
    assert ds.attrs["sync_rate"] == SYNC_RATE


def test_reconstruct_image_stops_reading_after_the_configured_frames():
    reader = FakeReader(make_stream(frames=5))
    calls = []
    with pytest.warns(DataQualityWarning, match="continue after"):
        ds = reconstruct_image(
            reader, config(frames=1), chunk_size=10,
            progress=lambda done, total: calls.append(done),
        )
    assert calls[-1] < reader.n_records / 2
    assert ds.sizes["frame"] == 1
    assert int(ds["photon_count"].sum()) == LINES


def test_progress_can_cancel_reconstruct_image():
    def cancel(done, total):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        reconstruct_image(
            FakeReader(make_stream()), config(frames=3), chunk_size=10,
            progress=cancel,
        )


def test_finalize_prints_nothing(capsys):
    reconstruct_image(FakeReader(make_stream()), config(frames=3))
    assert capsys.readouterr().out == ""


# ----------------------------------------------------------------------
# reconstruct_trace
# ----------------------------------------------------------------------

def test_reconstruct_trace_stops_past_the_window():
    events = make_stream(frames=5)
    reader = FakeReader(events)
    kwargs = {"stop_nsync": 20 * PERIOD, "bin_width_nsync": PERIOD}
    calls = []
    ds = reconstruct_trace(
        reader, chunk_size=10, progress=lambda done, total: calls.append(done),
        **kwargs,
    )
    assert calls[-1] < len(events) / 2

    full = TraceReconstructor(**kwargs)
    full.update(events)
    expected = full.finalize()
    np.testing.assert_array_equal(ds["photon_count"], expected["photon_count"])
    np.testing.assert_array_equal(
        ds["line_start_marker_nsync"], expected["line_start_marker_nsync"]
    )


# ----------------------------------------------------------------------
# Bidirectional alignment
# ----------------------------------------------------------------------

def test_bidirectional_profiles():
    # Photons sit at 0.4 of the line period, i.e. half way through the
    # 0.8-period line: pixel 2 of 4 forward, mirrored to pixel 1 backward.
    ds = bidirectional_profiles(
        FakeReader(make_stream(frames=1)), config(bidirectional=True)
    )
    assert int(ds["line_duration"]) == PERIOD * 8 // 10
    pairs = LINES // 2 - 1  # the last line has no following start
    assert int(ds["line_pairs"]) == pairs
    np.testing.assert_array_equal(ds["forward"], [0, 0, pairs, 0])
    np.testing.assert_array_equal(ds["backward"], [0, pairs, 0, 0])
    np.testing.assert_allclose(ds["time_axis"], [100, 300, 500, 700])


def test_bidirectional_profiles_time_axis_follows_the_delays():
    ds = bidirectional_profiles(
        FakeReader(make_stream(frames=1)),
        config(bidirectional=True, line_start_marker_delay=-100, line_stop_marker_delay=100),
    )
    np.testing.assert_allclose(ds["time_axis"], [-100 + 125 + 250 * i for i in range(4)])


def test_bidirectional_profiles_needs_bidirectional_config():
    with pytest.raises(ValueError, match="bidirectional"):
        bidirectional_profiles(FakeReader(make_stream()), config())


def test_direction_profiles_with_backward_first_line():
    image = np.array([[1, 2, 3], [10, 20, 30], [4, 5, 6], [40, 50, 60], [7, 8, 9]])
    forward, backward = workflow._direction_profiles(image, 0)
    np.testing.assert_array_equal(forward, [5, 7, 9])
    np.testing.assert_array_equal(backward, [50, 70, 90])
    forward, backward = workflow._direction_profiles(image, 1)
    np.testing.assert_array_equal(forward, [90, 70, 50])
    np.testing.assert_array_equal(backward, [9, 7, 5])
    with pytest.raises(ValueError, match="line pairs"):
        workflow._direction_profiles(image[:1], 0)


@pytest.mark.parametrize("converges", [True, False])
def test_bidirectional_shift_is_an_integer_with_fit_flag(monkeypatch, converges):
    fit = (12.6, np.linspace(-100, 100, 7), np.zeros(7)) if converges else None
    monkeypatch.setattr(workflow, "_fit_gaussian_peak", lambda *a, **k: fit)
    ds = estimate_bidirectional_shift(
        FakeReader(make_stream(frames=1)), config(bidirectional=True),
        max_shift=100, steps=5, verbose=False,
    )
    assert bool(ds["fit_converged"]) is converges
    best = ds["best_shift"].item()
    assert isinstance(best, int)
    if converges:
        assert best == 13
    else:
        assert best == int(ds["test_shift"].values[np.argmax(ds["scores"].values)])
    assert ds["scores"].dtype == float


# ----------------------------------------------------------------------
# Marker analysis
# ----------------------------------------------------------------------

def test_format_marker_analysis():
    result = analyze_markers(FakeReader(make_stream(frames=3)), verbose=False)
    assert result["line_start_count"] == 3 * LINES
    text = format_marker_analysis(result)
    assert "POSSIBLE COMBINATIONS" in text
    line_starts = next(l for l in text.splitlines() if "Line starts:" in l)
    assert line_starts.split()[-1] == str(3 * LINES)
