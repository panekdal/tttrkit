"""Data-quality accounting of ImageReconstructor: counts in Dataset.attrs,
DataQualityWarning only when losses are significant."""

import warnings

import numpy as np
import pytest

from tttrkit.ptuio.decoder import event_dtype
from tttrkit.ptuio.workflow import prescan_events
from tttrkit.ptuio.reconstructor import (
    DataQualityWarning,
    FrameSyncWarning,
    ImageReconstructor,
    ScanConfig,
)

from test_frame_sync import ACQUISITION, FRAMES, LINES, PERIOD, PIXELS, make_stream

IN_LINES = FRAMES * LINES  # one photon per line in make_stream


def _with(events, rows):
    extra = np.array(rows, dtype=event_dtype)
    out = np.concatenate([events, extra])
    return out[np.argsort(out["nsync"], kind="stable")]


def _photon_in_line(f, l, dtime=10, channel=0):
    """A photon in the middle of line l of frame f of make_stream()."""
    t = 5 * PERIOD + f * (LINES + 3) * PERIOD + l * PERIOD + PERIOD // 2
    return (t, dtime, channel, 0)


def run(events, chunk=None, sync_periods=1.05, **cfg):
    kw = dict(lines=LINES, pixels=PIXELS, frames=FRAMES, max_detector_channels=2)
    kw.update(cfg)
    config = ScanConfig(**kw)
    step = chunk or len(events)
    chunks = [events[a : a + step] for a in range(0, len(events), step)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prescan_events(chunks, config)
        rec = ImageReconstructor(
            config, outputs=["photon_count"], sync_periods=sync_periods,
            **ACQUISITION,
        )
        for c in chunks:
            rec.update(c)
        ds = rec.finalize()
    quality = [w for w in caught if issubclass(w.category, DataQualityWarning)]
    return ds, quality


def test_frame_sync_warning_is_a_data_quality_warning():
    assert issubclass(FrameSyncWarning, DataQualityWarning)


@pytest.mark.parametrize("chunk", [None, 1, 7])
def test_clean_stream_attrs(chunk):
    ds, quality = run(make_stream(), chunk=chunk)
    assert quality == []
    assert ds.attrs == {
        "line_duration": PERIOD * 8 // 10,  # the stop markers of make_stream
        "photons_in_lines": IN_LINES,
        "photons_discarded_tcspc": 0,
        "photons_discarded_detector": 0,
        "markers_total": FRAMES * (2 * LINES + 1),
        "markers_discarded": 0,
        "frame_markers_off_boundary": 0,
        "data_beyond_frames": 0,
    }


@pytest.mark.parametrize(
    "sync_periods, channels",
    [(1.05, 5250), (1, 5000), (0.03, 150), (2, 10000), (100, 2**15)],
)
def test_sync_periods_set_the_tcspc_channels(sync_periods, channels):
    # ACQUISITION: 40 MHz at 5 ps, 5000 channels per sync period
    config = ScanConfig(lines=LINES, pixels=PIXELS, frames=FRAMES, line_duration=10)
    rec = ImageReconstructor(config, sync_periods=sync_periods, **ACQUISITION)
    assert rec.tcspc_channels == channels


BIG = LINES * 200  # enough photons for one outlier to stay below 0.1 %


def test_single_tcspc_outlier_is_counted_not_warned():
    events = make_stream(lines=BIG)  # dtimes up to 100 * 2 + BIG - 1
    events = _with(events, [_photon_in_line(0, 3, dtime=6000)])  # past 1.05 periods
    ds, quality = run(events, lines=BIG)
    assert ds.attrs["photons_discarded_tcspc"] == 1
    assert quality == []


def test_too_few_sync_periods_is_warned():
    # make_stream dtimes are 100 * frame + line: frame 2 has 200..207;
    # 0.03 periods are 150 channels
    ds, quality = run(make_stream(), sync_periods=0.03)
    assert ds.attrs["photons_discarded_tcspc"] == LINES
    assert len(quality) == 1 and "sync_periods=0.03" in str(quality[0].message)


def test_stray_detector_channel_is_counted_not_warned():
    events = make_stream(lines=BIG)
    events = _with(events, [_photon_in_line(1, 5, channel=53)])
    ds, quality = run(events, lines=BIG)
    assert ds.attrs["photons_discarded_detector"] == 1
    assert quality == []


def test_real_detector_beyond_max_detector_is_warned():
    events = make_stream()
    events = _with(events, [_photon_in_line(f, l, channel=3) for f in range(FRAMES) for l in range(LINES)])
    ds, quality = run(events)
    assert ds.attrs["photons_discarded_detector"] == IN_LINES
    assert len(quality) == 1 and "{3: 24}" in str(quality[0].message)


def test_markers_with_unconfigured_inputs():
    # one glitch (frame + line start + input 8) among thousands of markers
    events = make_stream(lines=BIG)
    ds, quality = run(
        _with(events, [(5 * PERIOD + 10, 0, 13, 1)]), lines=BIG
    )
    assert ds.attrs["markers_discarded"] == 1
    assert quality == []

    # line stops wired to input 8 instead of 2: every stop is discarded
    events = make_stream()
    stops = (events["special"] == 1) & (events["channel"] == 2)
    events["channel"][stops] = 8
    ds, quality = run(events)
    assert ds.attrs["markers_discarded"] == FRAMES * LINES
    assert any("marker channels" in str(w.message) for w in quality)


def test_unestimated_line_duration_is_a_data_quality_warning():
    # a single line start marker: the pre-scan cannot estimate the line
    # duration and warns; the reconstructor refuses to run without it
    events = make_stream()
    line_markers = (events["special"] == 1) & np.isin(events["channel"], [1, 2])
    drop = np.flatnonzero(line_markers)[1:]
    config = ScanConfig(lines=LINES, pixels=PIXELS, frames=FRAMES)
    with pytest.warns(DataQualityWarning, match="could not be estimated"):
        prescan_events([np.delete(events, drop)], config)
    assert config.line_duration is None
    with pytest.raises(ValueError, match="line_duration is not set"):
        ImageReconstructor(config, **ACQUISITION)


def test_data_beyond_configured_frames_is_warned():
    ds, quality = run(make_stream(frames=5))
    assert ds.attrs["data_beyond_frames"] == 1
    assert len(quality) == 1
    assert "continue after the 3 configured frame(s)" in str(quality[0].message)


def test_photons_after_the_last_line_are_no_data_beyond_frames():
    # make_stream ends with a photon after the last line
    ds, quality = run(make_stream())
    assert ds.attrs["data_beyond_frames"] == 0
    assert quality == []
