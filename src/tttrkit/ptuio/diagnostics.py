"""Checks of the data: frame and line timing from marker arrays (nsync
units), the check of a ScanConfig against the first frame, and whole-file
checks for data that does not reconstruct as expected
(:func:`analyze_markers`, :func:`photons_per_sync_period`).

The first-frame check (:func:`scan_first_frame`) runs before
reconstruction, which processes one chunk at a time and needs the line
duration from the start. It reads the data once more, keeping only the
markers, so its memory use does not depend on the photon count. It stops
shortly after the first frame, or after the first frames holding at least
PRESCAN_MIN_LINES lines when frames are small.

The same pass checks the frame geometry: with frame markers, a marker must
sit at every multiple of lines_per_frame (= lines x sum(line_accumulations))
line starts, whether the hardware marks the frame start or its end.
Problems are reported, not diagnosed.

Its file-level entry point, which reads the file and warns, is
:func:`tttrkit.ptuio.workflow.prescan_first_frame`.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .config import (
    DEFAULT_FRAME_START_MARKER_CHANNEL,
    DEFAULT_LINE_START_MARKER_CHANNEL,
    DEFAULT_LINE_STOP_MARKER_CHANNEL,
    ScanConfig,
)
from .decoder import DTIME_CHANNELS, marker_events, resolve_markers
from .reader import TTTRReader

# Without line stop markers the line duration is guessed as this fraction of
# the line period (the remainder being the flyback). A guess, so it is
# reported with a ScanConfigWarning.
GUESSED_LINE_PHASE = 0.80

# Small frames: the line duration is estimated from the first frames that
# hold at least this many lines, so that it rests on enough lines.
PRESCAN_MIN_LINES = 128


def count_marker_values(events: np.ndarray) -> dict[int, int]:
    """{marker value: count} of the marker events."""
    markers = marker_events(events)["channel"]
    unique, counts = np.unique(markers, return_counts=True)
    return dict(zip(unique.tolist(), counts.tolist()))


def frame_boundary_mismatch(lines_before: int, lines_per_frame: int):
    """(frame, mismatch) of a frame marker preceded by ``lines_before`` lines.

    ``frame`` is the nearest frame boundary and ``mismatch`` the number of
    lines the marker is off it (0 for a marker on a boundary). Shared by the
    frame sync of ImageReconstructor and the first-frame pre-scan.
    """
    frame = int(np.floor(lines_before / lines_per_frame + 0.5))
    return frame, lines_before - frame * lines_per_frame


@dataclass(frozen=True)
class StopMarkerTiming:
    """Start-to-stop timing of the lines that have a stop marker.

    ``durations`` (start to stop) and ``paired_intervals`` (start to next
    start) are per paired line; ``phases`` is their ratio.
    """

    pair_count: int
    phases: NDArray[np.float64]
    durations: NDArray[np.int64]
    paired_intervals: NDArray[np.int64]
    median_phase: float | None
    median_duration: float | None


def _as_nsyncs(name: str, markers: NDArray[np.uint64]) -> NDArray[np.int64]:
    nsyncs = np.asarray(markers)
    if nsyncs.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if not np.issubdtype(nsyncs.dtype, np.integer):
        raise TypeError(f"{name} must contain integer nsync values")

    nsyncs = nsyncs.astype(np.int64, copy=False)
    if np.any(nsyncs[1:] < nsyncs[:-1]):
        raise ValueError(f"{name} must be sorted in ascending nsync order")
    return nsyncs


def analyze_stop_marker_timing(
    frame_nsyncs: NDArray[np.uint64],
    start_nsyncs: NDArray[np.uint64],
    stop_nsyncs: NDArray[np.uint64],
) -> StopMarkerTiming:
    """Analyze line timing within the first complete frame when available.

    With two or more frame markers, only markers in ``[frame[0], frame[1])``
    are used. With one frame marker, only markers at or after that marker are
    used. With no frame markers, all supplied line markers are used.
    """
    frame = _as_nsyncs("frame_nsyncs", frame_nsyncs)
    starts = _as_nsyncs("start_nsyncs", start_nsyncs)
    stops = _as_nsyncs("stop_nsyncs", stop_nsyncs)

    if len(frame):
        starts = starts[starts >= frame[0]]
        stops = stops[stops >= frame[0]]
    if len(frame) >= 2:
        starts = starts[starts < frame[1]]
        stops = stops[stops < frame[1]]

    intervals = np.diff(starts)
    # Each line can use only a stop after its start and at or before its next
    # start. A stop at the next start ends this line (no flyback gap); a stop
    # at its own start ends the previous line.
    stop_indices = np.searchsorted(stops, starts[:-1], side="right")
    paired = stop_indices < len(stops)
    paired[paired] &= stops[stop_indices[paired]] <= starts[1:][paired]

    durations = stops[stop_indices[paired]] - starts[:-1][paired]
    paired_intervals = intervals[paired]
    valid = (
        (durations > 0)
        & (paired_intervals > 0)
        & (durations <= paired_intervals)
    )
    durations = durations[valid]
    paired_intervals = paired_intervals[valid]
    phases = durations / paired_intervals

    return StopMarkerTiming(
        pair_count=len(durations),
        phases=phases,
        durations=durations,
        paired_intervals=paired_intervals,
        median_phase=float(np.median(phases)) if len(phases) else None,
        median_duration=float(np.median(durations)) if len(durations) else None,
    )


@dataclass(frozen=True)
class LineDurationEstimate:
    """Line duration estimated from line markers (all values in nsync units).

    ``source`` is "stop_markers" (median start-to-stop time), "line_period"
    (GUESSED_LINE_PHASE times the median line period, without stop markers)
    or None when nothing could be estimated. ``median_period`` is the median
    start-to-start interval of lines followed by a line of the same frame,
    None if there is none.
    """

    duration: int | None
    source: str | None
    median_period: float | None


def within_frame_intervals(
    start_nsyncs: NDArray[np.uint64],
    frame_nsyncs: NDArray[np.uint64],
    lines_per_frame: int | None = None,
    first_line: int = 0,
) -> NDArray[np.int64]:
    """Start-to-start intervals of lines followed by a line of the same frame.

    The interval from start i to start i + 1 is dropped when a frame marker
    lies in (start i, start i + 1] (a marker coinciding with a line start
    precedes that line, as in ImageReconstructor), or, with
    ``lines_per_frame``, when line ``first_line + i + 1`` starts a frame by
    line count. Dropped intervals hold the flyback and any pause between
    frames, e.g. of a time-lapse, which are not line periods.
    """
    starts = _as_nsyncs("start_nsyncs", start_nsyncs)
    frames = _as_nsyncs("frame_nsyncs", frame_nsyncs)
    intervals = np.diff(starts)
    keep = np.ones(len(intervals), dtype=bool)
    lines_before = np.searchsorted(starts, frames, side="left")
    lines_before = lines_before[
        (lines_before >= 1) & (lines_before <= len(intervals))
    ]
    keep[lines_before - 1] = False
    if lines_per_frame:
        next_line = first_line + np.arange(1, len(starts), dtype=np.int64)
        keep &= next_line % lines_per_frame != 0
    return intervals[keep]


def estimate_line_duration(
    frame_nsyncs: NDArray[np.uint64],
    start_nsyncs: NDArray[np.uint64],
    stop_nsyncs: NDArray[np.uint64],
    *,
    lines_per_frame: int | None = None,
    first_line: int = 0,
) -> LineDurationEstimate:
    """Estimate the line duration from all lines of the given markers.

    With line stop markers, the median start-to-stop time; a pause between
    frames does not affect it. Without, a guess: GUESSED_LINE_PHASE times
    the median line period, from within-frame intervals only (see
    :func:`within_frame_intervals`).
    """
    periods = within_frame_intervals(
        start_nsyncs, frame_nsyncs, lines_per_frame, first_line
    )
    median_period = float(np.median(periods)) if len(periods) else None
    timing = analyze_stop_marker_timing(
        np.empty(0, dtype=np.int64), start_nsyncs, stop_nsyncs
    )
    if timing.pair_count:
        return LineDurationEstimate(
            int(timing.median_duration), "stop_markers", median_period
        )
    if median_period is not None:
        return LineDurationEstimate(
            int(median_period * GUESSED_LINE_PHASE), "line_period", median_period
        )
    return LineDurationEstimate(None, None, None)


def guessed_line_duration_issue(estimate: LineDurationEstimate) -> str | None:
    """A message if the line duration of ``estimate`` is a guess from the
    line period (no line stop markers); None otherwise."""
    if estimate.source != "line_period":
        return None
    return (
        f"No line stop markers: line_duration guessed as "
        f"{GUESSED_LINE_PHASE:.0%} of the line period, {estimate.duration} "
        f"of {estimate.median_period:.0f} (nsync units). Set "
        f"ScanConfig.line_duration if the scanner's value is known."
    )


def coincident_stop_issue(
    start_nsyncs: NDArray[np.uint64], stop_nsyncs: NDArray[np.uint64]
) -> str | None:
    """A message if line stop markers coincide with line starts (same sync
    period); None otherwise. Each such stop ends the previous line."""
    stops = np.asarray(stop_nsyncs)
    n = int(np.count_nonzero(np.isin(stops, start_nsyncs)))
    if n == 0:
        return None
    message = (
        f"{n} of {len(stops)} line stop markers coincide with a line start "
        f"(same sync period); each is taken as the stop of the previous line."
    )
    return message


def line_duration_issue(
    line_duration: int, median_period: float | None
) -> str | None:
    """A message if ``line_duration`` exceeds the median line period, so that
    consecutive line windows overlap; None otherwise."""
    if median_period is None or line_duration <= median_period:
        return None
    return (
        f"line_duration={line_duration} exceeds the line period "
        f"{median_period:.0f} (median start-to-start interval within a "
        f"frame, nsync units); consecutive line windows overlap."
    )


# ----------------------------------------------------------------------
# First-frame check
# ----------------------------------------------------------------------

@dataclass
class FirstFrameScan:
    """Result of :func:`scan_first_frame` (and
    :func:`tttrkit.ptuio.workflow.prescan_first_frame`).

    line_duration_source:
        "config" (given, checked against the line period), "stop_markers"
        or "line_period" (estimated), None if it could not be estimated.
    measured_lines_per_frame:
        Most common spacing of the frame markers, in line starts; None
        without two frame markers to measure (or with frame_sync="count").
    issues:
        One message per problem found, empty if the data agrees with the
        config; each was also issued as a ScanConfigWarning unless
        warn=False. A line duration guessed from the line period (no line
        stop markers) is one, as are line stop markers coinciding with line
        starts. Without frame markers the frames are not checked.
    """

    line_duration: int | None = None  # nsync units
    line_duration_source: str | None = None
    median_line_period: float | None = None  # within-frame lines, nsync units
    measured_lines_per_frame: int | None = None
    issues: list[str] = field(default_factory=list)


def scan_first_frame(
    chunks: Iterable[np.ndarray], config: ScanConfig
) -> FirstFrameScan:
    """Check ``config`` against the first frame of overflow-corrected event
    chunks (``event_dtype``) starting at the start of the data; they are
    consumed only as far as needed.

    Fills ``config.line_duration`` with the estimate if it is None (and an
    estimate could be made); otherwise checks it against the line period.
    Issues no warnings: see :func:`tttrkit.ptuio.workflow.prescan_first_frame`.
    """
    lpf = config.lines_per_frame
    # Lines for the line duration: whole frames, at least PRESCAN_MIN_LINES
    estimate_lines = lpf * max(1, -(-PRESCAN_MIN_LINES // lpf))
    # Read on a little, to find a frame marker that comes a few lines late
    needed = estimate_lines + config.frame_sync_tolerance_lines + 1

    frames, starts, stops = [], [], []
    n_starts = 0
    for events in chunks:
        f, s, p = resolve_markers(
            events,
            config.frame_start_marker_channel,
            config.line_start_marker_channel,
            config.line_stop_marker_channel,
        )
        frames.append(f["nsync"])
        starts.append(s["nsync"])
        stops.append(p["nsync"])
        n_starts += len(s)
        if n_starts >= needed:
            break

    def joined(arrays):
        if not arrays:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(arrays).astype(np.int64)

    starts = joined(starts)[:needed]
    frames = joined(frames) if config.frame_sync != "count" else joined([])
    stops = joined(stops)
    end_of_data = len(starts) < needed
    if not end_of_data:
        # Markers after the last line start read cannot be placed yet
        frames = frames[frames <= starts[-1]]

    scan = FirstFrameScan()
    frame_lines = np.searchsorted(starts, frames, side="left")
    _check_frames(scan, config, frame_lines, len(starts), end_of_data)
    _line_duration(scan, config, frames, starts, stops, estimate_lines)
    return scan


def _check_frames(scan, config, frame_lines, n, end_of_data):
    """Compare the frame markers (line starts preceding each) with
    lines_per_frame."""
    lpf = config.lines_per_frame
    tolerance = config.frame_sync_tolerance_lines
    geometry = (
        f"lines_per_frame = lines x sum(line_accumulations) = "
        f"{config.lines} x {config.total_accumulations} = {lpf}"
    )
    positions = np.unique(frame_lines)
    # Line 0 starts frame 0, as in the frame sync. Spacings within the
    # tolerance (a glitch next to a marker) are no frame lengths.
    spacings = np.diff(np.union1d(0, positions))
    lengths = spacings[spacings > tolerance]
    if len(lengths):
        values, counts = np.unique(lengths, return_counts=True)
        scan.measured_lines_per_frame = int(values[np.argmax(counts)])

    if end_of_data and n < lpf:
        scan.issues.append(
            f"The data holds {n} line start markers, fewer than one frame "
            f"({geometry})."
        )
        return
    if len(positions) == 0:
        return  # nothing to check the frames against

    # Evenly spaced markers at a spacing other than lines_per_frame, e.g.
    # 0, 256, 512 for 512. A glitch breaks the even spacing; a spacing within
    # the tolerance of lines_per_frame (e.g. 399 for 400: a dropped line
    # marker) is left to the frame sync.
    if (
        len(lengths) == len(spacings) > 0
        and np.all(spacings == spacings[0])
        and abs(spacings[0] - lpf) > tolerance
    ):
        scan.issues.append(
            f"Frame markers are {spacings[0]} line starts apart, but "
            f"{geometry}."
        )
        return

    # The end of the data needs no marker (a frame-start marker would
    # follow it); otherwise a marker up to `tolerance` lines late must be
    # within the scanned lines.
    last = n - 1 if end_of_data else n - 1 - tolerance
    missing = _missing_boundary(positions, lpf, tolerance, last)
    if missing is not None:
        measured = scan.measured_lines_per_frame
        scan.issues.append(
            f"No frame marker within {tolerance} line(s) of line start "
            f"{missing} ({geometry})."
            + (f" Frame markers are {measured} line starts apart." if measured else "")
        )


def _missing_boundary(positions, lpf, tolerance, last):
    """First frame boundary up to line start ``last`` without a frame marker.

    Follows the frame sync (frame_sync="resync"): line 0 starts frame 0, and
    a marker at most ``tolerance`` lines off a boundary marks it and realigns
    the following boundaries; markers further off are glitches.
    """
    anchor, offset = 0, 0
    for p in positions.tolist():
        _, mismatch = frame_boundary_mismatch(p - offset, lpf)
        if abs(mismatch) > tolerance:
            continue
        if p > anchor + lpf + tolerance:
            return anchor + lpf
        anchor, offset = p, offset + mismatch
    return anchor + lpf if anchor + lpf <= last else None


def _line_duration(scan, config, frames, starts, stops, estimate_lines):
    # The first frame(s), plus the next line start to close the last line
    starts = starts[: estimate_lines + 1]
    if len(starts) > estimate_lines:
        frames = frames[frames <= starts[-1]]
        stops = stops[stops <= starts[-1]]
    estimate = estimate_line_duration(
        frames, starts, stops, lines_per_frame=config.lines_per_frame
    )
    scan.median_line_period = estimate.median_period
    issue = coincident_stop_issue(starts, stops)
    if issue:
        scan.issues.append(issue)

    if config.line_duration is not None:
        scan.line_duration = int(config.line_duration)
        scan.line_duration_source = "config"
        issue = line_duration_issue(scan.line_duration, estimate.median_period)
        if issue:
            scan.issues.append(issue)
    elif estimate.duration is None:
        scan.issues.append(
            f"The line duration could not be estimated from {len(starts)} "
            f"line start marker(s) (no line stop markers and no two "
            f"consecutive lines in a frame); set ScanConfig.line_duration."
        )
    else:
        scan.line_duration = config.line_duration = estimate.duration
        scan.line_duration_source = estimate.source
        issue = guessed_line_duration_issue(estimate)
        if issue:
            scan.issues.append(issue)


# ----------------------------------------------------------------------
# Whole-file checks
# ----------------------------------------------------------------------

def analyze_markers(
        reader: TTTRReader,
        max_accumulations: int = 64,
        verbose = True,
        *,
        frame_start_marker_channel: int = DEFAULT_FRAME_START_MARKER_CHANNEL,
        line_start_marker_channel: int = DEFAULT_LINE_START_MARKER_CHANNEL,
        line_stop_marker_channel: int = DEFAULT_LINE_STOP_MARKER_CHANNEL,
) -> dict:
    """Count the markers of the whole file, per raw marker value and per
    role (with the given marker channels), and list the (lines,
    accumulations) pairs matching the line starts per frame marker.

    Returns a dict with line_start_count, line_stop_count, frame_count,
    raw_marker_distribution ({marker value: count}) and
    suggested_combinations ([(lines, accumulations), ...]);
    :func:`format_marker_analysis` shows it as text."""
    start_marker_count: int = 0
    stop_marker_count: int = 0
    frame_marker_count: int = 0
    marker_distribution = Counter()

    for events in reader.iter_events():
        raw_markers = marker_events(events)
        marker_distribution.update(count_marker_values(raw_markers))
        frame_markers, start_markers, stop_markers = resolve_markers(
            events,
            frame_start_marker_channel,
            line_start_marker_channel,
            line_stop_marker_channel,
        )
        start_marker_count += len(start_markers)
        stop_marker_count += len(stop_markers)
        frame_marker_count += len(frame_markers)

    marker_distribution = dict(marker_distribution)
    frames = max(1, frame_marker_count) # suppose at least one frame, if it is image, even when there are no markers
    lines_per_frame = start_marker_count // frames

    suggestion_pairs = []
    for i in range(1, max_accumulations + 1):
        if lines_per_frame % i == 0:
            lines = lines_per_frame // i
            if 64 <= lines <= 4096:
                suggestion_pairs.append((lines, i))


    result = {
        "line_start_count": start_marker_count,
        "line_stop_count": stop_marker_count,
        "frame_count": frame_marker_count,
        "raw_marker_distribution": marker_distribution,
        "suggested_combinations": suggestion_pairs,
    }

    if verbose: print(format_marker_analysis(result))
    return result

def format_marker_analysis(analysis_results: dict) -> str:
    """The result of :func:`analyze_markers` as a text table (what it
    prints with verbose=True)."""
    lines = []
    lines.append("\n=== ALL MARKER EVENTS ===")
    lines.append(f"{'  Channel':<12}{'Events detected':<12}")
    lines.append("-" * 34)

    for k, v in analysis_results["raw_marker_distribution"].items():
        lines.append(f"  {k:<12}{v:<12}")

    lines.append("\n=== RESOLVED MARKERS ===")
    lines.append(
        f"{'  Frame starts:':<15} {analysis_results['frame_count']:<2}"
    )
    lines.append(
        f"{'  Line starts:':<15} {analysis_results['line_start_count']:<2}"
    )
    lines.append(
        f"{'  Line stops:':<15} {analysis_results['line_stop_count']:<2}"
    )

    lines.append("\n=== POSSIBLE COMBINATIONS ===")
    lines.append(f"{'  Lines':<12}{'Accumulations':<12}")
    lines.append("-" * 34)

    for k, v in analysis_results["suggested_combinations"]:
        lines.append(f"  {k:<12}{v:<12}")

    return "\n".join(lines)


def photons_per_sync_period(
    reader: TTTRReader, *, max_chunks: int | None = None, chunk_size: int = 1_000_000
) -> np.ndarray:
    """Photon counts by the sync period their TCSPC channel falls in.

    A quick check of what lies beyond one sync period, without
    reconstruction: every photon counts, in a line or not. Normally almost
    all photons are in period 0 (decay tails and glitches add a few later
    ones). Photons spread about evenly over the first d periods mean a sync
    divider d whose periods the hardware did not fold; to keep them, set
    sync_periods of ImageReconstructor to d (plus a margin).

    Args:
        reader: The file; read from the start of the data.
        max_chunks: Read at most this many chunks (None: the whole file).
        chunk_size: Records per read.

    Returns:
        Entry k: photons with k * P <= dtime < (k + 1) * P, where
        P = 1 / (sync_rate * tcspc_resolution) is the sync period in TCSPC
        channels; one entry for each period up to the highest dtime of 2**15.
    """
    period = 1 / (reader.header.sync_rate * reader.header.tcspc_resolution)
    counts = np.zeros(int(np.ceil(DTIME_CHANNELS / period)), dtype=np.int64)
    for i, events in enumerate(reader.iter_events(chunk_size)):
        if i == max_chunks:
            break
        dtime = events["dtime"][events["special"] == 0]
        counts += np.bincount(
            (dtime / period).astype(np.int64), minlength=len(counts)
        )[: len(counts)]
    return counts
