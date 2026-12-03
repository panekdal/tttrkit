"""The steps run on a whole file, each taking a reader and a ScanConfig.

- :func:`reconstruct_image`: the usual workflow in one call.
- :func:`reconstruct_trace`: photon counts over time, ignoring the scan.
- :func:`prescan_first_frame`: check a ScanConfig against the first frame
  and fill in its line duration (needed before ImageReconstructor).
- :func:`estimate_bidirectional_prealign`,
  :func:`estimate_bidirectional_shift`: acquisition parameters estimated
  from the data; :func:`bidirectional_profiles` checks them.

The whole-file steps take an optional ``progress`` callable, called after
each chunk as ``progress(records_read, records_total)``. An exception raised
from it stops the step, e.g. to cancel it.

The per-chunk building blocks they use are in :mod:`.reconstructor`
(events in, images out) and :mod:`.diagnostics` (checks of the data, also
the whole-file checks for data that does not reconstruct as expected).
"""

from collections.abc import Callable, Iterable, Sequence
import copy
import warnings

import numpy as np
import xarray as xr
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import correlate

from .config import (
    DEFAULT_FRAME_START_MARKER_CHANNEL,
    DEFAULT_LINE_START_MARKER_CHANNEL,
    DEFAULT_LINE_STOP_MARKER_CHANNEL,
    ScanConfig,
    ScanConfigWarning,
)
from .decoder import DETECTOR_CHANNELS, event_dtype, resolve_markers
from .diagnostics import FirstFrameScan, analyze_stop_marker_timing, scan_first_frame
from .reader import TTTRReader
from .reconstructor import ImageReconstructor, SegmentReconstructor, TraceReconstructor

#: ``progress(records_read, records_total)``, called after each chunk.
ProgressCallback = Callable[[int, int], None]


# ----------------------------------------------------------------------
# Image reconstruction
# ----------------------------------------------------------------------

def reconstruct_image(
    reader: TTTRReader,
    config: ScanConfig,
    *,
    roi_mask: np.ndarray | None = None,
    outputs: Sequence[str] | None = None,
    sync_periods: float = 1.05,
    chunk_size: int = 1_000_000,
    progress: ProgressCallback | None = None,
) -> xr.Dataset:
    """Reconstruct the image of a whole file.

    Runs :func:`prescan_first_frame` on a copy of ``config`` (the caller's
    config is not changed), then an ImageReconstructor over the events,
    with the sync rate and TCSPC resolution of the file header. Reading
    stops once the configured frames are complete.

    Args:
        reader: The file; read from the start of the data.
        config: The ScanConfig. With ``line_duration`` None, it is estimated
            from the first frame.
        roi_mask, outputs, sync_periods: As for ImageReconstructor.
        chunk_size: Records per read.
        progress: Called after each chunk as
            ``progress(records_read, reader.n_records)``.

    Returns:
        The Dataset of ImageReconstructor.finalize, with two more attrs:
        ``line_duration_source`` (as in FirstFrameScan: "config",
        "stop_markers" or "line_period", the latter a guess) and
        ``sync_rate`` (Hz). The line duration used is the ``line_duration``
        attr (nsync units). Problems found by the pre-scan are issued as
        ScanConfigWarning.
    """
    config = copy.deepcopy(config)
    scan = prescan_first_frame(reader, config, chunk_size=chunk_size)
    rec = ImageReconstructor(
        config,
        sync_rate=reader.header.sync_rate,
        tcspc_resolution=reader.header.tcspc_resolution,
        roi_mask=roi_mask,
        outputs=outputs,
        sync_periods=sync_periods,
    )
    total = reader.n_records if progress is not None else 0
    records = 0
    for events in reader.iter_events(chunk_size):
        rec.update(events)
        records += len(events)
        if progress is not None:
            progress(records, total)
        if rec.finished:
            break
    ds = rec.finalize()
    ds.attrs["line_duration_source"] = scan.line_duration_source
    ds.attrs["sync_rate"] = float(rec.sync_rate)
    return ds


def reconstruct_trace(
    reader: TTTRReader,
    *,
    stop_nsync: int,
    bin_width_nsync: int,
    start_nsync: int = 0,
    max_detector_channels: int = DETECTOR_CHANNELS,
    outputs: Sequence[str] | None = None,
    frame_start_marker_channel: int = DEFAULT_FRAME_START_MARKER_CHANNEL,
    line_start_marker_channel: int = DEFAULT_LINE_START_MARKER_CHANNEL,
    line_stop_marker_channel: int = DEFAULT_LINE_STOP_MARKER_CHANNEL,
    chunk_size: int = 1_000_000,
    progress: ProgressCallback | None = None,
) -> xr.Dataset:
    """Photon counts over time of a whole file, ignoring the scan.

    Runs a TraceReconstructor (see there for the arguments and the Dataset
    returned; times in nsync). Events are ordered in time, so reading stops
    at the first chunk past ``stop_nsync``: a short window early in a long
    acquisition reads only a few chunks.

    Args:
        reader: The file; read from the start of the data.
        chunk_size: Records per read.
        progress: Called after each chunk as
            ``progress(records_read, reader.n_records)``.
    """
    rec = TraceReconstructor(
        start_nsync=start_nsync,
        stop_nsync=stop_nsync,
        bin_width_nsync=bin_width_nsync,
        max_detector_channels=max_detector_channels,
        outputs=outputs,
        frame_start_marker_channel=frame_start_marker_channel,
        line_start_marker_channel=line_start_marker_channel,
        line_stop_marker_channel=line_stop_marker_channel,
    )
    total = reader.n_records if progress is not None else 0
    records = 0
    for events in reader.iter_events(chunk_size):
        rec.update(events)
        records += len(events)
        if progress is not None:
            progress(records, total)
        if len(events) and events["nsync"][-1] >= rec.stop_nsync:
            break
    return rec.finalize()


# ----------------------------------------------------------------------
# First-frame pre-scan
# ----------------------------------------------------------------------

def prescan_first_frame(
    reader: TTTRReader,
    config: ScanConfig,
    *,
    chunk_size: int = 1_000_000,
    warn: bool = True,
) -> FirstFrameScan:
    """Check ``config`` against the first frame; fill in its line duration.

    See :mod:`.diagnostics` for what is checked. Typical use::

        prescan_first_frame(reader, config)  # fills config.line_duration
        rec = ImageReconstructor(
            config,
            sync_rate=reader.header.sync_rate,
            tcspc_resolution=reader.header.tcspc_resolution,
        )
        for events in reader.iter_events():
            rec.update(events)
        ds = rec.finalize()

    or all of it with :func:`reconstruct_image`.

    Args:
        reader: Read from the start of the data.
        config: The ScanConfig to check. If ``config.line_duration`` is
            None, it is set to the estimate (if one could be made);
            otherwise it is checked: it must not exceed the line period.
            An estimate without line stop markers is a guess and is
            reported as an issue.
        chunk_size: Records per read.
        warn: Issue every problem found as a ScanConfigWarning.

    Returns:
        A FirstFrameScan. If the line duration could not be estimated,
        config.line_duration stays None and ImageReconstructor refuses it.
    """
    scan = scan_first_frame(reader.iter_events(chunk_size), config)
    return _report(scan, warn)


def prescan_events(
    chunks: Iterable[np.ndarray],
    config: ScanConfig,
    *,
    warn: bool = True,
) -> FirstFrameScan:
    """As :func:`prescan_first_frame`, for overflow-corrected event chunks
    (``event_dtype``) starting at the start of the data, e.g. synthetic
    data; they are consumed only as far as needed."""
    return _report(scan_first_frame(chunks, config), warn)


def _report(scan: FirstFrameScan, warn: bool) -> FirstFrameScan:
    if warn:
        for issue in scan.issues:
            # Attributed to the caller of the public function
            warnings.warn(issue, ScanConfigWarning, stacklevel=3)
    return scan


# ----------------------------------------------------------------------
# Acquisition parameters
# ----------------------------------------------------------------------

def _gaussian(x, a, mu, sigma, c):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + c


def _fit_gaussian_peak(
    shifts: np.ndarray,
    scores: np.ndarray,
    number_of_plot_points: int = 100,
) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Gaussian fitted to *scores*: ``(centre, amplitude, fit_shifts, fit)``,
    or None if the fit does not converge. A negative amplitude is a dip."""
    try:
        p0 = [
            scores.max() - scores.min(),
            shifts[np.argmax(scores)],
            0.1 * (shifts.max() - shifts.min()),
            scores.min(),
        ]
        with warnings.catch_warnings():
            # Flat or few scores leave the covariance undefined; unused here
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(_gaussian, shifts, scores, p0=p0)
        fit_shifts = np.linspace(shifts[0], shifts[-1], number_of_plot_points)

        fit = _gaussian(fit_shifts, *popt)
        return float(popt[1]), float(popt[0]), fit_shifts, fit

    except RuntimeError:
        return None


def _choose_best_shift(
    shifts: np.ndarray,
    scores: np.ndarray,
    fit_result: tuple[float, float, np.ndarray, np.ndarray] | None,
) -> tuple[int, bool, str]:
    """The best shift: the fitted peak if there is one inside the tested
    range, otherwise the test shift with the highest score.

    Returns ``(best_shift, fit_used, reason)``; *reason* says why the fit
    was not used (empty if it was).
    """
    if fit_result is None:
        reason = "the Gaussian fit did not converge"
    else:
        centre, amplitude, _, _ = fit_result
        if amplitude <= 0:
            reason = "the Gaussian fit is a dip, not a peak"
        elif not shifts.min() <= centre <= shifts.max():
            reason = "the fitted peak lies outside the tested range"
        else:
            return int(np.round(centre).item()), True, ""
    # Of equal highest scores, the smallest change of the delays
    best = shifts[scores == scores.max()]
    return int(best[np.argmin(np.abs(best))]), False, reason


def _alignment_score(photon_count: np.ndarray, parity: int) -> float | None:
    """Correlation (at lag zero) of the forward and backward lines of a
    (line, pixel) image whose first line runs in direction *parity*; None if
    no pair of lines both hold photons."""
    photon_count = photon_count.astype(np.float32)
    if parity == 0:
        fwd_vals = photon_count[0::2]
        bwd_vals = photon_count[1::2]
    else:
        fwd_vals = photon_count[1::2]
        bwd_vals = photon_count[0::2]

    # Ensure same number of lines
    num_pairs = min(len(fwd_vals), len(bwd_vals))
    fwd_vals = fwd_vals[:num_pairs]
    bwd_vals = bwd_vals[:num_pairs]

    # Mask out zero rows
    mask = ~((fwd_vals == 0).all(axis=1) | (bwd_vals == 0).all(axis=1))
    fwd_vals = fwd_vals[mask]
    bwd_vals = bwd_vals[mask]
    if len(fwd_vals) == 0:
        return None

    # Subtract mean along each line (axis=1)
    fwd_vals = fwd_vals - fwd_vals.mean(axis=1, keepdims=True)
    bwd_vals = bwd_vals - bwd_vals.mean(axis=1, keepdims=True)

    return float(np.sum(fwd_vals * bwd_vals))


def _peak_at_edge(scores: np.ndarray) -> bool:
    """Whether the scores still rise at either end of the tested range."""
    if len(scores) < 2:
        return False
    top = scores.max()
    return bool(
        (scores[0] == top and scores[0] > scores[1])
        or (scores[-1] == top and scores[-1] > scores[-2])
    )


def _skipped_line_parity(corrected_chunk: np.ndarray, config: ScanConfig, parity: int) -> int:
    """Update the running forward/backward line parity (0=forward, 1=backward)
    across a corrected chunk that is being skipped (not reconstructed).

    ``parity`` is the direction of the *next, not-yet-seen* line: the number
    of lines so far, mod 2. Scanning direction continues to alternate plainly
    across frame boundaries (a frame marker does not reset it back to
    forward), so this is a pure cumulative count of line-start markers.

    Counting is based only on line-start markers (never stop markers), so a
    line that starts in this chunk but only stops in the next one is still
    counted exactly once here, and the stray stop marker at the start of the
    next chunk is correctly ignored there.
    """
    _, start_markers, _ = resolve_markers(
        corrected_chunk,
        config.frame_start_marker_channel,
        config.line_start_marker_channel,
        config.line_stop_marker_channel,
    )
    return (parity + len(start_markers)) % 2


def _read_probe_chunk(
    reader: TTTRReader,
    config: ScanConfig,
    chunk_size: int,
    skip_chunks: int,
    verbose: bool,
) -> tuple[np.ndarray, int]:
    """Skip ``skip_chunks`` event chunks from the start of the data (tracking
    the forward/backward line parity through them), and return the next one
    to probe/test.

    Returns the probe chunk (empty past the end of the data) and the parity
    (0=forward, 1=backward) of its first line, needed to know whether local
    line index 0 is really forward or backward.
    """
    parity = 0
    for i, events in enumerate(reader.iter_events(chunk_size)):
        if i == skip_chunks:
            return events, parity
        parity = _skipped_line_parity(events, config, parity)
        if verbose:
            print(f"Skipped chunk {i + 1}/{skip_chunks}")
    return np.empty(0, dtype=event_dtype), parity


def _direction_profiles(
    photon_count: np.ndarray, parity: int
) -> tuple[np.ndarray, np.ndarray]:
    """Summed forward and backward lines of a SegmentReconstructor image
    (line, pixel), both in image pixel order, from the same number of lines.

    ``parity`` is the direction of local line 0 (0=forward, 1=backward), as
    returned by _read_probe_chunk. It alone decides which local lines are
    forward: the scanning direction alternates plainly and is not reset by a
    frame marker, so a frame break inside the chunk changes nothing. With
    parity 1 the reconstructor reversed the wrong lines, so the directions
    swap and both sums come out mirrored.
    """
    pairs = len(photon_count) // 2
    if pairs == 0:
        raise ValueError(
            "Not enough complete forward/backward line pairs in the probe "
            "chunk. Try increasing chunk_size."
        )
    first = photon_count[0 : 2 * pairs : 2].sum(axis=0)
    second = photon_count[1 : 2 * pairs : 2].sum(axis=0)
    if parity == 0:
        return first, second
    return second[::-1], first[::-1]


def _with_line_duration(reader: TTTRReader, config: ScanConfig) -> ScanConfig:
    """A copy of config with the line duration of the first frame filled in
    (see prescan_first_frame) if it is not set, so that segment
    reconstruction uses the same line duration as image reconstruction."""
    config = copy.deepcopy(config)
    if config.line_duration is None:
        prescan_first_frame(reader, config)
        if config.line_duration is None:
            raise ValueError(
                "The line duration could not be estimated from the first "
                "frame; set ScanConfig.line_duration."
            )
    return config


def estimate_bidirectional_prealign(
    reader: TTTRReader,
    config: ScanConfig,
    chunk_size: int = 500_000,
    skip_chunks: int = 0,
    verbose = True,
) -> xr.Dataset:
    """Coarse forward/backward alignment of a bidirectional scan.

    Reconstructs a probe chunk with a window widened by the median pause
    between lines and cross-correlates the summed forward and backward lines.
    The marker delays of ``config`` are not used: the probe window is
    symmetric about the line.

    Returns:
        XArray dataset, times in nsync units: forward, backward and
        backward_aligned line profiles (over pixel, with a time_axis
        coordinate: time of each probe pixel from the line start marker),
        pixel_shift (probe pixels), time_shift, and per paired line the
        durations (start to stop marker) and periods (start to next start).
    """
    sync_rate = reader.header.sync_rate
    probe_config = _with_line_duration(reader, config)

    corrected_chunk, parity = _read_probe_chunk(
        reader, config, chunk_size, skip_chunks, verbose
    )

    frame_markers, start_markers, stop_markers = resolve_markers(
        corrected_chunk,
        config.frame_start_marker_channel,
        config.line_start_marker_channel,
        config.line_stop_marker_channel,
    )

    marker_timing = analyze_stop_marker_timing(
        frame_markers["nsync"],
        start_markers["nsync"],
        stop_markers["nsync"],
    )
    if marker_timing.pair_count == 0:
        raise ValueError(
            "No line with both a start and a stop marker in the probe chunk; "
            "pre-alignment needs line stop markers. Check "
            "line_stop_marker_channel, or try a larger chunk_size."
        )
    # The line duration the segments are built with (first frame or given)
    duration_nsync = int(probe_config.line_duration)
    # Durations exist only for lines with a stop marker; pair them with
    # their own intervals (lines without a stop are left out of both)
    pauses_nsync = marker_timing.paired_intervals - marker_timing.durations
    if verbose:
        print(f"Durations [nsync]: {marker_timing.median_duration} +/- {np.std(marker_timing.durations)}")
        print(f"Pauses [nsync]: {np.median(pauses_nsync)} +/- {np.std(pauses_nsync)}")
        print(f"Duty: {marker_timing.median_phase}")

    # add margins to the reconstructed lines duration
    # ignore the input delays
    margin_nsync = int(np.median(pauses_nsync))

    probe_config.line_start_marker_delay = -int(margin_nsync /2 )
    probe_config.line_stop_marker_delay = int(margin_nsync /2)

    window_nsync = margin_nsync + duration_nsync

    # increase proportionally the number of pixels
    probe_config.pixels = int(np.ceil(config.pixels * (window_nsync) / duration_nsync))
    pixel = np.arange(probe_config.pixels)

    single_pixel_duration_nsync = int((window_nsync) / probe_config.pixels)

    # From the start marker(s): the window opens half a margin before them
    time_axis = pixel * single_pixel_duration_nsync - margin_nsync / 2

    probe_chunk, parity = _read_probe_chunk(
        reader,
        probe_config,
        chunk_size,
        skip_chunks,
        verbose
    )

    seg_recon = SegmentReconstructor(probe_config)
    ds = seg_recon.reconstruct(probe_chunk)

    if len(ds.frame_break_line) > 0 and verbose:
        print(f"Warning: {len(ds.frame_break_line.values)} frame break(s) detected in the chunk.")

    forward, backward = _direction_profiles(ds.photon_count.values, parity)

    cross_corr = correlate(
        forward - forward.mean(), backward - backward.mean(), mode="full", method="fft"
    )
    lags = np.arange(-len(forward) + 1, len(forward))
    pixel_shift = int(lags[np.argmax(cross_corr)])
    time_shift = pixel_shift * single_pixel_duration_nsync

    backward_aligned = np.roll(backward,pixel_shift)

    if verbose:
        print(f"Coarse forward/backward pixel offset: {pixel_shift}")
        print(f"Coarse shift [μs]: {1e6 * time_shift / sync_rate:.3f}")

    return xr.Dataset(
        {
            "forward": (("pixel",), forward),
            "backward": (("pixel",), backward),
            "backward_aligned":(("pixel",), backward_aligned),
            "durations": (("paired_interval"), marker_timing.durations),
            "periods": (("paired_interval"), marker_timing.paired_intervals),
            "pixel_shift": ((), pixel_shift),
            "time_shift": ((), time_shift),
        },
        coords={"pixel": pixel,
                "time_axis": time_axis,
                "paired_interval": np.arange(marker_timing.pair_count),
                },
    )

def estimate_bidirectional_shift(
    reader: TTTRReader,
    config: ScanConfig,
    max_shift: int = 500, # in nsync
    steps: int = 11,
    chunk_size: int = 500_000,
    skip_chunks: int = 0,
    verbose: bool = True,
) -> xr.Dataset:
    """
    Estimate the shift of both marker delays (nsync units) that best aligns
    the forward and backward lines of a bidirectional scan.

    Each test shift is added to both delays of ``config``; the score is the
    correlation of the forward and backward lines, and the peak of a
    Gaussian fitted to the scores gives the best shift. If the fit fails,
    fits a dip, or puts its peak outside the tested range, the test shift
    with the highest score is used instead. If that highest score is at
    either end of the range, the best shift may lie beyond it: a
    ``UserWarning`` says so and ``peak_at_edge`` is set; try a larger
    ``max_shift``.

    Args:
        reader: TTTRReader instance; also gives the sync rate.
        config: A ScanConfig instance.
        max_shift: Maximum shift to try (±max_shift, nsync units).
        steps: Number of shift steps to test.
        chunk_size: Number of events to read. Try increasing it when reconstruction fails, perhaps the reconstruction is feature-less
        skip_chunks: Number of leading chunks of chunk_size events to skip first, e.g. to
            probe the same region used by :func:`estimate_bidirectional_prealign`.
        verbose: Whether to print progress.

    Returns:
        XArray dataset (shifts in nsync units):
        best_shift: optimal shift (int), to add to both marker delays,
        scores: correlation amplitude for each test_shift,
        fit: values of the Gaussian fit at each fit_shift (NaN if the fit
            did not converge),
        fit_converged: whether the Gaussian fit converged,
        fit_used: whether best_shift is the fitted peak (otherwise the
            test shift with the highest score),
        peak_at_edge: whether the highest score is at the first or last
            test shift.
    """

    if not config.bidirectional:
        raise ValueError(
            "ScanConfig must have bidirectional=True to estimate phase shift."
        )

    sync_rate = reader.header.sync_rate
    if verbose:
        print("Estimating bidirectional phase shift...")

    n_intervals = round((2 * max_shift) / (steps - 1))

    steps_adjusted = (2 * max_shift) // n_intervals + 1

    shifts = np.linspace(
        -max_shift,
        +max_shift,
        steps_adjusted,
        dtype=int,
    )

    scores = np.zeros(len(shifts), dtype=float)

    config = _with_line_duration(reader, config)

    # Read the probe chunk once and reuse it for every shift, so all shifts are
    # evaluated on the same data; parity tells us whether local line 0 is really
    # forward or backward (see estimate_bidirectional_prealign for the same logic).
    corrected_chunk, parity = _read_probe_chunk(
        reader, config, chunk_size, skip_chunks, verbose
    )

    for i, shift in enumerate(shifts):

        # Clone config and apply shift
        test_config = copy.deepcopy(config)
        test_config.line_start_marker_delay += shift
        test_config.line_stop_marker_delay += shift
        seg_recon = SegmentReconstructor(test_config)
        ds = seg_recon.reconstruct(corrected_chunk)

        score = _alignment_score(ds.photon_count.values, parity)
        scores[i] = 0.0 if score is None else score

        if verbose:
            if score is None:
                print(f"Shift {shift / sync_rate * 1e6:.2f} μs → no usable line pairs")
            else:
                print(f"Shift {shift / sync_rate * 1e6:.2f} μs → score {score:.2f}")

    fit_result = _fit_gaussian_peak(shifts, scores)
    if fit_result is None:
        fit_shifts = np.full_like(scores, np.nan, dtype=float)
        fit = np.full_like(scores, np.nan, dtype=float)
    else:
        _, _, fit_shifts, fit = fit_result
    best_shift, fit_used, reason = _choose_best_shift(shifts, scores, fit_result)
    peak_at_edge = _peak_at_edge(scores)

    if verbose:
        if not fit_used:
            print(f"Using the highest score: {reason}.")
        print(f"Best estimated shift: {best_shift / sync_rate * 1e6:.3f} μs")
    if peak_at_edge:
        warnings.warn(
            f"The highest score is at the edge of the tested range "
            f"(±{max_shift} nsync, {max_shift / sync_rate * 1e6:.3g} µs): "
            "the best shift may lie outside it. Increase max_shift.",
            UserWarning,
            stacklevel=2,
        )

    return xr.Dataset(
        {
            "best_shift": ((),best_shift),
            "scores": (("test_shift",),scores),
            "fit": (("fit_shift",),fit),
            "fit_converged": ((), fit_result is not None),
            "fit_used": ((), fit_used),
            "peak_at_edge": ((), peak_at_edge),
        },
        coords={
            "test_shift": shifts,
            "fit_shift": fit_shifts,
        }
    )


def bidirectional_profiles(
    reader: TTTRReader,
    config: ScanConfig,
    chunk_size: int = 500_000,
    skip_chunks: int = 0,
) -> xr.Dataset:
    """Forward and backward line profiles at the marker delays of ``config``.

    The check of a bidirectional alignment: with the right delays the two
    profiles coincide. The probe chunk is the one that
    :func:`estimate_bidirectional_prealign` and
    :func:`estimate_bidirectional_shift` use for the same ``chunk_size`` and
    ``skip_chunks``. A line duration that ``config`` lacks is taken from the
    first frame (:func:`prescan_first_frame`), as in image reconstruction.

    Returns:
        XArray dataset, times in nsync units: forward and backward (over
        pixel, in image pixel order, each summed over line_pairs lines), a
        time_axis coordinate (centre of each pixel's acceptance window from
        the line start marker, for the forward lines; the backward lines run
        the other way through the same window), the line_duration used
        (before delays) and line_pairs.

    Raises:
        ValueError: If ``config`` is not bidirectional, or the probe chunk
            holds no complete forward/backward line pair.
    """
    if not config.bidirectional:
        raise ValueError("ScanConfig must have bidirectional=True.")
    config = _with_line_duration(reader, config)
    chunk, parity = _read_probe_chunk(
        reader, config, chunk_size, skip_chunks, verbose=False
    )
    photon_count = SegmentReconstructor(config).reconstruct(chunk)[
        "photon_count"
    ].values
    forward, backward = _direction_profiles(photon_count, parity)

    window = (
        config.line_duration
        + config.line_stop_marker_delay
        - config.line_start_marker_delay
    )
    pixel = np.arange(config.pixels)
    time_axis = config.line_start_marker_delay + (pixel + 0.5) * (
        window / config.pixels
    )
    return xr.Dataset(
        {
            "forward": (("pixel",), forward),
            "backward": (("pixel",), backward),
            "line_duration": ((), int(config.line_duration)),
            "line_pairs": ((), len(photon_count) // 2),
        },
        coords={"pixel": pixel, "time_axis": ("pixel", time_axis)},
    )
