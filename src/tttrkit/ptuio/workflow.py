"""The steps run on a whole file, each taking a reader and a ScanConfig.

- :func:`reconstruct_image`: the usual workflow in one call.
- :func:`prescan_first_frame`: check a ScanConfig against the first frame
  and fill in its line duration (needed before ImageReconstructor).
- :func:`analyze_markers`: marker counts of the whole file, for data that
  does not reconstruct as expected.
- :func:`estimate_tcspc_channels`, :func:`estimate_bidirectional_prealign`,
  :func:`estimate_bidirectional_shift`: acquisition parameters estimated
  from the data.

The per-chunk building blocks they use are in :mod:`.reconstructor`
(events in, images out) and :mod:`.diagnostics` (marker arrays in, checks
out).
"""

from collections import Counter
from collections.abc import Iterable, Sequence
import copy
import warnings

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit
from scipy.signal import correlate

from .config import (
    DEFAULT_FRAME_START_MARKER_CHANNEL,
    DEFAULT_LINE_START_MARKER_CHANNEL,
    DEFAULT_LINE_STOP_MARKER_CHANNEL,
    ScanConfig,
    ScanConfigWarning,
)
from .decoder import DTIME_CHANNELS, event_dtype, marker_events, resolve_markers
from .diagnostics import (
    FirstFrameScan,
    analyze_stop_marker_timing,
    count_marker_values,
    scan_first_frame,
)
from .reader import TTTRReader
from .reconstructor import ImageReconstructor, SegmentReconstructor


# ----------------------------------------------------------------------
# Image reconstruction
# ----------------------------------------------------------------------

def reconstruct_image(
    reader: TTTRReader,
    config: ScanConfig,
    *,
    roi_mask: np.ndarray | None = None,
    outputs: Sequence[str] | None = None,
    tcspc_channels: int = DTIME_CHANNELS,
    chunk_size: int = 1_000_000,
) -> xr.Dataset:
    """Reconstruct the image of a whole file.

    Runs :func:`prescan_first_frame` on a copy of ``config`` (the caller's
    config is not changed), then an ImageReconstructor over all events,
    with the sync rate and TCSPC resolution of the file header. The line
    duration used is in the ``line_duration`` attr (nsync units).

    Args:
        reader: The file; read from the start of the data.
        config: The ScanConfig. With ``line_duration`` None, it is estimated
            from the first frame.
        roi_mask, outputs, tcspc_channels: As for ImageReconstructor.
        chunk_size: Records per read.

    Returns:
        The Dataset of ImageReconstructor.finalize. Problems found by the
        pre-scan are issued as ScanConfigWarning.
    """
    config = copy.deepcopy(config)
    prescan_first_frame(reader, config, chunk_size=chunk_size)
    rec = ImageReconstructor(
        config,
        sync_rate=reader.header.sync_rate,
        tcspc_resolution=reader.header.tcspc_resolution,
        roi_mask=roi_mask,
        outputs=outputs,
        tcspc_channels=tcspc_channels,
    )
    for events in reader.iter_events(chunk_size):
        rec.update(events)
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
# Marker counts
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
    accumulations) pairs matching the line starts per frame marker."""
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

    if verbose: print(_format_marker_suggestions(result))
    return result

def _format_marker_suggestions(analysis_results: dict) -> str:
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


# ----------------------------------------------------------------------
# Acquisition parameters
# ----------------------------------------------------------------------

def estimate_tcspc_channels(
    sync_rate: float, tcspc_resolution: float, buffer: int = 10
) -> int:
    """TCSPC channels covering one sync period, plus ``buffer`` spare ones.

    Args:
        sync_rate: Hz, e.g. ``reader.header.sync_rate``.
        tcspc_resolution: Seconds per channel, e.g.
            ``reader.header.tcspc_resolution``.
        buffer: Spare channels; photons beyond the last channel are
            discarded (with a DataQualityWarning from ImageReconstructor).
    """
    channels = int(np.ceil(1 / tcspc_resolution / sync_rate)) + buffer
    return min(channels, DTIME_CHANNELS)


def _gaussian(x, a, mu, sigma, c):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + c


def _fit_gaussian_peak(
    shifts: np.ndarray,
    scores: np.ndarray,
    number_of_plot_points: int = 100,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    try:
        p0 = [
            scores.max() - scores.min(),
            shifts[np.argmax(scores)],
            0.1 * (shifts.max() - shifts.min()),
            scores.min(),
        ]
        popt, _ = curve_fit(_gaussian, shifts, scores, p0=p0)
        fit_shifts = np.linspace(shifts[0], shifts[-1], number_of_plot_points)

        fit = _gaussian(fit_shifts, *popt)
        return float(popt[1]), fit_shifts, fit  # mu = estimated phase shift

    except RuntimeError:
        return None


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

    Returns:
        XArray dataset: forward, backward and backward_aligned line profiles
        (over pixel, with a time_axis coordinate in seconds), pixel_shift,
        time_shift_s, and per paired line the durations and periods (nsync)
        and durations_s and periods_s.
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

    time_axis = pixel * single_pixel_duration_nsync / sync_rate

    # shift the time axis so it coincides with the start marker(s)
    time_axis -= margin_nsync / sync_rate / 2

    probe_chunk, parity = _read_probe_chunk(
        reader,
        probe_config,
        chunk_size,
        skip_chunks,
        verbose
    )

    seg_recon = SegmentReconstructor(probe_config)
    ds = seg_recon.reconstruct(probe_chunk)

    n_lines = ds.sizes["line"]
    # Forward/backward alignment is determined purely by the parity carried
    # over from the skipped region: scanning direction alternates plainly and
    # is not reset by a frame marker, so a break inside the probe chunk itself
    # doesn't change which local line is really forward.
    if len(ds.frame_break_line) > 0 and verbose:
        print(f"Warning: {len(ds.frame_break_line.values)} frame break(s) detected in the chunk.")

    photon_count = ds.photon_count.values[:n_lines]

    n = len(photon_count) // 2
    odd_line_sum = photon_count[0:2*n:2].sum(axis=0)
    even_line_sum = photon_count[1:2*n:2].sum(axis=0)

    if parity == 0:
        forward = odd_line_sum
        backward = even_line_sum
    else:
        forward = even_line_sum[::-1]
        backward = odd_line_sum[::-1]


    if len(forward) == 0 or len(backward) == 0:
        raise ValueError(
            "Not enough complete forward/backward line pairs in the probe chunk. "
            "Try increasing chunk_size."
        )

    cross_corr = correlate(
        forward - forward.mean(), backward - backward.mean(), mode="full", method="fft"
    )
    lags = np.arange(-len(forward) + 1, len(forward))
    pixel_shift = int(lags[np.argmax(cross_corr)])
    time_shift_s = pixel_shift * single_pixel_duration_nsync / sync_rate

    durations_s = marker_timing.durations / sync_rate
    periods_s = marker_timing.paired_intervals / sync_rate

    backward_aligned = np.roll(backward,pixel_shift)

    if verbose:
        print(f"Coarse forward/backward pixel offset: {pixel_shift}")
        print(f"Coarse shift [μs]: {1e6 * time_shift_s:.3f}")

    return xr.Dataset(
        {
            "forward": (("pixel",), forward),
            "backward": (("pixel",), backward),
            "backward_aligned":(("pixel",), backward_aligned),
            "durations": (("paired_interval"), marker_timing.durations),
            "periods": (("paired_interval"), marker_timing.paired_intervals),
            "durations_s": (("paired_interval"), durations_s),
            "periods_s": (("paired_interval"), periods_s),
            "pixel_shift": ((), pixel_shift),
            "time_shift_s": ((), time_shift_s),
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
    Estimate the optimal phase shift (as fraction of line duration) for backward lines
    in bidirectional scanning.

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
        best_shift: optimal shift, to add to both marker delays,
        scores: correlation amplitude for each test_shift,
        fit: values of the Gaussian fit at each fit_shift,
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

    scores = np.zeros_like(shifts)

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

        photon_count = ds.photon_count.values.astype(np.float32)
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
            scores[i] = 0.0
            if verbose:
                print(f"Shift {shift / sync_rate * 1e6:.2f} μs → no usable line pairs")
            continue

        # Subtract mean along each line (axis=1)
        fwd_vals = fwd_vals - fwd_vals.mean(axis=1, keepdims=True)
        bwd_vals = bwd_vals - bwd_vals.mean(axis=1, keepdims=True)

        # Compute dot products (correlation at lag zero)
        score = np.sum(fwd_vals * bwd_vals)

        scores[i] = score

        if verbose:
            print(f"Shift {shift / sync_rate * 1e6:.2f} μs → score {score:.2f}")

    fit_result = _fit_gaussian_peak(shifts, scores)
    if fit_result is None:
        best_shift = float(shifts[np.argmax(scores)])
        fit_shifts = np.full_like(scores, np.nan, dtype=float)
        fit = np.full_like(scores, np.nan, dtype=float)
    else:
        best_shift, fit_shifts, fit = fit_result
        best_shift = int(np.round(best_shift).item())

    if verbose:
        print(f"Best estimated shift: {best_shift / sync_rate * 1e6:.3f} μs")

    return xr.Dataset(
        {
            "best_shift": ((),best_shift),
            "scores": (("test_shift",),scores),
            "fit": (("fit_shift",),fit),
        },
        coords={
            "test_shift": shifts,
            "fit_shift": fit_shifts,
        }
    )
