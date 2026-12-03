"""Reading and image reconstruction of PicoQuant T3 (.ptu) files.

The usual workflow::

    from tttrkit.ptuio import ScanConfig, TTTRReader, reconstruct_image

    reader = TTTRReader(path)
    config = ScanConfig(lines=512, pixels=512)
    ds = reconstruct_image(reader, config)

reconstruct_image checks the config against the first frame and fills in
the line duration (prescan_first_frame), then runs an ImageReconstructor
over all events (``reader.iter_events()``). Run these steps yourself to
process the chunks differently.

The steps run on a whole file are in :mod:`tttrkit.ptuio.workflow` (also
the estimation of acquisition parameters from the data), the checks of the
data in :mod:`tttrkit.ptuio.diagnostics` (also the whole-file checks for
data that does not reconstruct as expected: analyze_markers,
photons_per_sync_period), the per-chunk reconstruction in
:mod:`tttrkit.ptuio.reconstructor`, record decoding in
:mod:`tttrkit.ptuio.decoder`.
"""

from .config import (
    DataQualityWarning,
    FrameSyncWarning,
    ScanConfig,
    ScanConfigWarning,
)
from .diagnostics import (
    FirstFrameScan,
    analyze_markers,
    format_marker_analysis,
    photons_per_sync_period,
)
from .reader import TTTRReader
from .reconstructor import (
    ImageReconstructor,
    SegmentReconstructor,
    TraceReconstructor,
)
from .workflow import (
    ProgressCallback,
    bidirectional_profiles,
    estimate_bidirectional_prealign,
    estimate_bidirectional_shift,
    prescan_events,
    prescan_first_frame,
    reconstruct_image,
    reconstruct_trace,
)

__all__ = [
    "DataQualityWarning",
    "FirstFrameScan",
    "FrameSyncWarning",
    "ImageReconstructor",
    "ProgressCallback",
    "ScanConfig",
    "ScanConfigWarning",
    "SegmentReconstructor",
    "TTTRReader",
    "TraceReconstructor",
    "analyze_markers",
    "bidirectional_profiles",
    "estimate_bidirectional_prealign",
    "estimate_bidirectional_shift",
    "format_marker_analysis",
    "photons_per_sync_period",
    "prescan_events",
    "prescan_first_frame",
    "reconstruct_image",
    "reconstruct_trace",
]
