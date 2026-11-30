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
from .diagnostics import FirstFrameScan, analyze_markers, photons_per_sync_period
from .reader import TTTRReader
from .reconstructor import (
    ImageReconstructor,
    SegmentReconstructor,
    TraceReconstructor,
    estimate_tcspc_channels,
)
from .workflow import (
    estimate_bidirectional_prealign,
    estimate_bidirectional_shift,
    prescan_events,
    prescan_first_frame,
    reconstruct_image,
)

__all__ = [
    "DataQualityWarning",
    "FirstFrameScan",
    "FrameSyncWarning",
    "ImageReconstructor",
    "ScanConfig",
    "ScanConfigWarning",
    "SegmentReconstructor",
    "TTTRReader",
    "TraceReconstructor",
    "analyze_markers",
    "estimate_bidirectional_prealign",
    "estimate_bidirectional_shift",
    "estimate_tcspc_channels",
    "photons_per_sync_period",
    "prescan_events",
    "prescan_first_frame",
    "reconstruct_image",
]
