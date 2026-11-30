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
the estimation of acquisition parameters from the data and marker counts),
the per-chunk building blocks in :mod:`tttrkit.ptuio.reconstructor` and
:mod:`tttrkit.ptuio.diagnostics`, record decoding in
:mod:`tttrkit.ptuio.decoder`.
"""

from .config import (
    DataQualityWarning,
    FrameSyncWarning,
    ScanConfig,
    ScanConfigWarning,
)
from .diagnostics import FirstFrameScan
from .reader import TTTRReader
from .reconstructor import (
    ImageReconstructor,
    SegmentReconstructor,
    TraceReconstructor,
)
from .workflow import (
    analyze_markers,
    estimate_bidirectional_prealign,
    estimate_bidirectional_shift,
    estimate_tcspc_channels,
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
    "prescan_events",
    "prescan_first_frame",
    "reconstruct_image",
]
