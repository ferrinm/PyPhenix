"""Opera Phenix adapter for the plate overview renderer.

The renderer lives in the vendor-neutral ``plate_overview`` package.
This module binds it to the Phenix reader. It does three things:

- It builds the plate-level facts dict the renderer asks for.
- It satisfies the render port with one method that reads one well.
- It calls the renderer.

There is no drawing code here, on purpose. One renderer, shared by
every acquisition format, is the reason the renderer moved out.
Importable without napari.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from plate_overview import PlateFacts, render_plate_overview

from ._colormaps import channel_color
from ._reader import OperaPhenixReader

try:
    from ._version import version as __pyphenix_version__
except ImportError:
    __pyphenix_version__ = "unknown"

__all__ = ["generate_plate_overview"]


class _PhenixWellSource:
    """Reads one Phenix well at a time, for the renderer.

    Satisfies ``plate_overview.WellSource``. The renderer reads a well,
    downsamples it, and drops it before it reads the next one, so this
    class holds no pixels of its own.
    """

    def __init__(self, reader: OperaPhenixReader):
        self._reader = reader

    def read_well(
        self,
        *,
        row: int,
        column: int,
        field: Optional[int],
        stitch_fields: bool,
        timepoint: int,
        channels: List[int],
        z_slices: Optional[List[int]],
        apply_ffc: bool,
    ) -> np.ndarray:
        """Read one well and return it as ``(C, Z, Y, X)``."""
        data, _ = self._reader.read_data(
            row=row,
            column=column,
            field=field,
            stitch_fields=stitch_fields,
            timepoints=timepoint,
            channels=channels,
            z_slices=z_slices,
            apply_ffc=apply_ffc,
            verbose=False,
        )
        # read_data returns (T, C, Z, Y, X). One timepoint was asked
        # for, so T is 1.
        return data[0]


def _objective_magnification(meta) -> Optional[str]:
    """First objective magnification recorded against any channel."""
    for ch in meta.channels.values():
        if ch.get("objective_mag"):
            return ch["objective_mag"]
    return None


def _selected_channels(
    all_channels: List[int],
    channels: Optional[List[int]],
) -> List[int]:
    """Apply the renderer's channel-selection rule.

    The renderer applies this same rule to pick the channels it draws.
    The adapter repeats it because a channel's color falls back to its
    position in the selection, and the facts dict is built before the
    renderer runs.
    """
    if channels is None:
        return list(all_channels)
    return [c for c in channels if c in all_channels]


def _plate_facts(
    reader: OperaPhenixReader,
    experiment_path: Path,
    channels: Optional[List[int]],
) -> PlateFacts:
    """Normalize the reader's metadata into the render port's facts dict.

    Parameters
    ----------
    reader : OperaPhenixReader
        Reader opened on the experiment.
    experiment_path : Path
        Path the reader was opened on. Only its basename reaches the
        JSON sidecar.
    channels : list of int, optional
        Channel selection the caller passed. It decides which channels
        get a color.

    Returns
    -------
    PlateFacts
        Every required key of the render port, plus the optional
        objective magnification, channel colors, and source name.
    """
    meta = reader.metadata
    channel_names = {
        ch_id: meta.channels[ch_id]["name"] for ch_id in meta.channel_ids
    }
    selected = _selected_channels(list(meta.channel_ids), channels)
    channel_colors = {
        ch_id: channel_color(channel_names[ch_id], idx)
        for idx, ch_id in enumerate(selected)
    }
    return PlateFacts(
        plate_id=meta.plate_id,
        plate_rows=meta.plate_rows,
        plate_columns=meta.plate_columns,
        channel_ids=list(meta.channel_ids),
        channel_names=channel_names,
        timepoints=list(meta.timepoints),
        fields=list(meta.fields),
        well_field_map=dict(reader.well_field_map),
        # The reader records both of these as (height, width), which is
        # the order the port asks for.
        image_size=tuple(meta.image_size),
        pixel_size_m=tuple(meta.pixel_size),
        objective_magnification=_objective_magnification(meta),
        channel_colors=channel_colors,
        source_name=str(experiment_path),
    )


def generate_plate_overview(
    experiment_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    field: Optional[Union[int, str]] = None,
    channels: Optional[List[int]] = None,
    timepoint: Optional[int] = None,
    z_slices: Optional[Union[int, List[int]]] = None,
    well_px: int = 300,
    contrast_limits: Optional[Dict[int, Tuple[float, float]]] = None,
    apply_ffc: bool = True,
    scalebar_um: Optional[float] = None,
    verbose: bool = True,
) -> List[Path]:
    """Generate plate overview PNGs and a JSON sidecar.

    Produces one PNG per non-empty channel combo (``2**N - 1`` for N
    selected channels) plus a single JSON provenance sidecar. Every PNG
    shares one set of plate-wide per-channel contrast limits so wells
    are visually comparable.

    Parameters
    ----------
    experiment_path : str or Path
        Path to an Opera Phenix Harmony export directory.
    output_dir : str or Path
        Directory to write PNGs and JSON sidecar into (created if absent).
    field : int, ``'stitched'``, or ``None``, optional
        Per-well field-choice rule applied uniformly to every well.
        ``None`` (default) uses each well's first available field.
        ``'stitched'`` stitches all fields. An integer selects that field
        from each well.
    channels : list of int, optional
        Channel IDs to consider (the full combo set comes from this
        subset). ``None`` uses every acquired channel.
    timepoint : int, optional
        Single timepoint to render. ``None`` uses the first timepoint.
    z_slices : int, list of int, or None, optional
        Z planes to load before max-projecting. ``None`` loads all.
    well_px : int, default 300
        Per-well render size on the longest side, in pixels.
    contrast_limits : dict, optional
        Optional ``{channel_id: (lo, hi)}`` override. Channels not listed
        fall back to the computed plate-wide value. Passing this skips
        nothing computationally — limits are still computed for the
        sidecar — but the override is applied for rendering.
    apply_ffc : bool, default True
        Apply flat-field correction if profiles are present.
    scalebar_um : float, optional
        Scale-bar length in µm. ``None`` (default) picks a nice 1/2/5×10^k
        value covering ~25-50 % of one displayed field. Must be positive.
    verbose : bool, default True
        Print progress and show a ``tqdm`` progress bar.

    Returns
    -------
    list of Path
        Every file written (PNGs + the JSON sidecar).

    Notes
    -----
    The drawing is done by ``plate_overview.render_plate_overview``.
    This function supplies the Phenix half: the plate facts and one
    method that reads one well.
    """
    experiment_path = Path(experiment_path)

    # Checked here as well as in the renderer, so a bad value is
    # rejected before the reader parses the whole experiment index.
    if scalebar_um is not None and scalebar_um <= 0:
        raise ValueError(f"scalebar_um must be positive, got {scalebar_um}")

    reader = OperaPhenixReader(str(experiment_path), verbose=verbose)
    return render_plate_overview(
        _PhenixWellSource(reader),
        _plate_facts(reader, experiment_path, channels),
        output_dir,
        field=field,
        channels=channels,
        timepoint=timepoint,
        z_slices=z_slices,
        well_px=well_px,
        contrast_limits=contrast_limits,
        apply_ffc=apply_ffc,
        scalebar_um=scalebar_um,
        verbose=verbose,
        provenance={"pyphenix_version": __pyphenix_version__},
    )
