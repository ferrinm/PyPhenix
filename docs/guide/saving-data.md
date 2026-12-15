# Save your data

[Back to the guide index](README.md)

A **Save** is what pyphenix writes. An **Export** is what Harmony writes and
pyphenix reads. The two words are not interchangeable. This page is about a
**Save**.

Use a **Save** to take one selected **Well** out of pyphenix, with the
**Channels**, **Z-planes**, and **Timepoints** that you chose.

## 1. The two formats

pyphenix writes two formats: `'ome-tiff'` and `'numpy'`.

| | `'ome-tiff'` | `'numpy'` |
|---|---|---|
| Files written | One `.ome.tiff` | One `.npy` plus one `.json` **Sidecar** |
| Carries its own metadata | Yes | No. The **Sidecar** carries it. |
| Opens in Fiji, QuPath, Bio-Formats | Yes | No |
| Reload speed in Python | Slower | Faster |
| Compressed | Yes, with lossless zlib | No |

### The rule for choosing

Pick `'ome-tiff'` if the file leaves Python. It is self-describing. Any tool
that reads OME-TIFF gets the pixel size, the **Channel** names, and the
T/C/Z structure from the file itself.

Pick `'numpy'` if the file stays in your own pipeline. It reloads faster,
and `np.load` needs no extra library.

A **Save** that stops being self-describing the moment somebody copies it
defeats the reason to choose OME-TIFF. [ADR
0002](../adr/0002-ome-tiff-saves-are-self-describing.md) records that
decision, and the reason the numpy format keeps its **Sidecar**.

## 2. How to save from Python

Pass `output_file` and `output_format` to `read_data()`. pyphenix reads the
**Well** and writes it in one call.

```python runnable
from pathlib import Path

from pyphenix import OperaPhenixReader

reader = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)

data, metadata = reader.read_data(
    row="A",
    column=1,
    output_file=str(Path(OUTPUT_DIR) / "well_A01"),
    output_format="ome-tiff",
    verbose=False,
)
print(sorted(p.name for p in Path(OUTPUT_DIR).iterdir()))
```

You do not need the extension. pyphenix normalizes the name to end in
`.ome.tiff`. `well_A01`, `well_A01.tiff`, and `well_A01.ome.tiff` all write
one file.

The numpy format works the same way:

```python runnable
data, metadata = reader.read_data(
    row="A",
    column=2,
    output_file=str(Path(OUTPUT_DIR) / "well_A02.npy"),
    output_format="numpy",
    verbose=False,
)
print(sorted(p.name for p in Path(OUTPUT_DIR).iterdir()))
```

Note the two files. The `.npy` holds the pixels. The `.json` holds the
metadata.

## 3. How to save from the widget

Open the `Save Options` panel in the napari widget.

1. Select `Browse`, and pick an output path.
2. Select the format in the `Save format` list.
3. Select `Save Current Data`.

The button stays disabled until you visualize a selection. The widget writes
through the same code as the Python call, so the two cannot drift.

The [napari widget page](napari-widget.md) tours that panel.

## 4. What the OME-TIFF carries

pyphenix writes these standard OME fields:

| OME field | Source |
|---|---|
| `PhysicalSizeX`, `PhysicalSizeY` | The pixel size, converted to micrometers |
| `PhysicalSizeZ` | The Z step, converted to micrometers |
| `TimeIncrement` | The mean time between **Timepoints** |
| `Channel/Name` | The **Channel** name |
| `Channel/Color` | The display color that pyphenix assigns |
| `Channel/ExcitationWavelength` | The excitation, in nm |
| `Channel/EmissionWavelength` | The emission, in nm |
| `Image/Name` | The plate ID and the **Well** |
| `axes` | `TCZYX` |

pyphenix writes a field only when it has a positive value for it. OME types
six of these as `PositiveFloat`, so a zero cannot be written. Harmony
reports an emission of 0 for Brightfield, so a Brightfield **Channel** keeps
its excitation and loses its emission. A single invalid value would make the
whole file fall back to a plain TIFF stack, which costs far more.

A single-plane acquisition has no Z step. pyphenix then writes no
`PhysicalSizeZ`, rather than a spacing the acquisition never had.

The Phenix facts that OME has no standard home for go into the OME-XML image
description, as JSON:

- `plate_id` and `plate_layout`
- `well` and `well_numeric`
- `fields`
- `timepoints` and `timepoint_offsets`
- `z_slices`
- `time_unit`
- `stitched`

An OME-TIFF **Save** gets no **Sidecar**. Everything is inside the file.

## 5. What the Sidecar carries

A numpy **Save** writes a `.json` **Sidecar** beside the `.npy`. It holds the
whole metadata dict that `read_data()` returned.

```python runnable
import json

sidecar = json.loads((Path(OUTPUT_DIR) / "well_A02.json").read_text())
for key in sorted(sidecar):
    print(key)
```

The fields are:

- `plate_id` and `plate_layout`, which identify the **Plate**.
- `well` and `well_numeric`, the **Well** in both notations.
- `shape`, with the `(T, C, Z, Y, X)` dimensions and a description of the
  axis order.
- `fields`, the **Fields** that were read.
- `timepoints`, `timepoint_offsets`, `time_increment`, and `time_unit`.
- `channels`, the **Channel** table, in C-axis order.
- `z_slices`, the **Z-planes** that were read.
- `pixel_size`, with `x`, `y`, and the unit. The unit is meters.
- `z_step`, in meters, or `null` for a single-plane acquisition.
- `stitched`, which says whether the **Fields** were combined.

Keep the `.json` with the `.npy`. Without it, the array has no scale and no
**Channel** names.

## 6. How to reload a Save

### Reload an OME-TIFF

```python runnable
import tifffile

with tifffile.TiffFile(Path(OUTPUT_DIR) / "well_A01.ome.tiff") as handle:
    reloaded = handle.asarray()
    ome_xml = handle.ome_metadata

print(reloaded.shape, reloaded.dtype)
print("PhysicalSizeX" in ome_xml)
```

tifffile squeezes an axis of length 1 out of the stored array. The OME-XML
keeps `SizeT`, `SizeC`, and `SizeZ`, so the true shape is never lost. Read
the XML if you need to restore the 5-D form.

### Reload a numpy Save

```python runnable
import numpy as np

reloaded = np.load(Path(OUTPUT_DIR) / "well_A02.npy")
print(reloaded.shape, reloaded.dtype)
```

The numpy form keeps all five axes.

Read the **Sidecar** back for the scale and the **Channel** names:

```python runnable
sidecar = json.loads((Path(OUTPUT_DIR) / "well_A02.json").read_text())

print("well:      ", sidecar["well"])
print("axis order:", sidecar["shape"]["description"])
print("pixel size:", sidecar["pixel_size"]["x"] * 1e6, "µm")
for channel_id, channel in sidecar["channels"].items():
    print("channel", channel_id, channel["name"])
```

The **Sidecar** keys are strings, because JSON has no integer key. The
**Channel** IDs come back as `"1"`, not `1`.

## Next steps

- [Scripting](scripting.md) covers the read that feeds a **Save**.
- [The plate overview](plate-overview.md) writes a different kind of output.
- [Run pyphenix headless](headless.md) saves in a batch job.
