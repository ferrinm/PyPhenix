# Scripting

[Back to the guide index](README.md)

This page takes you from an **Export** directory to a numpy array. Each step
builds on the step before it.

Set `EXPERIMENT_PATH` to your own **Export** directory before you run these
examples:

```python
EXPERIMENT_PATH = "/path/to/experiment"
```

## 1. Open an Export

Construct `OperaPhenixReader` with a path.

```python runnable
from pyphenix import OperaPhenixReader

reader = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)
print(reader.metadata.plate_id)
```

`verbose=False` asks for a quiet reader. Leave it out to see a full report of
the **Plate** on the console.

## 2. Look at the metadata

`reader.metadata` holds what the index XML recorded. Nothing is read from
disk to answer these questions.

```python runnable
meta = reader.metadata

print("plate layout:", meta.plate_rows, "x", meta.plate_columns)
print("wells:       ", meta.wells)
print("fields:      ", meta.fields)
print("channels:    ", meta.channel_ids)
print("z-planes:    ", meta.planes)
print("timepoints:  ", meta.timepoints)
print("image size:  ", meta.image_size)
```

Each **Channel** carries a record of its own.

```python runnable
for channel_id, channel in reader.metadata.channels.items():
    print(channel_id, channel["name"], channel["excitation"], channel["emission"])
```

A Harmony V5 **Export** records the name only. Every other field reads as
`None`.

The **Plate** lists every **Well** that the layout contains. Only some of
them hold data. Ask the reader which ones do.

```python runnable
wells = reader.get_available_wells()
print(wells)
print(reader.well_has_data(1, 1))
```

`get_available_wells()` returns `(row, column)` pairs of integers. Both are
1-based.

To see the full report without reading any pixels, pass `metadata_only=True`.

```python runnable
data, metadata = reader.read_data(row="A", column=1, metadata_only=True)
print(data)
print(metadata["shape"]["dimensions"])
```

`data` is `None`. `metadata` is the same dict that a real read returns.

## 3. Read one Well

Call `read_data()` with a **Well**.

```python runnable
data, metadata = reader.read_data(row="A", column=1, verbose=False)
print(data.shape)
```

`row` accepts a letter or a number. These two calls read the same **Well**,
`D04`:

```python
data, metadata = reader.read_data(row="D", column=4)
data, metadata = reader.read_data(row=4, column=4)
```

Those two blocks are not run by the docs check. The **Plate** it checks
against holds four **Wells**, `A01` to `B02`, and has no `D04`.

If the **Well** you ask for holds no data, `read_data()` raises
`ValueError` and lists the **Wells** that do.

Two static methods convert between the two forms.

```python runnable
print(OperaPhenixReader.row_to_letter(4))
print(OperaPhenixReader.letter_to_row("D"))
```

## 4. Understand the return value

`read_data()` returns two things: the pixels, and a metadata dict.

The array axis order is always `(T, C, Z, Y, X)`:

| Axis | Meaning |
|---|---|
| `T` | **Timepoint** |
| `C` | **Channel** |
| `Z` | **Z-plane** |
| `Y` | Image row |
| `X` | Image column |

Every axis is present, even when its length is 1.

```python runnable
timepoints, channels, z_planes, height, width = data.shape
print(f"{timepoints} timepoints, {channels} channels, {z_planes} z-planes")
print(f"each image is {height} x {width} pixels")
print(data.dtype)
```

The metadata dict describes what was read.

```python runnable
print(metadata["plate_id"])
print(metadata["well"], metadata["well_numeric"])
print(metadata["shape"]["description"])
print(metadata["fields"], metadata["timepoints"], metadata["z_slices"])
print(metadata["stitched"])
```

It carries the physical scale. The pixel size is in meters.

```python runnable
pixel_size = metadata["pixel_size"]
print(pixel_size["x"] * 1e6, "µm per pixel in x")
print(pixel_size["y"] * 1e6, "µm per pixel in y")
print(metadata["z_step"], "meters between z-planes")
```

`z_step` is `None` when the acquisition has one **Z-plane**. pyphenix
reports no spacing rather than a spacing it never measured.

It carries the **Channel** table, in C-axis order.

```python runnable
for channel_id, channel in metadata["channels"].items():
    print(channel_id, channel["name"])
```

For a time series it also carries `timepoint_offsets`, `time_increment`, and
`time_unit`. The offsets are seconds from the start of the acquisition.

## 5. Read a subset

A full **Well** can be large. Three arguments cut the read down. Each one
accepts one value or a list.

```python runnable
subset, subset_metadata = reader.read_data(
    row="A",
    column=1,
    channels=[1, 2],
    z_slices=1,
    timepoints=1,
    verbose=False,
)
print(subset.shape)
```

pyphenix reads only the files that the selection names. A smaller selection
is a faster read and a smaller array.

The [headless page](headless.md) covers memory control in depth.

## 6. Stitch Fields

By default `read_data()` reads one **Field**: the first one of the **Well**.

To combine every **Field** of one **Well** into a single larger image, pass
`stitch_fields=True`. pyphenix places each **Field** by its recorded stage
coordinates.

```python runnable
stitched, stitched_metadata = reader.read_data(
    row="A",
    column=1,
    stitch_fields=True,
    verbose=False,
)
print(stitched.shape)
print(stitched_metadata["stitched"])
```

To read one other **Field** instead, pass `field=`. The argument is ignored
when you stitch.

## 7. Loop over Wells

`get_available_wells()` gives you the **Wells** that hold data. Loop over it
to measure the whole **Plate**.

```python runnable
import numpy as np

results = []
for row, column in reader.get_available_wells():
    well_data, well_metadata = reader.read_data(
        row=row,
        column=column,
        channels=[1],
        verbose=False,
    )
    results.append(
        {
            "well": well_metadata["well"],
            "mean_intensity": float(np.mean(well_data)),
        }
    )

for result in results:
    print(result["well"], round(result["mean_intensity"], 1))
```

One measurement per **Well** is the shape of most **Plate** analysis. Write
the list to a CSV, and the **Plate** is ready for statistics.

## 8. Carry the data forward

The returned array is an ordinary numpy array. Every numpy operation works
on it.

A maximum projection over Z collapses a Z-stack into one image per
**Channel**:

```python runnable
projected = data.max(axis=2)
print(data.shape, "->", projected.shape)
```

One **Channel** of one **Timepoint** is a 2-D image:

```python runnable
first_channel = data[0, 0, 0]
print(first_channel.shape, first_channel.dtype)
print("min", first_channel.min(), "max", first_channel.max())
```

## Lazy loading

`lazy_loading=True` returns an array-like object that reads a TIFF only when
you index into it. It is faster to open and lighter in memory.

Two rules limit it:

- Lazy loading turns flat-field correction off. pyphenix warns when it does.
- Lazy loading with `stitch_fields=True` raises `ValueError`.

```python runnable
try:
    reader.read_data(
        row="A",
        column=1,
        stitch_fields=True,
        lazy_loading=True,
        verbose=False,
    )
except ValueError as error:
    print(error)
```

The [headless page](headless.md) covers lazy loading and its cache.

## Next steps

- [Flat-field correction](flat-field-correction.md) explains what pyphenix
  corrects by default, and how to control it.
- [Save your data](saving-data.md) writes a **Well** to a file.
- [The plate overview](plate-overview.md) pictures the whole **Plate** at
  once.
- [Run pyphenix headless](headless.md) covers servers and batch jobs.
