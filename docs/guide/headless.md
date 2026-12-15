# Run pyphenix headless

[Back to the guide index](README.md)

Headless means no screen. This page is for a shared server, a cluster job,
or a step inside an analysis pipeline.

Nothing on this page needs napari. Nothing on this page needs a display.

## 1. The minimal install

```
pip install pyphenix
```

This install brings in `numpy`, `Pillow`, `matplotlib`, `tqdm`, `tifffile`,
and `plate-overview`.

It does not bring in napari. It does not bring in Qt. It does not bring in
pandas.

Two things work in this install:

- `OperaPhenixReader`, the whole reader.
- `generate_plate_overview()`, the diagnostic picture of the **Plate**.

Only the widget needs the `napari` extra. If a cluster node has no display,
install the base package and nothing breaks.

## 2. A batch script over every Well

This script opens an **Export**, reads every **Well**, measures one number
per **Well**, and writes a result table.

```python runnable
import csv
from pathlib import Path

import numpy as np

from pyphenix import OperaPhenixReader

reader = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)

rows = []
for row, column in reader.get_available_wells():
    data, metadata = reader.read_data(
        row=row,
        column=column,
        channels=[1],
        verbose=False,
    )
    rows.append(
        {
            "well": metadata["well"],
            "mean_intensity": float(np.mean(data)),
            "max_intensity": int(np.max(data)),
        }
    )

output_path = Path(OUTPUT_DIR) / "results.csv"
with open(output_path, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["well", "mean_intensity", "max_intensity"])
    writer.writeheader()
    writer.writerows(rows)

print(output_path.read_text())
```

The script uses `csv` from the standard library, so it adds no dependency.
If pandas is already installed, `pandas.DataFrame(rows).to_csv(...)` does
the same job.

## 3. Memory control

One **Well** at full resolution, with every **Channel**, **Z-plane**, and
**Timepoint**, can be very large. A read that does not fit in memory kills
the job.

### Estimate the size before the read

pyphenix reads uint16, which is 2 bytes per pixel. The whole array is the
product of the five axes.

```python runnable
meta = reader.metadata
height, width = meta.image_size

n_timepoints = len(meta.timepoints)
n_channels = len(meta.channel_ids)
n_z = len(meta.planes)

pixels = n_timepoints * n_channels * n_z * height * width
gigabytes = pixels * 2 / 1024**3

print(f"full well: {n_timepoints} x {n_channels} x {n_z} x {height} x {width}")
print(f"estimated size: {gigabytes:.3f} GB")
```

Run this before the read. If the number is larger than the memory you have,
cut the read down.

A stitched read is larger again. It grows with the number of **Fields** in
the **Well**.

### Cut the read down

Three arguments restrict what pyphenix reads from disk. Each one accepts one
value or a list.

| Argument | What it limits |
|---|---|
| `channels=` | The **Channels** |
| `z_slices=` | The **Z-planes** |
| `timepoints=` | The **Timepoints** |

```python runnable
subset, _ = reader.read_data(
    row="A",
    column=1,
    channels=[1],
    z_slices=1,
    timepoints=1,
    verbose=False,
)
print(subset.shape)
print(f"{subset.nbytes / 1024:.1f} KB")
```

pyphenix opens only the files that the selection names. A smaller selection
is both a faster read and a smaller array.

Read one **Well** at a time in a loop. Do not collect every **Well** into
one list of arrays. Measure each **Well**, keep the number, and let the
pixels go.

## 4. Lazy loading

`lazy_loading=True` returns an array-like object instead of an array. It
reads a TIFF only when you index into it.

```python runnable
lazy, metadata = reader.read_data(
    row="A",
    column=1,
    lazy_loading=True,
    verbose=False,
)
print(lazy.shape, lazy.dtype)

plane = lazy[0, 0, 0]
print(plane.shape, plane.dtype)
```

Use it to open a large **Well** fast, and to look at a small part of it.

Indexing matches numpy. Integers, slices, `...`, `None`, index arrays, and
boolean masks all work.

### The cache

The object keeps the images it read, up to 100 of them. A second read of the
same image comes from memory.

```python runnable
print(lazy.get_cache_info())
```

`get_cache_info()` reports a dict:

- `cached_images` and `max_cache_size`, the state of the cache.
- `cache_hits` and `cache_misses`, how often a read was answered from
  memory.
- `hit_rate_percent`, the two above as a percentage.
- `missing_images`, the count of images the index declared but no file
  holds.

`clear_cache()` frees the memory and resets the counters.

```python runnable
lazy.clear_cache()
print(lazy.get_cache_info()["cached_images"])
```

### The two things lazy loading does not support

1. **Flat-field correction.** The reader turns FFC off and warns.
2. **Field stitching.** `stitch_fields=True` with `lazy_loading=True` raises
   `ValueError`.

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

For a measurement, use a normal read and keep FFC. Use lazy loading to look,
not to measure.

## 5. Quiet output

Pass `verbose=False` to keep the log readable. Both the constructor and
`read_data()` accept it.

```python runnable
quiet = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)
data, metadata = quiet.read_data(row="A", column=1, verbose=False)
print(data.shape)
```

`generate_plate_overview()` accepts `verbose=False` too. It also turns the
progress bar off, which matters in a log file that nobody watches live.

### Four messages still print

`verbose=False` does not silence pyphenix completely. Four messages still
reach stdout:

| Message | Where it comes from |
|---|---|
| `Detected directory format: Images/Index.xml` | Opening the reader |
| `Saved numpy array to: ...` | A numpy **Save** |
| `Saved metadata to: ...` | A numpy **Save** |
| `Cache cleared. Stats: ...` | `clear_cache()` |

A `metadata_only=True` read also prints
`### METADATA ONLY - No image data loaded ###`.

This is a known defect. It is tracked as [issue
#38](https://github.com/ferrinm/pyphenix/issues/38).

If your pipeline parses stdout, redirect it until that issue closes:

```python runnable
import contextlib
import io

captured = io.StringIO()
with contextlib.redirect_stdout(captured):
    silent = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)

print("captured:", captured.getvalue().strip())
```

## 6. A batch plate overview

`generate_plate_overview()` runs in a job script with no display.

```python runnable
from pyphenix import generate_plate_overview

written = generate_plate_overview(
    experiment_path=EXPERIMENT_PATH,
    output_dir=str(Path(OUTPUT_DIR) / "overview"),
    well_px=80,
    verbose=False,
)
print(len(written), "files written")
```

### The matplotlib backend

The renderer needs a non-interactive matplotlib backend. A backend that
looks for a display either fails on a cluster node or drags in a GUI
toolkit.

You do not have to set one. The renderer meets the requirement itself: it
builds its figure against the Agg canvas directly, and never touches
`pyplot`. Agg needs no display, and it holds no global figure registry to
leak.

You do not need `matplotlib.use("Agg")`. You do not need `MPLBACKEND` in the
job environment. Setting either one does no harm.

Set `verbose=False` in a job script. It turns off the progress bar, which
writes one line per update into a log file.

The [plate overview page](plate-overview.md) documents every argument.

## A complete job script

```python
"""Measure every Well of one Plate. Write one CSV and one overview."""

import csv
import sys
from pathlib import Path

import numpy as np

from pyphenix import OperaPhenixReader, generate_plate_overview

experiment_path = sys.argv[1]
output_dir = Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)

reader = OperaPhenixReader(experiment_path, verbose=False)

rows = []
for row, column in reader.get_available_wells():
    data, metadata = reader.read_data(
        row=row, column=column, channels=[1], verbose=False
    )
    rows.append({"well": metadata["well"], "mean": float(np.mean(data))})

with open(output_dir / "results.csv", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["well", "mean"])
    writer.writeheader()
    writer.writerows(rows)

generate_plate_overview(
    experiment_path=experiment_path,
    output_dir=output_dir / "overview",
    verbose=False,
)
```

Run it:

```
python measure_plate.py /path/to/experiment /path/to/output
```

## Next steps

- [Scripting](scripting.md) explains each reader call in depth.
- [Save your data](saving-data.md) writes a **Well** to a file.
- [Troubleshooting](troubleshooting.md) covers a read that ran out of
  memory.
