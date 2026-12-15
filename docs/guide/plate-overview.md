# The plate overview

[Back to the guide index](README.md)

A **Plate overview** is a diagnostic picture. It shows one downsampled
thumbnail per **Well**, laid out in the shape of the **Plate**.

Use it to find problems at a glance. An acquisition problem and a biology
problem both show up as a **Well** that does not look like its neighbors.

The point of the overview is to see what was acquired. It shows every
**Well** that holds data, with no filter applied.

## 1. Make one from Python

```python runnable
from pyphenix import generate_plate_overview

written = generate_plate_overview(
    experiment_path=EXPERIMENT_PATH,
    output_dir=OUTPUT_DIR,
    well_px=80,
    verbose=False,
)
for path in sorted(written):
    print(path.name)
```

The call returns every file it wrote.

### The keyword arguments

Both positional arguments are required. Every keyword argument is optional.

| Argument | Default | What it does |
|---|---|---|
| `experiment_path` | required | The **Export** directory to read. |
| `output_dir` | required | The directory to write into. pyphenix creates it if it is absent. |
| `field` | `None` | The **Field choice**. See below. |
| `channels` | `None` | The **Channel** IDs to use. `None` uses every acquired **Channel**. |
| `timepoint` | `None` | One **Timepoint** to render. `None` uses the first. |
| `z_slices` | `None` | The **Z-planes** to load before the maximum projection. `None` loads all. |
| `well_px` | `300` | The size of one **Well** thumbnail, in pixels, on its longest side. |
| `contrast_limits` | `None` | A `{channel_id: (low, high)}` override. See below. |
| `apply_ffc` | `True` | Apply flat-field correction when profiles exist. |
| `scalebar_um` | `None` | The scale bar length in micrometers. `None` picks a round value. Must be positive. |
| `verbose` | `True` | Print progress and show a progress bar. |

A `contrast_limits` override applies to the **Channels** that you list. Every
other **Channel** keeps its computed **Plate-wide contrast limits**. pyphenix
computes the limits either way, because the **Sidecar** records them.

If `scalebar_um` is zero or negative, the call raises `ValueError`.

## 2. Make one from the widget

Open the `Save Plate Overview Figure` panel in the napari widget. The panel
carries the same arguments as the function. Select `Generate plate overview`,
then pick an output directory.

The [napari widget page](napari-widget.md) tours that panel.

## 3. Channel combos

A **Channel combo** is a non-empty subset of the selected **Channels**. The
call writes one PNG per **Channel combo**.

For N selected **Channels** it writes `2**N - 1` PNG files.

| Selected **Channels** | PNG files |
|---|---|
| 1 | 1 |
| 2 | 3 |
| 3 | 7 |
| 4 | 15 |

Two rules set the colors:

- A **Singleton** holds one **Channel**. It uses `viridis`.
- A **Merge** holds two or more **Channels**. Each **Channel** keeps its own
  colormap, and the **Channels** blend additively. This matches what the
  napari widget shows.

```python runnable
written = generate_plate_overview(
    experiment_path=EXPERIMENT_PATH,
    output_dir=OUTPUT_DIR,
    channels=[1, 3],
    well_px=80,
    verbose=False,
)
pngs = sorted(p.name for p in written if p.suffix == ".png")
print(len(pngs), "PNG files")
print(pngs)
```

Two **Channels** give three files: one **Singleton** each, and the **Merge**.

## 4. Plate-wide contrast limits

**Plate-wide contrast limits** are one intensity range per **Channel**. The
range is `[0, p99.5]`. pyphenix computes it once, across every acquired
**Well**, then renders every **Well** with that same range.

This is the reason the overview is worth reading. A per-**Well** range would
stretch every thumbnail to fill its own histogram, so a dim **Well** and a
bright **Well** would look the same. One shared range makes the difference
between **Wells** visible.

pyphenix computes the percentile on the downsampled, maximum-projected
pixels that it already holds for rendering. This keeps the run to one pass
over the data. The trade-off is that overview intensities are not directly
comparable to live napari intensities. [ADR
0001](../adr/0001-plate-wide-contrast-on-downsampled-pixels.md) records the
decision.

## 5. Field choice

The **Field choice** is the per-**Well** rule for what to render. pyphenix
applies one rule to every **Well** in the run.

| `field=` | What it renders |
|---|---|
| `None` (default) | The first **Field** of each **Well**. |
| an integer | That **Field** index, from each **Well**. |
| `'stitched'` | Every **Field** of each **Well**, stitched together. |

`'stitched'` gives a true picture of each **Well**, and costs the most to
render. The default is the fastest.

## 6. The Sidecar

One run writes one **Sidecar**: a JSON file named `<plate_id>_overview.json`.
It records what produced the pictures.

```python runnable
import json
from pathlib import Path

sidecar_path = next(Path(OUTPUT_DIR).glob("*_overview.json"))
sidecar = json.loads(sidecar_path.read_text())
for key in sorted(sidecar):
    print(key)
```

The **Sidecar** records:

- `plate_id`, `plate_layout`, and `source_name`, which identify the
  **Plate**. `source_name` is a directory name, never a full path.
- `parameters`, which holds every argument of the call.
- `plate_contrast_limits`, the computed **Plate-wide contrast limits**, one
  entry per **Channel**.
- `rendering_contrast_limits`, the limits that the renderer actually used.
  The two differ only when you pass a `contrast_limits` override.
- `channel_names` and `channel_colormaps`, the **Channel** table and the
  color each **Channel** was drawn in.
- `pixel_size_m` and `objective_magnification`, the physical scale of the
  source data.
- `um_per_thumb_pixel`, the physical scale of one thumbnail pixel. The scale
  bar is drawn from it.
- `output_files`, the name of every PNG that the run wrote.
- `pyphenix_version` and `plate_overview_version`, the two packages that
  produced the run.

```python runnable
print(sidecar["plate_id"])
print(sidecar["channel_colormaps"])
print(sidecar["plate_contrast_limits"])
print(sidecar["pyphenix_version"], sidecar["plate_overview_version"])
```

Keep the **Sidecar** with the PNG files. Without it, nobody can tell which
contrast limits produced the picture.

## 7. How to read the result

Look for a **Well** that breaks the pattern of its neighbors.

**A dim row.** One row that is darker than the rest points at the liquid
handling, not at the biology. A missed dispense, a stale reagent, or a plate
that sat on one side all give this pattern.

**A bright edge.** The outer **Wells** of a **Plate** evaporate faster than
the inner ones. Cells in them concentrate, round up, and read brighter. This
is the classic edge effect. Treat an edge **Well** with care, or leave the
outer ring out of the analysis.

**One black Well.** The acquisition skipped it, or the focus failed. Check
the **Well** in the widget before you read anything into it.

**A bright spot in one Well.** Debris, or a bubble. It inflates any mean that
you compute from that **Well**.

Read the **Singleton** pictures to judge one **Channel**. Read the **Merge**
to judge how the **Channels** sit together.

## Where the drawing happens

The drawing happens in
[plate-overview](https://github.com/ferrinm/plate-overview), a
vendor-neutral package. It knows nothing about the Opera Phenix.

pyphenix supplies the Phenix half: the **Plate facts** dict, and one method
that reads one **Well**. To render the same picture from another acquisition
format, use plate-overview directly.

## Next steps

- [Flat-field correction](flat-field-correction.md) explains the `apply_ffc`
  argument.
- [Run pyphenix headless](headless.md) puts this call in a batch job.
- [The napari widget](napari-widget.md) tours the panel that wraps it.
