# pyphenix

A reader and napari widget for high-content microscopy data acquired on the
PerkinElmer/Revvity **Opera Phenix** and processed by its **Harmony** software.
This file captures the shared language used across the codebase, the napari
widget UI, and the wishlist features.

## Language

### Acquisition layout

**Plate**:
A multi-well container the acquisition was performed on, typically 96-well
(8 rows × 12 columns) or 384-well (16 × 24).
_Avoid_: dish, sample holder.

**Well**:
A single addressable position on the **Plate**, identified as `r{row:02d}c{col:02d}`
(e.g. `r02c03`). Rows are surfaced to humans as letters (A–H / A–P).
_Avoid_: site, position (these mean **Field**).

**Field**:
A single rectangular field-of-view captured at one X,Y position inside a
**Well**. Opera Phenix typically captures a grid of **Fields** per **Well**
(e.g. 25 fields = 5×5) which can be stitched.
_Avoid_: tile (overloaded), FOV (only fine in passing).

**Stitching**:
Combining all **Fields** of one **Well** into a single larger image using their
recorded stage coordinates. The opposite of "first-field" mode, which reads
only one **Field** per **Well**.

**Channel**:
A fluorescence acquisition (excitation/emission/exposure) — e.g. `DAPI`,
`Alexa 488`. Each **Channel** has a name, an integer ID, and a suggested
display colormap. The channel→colormap mapping is the single source of truth
shared by the napari widget and the plate overview.

**Z-plane** / **Z-slice**:
One depth slice in a Z-stack. Used interchangeably; **Z-slice** wins in API
parameter names (`z_slices=`).

**Timepoint**:
One time index in a time-series acquisition.

### Source data structure

**Export**:
A directory produced by Harmony's "Export" operation. Image files are TIFFs
under `Images/`. Metadata is in the index XML beside them. Harmony V6 and V7
name that file `Index.xml`. Harmony V5 names it `Index.idx.xml`. The reader
accepts `index.xml` as well, and picks the parser from the XML namespace
rather than from the filename. The primary input shape pyphenix reads.
_Avoid_: using for anything pyphenix writes out — that is a **Save**.

**Archive**:
An alternate Harmony output (`.kw.txt` + per-image files). Supported by the
reader; less common in practice.

**FFC (flat-field correction)**:
Per-**Channel** illumination-correction profile shipped alongside the acquisition.
When present and enabled, divides out the vignetting/gain pattern. On by default
in `read_data` and in the plate overview.

### Written output

**Save**:
A selected **Well** written out of pyphenix to a file the user chooses. The
OME-TIFF form is self-describing; the numpy form carries its metadata in a
**Sidecar**.
_Avoid_: export (that means the Harmony input directory).

**Sidecar**:
A JSON file written beside a primary output, holding metadata the primary file
cannot carry itself. Two exist: one per **Plate overview** run, and one per
numpy-format **Save**.

### Plate overview

The renderer lives in the vendor-neutral `plate-overview` package. pyphenix
supplies the Phenix half of it, so the terms below are shared with that
package. Two of them have a different name on each side of the boundary.

**Render port**:
The narrow interface `plate-overview` publishes for a consumer to satisfy.
It is two things: a **Plate facts** dict, and one method that reads one
**Well**. It is not a reader interface — it carries render-time facts only.

**Plate facts**:
The plate-level dict pyphenix builds from `OperaPhenixReader.metadata`.
`plate-overview` calls it `PlateFacts`.

**Adapter**:
`pyphenix._overview`. It builds the **Plate facts**, satisfies the **Render
port**, and calls the renderer. It draws nothing.
_Avoid_: renderer (that is the other package).

**Plate overview**:
A single diagnostic PNG showing a grid of downsampled **Well** thumbnails in
the layout of the **Plate**, used to spot acquisition or biology issues at a
glance. Generated as one PNG per **Channel combo**, written to a flat output
directory alongside a **Sidecar**.

**Channel combo**:
A non-empty subset of the acquired **Channels** rendered into one **Plate
overview** PNG. **Singletons** (one **Channel**) are colored with `viridis`;
**Merges** (two or more) use each **Channel**'s suggested colormap and additive
blending, matching what the napari widget shows.

**Plate-wide contrast limits**:
A per-**Channel** intensity display range `[0, p99.5]` computed once across
the downsampled, max-projected pixels of every acquired **Well**. Every
**Well** in every **Plate overview** is rendered with these identical limits,
so signal differences between wells are visually comparable.

**Field choice**:
The per-**Well** rule for what to render in the overview: a specific **Field**
index, `'stitched'`, or the default first **Field**. Applied uniformly to
every **Well** in the run.

## Relationships

- A **Plate** contains many **Wells**; a **Well** contains many **Fields**.
- A **Field** has many **Z-planes** × **Channels** × **Timepoints** (5-D `(T,C,Z,Y,X)`).
- A **Plate overview** is one PNG per **Channel combo** (so `2^N − 1` PNGs for
  N selected **Channels**) plus one **Sidecar**.
- **Plate-wide contrast limits** are computed once per overview run and shared
  by every **Channel combo** PNG in that run.
- The napari widget and the plate overview both consume the channel→colormap
  mapping from the same shared module — they must not duplicate it. The
  **Adapter** passes that mapping across the **Render port** as the
  `channel_colors` fact, so `plate-overview` never guesses a Phenix color.
- A **Well** reaches the renderer at full resolution. The renderer
  downsamples it. An **Adapter** that resamples first shifts the
  **Plate-wide contrast limits**, which is the divergence the split exists
  to prevent.

## Example dialogue

> **Dev:** "If I run the overview on a 6-channel plate with `channels=[1,4]`, how many PNGs do I get?"
> **Domain expert:** "Three — Ch1 alone in viridis, Ch4 alone in viridis, and a Ch1+Ch4 merge in their assigned colormaps. Plate-wide contrast is still computed per channel from the full set, then applied identically to every well."

> **Dev:** "Should the overview let users gray out wells filtered by the experimental metadata CSV?"
> **Domain expert:** "Not in v1. The point of the overview is to *see what was acquired*, not what you're going to analyze. If you've filtered wells, run the overview before the filter."

## Flagged ambiguities

- "Field" vs "tile" — both were used in the wishlist for what the napari
  widget calls a "tile" in side-by-side mode. Resolved: **Field** is always
  the acquisition unit; "tile" is only used for napari side-by-side viewer
  positioning.
- "Stitched" applies to **Field**-level combination only. The **Plate overview**
  grid is not "stitched" — it's a `matplotlib` grid of independent thumbnails.