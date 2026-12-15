# The napari widget

[Back to the guide index](README.md)

The widget loads one **Well** into napari, with the **Channels**,
**Z-planes**, and **Timepoints** you pick. It needs no Python.

![The widget docked beside the napari canvas](images/widget-whole-window.png)

The widget docks on the right. The canvas is in the middle. The napari
layer controls are on the left. One **Channel** becomes one napari layer.

> The pictures on this page come from a small synthetic **Plate**: 4
> **Wells**, 3 **Channels**, 1 **Field**, 1 **Z-plane**, 1 **Timepoint**.
> Your own **Plate** fills the lists with more entries. The controls are the
> same. Regenerate the pictures with `python
> tests/make_guide_screenshots.py`.

## Open the widget

There are three ways in. All three end in the same place.

### From the Plugins menu

1. Start napari.
2. Open the `Plugins` menu.
3. Select `Opera Phenix Data Loader`.

The widget opens empty. Point it at an **Export** with the
`Experiment Selection` panel.

### From Python

```python
from pyphenix import launch_viewer

viewer, widget = launch_viewer("/path/to/experiment")
```

`launch_viewer()` opens napari, docks the widget, and loads the **Export**
for you. It returns both objects, so a script can drive the widget.

To load a metadata CSV at the same time, pass it too:

```python
viewer, widget = launch_viewer(
    "/path/to/experiment",
    metadata_csv="/path/to/plate_metadata.csv",
)
```

If napari is missing, `launch_viewer()` raises `ImportError`. Read
[Troubleshooting](troubleshooting.md).

### By drag and drop

pyphenix registers a napari reader for an **Export** directory. Drag the
**Export** directory onto the napari window, and napari opens it.

Drag and drop uses the defaults: the first **Well**, every **Channel**,
every **Z-plane**, and every **Timepoint**. It gives you a fast look. Use
the widget when you want to choose.

## The panels

The panels run down the widget in the order below. Select a panel title to
collapse it, which is useful on a small screen.

### Experiment Selection

![The Experiment Selection panel](images/panel-experiment-selection.png)

1. Select `Browse`, and pick your **Export** directory.
2. Select `Load Experiment`.

The panel then reports the plate ID, the number of **Wells**, the number of
**Channels**, and whether the **Export** carries FFC profiles.

Every other panel stays disabled until the load succeeds.

If you select `Load Experiment` with an empty path, the browse dialog opens
for you.

### Experimental Metadata (optional)

![The Experimental Metadata panel](images/panel-experimental-metadata-optional.png)

This panel is optional. It loads a CSV of your own, and turns every column
into a filter.

1. Select `Browse`, and pick your CSV file.
2. Leave `Well column` blank to detect the well column automatically.
3. Select `Load Metadata CSV`.

A filter list appears for every column that is not the well column. Select
values in a filter, and the **Well** list drops to the **Wells** that match.

The `Well Selection` panel then shows the metadata of the selected **Well**
below the list.

If `Load Metadata CSV` reports an error, read [Prepare your
data](prepare-your-data.md) for the column rules.

### Well Selection

![The Well Selection panel](images/panel-well-selection.png)

Pick one **Well** from the list. The list holds every **Well** in the
**Plate** layout, or only the filtered ones if you loaded a metadata CSV.

**Wells** are listed in letter notation, for example `A01` and `B02`.

### Field Selection

![The Field Selection panel](images/panel-field-selection.png)

Pick one **Field**, or check `Stitch all fields`.

`Stitch all fields` combines every **Field** of the **Well** into one larger
image, by their recorded stage coordinates. The `Select Field` list goes
gray while the box is checked.

The list holds the **Fields** that the selected **Well** actually has. It
updates when you change **Well**.

### Timepoint Selection

![The Timepoint Selection panel](images/panel-timepoint-selection.png)

Pick one or more **Timepoints**. Use `Select All` and `Clear All` for the
whole list.

Hold `Shift` to pick a range. Hold `Ctrl` (`Cmd` on macOS) to add one entry.

Two or more **Timepoints** give napari a time slider.

### Channel Selection

![The Channel Selection panel](images/panel-channel-selection.png)

Pick one or more **Channels**. Every **Channel** is selected when the
experiment loads.

Each **Channel** becomes one napari layer, with its own colormap and
additive blending. The colormap comes from the **Channel** name, and
matches the one the [plate overview](plate-overview.md) uses.

### Z-slice Selection

![The Z-slice Selection panel](images/panel-z-slice-selection.png)

Pick one or more **Z-planes**. Every **Z-plane** is selected when the
experiment loads.

Two or more **Z-planes** give napari a Z slider, and let you switch to the
3D view.

### Visualization Mode

![The Visualization Mode panel](images/panel-visualization-mode.png)

This panel decides where the next `Visualize Data` puts the result.

| Mode | What happens |
|---|---|
| `Replace current view` | napari clears every layer, then shows the new selection. This is the default. |
| `Open in new window` | The current viewer stays untouched. A second napari window opens with the new selection. |
| `Add side-by-side` | The new selection is placed next to the data already loaded, in the same viewer. |

Use `Replace current view` to step through **Wells** one at a time.

Use `Open in new window` to compare two selections on two screens.

Use `Add side-by-side` to compare **Wells** in one view. pyphenix tiles each
new selection to the right of the last one.

`Tile gap (%)` sets the space between tiles, as a percentage of the image
width. It applies to `Add side-by-side` only. The default is 5.

`Reset Tiled Layout` clears the tiles and starts again from the left.

### Display Options

![The Display Options panel](images/panel-display-options.png)

**Apply flat field correction.** Divides out the per-**Channel**
illumination pattern. It is on by default. The box goes gray when the
**Export** carries no FFC profiles, as in the picture above. Read
[Flat-field correction](flat-field-correction.md).

**Use lazy loading.** Reads each image only when napari asks to show it.
A large **Well** then opens fast. Checking this box turns off both
`Apply flat field correction` and `Stitch all fields`, and grays them out.
The widget warns you when it does. Read [Run pyphenix
headless](headless.md).

**Show timepoint timestamp.** Draws the acquisition time of the current
**Timepoint** onto the canvas. Use it when you record a movie, so the
viewer can read the elapsed time.

### Save Options

![The Save Options panel](images/panel-save-options.png)

1. Select `Browse`, and pick an output path.
2. Pick `ome-tiff` or `numpy` in the `Save format` list.
3. Select `Save Current Data`.

`Save Current Data` stays disabled until you visualize a selection. It
writes what is loaded, not what is selected in the panels above.

Read [Save your data](saving-data.md) for the difference between the two
formats.

### Save Plate Overview Figure

![The Save Plate Overview Figure panel](images/panel-save-plate-overview-figure.png)

This panel renders a diagnostic picture of the whole **Plate**. It is
independent of the selection above it, and it carries its own copy of each
control.

Set the **Field**, the **Channels**, the **Timepoint**, and the
**Z-planes**. Set `Well render size (px)` for the size of one thumbnail.
Leave `Auto scale-bar length` checked to let pyphenix pick a round value.

Select `Generate plate overview`, then pick an output directory.

The run writes one PNG per **Channel combo**, plus one JSON **Sidecar**.
Read [The plate overview](plate-overview.md).

## Load the data

Select the green `Visualize Data` button at the bottom. It stays visible
while you scroll the panels.

## napari skills for your first day

The widget puts your data into napari. These four skills get you around it.

### Switch between the 2D view and the 3D view

Select the cube button at the bottom left of the window. It switches between
the 2D view and the 3D view.

In the 3D view, drag with the left mouse button to rotate. Scroll to zoom.

The 3D view needs two or more **Z-planes**. With one **Z-plane** there is
nothing to rotate.

### Use thick slicing

Thick slicing projects several **Z-planes** into the plane you are looking
at. It shows a cell that spans planes in one picture.

1. Select the arrow at the left of the Z slider to open the slider
   controls.
2. Drag the range handles to set how many planes to combine.
3. Set `projection mode` in the layer controls to `max`.

`max` is the usual choice for fluorescence. It keeps the brightest value
from each plane.

### Adjust a colormap and the contrast limits

Select a layer in the layer list. The layer controls at the top left then
apply to it.

**colormap** sets the color. pyphenix assigns one per **Channel** by name.
Change it freely. The change does not touch your data.

**contrast limits** is the two-handled slider. It sets which intensities map
to black and to white. pyphenix sets it to `[0, p99.5]` of the non-zero
pixels when it loads a layer.

- Drag the left handle right to darken the background.
- Drag the right handle left to brighten a dim signal.
- Select `once` for a fresh automatic range.

Contrast limits change the picture only. They never change the pixels, and
they do not reach a **Save**.

To compare two **Wells** by eye, set the same contrast limits on both. Or
use a [plate overview](plate-overview.md), which shares one range across
every **Well** for you.

### Read the scale bar and the physical pixel size

pyphenix turns the napari scale bar on, and labels it in micrometers. The
bar sits at the top left of the canvas.

The scale comes from the pixel size that Harmony recorded. pyphenix sets it
on each layer, so napari reports real distances rather than pixel counts.

To read the pixel size yourself:

```python
print(widget.reader.metadata.pixel_size)
```

The value is in meters. Multiply by `1e6` for micrometers.

If pyphenix warns with `DefaultPixelSizeWarning`, the scale bar is a guess.
Read [Troubleshooting](troubleshooting.md).

## Next steps

- [Scripting](scripting.md) does the same work from Python.
- [Save your data](saving-data.md) writes a **Well** to a file.
- [Downstream tools](downstream-tools.md) lists napari plugins that analyze
  what you loaded.
