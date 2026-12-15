# Downstream tools

[Back to the guide index](README.md)

pyphenix loads and inspects data. It does not segment. It does not track. It
does not measure objects.

napari plugins do that work. This page points at the plugins the maintainer
tested, and records what happened.

## How to find plugins

Two places list napari plugins:

- The [napari hub](https://napari-hub.org/) lists every published plugin,
  with a description and an install command.
- The plugin manager inside the bundled napari app installs a plugin for
  you. Open the `Plugins` menu, then `Install/Uninstall Plugins`.

Prefer the PyPI version of a plugin when the manager offers a choice.

## The compatibility table

The napari plugin ecosystem moves fast. A plugin that failed last month can
work today, and the reverse is just as true. Re-test any row that matters to
you before you trust it.

Every row below is one observation, on one machine. It is not a judgment on
the other project.

The rows come from the maintainer's workshop notes, last updated on
2026-03-30. The notes record a napari version for the first five rows only.
For every other row, the test date and the napari version are not recorded.
Nobody holds those values any more, so no later edit can recover them.

If you re-test a row, replace it. Record the date you tested, the napari
version, and what happened. A row with a date is worth far more than a row
without one.

| Plugin | napari version tested | Result | Observation |
|---|---|---|---|
| [napari-segment-blobs-and-things-with-membranes](https://napari-hub.org/plugins/napari-segment-blobs-and-things-with-membranes) | 0.7.0 | Works | Tested with napari 0.7.0 and the graphical installer. It works. The most useful of the four. |
| [napari-skimage](https://napari-hub.org/plugins/napari-skimage) | 0.7.0 | Works | Tested with napari 0.7.0 and the graphical installer. It works. |
| [napari-skimage-regionprops](https://napari-hub.org/plugins/napari-skimage-regionprops) | 0.7.0 | Works | Tested with napari 0.7.0 and the graphical installer. It works. |
| [napari-animation](https://napari.org/napari-animation/) | 0.7.0 | Works | Tested with napari 0.7.0 and the graphical installer. It works. |
| [devbio-napari](https://napari-hub.org/plugins/devbio-napari) | 0.5.6 | Works, pinned | Tested with napari 0.5.6. It works with the exact version set below, and not with a later napari. |
| [stardist-napari](https://napari-hub.org/plugins/stardist-napari) | Not recorded | Partial | Test date and napari version not recorded. It ran on 2-D data and on the plugin's own 3-D sample. It did not run on other 3-D data. |
| [cellpose-napari](https://napari-hub.org/plugins/cellpose-napari) | Not recorded | Did not run | Test date and napari version not recorded. It did not run. |
| [Allen segmenter](https://napari-hub.org/plugins/napari-allencell-segmenter) | Not recorded | Install failed | Test date and napari version not recorded. The install failed. |
| [napari-assistant](https://napari-hub.org/plugins/napari-assistant) | Not recorded | Install failed | Test date and napari version not recorded. The install failed. |
| [napari-ndev](https://napari-hub.org/plugins/napari-ndev) | Not recorded | Did not launch | Test date and napari version not recorded. A fresh environment and the project's own install instructions were both tried. It did not launch. |
| [segment-any-confocal-images](https://napari-hub.org/plugins/segment-any-confocal-images.html) | Not recorded | Did not run | Test date and napari version not recorded. It did not run. A scikit-image version conflict stopped it. |

## Known working plugins

Four plugins worked with napari 0.7.0, installed through the graphical
installer:

- **napari-segment-blobs-and-things-with-membranes** segments objects. It
  is the most useful of the four for Opera Phenix data.
- **napari-skimage** exposes scikit-image filters as napari operations.
- **napari-skimage-regionprops** measures labeled objects and writes a
  table.
- **napari-animation** records a movie from a napari viewer.

A normal workflow is: load a **Well** with pyphenix, segment it with
napari-segment-blobs-and-things-with-membranes, then measure the labels with
napari-skimage-regionprops.

## A pinned combination

devbio-napari bundles many analysis plugins at once. It works with one exact
version set, and not with others.

```bash
uv init --python 3.11
uv add napari[all]==0.5.6 devbio-napari pyphenix
```

Do not change the napari pin. devbio-napari did not work with a later napari
in testing.

## Make a movie

Use [napari-animation](https://napari.org/napari-animation/) to record a
movie from a napari viewer.

1. Load a **Well** with the pyphenix widget.
2. Open the napari-animation panel.
3. Set the viewer to the first position you want, then capture a key frame.
4. Move to the next position, then capture another key frame.
5. Select `Save Animation`.

A time series makes the clearest movie. Load every **Timepoint**, then step
the time slider between key frames.

## Before you report an incompatibility

A plugin that fails with pyphenix data usually fails for one of two reasons:

- **The array shape.** pyphenix gives napari one layer per **Channel**. Many
  plugins want a single 2-D or 3-D layer. Pick one **Channel**, and reduce
  the **Z-planes** to one with a maximum projection.
- **The dtype.** pyphenix returns uint16 by default, and float32 after
  flat-field correction. Some plugins accept one and not the other.

Try both before you open an issue against the plugin.

## Next steps

- [The napari widget](napari-widget.md) covers loading data into napari.
- [Scripting](scripting.md) gives you a numpy array for any Python tool.
- [Save your data](saving-data.md) writes an OME-TIFF for a tool outside
  napari.
