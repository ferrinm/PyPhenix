# Changelog

## Unreleased

### Added

- An OME-TIFF **Save** now writes `Channel/@Color`, so a reader that honours
  OME channel colours — napari-tiff, for one — restores the colormaps the
  viewer showed instead of falling back to greyscale. ([#30])

### Changed

- **The plate overview renderer moved out of pyphenix.** It now lives in
  [plate-overview](https://github.com/ferrinm/plate-overview), a
  vendor-neutral package, and pyphenix depends on release 0.1.0 of it.
  `generate_plate_overview()` is a Phenix adapter over that renderer: it
  builds the plate facts, it satisfies the render port with one method
  that reads one well, and it calls in. No colormap construction, no
  downsampling, no contrast computation, and no PNG composition is left
  in this repository. ([#33])
- The signature and the return value of `generate_plate_overview()` are
  unchanged, and the rendered PNGs are pixel-identical to the ones the
  old renderer produced. `tests/test_overview.py` pins that against
  golden images under `tests/data/golden`. ([#33])
- **Breaking:** the JSON sidecar no longer records `experiment_path`. It
  records `source_name`, the basename of the same path. A sidecar pasted
  into a public issue must not leak a filesystem layout, which is the
  rule plate-overview applies to every consumer. The sidecar also gained
  `plate_overview_version` beside the existing `pyphenix_version`. ([#33])
- The napari widget opens the Browse dialog when a path field is empty,
  instead of showing a "Please select..." warning. This covers the
  experiment path, the metadata CSV path and the save path. A path typed
  or pasted into the field is still used as before, and a cancelled
  dialog leaves the field untouched. ([#34])
- An OME-TIFF **Save** is now compressed with zlib (deflate). The result is
  lossless, and napari and Fiji both read it without `imagecodecs`. ([#30])

### Fixed

- **An OME-TIFF Save opens correctly in Fiji again.** Harmony reports an
  emission wavelength of 0 for Brightfield. OME types that attribute as
  `PositiveFloat`, so the 0 made the whole OME-XML schema-invalid,
  Bio-Formats abandoned the OME reader, and a two-channel plus Brightfield
  acquisition opened as one flat z-stack with the C/Z/T split lost. A value
  OME cannot carry is now omitted, and only from the channel that reports
  it — every real wavelength is still written. ([#30])
- The same `PositiveFloat` rule now guards `PhysicalSizeX`, `PhysicalSizeY`,
  `PhysicalSizeZ` and `TimeIncrement`. A zero was already dropped, but a
  negative value from a malformed `Index.xml` reached the file and
  invalidated it in exactly the way described above. ([#30])

### Internal

- CI action bumps: `pyvista/setup-headless-display-action` 5.0 to 5.2, and
  `hynek/build-and-inspect-python-package` 3.0.1 to 3.0.2. The installed
  package is unaffected. ([#37])

[#30]: https://github.com/ferrinm/PyPhenix/pull/30
[#33]: https://github.com/ferrinm/PyPhenix/issues/33
[#34]: https://github.com/ferrinm/PyPhenix/pull/34
[#37]: https://github.com/ferrinm/PyPhenix/pull/37

## 0.6.0 — 2026-09-01

### Added

- **Harmony V6 acquisitions are now readable.** The reader detects the OME-XML
  namespace from the file instead of assuming HarmonyV7, and accepts both
  `HarmonyV6` and `HarmonyV7`. An unrecognised version now raises the new
  `pyphenix.UnsupportedHarmonyVersionError` naming the version it found,
  rather than failing obscurely further along. ([#21])
- OME-TIFF **Saves** are now genuinely OME-TIFF. Previously the `ome-tiff`
  format wrote a plain multi-page TIFF — no OME-XML, `is_ome=False`, and
  unlabelled `QQQYX` axes. Saves now declare `TCZYX` axes and embed
  `PhysicalSizeX/Y/Z`, `TimeIncrement`, and per-channel `Name`,
  `ExcitationWavelength` and `EmissionWavelength`. Phenix provenance that OME
  has no standard field for (plate, well, fields, stitched, timepoint offsets)
  goes into the OME-XML image `Description`. ([#19])
- `tifffile` is now an explicit dependency. It was already arriving
  transitively via napari and scikit-image, so installs without the `[napari]`
  extra were relying on luck. ([#19])

### Changed

- **Breaking:** an OME-TIFF **Save** no longer writes a JSON sidecar beside
  itself. Every field it used to carry now lives inside the file. A numpy Save
  still writes one, because a bare `.npy` has nowhere to hold it — the
  asymmetry is deliberate and recorded in
  [ADR 0002](docs/adr/0002-ome-tiff-saves-are-self-describing.md). ([#19])
- **Breaking:** the napari reader no longer claims arbitrary files. Its
  `filename_patterns` was `['*']`, so pyphenix offered to open anything dropped
  onto the viewer; it is now empty, and the plugin only accepts directories —
  which is the only thing it could ever actually read. ([#23])
- The save file dialog filters on the format selected in the combo box instead
  of always offering `*.npy`. ([#19])
- Windows paths are handled correctly when constructing URLs on POSIX systems,
  via `PureWindowsPath`. ([#20])
- The plate overview scale bar label now says "well" rather than "field"; a
  stitched cell in the overview is a whole well.

### Removed

- The unused dummy writer inherited from the napari plugin template
  (`_writer.py`). It was never registered in `napari.yaml` and never exported,
  so nothing could have called it. ([#22])

### Fixed

- Saves are written by a single shared implementation (`pyphenix._save`) that
  both the reader and the napari widget delegate to, so the two can no longer
  drift apart. A third stale copy of the save logic (`_widget_backup.py`) was
  deleted. ([#19])

[#19]: https://github.com/ferrinm/PyPhenix/issues/19
[#20]: https://github.com/ferrinm/PyPhenix/pull/20
[#21]: https://github.com/ferrinm/PyPhenix/pull/21
[#22]: https://github.com/ferrinm/PyPhenix/pull/22
[#23]: https://github.com/ferrinm/PyPhenix/pull/23

## 0.5.0 — 2026-06-18

### Added

- **Stable public API.** `FFCProfile` and `FFCCoverageWarning` are now importable
  from the top-level `pyphenix` namespace (the latter also from `pyphenix.errors`).
  `OperaPhenixReader.apply_ffc`, `OperaPhenixReader.ffc_profiles`, and the new
  `OperaPhenixReader.ffc_correction_images` method are documented as part of the
  stable surface — see the "Public API" section of the README. ([#15])
- `OperaPhenixReader.ffc_correction_images(shape=None, channel_ids=None)` —
  returns per-channel `(Y, X)` float32 illumination tiles for chunk-wise FFC.
  Designed for amortising polynomial evaluation across many `dask.array`
  chunks. Channels without a real profile are omitted from the returned dict
  (callers should treat absence as "no correction for this channel"). Defaults
  to `metadata.image_size` and `metadata.channel_ids`. ([#15])
- `OperaPhenixReader.apply_ffc` gained a keyword-only `dtype="float32" |
  "uint16"` parameter. The default `"float32"` is bytewise-identical to the
  previous behaviour. `"uint16"` re-scales each corrected channel by
  `profile.mean` before clipping to `[0, 65535]`, rounding, and casting back
  to uint16 — useful when downstream storage must stay bounded. ([#15])

### Changed

- **Behaviour change:** `OperaPhenixReader.apply_ffc` now emits
  `pyphenix.FFCCoverageWarning` (once per call) when at least one requested
  channel lacks a real FFC profile and `ffc_profiles` is non-empty. The
  warning lists which channels are corrected vs. which are returned
  uncorrected and the reason for each gap. The reader stays silent in the
  fully-uncovered case (no FFC XML detected) and the fully-covered case.
  Existing callers — the napari widget and `generate_plate_overview` — will
  start surfacing this warning when an acquisition has partial FFC coverage.
  ([#15])

[#15]: https://github.com/ferrinm/PyPhenix/issues/15
