# Changelog

## Unreleased

### Added

- **A user guide, at `docs/guide/`.** Ten pages written for an Opera
  Phenix user rather than for a developer: install, data preparation, a
  tour of every widget panel with a picture of each, scripting, the
  plate overview, flat-field correction, saving, headless use,
  troubleshooting, and downstream napari plugins. Plain Markdown, no
  site generator. ([#42], [#43], [#44], [#45], [#46], [#47], [#48],
  [#49], [#50], [#51])
- **A CI check that keeps the guide true.** `.github/scripts/check_guide.py`
  confirms that every relative link in the guide resolves to a file, and
  runs every fenced `python` block marked `runnable` against the
  synthetic **Plate** the test suite builds. A guide example that stops
  working now fails a pull request instead of going stale in silence.
  ([#42])
- `tests/make_guide_screenshots.py`, which regenerates the widget
  pictures in the guide. ([#45])
- **Harmony V5 exports are now readable.** Three things stopped them. V5
  names its index `Images/Index.idx.xml` and the reader looked only for
  `Index.xml`. The V5 namespace was not in the supported table. A V5
  `Maps/Map/Entry` holds a flat-field profile and no `ChannelName`, so
  `metadata.channels` came out empty while `metadata.channel_ids` filled
  from the images, and every caller that joined the two raised
  `KeyError`. V5 describes each **Channel** on its `Image` elements
  instead, and the reader now reads it from there: the name, both
  wavelengths, the exposure and the objective. `harmony_version`
  reports `HarmonyV5`. Checked against 59 V5 exports on the archive
  shares, which all open. ([#40])
- **A V5 **Export** now reports its own pixel size.** V5 records
  `ImageResolutionX` and `ImageResolutionY` on each `Image` element, and
  the reader used to miss them and take a hard-coded default of
  0.297 µm. Real V5 exports on the archive shares range from 0.095 µm to
  2.392 µm, so the default was wrong for almost all of them, by up to
  8x. A wrong pixel size reaches the scale bar of the viewer, the
  `PhysicalSize` of an OME-TIFF **Save**, and the **Stitching**
  geometry. ([#40])
- **A V5 **Stitching** run now applies the orientation matrix.** V5
  records `OrientationMatrix` on each `Image` element rather than
  against a Maps entry, so `metadata.orientation_matrix` came out None
  and the stitcher kept the raw stage positions. The result was
  mis-scaled, and not flipped in Y. ([#40])
- `pyphenix.DefaultPixelSizeWarning`, emitted when an index XML records no
  image resolution. The reader has always fallen back to a hard-coded
  pixel size in that case, which is the value of a 40x objective and is
  wrong for every other magnification. It reached the scale bar of the
  viewer and the `PhysicalSize` of an OME-TIFF **Save** with nothing to
  mark it as a guess. No **Export** checked takes that path any more,
  and an **Export** that does now says so. ([#40])
- An OME-TIFF **Save** now writes `Channel/@Color`, so a reader that honours
  OME channel colours — napari-tiff, for one — restores the colormaps the
  viewer showed instead of falling back to greyscale. ([#30])
- `pyphenix.MissingImageWarning`, emitted the first time a lazy read finds an
  image the experiment declares but has no file for. Those pixels read as
  zero, which is indistinguishable from a genuinely black field, so a
  partial acquisition used to open silently and look complete. The eager
  path already reported its gaps. ([#35])

### Changed

- **The README is now a landing page.** The long install prose and the
  `generate_plate_overview()` parameter block moved into the guide, which
  covers both in more depth. The README keeps the badges, a
  shortest-path install, a link to each guide page, and the Public API
  section, which is unchanged. The duplicate link definitions at the
  bottom of the file are gone. ([#52])
- **Breaking: indexing a lazy array now follows numpy semantics.** Pass
  `lazy_loading=True` to `read_data` and the array it returns answers a key
  the way the equivalent numpy array would — the same shape, the same
  dropped and added axes, the same array-or-scalar result, and the same
  exception text when the key is invalid. Many keys return something
  different from before, because the old behaviour was inconsistent rather
  than documented. Code that worked around the old answers needs rechecking;
  code that assumed numpy rules did not work before and does now. ([#35])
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

- A lazy read no longer reopens the same TIFF once per repeat. A key that
  names an image more than once — `a[np.repeat(timepoints, 3)]`, or a fancy
  index that revisits a timepoint — opened it once per occurrence whenever
  the read was too wide for the cache to absorb, costing three times the
  disk traffic on a long timelapse. ([#35])
- Cache eviction no longer races. `popitem` could raise `KeyError` out of a
  napari worker thread when concurrent reads emptied the cache between the
  size check and the eviction. ([#35])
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

- The napari plugin is now offered for a V5 **Export** directory.
  `napari_get_reader` tested for `Images/Index.xml` by name and returned
  nothing for a V5 directory, so napari did not list the plugin. It now
  shares one index-file search with the reader. ([#40])
- The dataset overview no longer prints `excitation: None nm` for a
  channel whose index XML records no wavelength. It prints the fields
  the export records and omits the rest. ([#40])

### Internal

- CI action bumps: `pyvista/setup-headless-display-action` 5.0 to 5.2, and
  `hynek/build-and-inspect-python-package` 3.0.1 to 3.0.2. The installed
  package is unaffected. ([#37])
- A new workflow, `rerun-dropped-jobs.yml`, re-runs a test run that lost a
  job to the GitHub queue. Such a job holds no runner, runs no step, and ends
  as `cancelled`, which turned the whole run red. The re-run happens only
  when every failure is such a job, so a real test failure still stays red,
  and a cap of three attempts stops a repeated drop from looping. The
  installed package is unaffected. ([#54])

[#30]: https://github.com/ferrinm/PyPhenix/pull/30
[#33]: https://github.com/ferrinm/PyPhenix/issues/33
[#34]: https://github.com/ferrinm/PyPhenix/pull/34
[#35]: https://github.com/ferrinm/PyPhenix/pull/35
[#37]: https://github.com/ferrinm/PyPhenix/pull/37
[#40]: https://github.com/ferrinm/PyPhenix/issues/40
[#42]: https://github.com/ferrinm/PyPhenix/issues/42
[#43]: https://github.com/ferrinm/PyPhenix/issues/43
[#44]: https://github.com/ferrinm/PyPhenix/issues/44
[#45]: https://github.com/ferrinm/PyPhenix/issues/45
[#46]: https://github.com/ferrinm/PyPhenix/issues/46
[#47]: https://github.com/ferrinm/PyPhenix/issues/47
[#48]: https://github.com/ferrinm/PyPhenix/issues/48
[#49]: https://github.com/ferrinm/PyPhenix/issues/49
[#50]: https://github.com/ferrinm/PyPhenix/issues/50
[#51]: https://github.com/ferrinm/PyPhenix/issues/51
[#52]: https://github.com/ferrinm/PyPhenix/issues/52
[#54]: https://github.com/ferrinm/PyPhenix/issues/54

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
