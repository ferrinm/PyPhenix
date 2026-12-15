# pyphenix

[![License GNU GPL v3.0](https://img.shields.io/pypi/l/pyphenix.svg?color=green)](https://github.com/ferrinm/pyphenix/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/pyphenix.svg?color=green)](https://pypi.org/project/pyphenix)
[![Python Version](https://img.shields.io/pypi/pyversions/pyphenix.svg?color=green)](https://python.org)
[![tests](https://github.com/ferrinm/pyphenix/workflows/tests/badge.svg)](https://github.com/ferrinm/pyphenix/actions)
[![codecov](https://codecov.io/gh/ferrinm/pyphenix/branch/main/graph/badge.svg)](https://codecov.io/gh/ferrinm/pyphenix)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/pyphenix)](https://napari-hub.org/plugins/pyphenix)
[![npe2](https://img.shields.io/badge/plugin-npe2-blue?link=https://napari.org/stable/plugins/index.html)](https://napari.org/stable/plugins/index.html)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-purple.json)](https://github.com/copier-org/copier)

A reader and a napari widget for high-content microscopy data. pyphenix
reads data acquired on the Revvity Opera Phenix and processed by its
Harmony software. Use the reader in a script, on a server, or in a
pipeline. Use the widget to look at a plate without writing Python.

## Installation

```
pip install pyphenix             # the reader only
pip install "pyphenix[napari]"   # the reader and the napari widget
```

To install without a command prompt, use the plugin manager inside the
bundled napari app. The [installation page](docs/guide/installation.md)
covers every route, including the development version.

## Start here

The [user guide](docs/guide/README.md) is written for an Opera Phenix user.

1. [Install pyphenix](docs/guide/installation.md)
2. [Prepare your data](docs/guide/prepare-your-data.md)
3. [The napari widget](docs/guide/napari-widget.md)
4. [Scripting](docs/guide/scripting.md)
5. [The plate overview](docs/guide/plate-overview.md)
6. [Flat-field correction](docs/guide/flat-field-correction.md)
7. [Save your data](docs/guide/saving-data.md)
8. [Run pyphenix headless](docs/guide/headless.md)
9. [Troubleshooting](docs/guide/troubleshooting.md)
10. [Downstream tools](docs/guide/downstream-tools.md)

## Public API

The following names are part of pyphenix's stable public surface — signatures
and return semantics will not shift between minor versions.

Top-level (`from pyphenix import …`):

- `OperaPhenixReader` — the reader class.
- `FFCProfile` — flat-field correction profile container.
  Stable members: `has_correction()`, `generate_correction_image((Y, X))`,
  `channel_id`, `character`, `mean`, `quality`, `profile_type`.
- `FFCCoverageWarning` — emitted on partial FFC coverage
  (also importable from `pyphenix.errors`).
- `generate_plate_overview()` — plate overview PNG generator.
- `launch_viewer()`, `napari_get_reader()` — napari entry points.

`OperaPhenixReader` methods that are part of the stable surface:

- `apply_ffc(data, channel_ids, apply=True, verbose=True, *, dtype="float32" | "uint16")`
  — apply flat-field correction to a `(T, C, Z, Y, X)` array. Returns float32
  by default; `dtype="uint16"` re-scales each channel by `profile.mean` then
  clips/rounds/casts to uint16.
- `ffc_correction_images(shape=None, channel_ids=None) -> dict[int, np.ndarray]`
  — return per-channel illumination tiles (float32, shape `(Y, X)`) for
  chunk-wise FFC. Channels without a real profile are omitted from the dict.
  Defaults: `shape = metadata.image_size`, `channel_ids = metadata.channel_ids`.
- `ffc_profiles: dict[int, FFCProfile]` — per-channel correction profiles
  loaded from the FFC XML (empty dict if no FFC data is present).

Both `apply_ffc` and `ffc_correction_images` emit `FFCCoverageWarning` once
per call when at least one requested channel lacks a real profile and
`ffc_profiles` is non-empty.

## Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

## License

Distributed under the terms of the [GNU GPL v3.0] license,
"pyphenix" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[GNU GPL v3.0]: http://www.gnu.org/licenses/gpl-3.0.txt
[file an issue]: https://github.com/ferrinm/pyphenix/issues
[tox]: https://tox.readthedocs.io/en/latest/
