import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pyphenix import generate_plate_overview


PHENIX_NS = "43B2A954-E3C3-47E1-B392-6635266B0DD3/HarmonyV7"

# Golden PNGs pin the rendered output against the mock plate. One
# singleton (the viridis path) and one merge (the additive path) cover
# both ways a cell is drawn. Regenerate with ``tests/make_goldens.py``.
GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden"
GOLDEN_WELL_PX = 80
GOLDEN_COMBOS = (
    "MOCK001_overview_ch1.png",
    "MOCK001_overview_merge_all.png",
)


def _add_text(parent, tag, text, **attrs):
    el = ET.SubElement(parent, tag, **attrs)
    el.text = str(text)
    return el


def _add_channel_entry(maps_el, ch_id: int, ch_name: str, img_size: int):
    entry = ET.SubElement(maps_el, "Entry", ChannelID=str(ch_id))
    _add_text(entry, "ChannelName", ch_name)
    _add_text(entry, "ImageType", "Signal")
    _add_text(entry, "ImageResolutionX", "3.0E-07", Unit="m")
    _add_text(entry, "ImageResolutionY", "3.0E-07", Unit="m")
    _add_text(entry, "ImageSizeX", img_size)
    _add_text(entry, "ImageSizeY", img_size)
    _add_text(entry, "MainExcitationWavelength", "405", Unit="nm")
    _add_text(entry, "MainEmissionWavelength", "456", Unit="nm")
    _add_text(entry, "ObjectiveMagnification", "40", Unit="")
    _add_text(entry, "ObjectiveNA", "1.1", Unit="")
    _add_text(entry, "ExposureTime", "0.1", Unit="s")


def _add_image_entry(images_el, row, col, ch_id, ch_name):
    image_id = f"{row:02d}{col:02d}K1F1P1R1"
    image = ET.SubElement(images_el, "Image", Version="1")
    _add_text(image, "id", image_id)
    _add_text(image, "State", "Ok")
    fname = f"r{row:02d}c{col:02d}f01p01-ch{ch_id}sk1fk1fl1.tiff"
    _add_text(image, "URL", fname)
    _add_text(image, "Row", row)
    _add_text(image, "Col", col)
    _add_text(image, "FieldID", "1")
    _add_text(image, "PlaneID", "1")
    _add_text(image, "TimepointID", "1")
    _add_text(image, "ChannelID", ch_id)
    _add_text(image, "PositionX", "0.0003", Unit="m")
    _add_text(image, "PositionY", "0.0003", Unit="m")
    _add_text(image, "PositionZ", "-2E-06", Unit="m")
    _add_text(image, "AbsPositionZ", "0.135", Unit="m")
    return fname


def build_mock_plate(tmp_path):
    """A 2×2 plate, every well populated, 3 channels, 1 field, 1 z, 1 tp.

    Image size is 60×60 so tests stay fast. The pixel values come from a
    seeded generator, so every call writes the same plate. The golden
    PNGs under ``tests/data/golden`` depend on that.
    """
    images_dir = tmp_path / "Images"
    images_dir.mkdir()

    img_size = 60
    plate_rows, plate_cols = 2, 2
    channels = [(1, "DAPI"), (2, "Alexa 488"), (3, "mCherry")]

    root = ET.Element("EvaluationInputData")
    root.set("xmlns", PHENIX_NS)
    root.set("Version", "2")
    _add_text(root, "User", "TEST")
    _add_text(root, "InstrumentType", "Phenix")

    plates = ET.SubElement(root, "Plates")
    plate = ET.SubElement(plates, "Plate")
    _add_text(plate, "PlateID", "MOCK001")
    _add_text(plate, "PlateRows", plate_rows)
    _add_text(plate, "PlateColumns", plate_cols)
    for r in range(1, plate_rows + 1):
        for c in range(1, plate_cols + 1):
            ET.SubElement(plate, "Well", id=f"{r:02d}{c:02d}")

    wells = ET.SubElement(root, "Wells")
    for r in range(1, plate_rows + 1):
        for c in range(1, plate_cols + 1):
            well = ET.SubElement(wells, "Well")
            _add_text(well, "id", f"{r:02d}{c:02d}")
            _add_text(well, "Row", r)
            _add_text(well, "Col", c)
            for ch_id, _ in channels:
                ET.SubElement(
                    well, "Image", id=f"{r:02d}{c:02d}K1F1P1R1"
                )

    maps = ET.SubElement(root, "Maps")
    map_elem = ET.SubElement(maps, "Map")
    for ch_id, ch_name in channels:
        _add_channel_entry(map_elem, ch_id, ch_name, img_size)

    images_el = ET.SubElement(root, "Images")
    rng = np.random.default_rng(42)
    for r in range(1, plate_rows + 1):
        for c in range(1, plate_cols + 1):
            for ch_id, ch_name in channels:
                fname = _add_image_entry(images_el, r, c, ch_id, ch_name)
                # Per-channel intensity scale so plate-wide contrast varies.
                scale = 200 + 800 * ch_id
                arr = rng.integers(
                    0, scale, (img_size, img_size), dtype=np.uint16
                )
                Image.fromarray(arr).save(images_dir / fname)

    tree = ET.ElementTree(root)
    tree.write(
        images_dir / "Index.xml", encoding="utf-8", xml_declaration=True
    )
    return tmp_path


@pytest.fixture
def mock_plate(tmp_path):
    """The mock plate, built into a temporary directory."""
    return build_mock_plate(tmp_path)


def test_writes_all_combos_and_sidecar(mock_plate, tmp_path):
    out = tmp_path / "overviews"
    written = generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )

    # 3 channels → 2^3 - 1 = 7 PNGs, plus one JSON sidecar.
    pngs = sorted(out.glob("*.png"))
    assert len(pngs) == 7
    sidecars = list(out.glob("*.json"))
    assert len(sidecars) == 1
    assert set(written) == set(pngs + sidecars)


def test_filename_conventions(mock_plate, tmp_path):
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )
    names = {p.name for p in out.glob("*.png")}
    # Singletons named ch{X}
    assert "MOCK001_overview_ch1.png" in names
    assert "MOCK001_overview_ch2.png" in names
    assert "MOCK001_overview_ch3.png" in names
    # Pairwise merges named with ch{X}+ch{Y}
    assert "MOCK001_overview_ch1+ch2.png" in names
    assert "MOCK001_overview_ch1+ch3.png" in names
    assert "MOCK001_overview_ch2+ch3.png" in names
    # Grand merge has special name
    assert "MOCK001_overview_merge_all.png" in names


def test_sidecar_contents(mock_plate, tmp_path):
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )
    sidecar = json.loads((out / "MOCK001_overview.json").read_text())
    assert sidecar["plate_id"] == "MOCK001"
    assert sidecar["plate_layout"] == {"rows": 2, "columns": 2}
    assert sidecar["parameters"]["well_px"] == 80
    assert sidecar["parameters"]["apply_ffc"] is True
    # All 3 channels show up with computed contrast.
    assert set(sidecar["plate_contrast_limits"]) == {"1", "2", "3"}
    for lo, hi in sidecar["plate_contrast_limits"].values():
        assert lo == 0.0
        assert hi > 0
    # Channel colormaps come from _colormaps.channel_color.
    assert sidecar["channel_colormaps"] == {
        "1": "cyan",
        "2": "green",
        "3": "magenta",
    }
    assert sidecar["channel_names"] == {
        "1": "DAPI",
        "2": "Alexa 488",
        "3": "mCherry",
    }
    assert sidecar["objective_magnification"] == "40"
    assert "pyphenix_version" in sidecar
    assert sidecar["pixel_size_m"][0] == pytest.approx(3.0e-7)


def test_sidecar_records_both_versions(mock_plate, tmp_path):
    """The sidecar names the adapter and the renderer that drew it."""
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )
    sidecar = json.loads((out / "MOCK001_overview.json").read_text())
    assert sidecar["pyphenix_version"]
    assert sidecar["plate_overview_version"]


def test_sidecar_records_a_name_not_a_path(mock_plate, tmp_path):
    """The sidecar must not leak the filesystem layout.

    Before the move, the sidecar wrote the whole ``experiment_path``.
    plate-overview records a basename under ``source_name`` instead, so
    a sidecar pasted into a public issue carries no directory tree.
    """
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )
    sidecar = json.loads((out / "MOCK001_overview.json").read_text())
    assert "experiment_path" not in sidecar
    assert sidecar["source_name"] == Path(mock_plate).name
    assert "/" not in sidecar["source_name"]


def test_channels_filter_limits_combos(mock_plate, tmp_path):
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        channels=[1, 3],
        well_px=80,
        verbose=False,
    )
    pngs = {p.name for p in out.glob("*.png")}
    # With 2 selected channels: 2^2 - 1 = 3 combos.
    assert pngs == {
        "MOCK001_overview_ch1.png",
        "MOCK001_overview_ch3.png",
        "MOCK001_overview_merge_all.png",
    }


def test_contrast_override_appears_in_sidecar(mock_plate, tmp_path):
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        contrast_limits={1: (10.0, 500.0)},
        verbose=False,
    )
    sidecar = json.loads((out / "MOCK001_overview.json").read_text())
    assert sidecar["rendering_contrast_limits"]["1"] == [10.0, 500.0]
    # Override is recorded under parameters too.
    assert sidecar["parameters"]["contrast_limits_override"] == {
        "1": [10.0, 500.0]
    }
    # Unoverridden channels keep computed plate-wide value.
    assert (
        sidecar["rendering_contrast_limits"]["2"]
        == sidecar["plate_contrast_limits"]["2"]
    )


def test_png_files_are_non_empty(mock_plate, tmp_path):
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )
    for p in out.glob("*.png"):
        # PNGs render to >5KB even for a 2x2 plate at 80px/well.
        assert p.stat().st_size > 5000, p


def test_overview_module_source_has_no_napari_import():
    import pyphenix._overview as overview_module
    src = Path(overview_module.__file__).read_text()
    for line in src.splitlines():
        stripped = line.split("#", 1)[0].strip()
        assert not stripped.startswith(
            ("import napari", "from napari")
        ), f"_overview.py must not import napari: {line!r}"


def test_overview_works_when_napari_is_blocked():
    # Headless-pipeline scenario: napari not installed. Run in a fresh
    # subprocess with a meta_path blocker, then import _overview directly
    # (skipping pyphenix.__init__, which conditionally imports the widget).
    import subprocess
    import textwrap

    script = textwrap.dedent(
        """
        import sys, importlib.util
        from pathlib import Path

        class _Block:
            def find_spec(self, name, path=None, target=None):
                if name == 'napari' or name.startswith('napari.'):
                    raise ImportError(f'blocked: {name}')
                return None

        sys.meta_path.insert(0, _Block())

        # Import _overview without triggering pyphenix/__init__.
        pkg_init = Path(sys.argv[1]) / 'pyphenix' / '__init__.py'
        spec = importlib.util.spec_from_file_location(
            'pyphenix', pkg_init,
            submodule_search_locations=[str(pkg_init.parent)],
        )
        # Build a stub package so relative imports inside _overview resolve.
        import types
        pkg = types.ModuleType('pyphenix')
        pkg.__path__ = [str(pkg_init.parent)]
        sys.modules['pyphenix'] = pkg

        from pyphenix import _overview
        assert hasattr(_overview, 'generate_plate_overview')
        print('ok')
        """
    )
    src_root = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-c", script, str(src_root)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )


# ── The adapter over plate-overview ───────────────────────────────────
# The label helpers, the colormaps, the downsampling and the figure
# composition now live in plate-overview, and are tested there. What
# pyphenix owns is the adapter: the facts it reports and the pixels it
# hands over.


def test_module_holds_no_renderer():
    """AC-1: pyphenix contains no rendering code of its own."""
    import pyphenix._overview as overview_module

    src = Path(overview_module.__file__).read_text()
    for banned in (
        "matplotlib",
        "LinearSegmentedColormap",
        "colormaps[",
        "percentile",
        "savefig",
        "add_axes",
        "imshow",
    ):
        assert banned not in src, (
            f"_overview.py must not render; found {banned!r}"
        )


def test_well_source_satisfies_the_render_port(mock_plate):
    """AC-4: the port is enough, with no Phenix-shaped addition."""
    from plate_overview import WellSource

    from pyphenix._overview import _PhenixWellSource
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    assert isinstance(_PhenixWellSource(reader), WellSource)


def test_plate_facts_report_the_mock_plate(mock_plate):
    from pyphenix._overview import _plate_facts
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    facts = _plate_facts(reader, Path(mock_plate), None)

    assert facts["plate_id"] == "MOCK001"
    assert facts["plate_rows"] == 2
    assert facts["plate_columns"] == 2
    assert facts["channel_ids"] == [1, 2, 3]
    assert facts["channel_names"] == {
        1: "DAPI",
        2: "Alexa 488",
        3: "mCherry",
    }
    assert facts["timepoints"] == [1]
    assert facts["fields"] == [1]
    assert facts["well_field_map"] == {
        (1, 1): [1],
        (1, 2): [1],
        (2, 1): [1],
        (2, 2): [1],
    }
    assert facts["image_size"] == (60, 60)
    assert facts["pixel_size_m"] == pytest.approx((3.0e-7, 3.0e-7))
    assert facts["objective_magnification"] == "40"
    assert facts["channel_colors"] == {1: "cyan", 2: "green", 3: "magenta"}


def test_plate_facts_cover_every_required_port_key(mock_plate):
    from plate_overview._port import _RequiredPlateFacts

    from pyphenix._overview import _plate_facts
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    facts = _plate_facts(reader, Path(mock_plate), None)
    assert set(_RequiredPlateFacts.__annotations__) <= set(facts)


def test_plate_facts_report_the_wells_the_reader_lists(mock_plate):
    """The renderer visits the keys of the well-field map."""
    from pyphenix._overview import _plate_facts
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    facts = _plate_facts(reader, Path(mock_plate), None)
    assert sorted(facts["well_field_map"]) == reader.get_available_wells()


def test_channel_colors_follow_the_selection(mock_plate):
    """A filtered run colors the channels it kept, and only those."""
    from pyphenix._overview import _plate_facts
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    facts = _plate_facts(reader, Path(mock_plate), [1, 3])
    assert facts["channel_colors"] == {1: "cyan", 3: "magenta"}


def test_read_well_returns_czyx(mock_plate):
    from pyphenix._overview import _PhenixWellSource
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    arr = _PhenixWellSource(reader).read_well(
        row=1,
        column=1,
        field=1,
        stitch_fields=False,
        timepoint=1,
        channels=[1, 3],
        z_slices=None,
        apply_ffc=True,
    )
    # (C, Z, Y, X) with C in the order that was asked for.
    assert arr.shape == (2, 1, 60, 60)

    expected, _ = reader.read_data(
        row=1,
        column=1,
        field=1,
        stitch_fields=False,
        timepoints=1,
        channels=[1, 3],
        z_slices=None,
        apply_ffc=True,
        verbose=False,
    )
    assert np.array_equal(arr, expected[0])


def test_read_well_gives_the_renderer_full_resolution_pixels(mock_plate):
    """The renderer downsamples. An adapter that resamples first shifts
    the plate contrast, so the array must arrive at full size."""
    from pyphenix._overview import _PhenixWellSource, _plate_facts
    from pyphenix._reader import OperaPhenixReader

    reader = OperaPhenixReader(str(mock_plate), verbose=False)
    facts = _plate_facts(reader, Path(mock_plate), None)
    arr = _PhenixWellSource(reader).read_well(
        row=1,
        column=1,
        field=1,
        stitch_fields=False,
        timepoint=1,
        channels=[1, 2, 3],
        z_slices=None,
        apply_ffc=True,
    )
    assert arr.shape[2:] == facts["image_size"]


@pytest.mark.parametrize("golden_name", GOLDEN_COMBOS)
def test_render_matches_golden(mock_plate, tmp_path, golden_name):
    """The rendered PNG is pixel-identical to the pre-move renderer.

    The goldens were produced before the renderer moved into
    ``plate-overview``. Consolidating on one renderer is the point of
    the move, so a pixel difference here is a failure, not a warning.

    Matplotlib rasterizes text differently between releases, so the
    comparison runs only against the version that wrote the goldens.
    """
    import matplotlib

    meta = json.loads((GOLDEN_DIR / "golden_meta.json").read_text())
    if matplotlib.__version__ != meta["matplotlib"]:
        pytest.skip(
            f"goldens were written with matplotlib {meta['matplotlib']}, "
            f"this environment has {matplotlib.__version__}"
        )

    matplotlib.use("Agg")
    out = tmp_path / "overviews"
    generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=meta["well_px"],
        verbose=False,
    )

    rendered = np.asarray(Image.open(out / golden_name).convert("RGBA"))
    golden = np.asarray(Image.open(GOLDEN_DIR / golden_name).convert("RGBA"))
    assert rendered.shape == golden.shape, (
        f"{golden_name}: rendered {rendered.shape}, golden {golden.shape}"
    )
    differing = int(np.count_nonzero(np.any(rendered != golden, axis=-1)))
    assert differing == 0, (
        f"{golden_name}: {differing} pixels differ from the golden"
    )


def test_empty_well_yields_blank_cell(mock_plate, tmp_path):
    # Delete one well's image files; the well drops out of the index but
    # the plate layout (and its row/col labels) should still render.
    images_dir = mock_plate / "Images"
    for f in images_dir.glob("r02c02*.tiff"):
        f.unlink()

    out = tmp_path / "overviews"
    written = generate_plate_overview(
        experiment_path=mock_plate,
        output_dir=out,
        well_px=80,
        verbose=False,
    )
    # Still produce all 7 PNGs + 1 sidecar; one well is just blank.
    assert sum(1 for p in written if p.suffix == ".png") == 7
