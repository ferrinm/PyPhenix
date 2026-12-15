"""Regenerate the napari widget screenshots used by the user guide.

The pictures in ``docs/guide/napari-widget.md`` come from this script. It
builds the same synthetic **Plate** the tests use, loads it into the
widget, and grabs one picture per panel plus one of the whole window.

Run it when the widget layout changes on purpose. Record the reason in the
commit message, and ask the maintainer to look at the result. A screenshot
is the one thing in the guide that no CI check can verify.

Usage::

    python tests/make_guide_screenshots.py

A note on the Qt platform. Qt's ``offscreen`` platform has no OpenGL on
macOS, so ``viewer.screenshot()`` segfaults under it. This script uses the
native platform with ``show=False`` instead, which renders the same picture
without putting a window on screen. On Linux CI, set ``QT_QPA_PLATFORM`` to
``offscreen`` before you run it.
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_overview import build_mock_plate  # noqa: E402

IMAGE_DIR = Path(__file__).resolve().parents[1] / "docs" / "guide" / "images"

# A panel grab narrower than this is a layout that never settled.
MIN_PANEL_WIDTH = 120

# Wide enough that no panel title is clipped in the window picture.
DOCK_WIDTH = 480

# A picture with fewer distinct colors than this is blank.
MIN_COLORS = 8


def _slug(title: str) -> str:
    """Turn a panel title into a file name."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower())
    return slug.strip("-")


def _check_readable(path: Path) -> None:
    """Fail loudly if a written picture is blank.

    The guide must not ship a picture that renders as a gray rectangle.
    """
    pixels = np.asarray(Image.open(path).convert("RGB"))
    colors = len(np.unique(pixels.reshape(-1, 3), axis=0))
    if colors < MIN_COLORS:
        raise SystemExit(
            f"{path.name} holds {colors} distinct colors, which is blank. "
            f"Offscreen capture did not produce a readable image."
        )
    print(
        f"  {path.name}  {pixels.shape[1]}x{pixels.shape[0]}  {colors} colors"
    )


def _grab_panels(widget) -> int:
    """Write one picture per collapsible panel. Return how many."""
    from pyphenix._widget import CollapsibleSection

    written = 0
    for section in widget.findChildren(CollapsibleSection):
        title = section.title_label.text()
        if not title:
            continue
        pixmap = section.grab()
        if pixmap.width() < MIN_PANEL_WIDTH:
            raise SystemExit(
                f"Panel {title!r} grabbed at {pixmap.width()} px wide. "
                f"The layout never settled."
            )
        path = IMAGE_DIR / f"panel-{_slug(title)}.png"
        pixmap.save(str(path), "PNG")
        _check_readable(path)
        written += 1
    return written


def main() -> None:
    import napari

    from pyphenix._widget import PhenixDataLoaderWidget

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        export_dir = Path(tmp) / "MOCK001"
        export_dir.mkdir()
        build_mock_plate(export_dir)

        viewer = napari.Viewer(show=False)
        widget = PhenixDataLoaderWidget(viewer)
        dock = viewer.window.add_dock_widget(
            widget, name="Opera Phenix Loader", area="right"
        )
        # The default dock is narrow enough to clip every panel title.
        dock.setMinimumWidth(DOCK_WIDTH)

        widget.path_input.setText(str(export_dir))
        widget._load_experiment()

        # The panels size themselves from the loaded experiment, so the
        # grabs happen after the load, not before.
        widget.resize(DOCK_WIDTH, widget.sizeHint().height())
        widget.adjustSize()

        print("panels:")
        count = _grab_panels(widget)

        # One picture of the whole window, with data in the canvas.
        widget._visualize_data()
        shot = viewer.screenshot(canvas_only=False, flash=False)
        whole = IMAGE_DIR / "widget-whole-window.png"
        Image.fromarray(shot).save(whole)
        print("window:")
        _check_readable(whole)

        viewer.close()

    print(
        f"\nwrote {count} panel pictures and 1 window picture to {IMAGE_DIR}"
    )
    print("Ask the maintainer to look at them before you merge.")


if __name__ == "__main__":
    main()
