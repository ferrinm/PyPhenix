"""Regenerate the golden plate overview PNGs.

The golden PNGs pin the rendered output of :func:`generate_plate_overview`
against the mock plate. ``tests/test_overview.py`` compares fresh renders
to them pixel by pixel.

Run this script only when the rendered output must change on purpose.
Record the reason in the commit message.

Usage::

    python tests/make_goldens.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_overview import (  # noqa: E402
    GOLDEN_COMBOS,
    GOLDEN_DIR,
    GOLDEN_WELL_PX,
    build_mock_plate,
)

from pyphenix import generate_plate_overview  # noqa: E402


def main() -> None:
    matplotlib.use("Agg")
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        plate_dir = tmp_path / "plate"
        plate_dir.mkdir()
        plate = build_mock_plate(plate_dir)
        out = tmp_path / "out"
        generate_plate_overview(
            experiment_path=plate,
            output_dir=out,
            well_px=GOLDEN_WELL_PX,
            verbose=False,
        )
        for name in GOLDEN_COMBOS:
            shutil.copyfile(out / name, GOLDEN_DIR / name)

    meta = {
        "matplotlib": matplotlib.__version__,
        "well_px": GOLDEN_WELL_PX,
        "files": list(GOLDEN_COMBOS),
    }
    (GOLDEN_DIR / "golden_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(f"wrote {len(GOLDEN_COMBOS)} goldens to {GOLDEN_DIR}")


if __name__ == "__main__":
    main()
