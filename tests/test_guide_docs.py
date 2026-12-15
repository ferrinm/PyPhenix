"""Tests for the CI helper that keeps the user guide true.

The helper lives in `.github/scripts/`, which is not an importable package,
so it is loaded by path. The same pattern is used by `test_ci_rerun.py`.
"""

import importlib.util
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / ".github" / "scripts" / "check_guide.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("check_guide", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


# ---------------------------------------------------------------------
# Seam 1: broken_links
# ---------------------------------------------------------------------


def _page(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_broken_links_reports_a_link_to_a_missing_file(tmp_path):
    page = _page(
        tmp_path, "index.md", "See [the install page](installation.md)."
    )
    assert helper.broken_links(page) == ["installation.md"]


def test_broken_links_accepts_a_link_to_a_file_that_exists(tmp_path):
    _page(tmp_path, "installation.md", "# Install")
    page = _page(
        tmp_path, "index.md", "See [the install page](installation.md)."
    )
    assert helper.broken_links(page) == []


def test_broken_links_ignores_an_external_target(tmp_path):
    page = _page(
        tmp_path,
        "index.md",
        "[napari](https://napari.org) and [a heading](#the-pages).",
    )
    assert helper.broken_links(page) == []


def test_broken_links_ignores_a_link_inside_a_code_span(tmp_path):
    """A link written as code is an example, not a link."""
    page = _page(
        tmp_path,
        "index.md",
        "Write it as `[the install page](installation.md)` in your page.",
    )
    assert helper.broken_links(page) == []


def test_broken_links_checks_an_image_wrapped_in_a_link(tmp_path):
    """`[![alt](img)](page)` holds two targets. Both must be checked."""
    page = _page(
        tmp_path,
        "index.md",
        "[![a picture](images/shot.png)](napari-widget.md)",
    )
    assert sorted(helper.broken_links(page)) == [
        "images/shot.png",
        "napari-widget.md",
    ]


# ---------------------------------------------------------------------
# Seam 2: runnable_blocks
# ---------------------------------------------------------------------


def test_runnable_blocks_returns_only_the_marked_blocks():
    text = (
        "Text.\n\n"
        "```python runnable\n"
        "marked = 1\n"
        "```\n\n"
        "More text.\n\n"
        "```python\n"
        "unmarked = 2\n"
        "```\n"
    )
    assert helper.runnable_blocks(text) == ["marked = 1\n"]


def test_runnable_blocks_does_not_desync_on_a_four_backtick_fence():
    """A four-backtick fence holds a three-backtick fence as text.

    The guide index shows the marker convention inside such a fence. A
    scanner that treats the inner fence as real loses every block after
    it, which makes the whole page pass without running anything.
    """
    text = (
        "````\n"
        "```python runnable\n"
        "shown_not_run = 1\n"
        "```\n"
        "````\n\n"
        "```python runnable\n"
        "really_run = 1\n"
        "```\n"
    )
    assert helper.runnable_blocks(text) == ["really_run = 1\n"]


def test_runnable_blocks_finds_an_indented_fence():
    """A fence inside a numbered list is indented, and still runs."""
    text = (
        "1. Do this:\n\n"
        "   ```python runnable\n"
        "   indented = 1\n"
        "   ```\n"
    )
    assert helper.runnable_blocks(text) == ["indented = 1\n"]


# ---------------------------------------------------------------------
# Seam 3: run_page
# ---------------------------------------------------------------------


def test_run_page_shares_one_namespace_across_the_blocks(tmp_path):
    """A later block can use a name an earlier block defined."""
    page = _page(
        tmp_path,
        "scripting.md",
        "```python runnable\n"
        "reader = 'opened'\n"
        "```\n\n"
        "```python runnable\n"
        "result = reader.upper()\n"
        "```\n",
    )
    namespace = {}
    helper.run_page(page, namespace)
    assert namespace["result"] == "OPENED"


def test_run_page_names_the_block_that_raised(tmp_path):
    page = _page(
        tmp_path,
        "scripting.md",
        "```python runnable\n"
        "first = 1\n"
        "```\n\n"
        "```python runnable\n"
        "raise ValueError('the guide is out of date')\n"
        "```\n",
    )
    with pytest.raises(helper.GuideBlockError) as caught:
        helper.run_page(page, {})
    assert caught.value.number == 2
    assert "the guide is out of date" in str(caught.value)


def test_run_page_ignores_an_unmarked_block_that_would_raise(tmp_path):
    """An illustration block is shown, not run."""
    page = _page(
        tmp_path,
        "installation.md",
        "```python\n"
        "from pyphenix import launch_viewer\n"
        "viewer, widget = launch_viewer('/path/to/experiment')\n"
        "```\n",
    )
    helper.run_page(page, {})


# ---------------------------------------------------------------------
# Seam 4: main
# ---------------------------------------------------------------------


def test_main_fails_on_a_broken_link(tmp_path, capsys):
    _page(
        tmp_path, "guide/README.md", "See [the install page](installation.md)."
    )
    assert helper.main([str(tmp_path / "guide"), "--skip-code"]) == 1
    assert "installation.md" in capsys.readouterr().out


def test_main_passes_on_a_guide_with_no_broken_link(tmp_path):
    _page(tmp_path, "guide/installation.md", "# Install")
    _page(
        tmp_path, "guide/README.md", "See [the install page](installation.md)."
    )
    assert helper.main([str(tmp_path / "guide"), "--skip-code"]) == 0


def test_main_runs_the_marked_blocks_against_a_real_export(tmp_path):
    """The injected `EXPERIMENT_PATH` opens with the real reader."""
    _page(
        tmp_path,
        "guide/scripting.md",
        "```python runnable\n"
        "from pathlib import Path\n"
        "from pyphenix import OperaPhenixReader\n"
        "reader = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)\n"
        "assert reader.metadata.plate_id == 'MOCK001'\n"
        "assert Path(OUTPUT_DIR).is_dir()\n"
        "```\n",
    )
    assert helper.main([str(tmp_path / "guide")]) == 0


def test_main_gives_two_pages_of_one_name_separate_output_dirs(tmp_path):
    """`docs/guide/README.md` and the top-level `README.md` share a stem.

    One shared output directory would let the first page leave a file
    that makes the second page pass.
    """
    block = (
        "```python runnable\n"
        "from pathlib import Path\n"
        "seen = sorted(p.name for p in Path(OUTPUT_DIR).iterdir())\n"
        "assert seen == [], seen\n"
        "(Path(OUTPUT_DIR) / 'left_behind.txt').write_text('x')\n"
        "```\n"
    )
    _page(tmp_path, "guide/README.md", block)
    _page(tmp_path, "guide/nested/README.md", block)
    assert helper.main([str(tmp_path / "guide")]) == 0


def test_main_fails_when_a_marked_block_raises(tmp_path, capsys):
    _page(
        tmp_path,
        "guide/scripting.md",
        "```python runnable\nraise RuntimeError('stale example')\n```\n",
    )
    assert helper.main([str(tmp_path / "guide")]) == 1
    assert "stale example" in capsys.readouterr().out


def test_the_real_guide_passes_both_checks():
    """The guide in this repository is correct right now.

    This is the check that matters. The tests above pin the helper's
    behaviour; this one pins the documentation itself.
    """
    assert helper.main([]) == 0
