"""Keep the user guide true.

Two checks, both run on every pull request:

- Every relative Markdown link resolves to a file that exists.
- Every fenced `python` block marked runnable executes without raising.

See `docs/guide/README.md` for the marker convention.
"""

import argparse
import re
import sys
import tempfile
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Checked by default: every page of the guide, and the landing page that
# sends a reader into it.
_DEFAULT_PATHS = ("docs/guide", "README.md")

# The word that marks a fenced `python` block as runnable. It goes in the
# info string, after the language: ```python runnable
RUNNABLE_MARKER = "runnable"

# A fence opens with three or more backticks, indented at most three
# spaces, and carries an info string with no backtick in it. The info
# string rules out `````` opening a fence of three with a backtick of
# info, which is what makes a four-backtick wrapper hold a three-backtick
# fence as plain text.
_FENCE_OPEN = re.compile(
    r"^(?P<indent> {0,3})(?P<fence>`{3,})(?P<info>[^`]*)$"
)

# A fence closes with at least as many backticks as opened it, and
# nothing else on the line.
_FENCE_CLOSE = re.compile(r"^ {0,3}(?P<fence>`{3,})[ \t]*$")

# Every Markdown link and image ends `](target)`. Matching the tail alone
# finds both halves of a nested `[![alt](image)](page)`, which a pattern
# anchored on the opening bracket cannot do.
# Reference links (`[text][label]`) are not checked. The guide uses none.
_LINK_TAIL = re.compile(r"\]\(\s*<?([^)\s>]+)>?[^)]*\)")

# A code span: a run of backticks, the shortest text, then the same run.
_CODE_SPAN = re.compile(r"(?P<ticks>`+).+?(?P=ticks)", re.DOTALL)

# Link targets that leave the repository or stay on the page.
_EXTERNAL = ("http://", "https://", "mailto:", "ftp://", "//")


def _unindent(line, width):
    """Drop up to *width* leading spaces from *line*."""
    kept = 0
    while kept < width and line[kept : kept + 1] == " ":
        kept += 1
    return line[kept:]


def fenced_blocks(text):
    """Every fenced code block, as `(info string, body)` pairs.

    A fence closes only on a run of backticks at least as long as the one
    that opened it. A shorter run inside is body text, so a four-backtick
    wrapper holds a three-backtick fence without ending the block.
    """
    blocks = []
    lines = text.splitlines(keepends=True)
    index = 0
    while index < len(lines):
        opening = _FENCE_OPEN.match(lines[index].rstrip("\n"))
        if opening is None:
            index += 1
            continue
        width = len(opening.group("fence"))
        indent = len(opening.group("indent"))
        body = []
        index += 1
        while index < len(lines):
            closing = _FENCE_CLOSE.match(lines[index].rstrip("\n"))
            if closing is not None and len(closing.group("fence")) >= width:
                index += 1
                break
            body.append(_unindent(lines[index], indent))
            index += 1
        blocks.append((opening.group("info").strip(), "".join(body)))
    return blocks


def runnable_blocks(text):
    """The bodies of the runnable `python` blocks, in document order.

    A block runs only when its info string names `python` first and
    carries the word `runnable` after it.
    """
    bodies = []
    for info, body in fenced_blocks(text):
        words = info.split()
        if words[:1] == ["python"] and RUNNABLE_MARKER in words[1:]:
            bodies.append(body)
    return bodies


def prose(text):
    """*text* with every code block and code span removed.

    A link inside code is an example of a link, not a link. Checking one
    reports a file the page never meant to point at.
    """
    kept = []
    lines = text.splitlines(keepends=True)
    index = 0
    while index < len(lines):
        opening = _FENCE_OPEN.match(lines[index].rstrip("\n"))
        if opening is None:
            kept.append(lines[index])
            index += 1
            continue
        width = len(opening.group("fence"))
        index += 1
        while index < len(lines):
            closing = _FENCE_CLOSE.match(lines[index].rstrip("\n"))
            index += 1
            if closing is not None and len(closing.group("fence")) >= width:
                break
    return _CODE_SPAN.sub(" ", "".join(kept))


def link_targets(text):
    """Every link and image target in the prose of a Markdown document."""
    return _LINK_TAIL.findall(prose(text))


def is_relative(target):
    """Return True if *target* names a path inside the repository."""
    if target.startswith("#"):
        return False
    return not target.startswith(_EXTERNAL)


def broken_links(path):
    """Relative link targets in *path* that resolve to no file.

    A target is resolved against the directory that holds *path*. Any
    `#anchor` is dropped first, because this check is about files. It
    does not read the target to confirm that the heading exists.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    broken = []
    for target in link_targets(text):
        if not is_relative(target):
            continue
        filename = target.split("#", 1)[0]
        if not filename:
            continue
        if not (path.parent / filename).exists():
            broken.append(target)
    return broken


class GuideBlockError(Exception):
    """A runnable block raised.

    Carries the page and the 1-based position of the block inside it, so
    the CI log names the block a reader must go and fix.
    """

    def __init__(self, path, number, cause):
        self.path = Path(path)
        self.number = number
        self.cause = cause
        super().__init__(
            f"{self.path}: runnable block {number} raised "
            f"{type(cause).__name__}: {cause}"
        )


def run_page(path, namespace):
    """Run every runnable block of *path* in order, in *namespace*.

    One namespace per page, so a later block can use a name an earlier
    block defined. That is what lets a page read like one session.

    Raises
    ------
    GuideBlockError
        If a block raises. The original exception is the ``__cause__``.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    for number, body in enumerate(runnable_blocks(text), start=1):
        code = compile(body, f"{path}:block{number}", "exec")
        try:
            exec(code, namespace)
        except Exception as error:
            raise GuideBlockError(path, number, error) from error


def markdown_pages(paths):
    """Every Markdown file under *paths*, sorted, without duplicates.

    A path that names a directory contributes every `.md` file below it.
    A path that names a file contributes itself.
    """
    unique = []
    seen = set()
    for entry in paths:
        entry = Path(entry)
        if entry.is_dir():
            found = sorted(entry.rglob("*.md"))
        elif entry.exists():
            found = [entry]
        else:
            found = []
        for page in found:
            resolved = page.resolve()
            if resolved not in seen:
                seen.add(resolved)
                unique.append(page)
    return unique


def _build_export(directory):
    """Build the synthetic **Export** the guide's examples run against.

    Uses the same `build_mock_plate` the overview tests use, so the guide
    and the test suite describe one **Plate** and cannot drift.
    """
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from tests.test_overview import build_mock_plate

    return build_mock_plate(directory)


def check_links(pages):
    """Report every broken relative link. Return the number found."""
    total = 0
    for page in pages:
        for target in broken_links(page):
            print(f"BROKEN LINK  {page}: {target}")
            total += 1
    return total


def check_code(pages, experiment_path, output_root):
    """Run every page's runnable blocks. Return the number that failed.

    Each page gets a fresh namespace and an output directory of its own,
    so one page cannot leave state behind that makes the next one pass.
    The directory is numbered, because two pages can share a file name --
    `docs/guide/README.md` and the top-level `README.md` do.
    """
    total = 0
    for number, page in enumerate(pages, start=1):
        text = page.read_text(encoding="utf-8")
        if not runnable_blocks(text):
            continue
        output_dir = output_root / f"{number:02d}-{page.stem}"
        output_dir.mkdir(parents=True)
        namespace = {
            "__name__": "__main__",
            "__file__": str(page),
            "EXPERIMENT_PATH": str(experiment_path),
            "OUTPUT_DIR": str(output_dir),
        }
        try:
            run_page(page, namespace)
        except GuideBlockError as failure:
            print(f"FAILED BLOCK {failure}")
            traceback.print_exception(
                type(failure.cause),
                failure.cause,
                failure.cause.__traceback__,
                file=sys.stdout,
            )
            total += 1
        else:
            print(f"ok           {page}")
    return total


def main(argv=None):
    """Check the guide. Return 0 if it is correct, 1 if it is not."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Markdown files or directories to check. Defaults to the guide.",
    )
    parser.add_argument(
        "--skip-code",
        action="store_true",
        help="Check links only. Do not run any code block.",
    )
    args = parser.parse_args(argv)

    paths = args.paths or [_REPO_ROOT / p for p in _DEFAULT_PATHS]
    pages = markdown_pages(paths)
    if not pages:
        print("No Markdown page found.")
        return 1

    failures = check_links(pages)

    if not args.skip_code:
        with tempfile.TemporaryDirectory() as workspace:
            workspace = Path(workspace)
            export_dir = workspace / "export"
            export_dir.mkdir()
            experiment_path = _build_export(export_dir)
            failures += check_code(
                pages, experiment_path, workspace / "output"
            )

    if failures:
        print(f"\n{failures} problem(s) found in the guide.")
        return 1
    print(f"\n{len(pages)} page(s) checked. The guide is correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
