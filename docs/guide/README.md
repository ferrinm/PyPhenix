# The pyphenix user guide

pyphenix reads high-content microscopy data from the Revvity **Opera
Phenix**, after Harmony processes it. It gives you two things: a Python
reader, and a widget for napari.

## Who this guide is for

This guide is for an Opera Phenix user who wants to look at their own data.

You do not need to write Python. The widget pages use the mouse only. The
scripting pages assume that you can run a Python snippet, and nothing more.

The guide uses one word for one thing. **Plate**, **Well**, **Field**,
**Channel**, **Export**, and **Save** carry the meanings that
[`CONTEXT.md`](../../CONTEXT.md) gives them. An **Export** is what Harmony
writes and pyphenix reads. A **Save** is what pyphenix writes.

## The pages

Read them in this order the first time.

1. [Install pyphenix](installation.md) — the three install paths, and how to
   confirm that the install worked.
2. [Prepare your data](prepare-your-data.md) — what pyphenix accepts, and the
   optional metadata CSV.
3. [The napari widget](napari-widget.md) — a tour of every panel, with
   pictures.
4. [Scripting](scripting.md) — from an **Export** directory to a numpy array.
5. [The plate overview](plate-overview.md) — one diagnostic picture of the
   whole **Plate**.
6. [Flat-field correction](flat-field-correction.md) — what pyphenix corrects,
   and how to control it.
7. [Save your data](saving-data.md) — write a **Well** to OME-TIFF or numpy.
8. [Run pyphenix headless](headless.md) — a server, a cluster, or a batch job.
9. [Troubleshooting](troubleshooting.md) — a symptom, a cause, and a fix.
10. [Downstream tools](downstream-tools.md) — napari plugins that analyze what
    pyphenix loads.

## How the code examples are checked

Some Python blocks in this guide are marked runnable. A marked block carries
the word `runnable` in its fence, after the language:

````
```python runnable
from pyphenix import OperaPhenixReader
```
````

A job runs every marked block on each pull request. If a block raises, the
job fails. This keeps the guide true as the code changes. A block without
the marker is an illustration. The job does not run it.

The job runs the marked blocks of one page in order, in one namespace. A
later block can use a name that an earlier block defined, so a page reads
like one session.

Each marked block assumes two names:

- `EXPERIMENT_PATH` names an **Export** directory.
- `OUTPUT_DIR` names a directory that you can write to.

Set both before you run an example on your own machine:

```python
EXPERIMENT_PATH = "/path/to/experiment"
OUTPUT_DIR = "/path/to/output"
```

The job sets them for you. It points `EXPERIMENT_PATH` at a small synthetic
**Plate** that the test suite builds, so the examples run with no real data.

The job also confirms that every relative link in this guide points at a
file that exists. The checker is
[`.github/scripts/check_guide.py`](../../.github/scripts/check_guide.py).

## Where to go next

- The [top-level README](../../README.md) lists the public API.
- The [decision records](../adr/) explain why two parts work the way they do.
- Report a problem on the [issue
  tracker](https://github.com/ferrinm/pyphenix/issues).
