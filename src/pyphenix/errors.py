"""Public warning and exception types for pyphenix."""

import warnings


class UnsupportedHarmonyVersionError(ValueError):
    """Raised when a Harmony XML file carries an unrecognised XML namespace.

    Harmony declares its schema version as the default XML namespace on the
    root element (see ``pyphenix._reader.HARMONY_NAMESPACES``). Raised by
    :class:`OperaPhenixReader` when an index XML is un-namespaced or written
    for a Harmony version pyphenix cannot parse, rather than failing later
    with an opaque ``AttributeError`` from a lookup that matched nothing.
    """


class FFCCoverageWarning(UserWarning):
    """Emitted when FFC profiles cover only some of the requested channels.

    Raised by :meth:`OperaPhenixReader.apply_ffc` and
    :meth:`OperaPhenixReader.ffc_correction_images` when at least one requested
    channel is missing a real correction profile (either absent from
    ``ffc_profiles`` entirely or present with ``has_correction() == False``).
    The reader is silent only when ``ffc_profiles`` is empty (no FFC XML
    detected at all) or when every requested channel has a real profile.
    """


class MissingImageWarning(UserWarning):
    """Emitted when an experiment declares an image it has no file for.

    An interrupted acquisition leaves gaps: the index XML lists an image,
    but nothing wrote the TIFF. Those pixels read as zero, which is
    indistinguishable from a genuinely black field. Emitted once per
    :class:`~pyphenix.OperaPhenixReader`, the first time a read finds a gap,
    so a long Z or T sweep over a broken **Well** does not warn per plane.
    ``OperaPhenixReader.read_data`` counts every gap it found; the lazy path
    reports the running total through ``get_cache_info()``.
    """


class PhenixFormatWarning(UserWarning):
    """Emitted when pyphenix cannot make sense of an input it must read.

    Two cases emit it, and both leave the reader working from a guess
    rather than from the data:

    - :class:`~pyphenix.OperaPhenixReader` cannot classify a directory as
      an **Export** or an **Archive**, so it assumes an **Export**.
    - The **FFC** profile parser cannot read a ``Coefficients`` array, so
      the profile loses its polynomial and corrects nothing.

    A reader built with ``verbose=False`` still emits this. That flag asks
    for a quiet stdout, not for a quiet failure, and a warning goes to
    stderr. A caller that wants neither report can filter the category.
    """


# Both of these say that what the caller is about to look at is not what
# the instrument recorded: missing pixels in one case, and a guess about
# the input in the other. So they are worth repeating. Python's default
# filter shows a warning once per (text, category, module, line), which
# would silence the second **Load** of the same experiment in one napari
# session -- exactly the case a user needs to be told about.
warnings.simplefilter('always', MissingImageWarning)
warnings.simplefilter('always', PhenixFormatWarning)
