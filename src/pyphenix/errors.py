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


class DefaultPixelSizeWarning(UserWarning):
    """Emitted when an index XML records no image resolution.

    Harmony V6 and V7 record ``ImageResolutionX`` and ``ImageResolutionY``
    against each channel in the ``Maps`` section. A V5 **Export** records
    no channel metadata there at all, so the reader looks on the ``Image``
    elements instead. If neither place holds a resolution, the reader
    falls back to ``pyphenix._reader.DEFAULT_PIXEL_SIZE_M``, which is the
    value of a 40x objective on this instrument and is wrong for every
    other magnification. Emitted by :class:`OperaPhenixReader` at
    construction, because a wrong pixel size reaches the scale bar of the
    napari viewer and the ``PhysicalSize`` of an OME-TIFF **Save** with
    nothing else to mark it as a guess.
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


# This one says that the pixels the caller is about to look at are not the
# pixels the instrument recorded, so it is worth repeating. Python's default
# filter shows a warning once per (text, category, module, line), which would
# silence the second **Load** of the same broken experiment in one napari
# session -- exactly the case a user needs to be told about.
warnings.simplefilter('always', MissingImageWarning)
