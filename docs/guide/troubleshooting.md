# Troubleshooting

[Back to the guide index](README.md)

Each entry below has three parts: the symptom you see, the cause, and the
fix. The messages are quoted exactly, so a search for the text you got lands
on the right entry.

## Install problems

### The widget does not appear in napari

**Symptom.** napari starts. The `Plugins` menu holds no `Opera Phenix Data
Loader` entry, or the entry is there and nothing opens.

**Cause.** The base install does not bring in napari, Qt, or pandas. The
widget needs all three. If any one of them is missing, pyphenix imports
without the widget and says nothing.

**Fix.** Install the `napari` extra.

```
pip install "pyphenix[napari]"
```

Then confirm:

```python
import pyphenix

print(pyphenix.PhenixDataLoaderWidget is not None)
```

If it prints `True`, the widget is available. Restart napari after the
install.

### `launch_viewer()` raises an ImportError

**Symptom.** One of these two messages:

```
napari is required for launch_viewer(). Install it with:  pip install 'pyphenix[napari]'  or  pip install napari
```

```
The pyphenix widget could not be imported. Make sure napari and qtpy are installed.
```

**Cause.** The first message means that napari is absent. The second means
that napari is present but the widget still failed to import. A missing
`qtpy`, a missing Qt binding, or a missing `pandas` all cause the second.

**Fix.** Install the `napari` extra, which brings all of them.

```
pip install "pyphenix[napari]"
```

## Data problems

### An unsupported Harmony version

**Symptom.** `UnsupportedHarmonyVersionError`, with a message in this shape:

```
.../Images/Index.xml is not a supported Harmony index XML: its root element <EvaluationInputData> carries no recognised namespace. Supported: HarmonyV5 (http://www.perkinelmer.com/PEHH/HarmonyV5), HarmonyV6 (http://www.perkinelmer.com/PEHH/HarmonyV6), HarmonyV7 (43B2A954-E3C3-47E1-B392-6635266B0DD3/HarmonyV7).
```

**Cause.** Harmony declares its version as the XML namespace of the index
file. pyphenix read a namespace it does not know, or no namespace at all.
pyphenix stops here on purpose. A later failure would be an unreadable
`AttributeError` from a lookup that matched nothing.

**Fix.** pyphenix reads Harmony V5, V6, and V7. If your **Export** came from
another version, [open an
issue](https://github.com/ferrinm/pyphenix/issues/new/choose).

Include these four things in the report:

1. The Harmony version that wrote the **Export**.
2. The first two lines of the index XML file. The namespace is on the root
   element.
3. The full message text.
4. The name of the index file, for example `Index.xml` or `Index.idx.xml`.

Do not attach image data. The index XML header is enough.

### A directory is not recognized as an Export

**Symptom.** One of these messages, or both:

```
WARNING: Could not definitively detect format. Assuming export format.
```

```
FileNotFoundError: Index XML not found: /path/to/experiment/Images/Index.xml
```

You can also see:

```
FileNotFoundError: Images directory not found: /path/to/experiment/Images
```

**Cause.** pyphenix applies one test. It looks for an images directory,
then for an index file inside it.

The images directory must be named `Images` or `images`. The index file
inside it must be named `Index.xml`, `index.xml`, or `Index.idx.xml`.

**Fix.** Check the directory you passed.

- If you passed the parent of the **Export**, pass the **Export** itself.
- If you passed the `Images` directory, pass its parent instead.
- If Harmony wrote an **Archive**, the layout is different. Read [Prepare
  your data](prepare-your-data.md).
- If the files sit on a network share, confirm that the share is mounted and
  readable.

### The requested Well has no data

**Symptom.** `ValueError`, in this shape:

```
Well D04 (r04c04) has no data in the image index.
Available wells: A01, A02, B01, B02
```

**Cause.** The **Plate** layout declares the **Well**, but the acquisition
never wrote an image for it.

**Fix.** Read the list in the message. Or ask the reader directly:

```python
print(reader.get_available_wells())
print(reader.well_has_data(1, 1))
```

`get_available_wells()` returns `(row, column)` integer pairs. Loop over it
rather than over the full **Plate** layout.

### The pixel size is a guess

**Symptom.** `DefaultPixelSizeWarning`, in this shape:

```
.../Index.xml records no image resolution, so the reader used a default pixel size of 2.96688132474701e-07 m. If this experiment was acquired at another resolution, every scale bar and every OME-TIFF physical size taken from it is wrong.
```

**Cause.** The index XML recorded no image resolution. pyphenix fell back to
the value of a 40x objective on this instrument.

**Fix.** If you acquired at 40x, the value is right and you can ignore the
warning. If you acquired at another magnification, do not trust the scale
bar or the `PhysicalSize` of an OME-TIFF **Save**. Re-export from Harmony
with the channel metadata included.

### Some pixels read as zero

**Symptom.** `MissingImageWarning`, in this shape:

```
No image file for (t, c, z) = (0, 1, 0) in this experiment. Those pixels read as zero, not as recorded signal. get_cache_info()['missing_images'] counts every gap found so far.
```

**Cause.** The index XML lists an image, but no file holds it. An
interrupted acquisition leaves gaps like this.

**Fix.** Treat those pixels as absent, not as black. A zero plane drags any
mean you compute from the **Well** down. Count the gaps before you measure:

```python
print(lazy.get_cache_info()["missing_images"])
```

Re-export the **Well** from Harmony if the gap matters.

## Correction problems

### Flat-field correction turned itself off

**Symptom.** A `UserWarning`:

```
Flat field correction is not compatible with lazy loading mode. FFC will be disabled.
```

**Cause.** You passed `lazy_loading=True` and `apply_ffc=True`, and the
**Export** carries FFC profiles. Lazy loading hands back raw file contents
on demand. FFC needs the whole array.

**Fix.** Pick one.

- For a measurement, drop `lazy_loading=True` and keep FFC.
- For a quick look, keep lazy loading and accept raw pixels.

Read [Flat-field correction](flat-field-correction.md) for the detail.

### Stitching failed under lazy loading

**Symptom.** `ValueError`:

```
Field stitching is not compatible with lazy loading mode. Please disable either stitching or lazy loading.
```

**Cause.** `stitch_fields=True` and `lazy_loading=True` were both passed.
Stitching places every **Field** into one array, which defeats the point of
loading on demand. pyphenix raises rather than silently picking one.

**Fix.** Turn one of the two off.

```python
data, metadata = reader.read_data(row="A", column=1, stitch_fields=True)
```

### `FFCCoverageWarning` appeared

**Symptom.** `FFCCoverageWarning`, in this shape:

```
FFC profiles cover channels [1, 2] but not [3]; channels [3] will be returned uncorrected (channel 3: no profile).
```

**Cause.** At least one **Channel** you asked for has no real correction
profile, while other **Channels** do. pyphenix is silent when the **Export**
carries no FFC data at all. It warns only on partial coverage, which is the
case that can mislead you.

**What the output means.** The array is mixed. The listed **Channels** carry
raw pixels. Every other **Channel** is corrected. The two are on different
intensity scales, so a ratio or a comparison across that boundary is
meaningless.

**Fix.** Pick one of three.

1. Restrict the read to the **Channels** that have a profile.
2. Keep every **Channel**, and measure each one on its own.
3. Pass `apply_ffc=False`, so every **Channel** is raw and comparable.

## Resource problems

### A read used all the memory

**Symptom.** The process is killed. The job log ends with `MemoryError`, or
with nothing at all.

**Cause.** A full **Well**, at full resolution, with every **Channel**,
**Z-plane**, and **Timepoint**, does not fit in the memory you have. A
stitched read is larger again.

**Fix.** Estimate the size before the read, then cut the read down with
`channels=`, `z_slices=`, and `timepoints=`.

Read one **Well** at a time. Keep the measurement, and let the pixels go.

[Run pyphenix headless](headless.md) covers both in depth.

## Metadata CSV problems

### The metadata CSV loaded no filters

**Symptom.** `ValueError`, in this shape:

```
Could not find a well column in CSV. Available columns: ['plate', 'cell_line', 'treatment']
```

The filter panel can also load and show fewer filters than you expected.

**Cause.** pyphenix found no column it recognizes as the well column.

It looks for a column named `well`, then one holding both `well` and
`destination`, then any column holding `well`. If none matches, it looks
for a `Row` column plus a `Column` column.

**Fix.** Do one of these.

- Rename your well column to `well`.
- Type the exact column name into the `Well column` box in the
  `Experimental Metadata (optional)` panel.
- Add a `Row` column and a `Column` column.

Every column that is not the well column becomes a filter. If a filter is
missing, that column is being used as the well column.

Read [Prepare your data](prepare-your-data.md) for the rules and an example
file.

## How to report a problem

Open an issue on the [issue
tracker](https://github.com/ferrinm/pyphenix/issues).

Include all five of these. Without them, nobody can reproduce what you saw.

1. **The pyphenix version.**

   ```python
   import pyphenix

   print(pyphenix.__version__)
   ```

2. **The Harmony version** that wrote the **Export**. If you do not know it,
   paste the first two lines of the index XML file.

3. **The install route.** One of: the napari plugin manager, `pip install
   pyphenix`, or `pip install "pyphenix[napari]"`.

4. **The full message text.** Paste the whole traceback, not a summary of
   it. The line that raised is the useful part.

5. **What you ran.** The smallest snippet or the panel selections that
   produce the problem.

If the problem is visual, attach a screenshot. Do not attach image data
unless somebody asks for it.
