# Prepare your data

[Back to the guide index](README.md)

Read this page before you install pyphenix. It states what pyphenix accepts.

pyphenix reads two shapes of Harmony output. It also accepts one optional
file of your own: a metadata CSV that drives the filter panel in the napari
widget.

## The Harmony Export

An **Export** is the primary input. Harmony writes it when you run the
Export operation.

### The directory layout

An **Export** is a directory. It holds an images directory. The images
directory holds one TIFF per image, plus an index XML file.

```
my_experiment/
├── Images/
│   ├── Index.xml
│   ├── r01c01f01p01-ch1sk1fk1fl1.tiff
│   ├── r01c01f01p01-ch2sk1fk1fl1.tiff
│   └── ...
└── FFC_Profile/
    └── FFC_Profile_...xml
```

One TIFF holds one **Field**, at one **Z-plane**, in one **Channel**, at one
**Timepoint**. The index XML records which file is which.

The `FFC_Profile` directory is optional. It carries the flat-field
correction profiles. The [flat-field correction
page](flat-field-correction.md) covers them.

### The test pyphenix applies

pyphenix decides that a directory is an **Export** by one test. It looks for
an images directory, then for an index file inside it.

The images directory must be named `Images` or `images`.

The index file inside it must be named one of these:

- `Index.xml`, which Harmony V6 and V7 write.
- `index.xml`.
- `Index.idx.xml`, which Harmony V5 writes.

If pyphenix finds both, the directory is an **Export**. The same test
decides whether napari offers to open a directory that you drag into it.

### The Harmony versions pyphenix reads

Harmony declares its version as the XML namespace of the index file.
pyphenix reads three versions.

| Version | Namespace |
|---|---|
| Harmony V5 | `http://www.perkinelmer.com/PEHH/HarmonyV5` |
| Harmony V6 | `http://www.perkinelmer.com/PEHH/HarmonyV6` |
| Harmony V7 | `43B2A954-E3C3-47E1-B392-6635266B0DD3/HarmonyV7` |

If the index file carries another namespace, or no namespace, pyphenix
raises `UnsupportedHarmonyVersionError`. The message names the file, the
root element, and the three supported versions.

A V5 **Export** records less than a V6 or a V7 one. It records no excitation
wavelength, no emission wavelength, no exposure time, and no objective. Every
field is still present on the **Channel** record. A field that V5 does not
record reads as `None`.

If an index file records no image resolution, pyphenix warns with
`DefaultPixelSizeWarning` and uses the pixel size of a 40x objective. If you
acquired at another magnification, every scale bar and every OME-TIFF pixel
size is then wrong.

## The Harmony Archive

An **Archive** is the alternate Harmony output. It is a `.kw.txt` file plus
per-image files, in a different directory layout.

```
my_experiment/
├── images/
├── index/
│   └── ....xml
└── flatfieldcorrection/
```

pyphenix detects an **Archive** when the directory holds an images directory
and a separate index directory with an XML file in it.

The reader supports an **Archive**. It is less common in practice. Use an
**Export** when you can choose. The guide describes the **Export** path
throughout.

## The experimental metadata CSV

This file is optional. pyphenix never needs it to read images. It drives the
filter panel in the napari widget, so you can pick **Wells** by what is in
them rather than by position.

### The rules

The file must be a CSV.

The file must carry a well column. pyphenix applies four rules, in this
order, and stops at the first one that matches:

1. A column with the exact name that you typed in the widget. The widget
   uses `well` when you leave the box blank.
2. A column named `well`, in any letter case.
3. A column whose name holds both `well` and `destination`, in any letter
   case. For example, `destination_well`.
4. Any other column whose name holds `well`, in any letter case.

If no rule matches, pyphenix looks for a `Row` column and a `Column` column.
It combines the two into a well identifier. Letter case does not matter for
either name.

If none of that works, pyphenix raises `ValueError`. The message lists every
column it found.

Every column that is not the well column becomes a filter in the widget.
Two kinds are left out: a column whose name starts with `_`, and the well
column itself. If pyphenix built the well column from `Row` plus `Column`,
both of those stay as filters as well.

### An example CSV

```csv
well,cell_line,treatment
A01,HeLa,DMSO
A02,HeLa,Drug A
B01,U2OS,DMSO
B02,U2OS,Drug A
```

This file gives the widget two filters: `cell_line` and `treatment`. Select
`U2OS` in the first filter, and the **Well** list drops to `B01` and `B02`.

A file with no well column works too, if it carries `Row` and `Column`:

```csv
Row,Column,cell_line,treatment
1,1,HeLa,DMSO
1,2,HeLa,Drug A
```

pyphenix reads row `1`, column `1` as **Well** `A01`.

## Next steps

- [Install pyphenix](installation.md), if you have not yet.
- [The napari widget](napari-widget.md) shows the filter panel in use.
- [Scripting](scripting.md) reads an **Export** from Python.
- [Troubleshooting](troubleshooting.md) covers a directory that pyphenix does
  not recognize.
