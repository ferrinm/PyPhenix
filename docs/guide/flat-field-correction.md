# Flat-field correction

[Back to the guide index](README.md)

A microscope does not light a **Field** evenly. The center is brighter than
the corners. Each **Channel** has its own pattern, because each one uses a
different light path.

An FFC profile is that pattern, measured once and shipped with the
acquisition. Harmony writes it beside the images. pyphenix divides the
pattern out of the pixels. This removes vignetting and gain non-uniformity,
so a cell at the corner of a **Field** reads the same as the same cell at
the center.

Correct the illumination before you measure intensity. Without it, a
measurement depends on where the cell sat in the **Field**.

> The examples on this page are guarded. Many **Exports** carry no FFC data,
> including the synthetic **Plate** that checks this guide. A guarded example
> prints a message instead of failing.

## 1. When FFC happens by default

pyphenix applies FFC without being asked, in two places:

- `read_data()` applies FFC when profiles exist. The argument is
  `apply_ffc=True`.
- `generate_plate_overview()` applies FFC when profiles exist. The argument
  is `apply_ffc=True`.

If the **Export** carries no profiles, both calls read the raw pixels and
say so.

To turn FFC off, pass `apply_ffc=False`:

```python runnable
from pyphenix import OperaPhenixReader

reader = OperaPhenixReader(EXPERIMENT_PATH, verbose=False)

raw, _ = reader.read_data(row="A", column=1, apply_ffc=False, verbose=False)
print(raw.shape, raw.dtype)
```

Read the raw pixels when you want the instrument counts, for example to
compare against a Harmony measurement.

## 2. How to check for profiles

`reader.ffc_profiles` is a dict. The key is the **Channel** ID. The value is
an `FFCProfile`. The dict is empty when the **Export** carries no FFC data.

```python runnable
print("channels with a profile:", sorted(reader.ffc_profiles))

if not reader.ffc_profiles:
    print("This export carries no FFC data.")
```

### The FFCProfile

These members are part of the stable public surface:

| Member | What it gives you |
|---|---|
| `channel_id` | The **Channel** this profile corrects. |
| `has_correction()` | `True` only when the profile holds real correction data. |
| `generate_correction_image((Y, X))` | The illumination image, at the shape you ask for. |
| `character` | `NonFlat` for a real profile. `Null` for none. |
| `mean` | The expected center brightness, in raw counts. |
| `quality` | How well Harmony fitted the profile. |
| `profile_type` | `Polynomial` for a real profile. `Identity` for none. |

A profile can be present and still correct nothing. `has_correction()` is
the test to use. It returns `True` only when the type is `Polynomial`, the
coefficients exist, and the character is `NonFlat`.

```python runnable
for channel_id, profile in sorted(reader.ffc_profiles.items()):
    print(
        channel_id,
        profile.character,
        profile.profile_type,
        profile.has_correction(),
        profile.mean,
    )
```

`generate_correction_image()` returns the illumination pattern as a float32
array. A value of 1.0 means no change at that pixel.

```python runnable
if reader.ffc_profiles:
    profile = next(iter(reader.ffc_profiles.values()))
    illumination = profile.generate_correction_image((256, 256))
    print(illumination.shape, illumination.dtype)
    print("center", illumination[128, 128], "corner", illumination[0, 0])
else:
    print("No profile to show.")
```

## 3. How to apply FFC to an array you already hold

Use `apply_ffc()` when you read with `apply_ffc=False` and decide later.

```python runnable
corrected = reader.apply_ffc(raw, reader.metadata.channel_ids, verbose=False)
print(corrected.shape, corrected.dtype)
```

The second argument lists the **Channel** IDs in C-axis order. It must match
the C axis of the array.

If `ffc_profiles` is empty, the call returns the input unchanged, with its
original dtype. The table below describes a call that has profiles to work
with.

### The dtype choice

| `dtype` | What you get |
|---|---|
| `"float32"` (default) | The corrected values, as float32. Nothing is lost. |
| `"uint16"` | Each **Channel** is re-scaled by its `profile.mean`, then clipped to `[0, 65535]`, rounded, and cast to uint16. |

Division makes the corrected values small, because the illumination image
centers near the raw count level. `"float32"` keeps them as they are.

`"uint16"` puts them back into the raw count range and keeps the array the
same size as the input. Use it when the storage downstream must stay
bounded. The cast loses precision, and a bright pixel can clip at 65535.

```python runnable
as_uint16 = reader.apply_ffc(
    raw, reader.metadata.channel_ids, verbose=False, dtype="uint16"
)
print(as_uint16.dtype)
```

Any other value raises `ValueError`.

## 4. How to correct data chunk by chunk

A whole **Well** may not fit in memory. `ffc_correction_images()` gives you
one correction image per **Channel**, so you can correct one chunk at a
time.

```python runnable
corrections = reader.ffc_correction_images()
print("correction images for channels:", sorted(corrections))
```

Both arguments are optional:

- `shape` defaults to `reader.metadata.image_size`.
- `channel_ids` defaults to `reader.metadata.channel_ids`.

A **Channel** without a real profile is absent from the dict. Treat absence
as "no correction for this **Channel**".

```python runnable
import numpy as np

chunk = raw[0, :, 0]
channel_ids = list(reader.metadata.channel_ids)
corrections = reader.ffc_correction_images(shape=chunk.shape[-2:])

corrected_chunk = chunk.astype(np.float32)
for index, channel_id in enumerate(channel_ids):
    correction = corrections.get(channel_id)
    if correction is None:
        continue
    corrected_chunk[index] /= correction

print(corrected_chunk.shape, corrected_chunk.dtype)
```

The `continue` is the whole point. A missing correction image means that
pyphenix has no pattern for that **Channel**, so the chunk passes through
untouched.

## 5. Partial coverage

`FFCCoverageWarning` is emitted once per call, by `apply_ffc()` and by
`ffc_correction_images()`. The exact condition is both of these at once:

- At least one requested **Channel** has no real profile. It is absent from
  `ffc_profiles`, or present with `has_correction()` returning `False`.
- `ffc_profiles` is not empty.

If `ffc_profiles` is empty, pyphenix stays silent. There is no FFC data at
all, which is a different situation from partial data.

The message names both sets:

```
FFC profiles cover channels [1, 2] but not [3]; channels [3] will be
returned uncorrected (channel 3: no profile).
```

The warning tells you that your array is mixed. Some **Channels** are
corrected. Others are not. Do not compare intensities across that boundary.

Do one of three things:

1. Restrict the read to the **Channels** that have a profile.
2. Keep every **Channel**, and measure each one on its own.
3. Turn FFC off with `apply_ffc=False`, so every **Channel** is raw and
   comparable.

To catch the warning in a script, use `warnings.catch_warnings()`:

```python runnable
import warnings

from pyphenix import FFCCoverageWarning

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    reader.apply_ffc(raw, reader.metadata.channel_ids, verbose=False)

coverage = [w for w in caught if issubclass(w.category, FFCCoverageWarning)]
print("coverage warnings:", len(coverage))
```

## 6. The lazy loading conflict

FFC and `lazy_loading=True` do not work together. Lazy loading hands back
raw file contents on demand, and FFC needs the whole array.

When you ask for both, the reader turns FFC off and warns:

```
Flat field correction is not compatible with lazy loading mode.
FFC will be disabled.
```

The read still succeeds. The pixels are not corrected.

Pick one:

- For measurement, use a normal read and keep FFC.
- For a quick look at a large **Well**, use lazy loading and accept raw
  pixels.

The [headless page](headless.md) covers lazy loading in depth.

## Next steps

- [Scripting](scripting.md) covers `read_data()` in full.
- [The plate overview](plate-overview.md) applies FFC by default.
- [Troubleshooting](troubleshooting.md) covers the warnings on this page.
