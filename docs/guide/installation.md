# Install pyphenix

[Back to the guide index](README.md)

pyphenix has three install paths. Read the table. Pick the row that matches
your work.

| Path | Use it for | Needs a command prompt |
|---|---|---|
| The napari plugin manager | The interactive widget, with no typed commands | No |
| `pip install pyphenix` | Scripts, servers, and batch jobs | Yes |
| `pip install "pyphenix[napari]"` | The widget, inside your own environment | Yes |

## Install with the napari plugin manager

Use this path if you do not want to type commands. The bundled napari app
carries its own Python. It installs pyphenix for you.

1. Open the [napari installation
   instructions](https://napari.org/stable/tutorials/fundamentals/installation_bundle_conda.html).
2. Download the bundled app for your operating system. macOS, Windows, and
   Linux are all supported.
3. Install the app.
4. Start napari.
5. Open the `Plugins` menu.
6. Select `Install/Uninstall Plugins`.
7. Type `pyphenix` in the search bar.
8. Select `Install` next to pyphenix.
9. Restart napari when the install finishes.

For more detail, read the napari guide to [finding and installing
plugins](https://napari.org/stable/plugins/start_using_plugins/finding_and_installing_plugins.html#installing-plugins-with-napari).

## Install the reader only

Use this path on a server, in a batch job, or in an analysis pipeline. It
gives you `OperaPhenixReader` and `generate_plate_overview()`.

```
pip install pyphenix
```

This path installs `numpy`, `Pillow`, `matplotlib`, `tqdm`, `tifffile`, and
`plate-overview`. It does not install napari. It does not install Qt. It does
not install pandas.

The [headless page](headless.md) covers this install in depth.

## Install the reader and the widget

Use this path for the interactive widget inside your own Python environment.

```
pip install "pyphenix[napari]"
```

This path adds `napari[all]`, `qtpy`, `pandas`, and `packaging` to the list
above.

If napari is already installed in your environment, the base install is
enough. pyphenix looks for napari when you import it. If it finds napari, it
makes the widget available.

## Install the development version

Use this path only to test a change that is not released yet.

```
pip install git+https://github.com/ferrinm/pyphenix.git
```

## Confirm that the install worked

Run this snippet in Python. It prints the installed version.

```python runnable
import pyphenix

print(pyphenix.__version__)
```

If the snippet prints a version number, the reader works.

Now confirm whether the widget is available.

```python runnable
import pyphenix

print(pyphenix.PhenixDataLoaderWidget is not None)
```

If the snippet prints `True`, the widget is available. If it prints `False`,
napari or Qt is missing. Install the `napari` extra to fix it.

To confirm the install against your own data, open an **Export**:

```python
from pyphenix import OperaPhenixReader

reader = OperaPhenixReader("/path/to/experiment")
print(reader.get_available_wells())
```

If the call lists **Wells**, pyphenix reads your data.

## Next steps

- [Prepare your data](prepare-your-data.md) states what pyphenix accepts.
- [The napari widget](napari-widget.md) tours the interactive panels.
- [Scripting](scripting.md) takes you from an **Export** to a numpy array.
- [Troubleshooting](troubleshooting.md) covers an install that did not work.
