# tttrkit examples

Jupyter notebooks in `src/examples/` showing basic tttrkit workflows on real data:

| Notebook | Shows | Data |
|---|---|---|
| `example_01_bidirectional_linear_masking.ipynb` | bidirectional scan alignment, background masking, decays, phasor calibration without a reference | `Zeiss_LSM880_HydraHarp400/NADH.ptu` |
| `example_03_sted_4sequences.ipynb` | four line sequences (confocal and STED, two channels), curtain view | `Abberior_Infinity_MultiHarp150/STED_4seq/Cells_2C.ptu` |
| `example_04_phasor_calibration.ipynb` | phasor calibration with a reference dye, lifetime image, self-calibration | `Abberior_Infinity_MultiHarp150/convalaria/reference_STAR488_in_water_500px_1accu.ptu`, `Abberior_Infinity_MultiHarp150/convalaria/convalaria_px500_f3_ch1_accu1.ptu` |

## Setup

The examples need Python 3.14 or newer (uv downloads it if needed). From the repository root:

```sh
uv sync --all-packages          # installs tttrkit, the dev tools and this examples package
cp .env.example .env            # then edit .env
```

A plain `uv sync` installs only tttrkit and the dev tools, and removes the notebook packages (Jupyter, scikit-image, stackview) from the environment. Run `uv sync --all-packages` again to get them back.

## Running the notebooks

```sh
uv run jupyter lab
```

or open a notebook in VS Code and select the `.venv` interpreter of the repository as the kernel.

The curtain view in example 3 uses ipywidgets and needs a running kernel; it does not show in a static copy of the notebook.

## Data

Notebooks load data with `data_path("relative/path.ptu")` from the `examples`
package. Files are looked up in the folders listed in `TTTRKIT_EXAMPLES_DATA`
(`;`-separated on Windows, `:` elsewhere), then in `examples/data/` (gitignored). Set the
variable in the gitignored `.env` at the repository root, or in your
environment. Never commit absolute paths in notebooks.

## Notebook outputs

Notebooks are committed without outputs. A git filter
([nbstripout](https://github.com/kynan/nbstripout)) strips outputs, execution
counts, the kernel spec and the Python version when git reads a notebook.
Your local copy keeps its outputs, and running a notebook does not show up as
a change. Enable the filter once per clone, from the repository root:

```sh
uv run python -m nbstripout --install --attributes .gitattributes
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info.version"
```
