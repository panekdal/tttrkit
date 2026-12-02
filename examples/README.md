# tttrkit examples

Jupyter notebooks in `src/examples/` showing basic tttrkit workflows on real
measurements from different microscopes: image reconstruction from PTU files,
scan configurations (bidirectional scans, line sequences and accumulations),
fluorescence decays, and phasor analysis with calibration. Each notebook
explains its steps and names the data file it needs at the top.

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

Interactive widgets (for example stackview viewers) need a running kernel; they do not show in a static copy of a notebook.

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

## Notebooks in the documentation

The documentation shows the notebooks with their outputs, from copies in
`docs/examples/` that are committed as they are (the filter does not apply
there). After changing a notebook, update the copies from the repository root:

```sh
uv run --all-packages --group docs python scripts/sync_docs_notebooks.py --execute
```

This runs the notebooks with your data and copies them. Without `--execute`,
it copies the notebooks as last run and saved. The script refuses copies that
contain anything specific to your machine, such as absolute paths, your user
name or your data folders, and lists what it found. Fix the notebook and run
it again. CI checks the copies with `--check`.
