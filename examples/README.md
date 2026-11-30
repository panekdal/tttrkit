# tttrkit examples

Jupyter notebooks in `src/examples/` demonstrating tttrkit.

## Setup

From the repository root:

```sh
uv sync --all-packages          # installs tttrkit and this examples package
cp .env.example .env            # then edit .env
```

## Data

Notebooks load data with `data_path("relative/path.ptu")` from the `examples`
package. Files are looked up in the folders listed in `TTTRKIT_EXAMPLES_DATA`
(`;`-separated on Windows), then in `examples/data/` (gitignored). Set the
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
