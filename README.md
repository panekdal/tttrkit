# tttrkit

**Documentation:** https://panekdal.github.io/tttrkit/

<!-- --8<-- [start:overview] -->
**Tools for reading, streaming, and reconstructing images from PicoQuant TTTR data.**

`tttrkit` is a Python toolkit for working with time-tagged time-resolved (TTTR) data acquired with PicoQuant instrumentation. It provides tools to read TTTR data, process it in chunks, and reconstruct images (and more) according to user-defined scanning schemes.

The processing is designed around **chunk-wise streaming**, allowing large TTTR datasets to be processed without loading the complete acquisition into memory.

## Features

* Read and process PicoQuant TTTR data
* Chunk-wise streaming of TTTR records
* Chunk-wise image reconstruction
* Configurable scanning schemes and acquisition configurations
* Support for non-standard and custom scanning patterns
* Line accumulation and repeated/sequence-based acquisitions
* Utilities for FLIM data processing
* Phasor analysis utilities
* Python API suitable for interactive analysis and custom processing pipelines

## Processing model

`tttrkit` processes TTTR data **chunk-wise**:

The complete acquisition does not need to be loaded into memory at once. This is particularly useful for large time-resolved imaging datasets where the images, histograms, phasors, etc. are reconstructed by iteration over chunks of defined size.

The chunk-wise architecture also allows processing to be combined with custom analysis or downstream pipelines.

## Scanning schemes

A central concept in `tttrkit` is the **scanning scheme** (or acquisition configuration).

This allows `tttrkit` to handle acquisition strategies such as:

* standard raster scanning
* line accumulation
* line sequences (i.e, different acuisition settings altered between lines)
* ...

The intention is to keep the reconstruction logic independent of a particular microscope's scanning implementation.

## FLIM

`tttrkit` includes utilities for working with fluorescence lifetime imaging microscopy (FLIM) data.

Depending on the acquisition and reconstruction configuration, the resulting data can be used for lifetime analysis and visualization.

## Phasor analysis

The package also contains utilities for **phasor analysis of FLIM data**, providing a frequency-domain representation of fluorescence lifetime information.

These utilities are intended to facilitate analysis and visualization of FLIM datasets reconstructed from TTTR acquisitions.

## Installation

Install the package (Python 3.10 or newer) with:

```bash
pip install tttrkit
```

The plotting helpers in `tttrkit.analysis.visualization` need matplotlib, which the `plot` extra installs:

```bash
pip install "tttrkit[plot]"
```
<!-- --8<-- [end:overview] -->

## Basic usage

See the [examples](https://panekdal.github.io/tttrkit/examples/) in the documentation for basic usage. To run the notebooks yourself, see [examples/](https://github.com/panekdal/tttrkit/tree/main/examples) in the repository.

## Development

Development takes place on GitHub.

For issues, feature requests, and contributions, please use the project's GitHub repository.

The repository is a [uv](https://docs.astral.sh/uv/) workspace with one environment (`.venv`) at its root:

```bash
uv sync                  # tttrkit and the dev tools (pytest)
uv run pytest            # run the tests
uv sync --all-packages   # also the example notebooks (Jupyter, scikit-image, ...)
```

`uv sync` makes the environment match exactly what it installs, so a plain `uv sync` removes the notebook packages again. Use `uv sync --all-packages` if you work with the notebooks.

The documentation is built with [MkDocs](https://www.mkdocs.org/), from `docs/`, the docstrings and the example notebooks:

```bash
uv run --group docs mkdocs serve   # preview at http://127.0.0.1:8000
```

It is published to GitHub Pages when a release is tagged. See [examples/](https://github.com/panekdal/tttrkit/tree/main/examples) for updating the notebooks shown in it.

## Status

`tttrkit` is under active development. APIs may change between versions.

## License

[![License MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/panekdal/tttrkit/blob/main/LICENSE)