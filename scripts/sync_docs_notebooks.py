"""Copy the example notebooks, with outputs, into the docs, and check them.

The notebooks in examples/src/examples are committed without outputs
(nbstripout). The documentation shows them with outputs, from the copies in
docs/examples, which are committed as they are. This script makes those
copies and checks that they contain nothing specific to this machine.

From the repository root:

    uv run python scripts/sync_docs_notebooks.py            # copy the notebooks as last run and saved
    uv run python scripts/sync_docs_notebooks.py --execute  # run them first (needs the example data)
    uv run python scripts/sync_docs_notebooks.py --check    # only check docs/examples (as CI does)

Copying cleans each notebook: notebook metadata (kernel, interpreter,
widget state) and per-cell execution timestamps are removed, and so are
interactive widget outputs, which do not render on a static page. Paths
inside the repository in outputs (Python prints the file that issued a
warning) become relative paths. A notebook with a code cell that has not
been run is not copied.

The check fails if the copies contain absolute paths (Windows, UNC, or
common POSIX locations) or, when run locally, this machine's user name, host
name, home folder, repository folder, Python environment or example data
folders. It also fails if a copy is missing, if its cells differ from the
source notebook (re-copy after changing a notebook), or if a notebook is not
in the mkdocs.yml navigation. Nothing is written for a notebook that fails.
"""

import argparse
import getpass
import os
import re
import socket
import sys
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "examples" / "src" / "examples"
DOCS_DIR = REPO_ROOT / "docs" / "examples"
MKDOCS_YML = REPO_ROOT / "mkdocs.yml"
DATA_ENV_VAR = "TTTRKIT_EXAMPLES_DATA"

WIDGET_MIME = "application/vnd.jupyter.widget-view+json"
TEXT_MIME = re.compile(r"^(text/|application/(json|javascript)$)")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Absolute paths on any machine.
GENERIC_PATTERNS = [
    ("Windows path", re.compile(r"(?<![\w])[A-Za-z]:(?:\\\\|\\|/)[\w.$~-]")),
    ("UNC path", re.compile(r"(?<![\w\\])\\\\[\w.-]+\\[\w.$-]")),
    (
        "POSIX path",
        re.compile(r"(?<![\w.:/])/(?:home|Users|root|mnt|media|tmp|private|var/folders|opt|srv)/"),
    ),
]


# ----------------------------------------------------------------------
# Machine-specific strings
# ----------------------------------------------------------------------

def _env_data_dirs() -> list[str]:
    """The entries of $TTTRKIT_EXAMPLES_DATA, from the environment or .env."""
    value = os.environ.get(DATA_ENV_VAR)
    env_file = REPO_ROOT / ".env"
    if value is None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, val = line.strip().partition("=")
            if sep and key.strip() == DATA_ENV_VAR:
                value = val.strip().strip("\"'")
    return [p for p in (value or "").split(os.pathsep) if p.strip()]


def _path_variants(path: str | Path) -> set[str]:
    """Spellings of a path as it may appear in output text."""
    p = str(Path(path).expanduser().resolve()).rstrip("\\/")
    variants = {p, p.replace("\\", "/"), p.replace("\\", "\\\\")}
    return {v for v in variants if len(v) > 3}


def local_patterns() -> list[tuple[str, re.Pattern]]:
    """Strings of this machine: user, host, and folders."""
    patterns = []
    folders = {
        "home folder": Path.home(),
        "repository folder": REPO_ROOT,
        "Python environment": sys.prefix,
        "Python installation": sys.base_prefix,
    }
    for i, d in enumerate(_env_data_dirs()):
        folders[f"data folder {i + 1}"] = d
    for label, folder in folders.items():
        for v in sorted(_path_variants(folder), key=len, reverse=True):
            patterns.append((label, re.compile(re.escape(v), re.IGNORECASE)))
    names = {"user name": getpass.getuser(), "host name": socket.gethostname()}
    for label, name in names.items():
        if name and len(name) > 2:
            flags = re.IGNORECASE if label == "host name" else 0
            patterns.append((label, re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])", flags)))
    return patterns


# ----------------------------------------------------------------------
# Checking
# ----------------------------------------------------------------------

def _texts(nb: nbformat.NotebookNode):
    """(location, text) for everything in a notebook that is shown as text."""
    yield "notebook metadata", str(nb.metadata)
    for i, cell in enumerate(nb.cells):
        yield f"cell {i} ({cell.cell_type} source)", cell.source
        for j, out in enumerate(cell.get("outputs", [])):
            where = f"cell {i}, output {j} ({out.output_type})"
            if out.output_type == "stream":
                yield where, out.text
            elif out.output_type == "error":
                yield where, "\n".join([out.ename, out.evalue, *out.traceback])
            else:
                for mime, data in out.get("data", {}).items():
                    if TEXT_MIME.match(mime):
                        yield f"{where} {mime}", data if isinstance(data, str) else str(data)


def find_problems(nb: nbformat.NotebookNode, patterns) -> list[str]:
    problems = []
    for where, text in _texts(nb):
        text = ANSI.sub("", text)
        for label, pattern in patterns:
            for m in pattern.finditer(text):
                start, end = max(m.start() - 30, 0), min(m.end() + 30, len(text))
                snippet = text[start:end].replace("\n", "\\n")
                problems.append(f"{where}: {label}: ...{snippet}...")
    return problems


def _cells(nb: nbformat.NotebookNode) -> list[tuple[str, str]]:
    return [(c.cell_type, c.source) for c in nb.cells]


def compare_to_source(name: str, docs_nb: nbformat.NotebookNode) -> list[str]:
    source = SOURCE_DIR / name
    if not source.exists():
        return [f"no source notebook {source.relative_to(REPO_ROOT).as_posix()}"]
    if _cells(nbformat.read(source, as_version=4)) != _cells(docs_nb):
        return ["cells differ from the source notebook; copy it again"]
    return []


def in_nav(name: str) -> bool:
    return f"examples/{name}" in MKDOCS_YML.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# Copying
# ----------------------------------------------------------------------

def unexecuted_cells(nb: nbformat.NotebookNode) -> list[int]:
    return [
        i for i, c in enumerate(nb.cells)
        if c.cell_type == "code" and c.source.strip() and c.execution_count is None
    ]


def execute(nb: nbformat.NotebookNode, workdir: Path) -> None:
    from nbclient import NotebookClient

    NotebookClient(
        nb, timeout=None, kernel_name="python3",
        resources={"metadata": {"path": str(workdir)}},
    ).execute()


_IN_REPO = re.compile(
    "(?:" + "|".join(re.escape(v) for v in sorted(_path_variants(REPO_ROOT), key=len, reverse=True)) + ")"
    + r"(?:\\\\|\\|/)([\w.\\/-]+)",
    re.IGNORECASE,
)


def relative_to_repo(text: str) -> str:
    """Paths inside the repository as relative paths, e.g. in warning headers."""
    return _IN_REPO.sub(lambda m: re.sub(r"\\\\|\\", "/", m.group(1)), text)


def clean(nb: nbformat.NotebookNode) -> int:
    """Strip metadata and widget outputs in place; returns the widgets removed.

    Paths inside the repository (Python prints the file that issued a warning)
    become relative paths.
    """
    nb.metadata = nbformat.from_dict({"language_info": {"name": "python"}})
    removed = 0
    for cell in nb.cells:
        for key in ("execution", "ExecuteTime", "collapsed", "scrolled"):
            cell.metadata.pop(key, None)
        if cell.cell_type != "code":
            continue
        kept = []
        for out in cell.outputs:
            if out.output_type == "stream":
                out.text = relative_to_repo(out.text)
            elif out.output_type == "error":
                out.evalue = relative_to_repo(out.evalue)
                out.traceback = [relative_to_repo(t) for t in out.traceback]
            for mime, value in out.get("data", {}).items():
                if TEXT_MIME.match(mime) and isinstance(value, str):
                    out.data[mime] = relative_to_repo(value)
            data = out.get("data", {})
            if WIDGET_MIME in data:
                removed += 1
                # Keep a static fallback (an image, say), not the widget's text repr.
                fallback = {k: v for k, v in data.items() if k != WIDGET_MIME and k != "text/plain"}
                if not fallback:
                    continue
                out.data = nbformat.from_dict(fallback)
            kept.append(out)
        cell.outputs = kept
    return removed


# ----------------------------------------------------------------------

def _report(name: str, problems: list[str]) -> None:
    print(f"FAIL {name}")
    for p in problems:
        print(f"    {p}")


def check(patterns) -> int:
    failed = 0
    sources = {p.name for p in SOURCE_DIR.glob("*.ipynb")}
    copies = {p.name for p in DOCS_DIR.glob("*.ipynb")}
    for name in sorted(sources - copies):
        _report(name, ["missing in docs/examples; run this script to copy it"])
        failed += 1
    for name in sorted(copies):
        nb = nbformat.read(DOCS_DIR / name, as_version=4)
        problems = compare_to_source(name, nb) + find_problems(nb, patterns)
        if not in_nav(name):
            problems.append("not in the nav of mkdocs.yml")
        if problems:
            _report(name, problems)
            failed += 1
        else:
            print(f"ok   {name}")
    return failed


def sync(patterns, names: list[str], run: bool) -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    paths = [SOURCE_DIR / n for n in names] if names else sorted(SOURCE_DIR.glob("*.ipynb"))
    failed = 0
    for path in paths:
        nb = nbformat.read(path, as_version=4)
        if run:
            print(f"run  {path.name} ...", flush=True)
            execute(nb, path.parent)
        missing = unexecuted_cells(nb)
        if missing:
            _report(path.name, [f"code cells not run: {missing}; run the notebook and save it, or use --execute"])
            failed += 1
            continue
        widgets = clean(nb)
        problems = find_problems(nb, patterns)
        if not in_nav(path.name):
            problems.append("not in the nav of mkdocs.yml")
        if problems:
            _report(path.name, problems)
            failed += 1
            continue
        nbformat.write(nb, DOCS_DIR / path.name)
        note = f" ({widgets} widget output(s) removed)" if widgets else ""
        print(f"ok   {path.name}{note}")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("notebooks", nargs="*", help="file names in examples/src/examples (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="run the notebooks before copying")
    mode.add_argument("--check", action="store_true", help="only check the copies in docs/examples")
    args = parser.parse_args()

    patterns = GENERIC_PATTERNS + local_patterns()
    failed = check(patterns) if args.check else sync(patterns, args.notebooks, args.execute)
    if failed:
        print(f"\n{failed} notebook(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
