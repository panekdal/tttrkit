"""Helpers shared by the example notebooks."""

import os
from pathlib import Path

_EXAMPLES_DIR = Path(__file__).resolve().parents[2]  # .../tttrkit/examples
_REPO_ROOT = _EXAMPLES_DIR.parent

DATA_ENV_VAR = "TTTRKIT_EXAMPLES_DATA"


def _load_dotenv() -> None:
    """Load ``<repo>/.env`` (gitignored) without overriding real env vars."""
    env_file = _REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_file, override=False)


def data_dirs() -> list[Path]:
    """Directories searched for example data, in order.

    The entries of ``$TTTRKIT_EXAMPLES_DATA`` (``os.pathsep``-separated, i.e.
    ``;`` on Windows), followed by ``examples/data``.
    """
    _load_dotenv()
    dirs = [Path(p).expanduser() for p in os.environ.get(DATA_ENV_VAR, "").split(os.pathsep) if p]
    dirs.append(_EXAMPLES_DIR / "data")
    return dirs


def data_path(relative: str) -> Path:
    """Resolve ``relative`` (a POSIX-style path) against the example data dirs."""
    dirs = data_dirs()
    for d in dirs:
        candidate = d / relative
        if candidate.exists():
            return candidate
    searched = "\n  ".join(str(d) for d in dirs)
    raise FileNotFoundError(
        f"{relative!r} not found in any example data directory:\n  {searched}\n"
        f"Set {DATA_ENV_VAR} (e.g. in the repository's .env file) to the folder containing it."
    )


def main() -> None:
    print("Hello from examples!")
