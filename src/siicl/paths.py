"""Where SIICL writes its output, and the guard that keeps it out of the repo."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


class OutputPathError(ValueError):
    pass


def project_root() -> Path | None:
    """The SIICL source checkout this module runs from, if any."""
    for parent in Path(__file__).resolve().parents:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file() and 'name = "siicl"' in pyproject.read_text(errors="replace"):
            return parent
    return None


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "siicl"


def ensure_outside_repo(path: Path, root: Path | None = None) -> Path:
    """Refuse an output folder inside the SIICL repository (see CLAUDE.md)."""
    resolved = path.expanduser().resolve()
    root = root or project_root()
    if root is not None and resolved.is_relative_to(root):
        raise OutputPathError(
            f"{resolved} is inside the SIICL repository ({root}). Output from a game dump must stay "
            "outside the repository; choose another folder."
        )
    return resolved


def is_link(path: Path) -> bool:
    """Whether path is a symbolic link, or a junction on Windows, which siicl does not write through."""
    return path.is_symlink() or path.is_junction()


def write_file(path: Path, data: bytes) -> None:
    """Write data as the file path without following a link there. The bytes go to a new file in the
    same folder, which then takes path's name: os.replace replaces a link (or a file) at path rather
    than what it leads to, and a reader never sees part of the file."""
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
