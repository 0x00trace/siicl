"""Where SIICL writes its output, the guard that keeps it out of the repo, and where the native
libraries it loads are."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Whether siicl runs on Windows. Code that differs between Linux and Windows asks this, so tests can
# change it without changing os.name, which pathlib reads.
WINDOWS = os.name == "nt"


class OutputPathError(ValueError):
    pass


def project_root() -> Path | None:
    """The SIICL source checkout this module runs from, if any."""
    for parent in Path(__file__).resolve().parents:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file() and 'name = "siicl"' in pyproject.read_text(encoding="utf-8", errors="replace"):
            return parent
    return None


def cache_dir() -> Path:
    """%LOCALAPPDATA%\\siicl on Windows, $XDG_CACHE_HOME/siicl or ~/.cache/siicl elsewhere."""
    if WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "siicl"


def native_library(stem: str, env: str) -> Path:
    """Where the native library `stem` that siicl builds from native/ is: the file the environment
    variable `env` names, or else build/native in the source checkout, as lib<stem>.so on Linux and
    <stem>.dll on Windows."""
    if value := os.environ.get(env):
        return Path(value)
    name = f"{stem}.dll" if WINDOWS else f"lib{stem}.so"
    return Path(__file__).resolve().parents[2] / "build" / "native" / name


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
