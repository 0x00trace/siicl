"""scripts/parity.sh, with small shell commands standing in for the two sides."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "parity.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("git") is None,
    reason="parity.sh is a bash script that runs in WSL and on Linux",
)

# A side: write each argument as a line of stdout and of boot.log in its cache folder, with EXTRA
# appended to the log; print the cache folder's path too.
SIDE = """#!/bin/bash
mkdir -p "$XDG_CACHE_HOME/siicl/title"
printf '%s\\n' "$@" "$EXTRA" > "$XDG_CACHE_HOME/siicl/title/boot.log"
printf '%s\\n' "$@"
echo "wrote $XDG_CACHE_HOME/siicl/title/boot.log"
"""


def side(tmp_path: Path, name: str, extra: str = "") -> str:
    path = tmp_path / name
    path.write_text(SIDE.replace('"$EXTRA"', repr(extra)))
    path.chmod(0o755)
    return str(path)


def parity(tmp_path: Path, *args: str, reference: str, candidate: str, cwd: Path | None = None):
    env = dict(
        os.environ,
        XDG_CACHE_HOME=str(tmp_path / "cache"),
        SIICL_REFERENCE="HEAD",
        SIICL_REFERENCE_COMMAND=reference,
        SIICL_CANDIDATE=candidate,
    )
    return subprocess.run(
        ["bash", str(SCRIPT), *args], env=env, cwd=cwd or tmp_path, capture_output=True, text=True, check=False
    )


def test_two_sides_that_write_the_same_are_the_same(tmp_path):
    # Their output names their own cache folders, which the script writes as <cache>.
    out = parity(tmp_path, "info", "x", reference=side(tmp_path, "a"), candidate=side(tmp_path, "b"))
    assert (out.returncode, out.stdout) == (0, "same\n"), out.stderr


def test_the_first_differing_line_of_a_log_is_named(tmp_path):
    out = parity(tmp_path, "info", "x", reference=side(tmp_path, "a", "one"), candidate=side(tmp_path, "b", "two"))
    assert out.returncode == 1
    assert "differ: cache/siicl/title/boot.log" in out.stdout
    assert "line 3, reference: one" in out.stdout and "line 3, candidate: two" in out.stdout


def test_ignored_lines_are_left_out_and_a_bad_pattern_fails(tmp_path):
    a, b = side(tmp_path, "a", "device one"), side(tmp_path, "b", "device two")
    assert parity(tmp_path, "--ignore", "^device", "info", "x", reference=a, candidate=b).stdout == "same\n"
    out = parity(tmp_path, "--ignore", "[", "info", "y", reference=a, candidate=b)
    assert out.returncode == 2 and "same" not in out.stdout


def test_the_reference_is_run_once_until_an_input_in_a_folder_changes(tmp_path):
    inputs = tmp_path / "exefs"
    inputs.mkdir()
    (inputs / "main").write_bytes(b"1")
    count = tmp_path / "count"
    reference = tmp_path / "ref"
    reference.write_text(f'#!/bin/bash\necho run >> {count}\nmkdir -p "$XDG_CACHE_HOME/siicl"\n')
    reference.chmod(0o755)
    candidate = side(tmp_path, "b")
    for _ in range(2):
        parity(tmp_path, "scan", str(inputs), reference=str(reference), candidate=candidate)
    assert count.read_text().count("run") == 1
    (inputs / "main").write_bytes(b"22")
    parity(tmp_path, "scan", str(inputs), reference=str(reference), candidate=candidate)
    assert count.read_text().count("run") == 2


@pytest.mark.parametrize("option", ["--out", "--save=/tmp/x"])
def test_a_shared_output_place_is_refused(tmp_path, option):
    out = parity(tmp_path, "boot", "x", option, "y", reference=side(tmp_path, "a"), candidate=side(tmp_path, "b"))
    assert out.returncode == 2 and "both sides" in out.stderr


def test_a_boot_runs_the_reference_on_dynarmic(tmp_path):
    out = parity(tmp_path, "boot", "x", reference=side(tmp_path, "a"), candidate=side(tmp_path, "b"))
    assert out.returncode == 1 and "line 3, reference: --cpu" in out.stdout
