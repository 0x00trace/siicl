"""scripts/windows.sh exe and cargo-test, with a stand-in for cargo and shell scripts standing in for
the Windows executables, so that they run on Linux too."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "windows.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("git") is None,
    reason="windows.sh is a bash script that runs in WSL",
)

# cargo: print one artifact, a test executable unless TEST is false, and exit with STATUS.
CARGO = """#!/bin/bash
echo "{\\"reason\\":\\"compiler-artifact\\",\\"profile\\":{\\"test\\":${TEST:-true}},\\"executable\\":\\"$EXE\\"}"
exit ${STATUS:-0}
"""


def program(path: Path, body: str = "echo ran") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def windows(tmp_path: Path, *args: str, exe: Path, status: int = 0, test: bool = True):
    bin_dir = tmp_path / "fake-bin"
    if not (bin_dir / "cargo").exists():
        program(bin_dir / "cargo", CARGO.removeprefix("#!/bin/bash\n"))
    env = dict(
        os.environ,
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        SIICL_WINDOWS_DIR=str(tmp_path / "run"),
        EXE=str(exe),
        STATUS=str(status),
        TEST="true" if test else "false",
    )
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, check=False)


def test_cargo_test_runs_nothing_when_cargo_fails(tmp_path):
    ran = tmp_path / "ran"
    exe = program(tmp_path / "build" / "a.exe", f"touch {ran}")
    out = windows(tmp_path, "cargo-test", exe=exe, status=101)
    assert out.returncode != 0 and "cargo failed" in out.stderr
    assert not ran.exists()


def test_cargo_test_fails_when_a_test_executable_fails(tmp_path):
    out = windows(tmp_path, "cargo-test", exe=program(tmp_path / "build" / "a.exe", "exit 3"))
    assert out.returncode == 1 and "1 test executables failed" in out.stderr


def test_cargo_test_removes_only_the_executables_it_copied(tmp_path):
    run = tmp_path / "run"
    (run / "rust-tests").mkdir(parents=True)
    (run / ".siicl-run-folder").touch()
    mine = run / "rust-tests" / "mine.exe"
    mine.write_text("keep", encoding="utf-8")
    assert windows(tmp_path, "cargo-test", exe=program(tmp_path / "build" / "a.exe")).returncode == 0
    assert (run / "rust-tests" / "a.exe").exists()
    out = windows(tmp_path, "cargo-test", exe=program(tmp_path / "build" / "b.exe"))
    assert out.returncode == 0 and "== b.exe" in out.stdout
    assert sorted(p.name for p in (run / "rust-tests").glob("*.exe")) == ["b.exe", "mine.exe"]
    assert mine.read_text(encoding="utf-8") == "keep"


def test_copies_never_follow_a_link_out_of_the_run_folder(tmp_path):
    run = tmp_path / "run"
    (run / "rust-tests").mkdir(parents=True)
    (run / "bin").mkdir()
    (run / ".siicl-run-folder").touch()
    outside = tmp_path / "outside.exe"
    outside.write_text("other build", encoding="utf-8")
    (run / "rust-tests" / "a.exe").symlink_to(outside)
    (run / "bin" / "siicl.exe").symlink_to(outside)
    assert windows(tmp_path, "cargo-test", exe=program(tmp_path / "build" / "a.exe")).returncode == 0
    out = windows(tmp_path, "exe", "--help", exe=program(tmp_path / "build" / "siicl.exe", "echo help"), test=False)
    assert (out.returncode, out.stdout) == (0, "help\n"), out.stderr
    assert outside.read_text(encoding="utf-8") == "other build"
    assert not (run / "bin" / "siicl.exe").is_symlink()


def test_lists_are_never_written_through_a_link(tmp_path):
    run = tmp_path / "run"
    (run / "rust-tests").mkdir(parents=True)
    (run / ".siicl-run-folder").touch()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    (run / "rust-tests" / ".siicl-rust-tests.new").symlink_to(outside)
    assert windows(tmp_path, "cargo-test", exe=program(tmp_path / "build" / "a.exe")).returncode == 0
    assert outside.read_text(encoding="utf-8") == "keep"
    assert (run / "rust-tests" / ".siicl-rust-tests").read_text(encoding="utf-8") == "a.exe\n"
