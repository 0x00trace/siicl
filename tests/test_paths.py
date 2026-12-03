"""Where siicl writes its output and finds its native libraries, on Linux and on Windows."""

import os
import sys
from pathlib import Path

import pytest

from siicl import dynarmic, lz4, paths


def test_the_cache_folder_is_under_xdg_cache_home_on_linux(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "WINDOWS", False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert paths.cache_dir() == tmp_path / "siicl"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert paths.cache_dir() == Path.home() / ".cache" / "siicl"


def test_the_cache_folder_is_under_local_app_data_on_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "WINDOWS", True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))  # not read on Windows
    assert paths.cache_dir() == tmp_path / "siicl"


@pytest.mark.parametrize(("windows", "name"), [(False, "libsiicl_dynarmic.so"), (True, "siicl_dynarmic.dll")])
def test_a_native_library_is_in_build_native_with_the_platforms_file_name(monkeypatch, windows, name):
    monkeypatch.setattr(paths, "WINDOWS", windows)
    monkeypatch.delenv("SIICL_DYNARMIC", raising=False)
    path = dynarmic.library_path()
    assert path.name == name and path.parent.parts[-2:] == ("build", "native")


def test_an_environment_variable_names_a_native_library_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv("SIICL_DYNARMIC", str(tmp_path / "mine.dll"))
    assert dynarmic.library_path() == tmp_path / "mine.dll"


def test_windows_loads_lz4_from_build_native_and_says_how_to_build_it(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "WINDOWS", True)
    monkeypatch.setattr(lz4, "_lib", None)
    monkeypatch.setenv("SIICL_LZ4", str(tmp_path / "lz4.dll"))
    with pytest.raises(OSError, match=r"lz4\.dll .*native/"):
        lz4.decompress_block(b"\x10a", 1)


def test_output_inside_another_checkout_is_refused(tmp_path):
    # A worktree's guard knows its own tree; the main checkout around it, or another clone, is a
    # SIICL checkout too.
    other = tmp_path / "siicl"
    other.mkdir()
    (other / "pyproject.toml").write_text('[project]\nname = "siicl"\n', encoding="utf-8")
    with pytest.raises(paths.OutputPathError, match="inside the SIICL repository"):
        paths.ensure_outside_repo(other / "docs" / "out", tmp_path / "this")


def test_output_inside_another_project_is_allowed(tmp_path):
    project = tmp_path / "other"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "other"\n', encoding="utf-8")
    out = project / "out"
    assert paths.ensure_outside_repo(out, tmp_path / "this") == out.resolve()


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a file its owner can't read")
def test_output_inside_a_checkout_whose_marker_is_unreadable_is_refused(tmp_path):
    # A pyproject.toml that can't be read can't show the folder isn't a checkout.
    other = tmp_path / "siicl"
    other.mkdir()
    marker = other / "pyproject.toml"
    marker.write_text('[project]\nname = "siicl"\n', encoding="utf-8")
    marker.chmod(0)
    try:
        with pytest.raises(paths.OutputPathError, match="inside the SIICL repository"):
            paths.ensure_outside_repo(other / "out", tmp_path / "this")
    finally:
        marker.chmod(0o644)
