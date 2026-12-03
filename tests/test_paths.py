"""Where siicl writes its output and finds its native libraries, on Linux and on Windows."""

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
