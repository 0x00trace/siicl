"""Tests for the save data file system of fsp-srv, with requests the tests build and a temporary folder."""

import errno
import os
import shutil
import struct
import threading
from pathlib import Path

import pytest

from siicl import ipc, services
from siicl.services import fs
from tests.test_services import cmif, process, response, send

pytestmark = pytest.mark.usefixtures("cpu_backend")  # each test runs on Unicorn and on dynarmic

USER = (0x1111_2222_3333_4444, 0x5555_6666_7777_8888)
PROGRAM = 0x0400_0000_0000_1000  # the program ID of the NPDM process() builds


def opened(p, msg):
    assert response(msg)[0] == 0
    return services.Session(p.handles.get(msg.move_handles[0]).obj)


def open_save(p, program=0, rank=0):
    attribute = struct.pack("<B7xQQQQBBH", 1, program, *USER, 0, 1, rank, 0).ljust(0x48, b"\0")
    text, msg = send(p, services.Session(fs.FileSystemProxy(p)), cmif(51, attribute))
    return text, msg


class Requests:
    """Builds requests with paths in send statics and data in send and receive buffers on the stack."""

    def __init__(self, p, session):
        self.p, self.session = p, session
        self.base = p.main_thread.stack_top - 0x3000

    def path(self, index, text):
        address = self.base + index * 0x400
        self.p.cpu.write(address, text.encode().ljust(0x301, b"\0"))
        return ipc.Buffer(address, 0x301, index)

    def __call__(self, command, payload=b"", *paths, **kw):
        statics = [self.path(i, path) for i, path in enumerate(paths)]
        text, msg = send(self.p, self.session, cmif(command, payload, statics=statics, **kw))
        return text, msg


def test_a_save_opens_as_a_folder_of_the_save_root(tmp_path):
    p = process()
    _, msg = open_save(p)
    assert response(msg)[0] == fs.RESULT_TARGET_NOT_FOUND  # no save root: no save data
    p.save_root = tmp_path
    text, msg = open_save(p)
    assert f"user space, account save, program {PROGRAM:#x} (the caller), user 55556666777788881111222233334444" in text
    save = opened(p, msg)
    assert isinstance(save.obj, fs.FileSystem) and save.obj.root.parent == tmp_path and save.obj.root.is_dir()


def test_files_and_folders_are_created_written_read_and_listed(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    root = save.session.obj.root

    assert response(save(2, b"", "/data")[1])[0] == 0
    assert response(save(2, b"", "/data")[1])[0] == fs.RESULT_PATH_ALREADY_EXISTS
    assert response(save(0, struct.pack("<I4xq", 0, 8), "/data/a.bin")[1])[0] == 0
    assert (root / "data" / "a.bin").read_bytes() == bytes(8)
    assert response(save(0, struct.pack("<I4xq", 0, 8), "/none/a.bin")[1])[0] == fs.RESULT_PATH_NOT_FOUND
    assert response(save(7, b"", "/data/a.bin")[1])[1][:4] == struct.pack("<I", 1)
    assert response(save(7, b"", "/data")[1])[1][:4] == struct.pack("<I", 0)
    assert response(save(7, b"", "/data/b.bin")[1])[0] == fs.RESULT_PATH_NOT_FOUND
    assert response(save(7, b"", "/../outside")[1])[0] == fs.RESULT_INVALID_PATH

    file = Requests(p, opened(p, save(8, struct.pack("<I", 3), "/data/a.bin")[1]))
    data = save.base + 0x1000
    p.cpu.write(data, b"saved!")
    _, msg = file(1, struct.pack("<I4xqq", 0, 2, 6), sends=[ipc.Buffer(data, 6)])
    assert response(msg)[0] == 0 and (root / "data" / "a.bin").read_bytes() == b"\0\0saved!"
    p.cpu.write(data, bytes(0x10))
    text, msg = file(0, struct.pack("<I4xqq", 0, 1, 0x10), receives=[ipc.Buffer(data, 0x10)])
    assert response(msg)[1][:8] == struct.pack("<q", 7) and p.cpu.read(data, 7) == b"\0saved!"
    assert response(file(4)[1])[1][:8] == struct.pack("<q", 8)

    assert response(save(5, b"", "/data/a.bin", "/data/c.bin")[1])[0] == 0
    assert response(save(3, b"", "/data")[1])[0] == fs.RESULT_DIRECTORY_NOT_EMPTY
    directory = Requests(p, opened(p, save(9, struct.pack("<I", 3), "/data")[1]))
    assert response(directory(1)[1])[1][:8] == struct.pack("<q", 1)
    _, msg = directory(0, receives=[ipc.Buffer(data, 0x620)])
    assert response(msg)[1][:8] == struct.pack("<q", 1)
    entry = p.cpu.read(data, 0x310)
    assert entry[:6] == b"c.bin\0" and struct.unpack_from("<bxxxq", entry, 0x304) == (1, 8)
    assert response(save(4, b"", "/data")[1])[0] == 0 and not (root / "data").exists()


def save_key(user=USER, program=PROGRAM, rank=0):
    """The name of the folder that holds the save open_save opens, in the save root and in the store."""
    return f"1-1-{program:016x}-{user[1]:016x}{user[0]:016x}-{0:016x}-{rank}-0"


def test_program_id_0_names_the_calling_title_and_each_title_and_rank_has_its_own_save(tmp_path):
    p = process()
    assert p.program_id == PROGRAM
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    assert opened(p, open_save(p)[1]).obj.root.name == save_key()
    assert opened(p, open_save(p, program=PROGRAM)[1]).obj.root.name == save_key()  # the same save
    assert opened(p, open_save(p, rank=1)[1]).obj.root.name == save_key(rank=1)
    other = process()
    other.program_id = 0x0400_0000_0000_2000
    other.save_root, other.save_store = tmp_path / "work", tmp_path / "store"
    assert opened(other, open_save(other)[1]).obj.root.name == save_key(program=other.program_id)
    assert sorted(f.name for f in p.save_root.iterdir()) == sorted(
        [save_key(), save_key(rank=1), save_key(program=other.program_id)]
    )


def test_a_save_of_a_title_whose_program_id_is_unknown_is_kept_for_the_boot_only(tmp_path):
    # Every title whose program ID siicl does not know would share the save's folder in the store.
    p = process()
    p.program_id = 0  # such as an extracted ExeFS without main.npdm
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    shared = p.save_store / save_key(program=0)
    shared.mkdir(parents=True)
    (shared / "a.bin").write_bytes(b"another title's")
    text, msg = open_save(p)
    assert "program ID is unknown, so the save is not kept" in text
    save = Requests(p, opened(p, msg))
    assert save.session.obj.store is None and list(save.session.obj.root.iterdir()) == []
    assert response(save(0, struct.pack("<I4xq", 0, 4), "/new.bin")[1])[0] == 0
    assert response(save(10)[1])[0] == 0
    assert sorted(f.name for f in shared.iterdir()) == ["a.bin"]
    # A save the game names by its program ID is kept as usual.
    assert opened(p, open_save(p, program=PROGRAM)[1]).obj.store == p.save_store / save_key()


def test_a_save_starts_as_a_copy_of_its_folder_in_the_store(tmp_path):
    p = process()
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    (p.save_store / save_key() / "data").mkdir(parents=True)
    (p.save_store / save_key() / "data" / "a.bin").write_bytes(b"seeded")
    save = Requests(p, opened(p, open_save(p)[1]))
    assert save.session.obj.root == p.save_root / save_key()

    assert response(save(7, b"", "/data/a.bin")[1])[1][:4] == struct.pack("<I", 1)  # a file
    file = Requests(p, opened(p, save(8, struct.pack("<I", 1), "/data/a.bin")[1]))
    data = save.base + 0x1000
    _, msg = file(0, struct.pack("<I4xqq", 0, 0, 0x10), receives=[ipc.Buffer(data, 0x10)])
    assert response(msg)[1][:8] == struct.pack("<q", 6) and p.cpu.read(data, 6) == b"seeded"


def test_what_the_game_commits_stays_in_the_store_and_what_it_does_not_commit_does_not(tmp_path):
    p = process()
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    store = p.save_store / save_key()
    store.mkdir(parents=True)
    (store / "old.bin").write_bytes(b"old")
    save = Requests(p, opened(p, open_save(p)[1]))

    assert response(save(0, struct.pack("<I4xq", 0, 4), "/new.bin")[1])[0] == 0
    assert response(save(1, b"", "/old.bin")[1])[0] == 0
    assert sorted(f.name for f in store.iterdir()) == ["old.bin"]  # not committed yet
    text, msg = save(10)
    assert response(msg)[0] == 0 and "Commit(account save)" in text
    assert sorted(f.name for f in store.iterdir()) == ["new.bin"] and (store / "new.bin").read_bytes() == bytes(4)
    assert sorted(f.name for f in p.save_store.iterdir()) == [save_key(), save_key() + ".lock"]  # no staging folders

    assert response(save(0, struct.pack("<I4xq", 0, 4), "/later.bin")[1])[0] == 0
    assert not (store / "later.bin").exists()  # written after the commit, and never committed


def test_without_a_store_a_commit_keeps_the_files_where_they_are(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    assert response(save(0, struct.pack("<I4xq", 0, 4), "/a.bin")[1])[0] == 0
    assert response(save(10)[1])[0] == 0
    assert sorted(f.name for f in tmp_path.iterdir()) == [save_key()]
    assert (tmp_path / save_key() / "a.bin").exists()


def commit(p, files):
    """Open the save, write files (name -> bytes) into it and commit it."""
    save = Requests(p, opened(p, open_save(p)[1]))
    for name, data in files.items():
        (save.session.obj.root / name).write_bytes(data)
    assert response(save(10)[1])[0] == 0


def test_a_commit_a_run_stopped_in_the_middle_leaves_the_last_commit_that_finished(tmp_path, monkeypatch):
    p = process()
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    commit(p, {"a.bin": b"first"})
    store = p.save_store / save_key()
    assert (store / "a.bin").read_bytes() == b"first"

    # Stop the next commit between moving the store's folder aside and moving the new copy in.
    real, renames = fs.Path.rename, []

    def rename(path, target):
        renames.append(path.name)
        if path.name.endswith(".commit"):
            raise KeyboardInterrupt
        return real(path, target)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(fs.Path, "rename", rename)
        commit(p, {"a.bin": b"second"})
    assert renames == [save_key(), save_key() + ".commit"]
    assert not store.exists() and (store.with_name(save_key() + ".old") / "a.bin").read_bytes() == b"first"

    # The next boot finds the last commit that finished, and nothing else beside it.
    shutil.rmtree(p.save_root)
    save = Requests(p, opened(p, open_save(p)[1]))
    assert (save.session.obj.root / "a.bin").read_bytes() == b"first"
    assert sorted(f.name for f in p.save_store.iterdir()) == [save_key(), save_key() + ".lock"]
    assert (store / "a.bin").read_bytes() == b"first"

    # A commit stopped while it copied leaves the store as it was; one stopped after it moved the new
    # copy in has finished, and only its .old copy is left to remove.
    for name in (".commit", ".old"):
        (store.with_name(save_key() + name)).mkdir()
        (store.with_name(save_key() + name) / "a.bin").write_bytes(b"left over")
    fs.recover_folder(store)
    assert sorted(f.name for f in p.save_store.iterdir()) == [save_key(), save_key() + ".lock"]
    assert (store / "a.bin").read_bytes() == b"first"

    commit(p, {"a.bin": b"third"})
    assert (store / "a.bin").read_bytes() == b"third"
    assert sorted(f.name for f in p.save_store.iterdir()) == [save_key(), save_key() + ".lock"]


def test_boots_that_share_a_store_wait_for_each_other_s_commit(tmp_path, monkeypatch):
    """Two boots, each with its own working copy, share a store. While the first one commits, the
    second waits for the commit to finish before it opens the save, and before it commits."""
    a, b = process(), process()
    a.save_root, b.save_root = tmp_path / "work-a", tmp_path / "work-b"
    a.save_store = b.save_store = tmp_path / "store"
    store = a.save_store / save_key()
    first = opened(a, open_save(a)[1]).obj
    (first.root / "a.bin").write_bytes(b"from a")

    # Stop the first boot's commits once they have copied the save beside the store's folder, and let
    # them go on a moment later, from another thread.
    copies, copied, go = [], threading.Event(), threading.Event()
    real = fs._copy_folder

    def copy_folder(source, target):
        real(source, target)
        copies.append((Path(source).parent.name, Path(target).name))
        if Path(source).parent == a.save_root:
            copied.set()
            assert go.wait(10)

    errors = []

    def commit_first():
        copied.clear()
        go.clear()

        def run():
            try:
                fs.commit_folder(first.root, first.store)
            except Exception as error:  # kept for the test, not lost in the thread
                errors.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        assert copied.wait(10)
        threading.Timer(0.2, go.set).start()
        return thread

    monkeypatch.setattr(fs, "_copy_folder", copy_folder)
    thread = commit_first()
    second = Requests(b, opened(b, open_save(b)[1]))  # waits for the commit, then copies it
    thread.join(10)
    assert not errors and copies == [("work-a", save_key() + ".commit"), ("store", save_key())]
    assert (second.session.obj.root / "a.bin").read_bytes() == b"from a"

    (first.root / "a.bin").write_bytes(b"from a again")
    (second.session.obj.root / "a.bin").write_bytes(b"from b")
    copies.clear()
    thread = commit_first()
    assert response(second(10)[1])[0] == 0  # waits for the first boot's commit, then commits
    thread.join(10)
    assert not errors and copies == [("work-a", save_key() + ".commit"), ("work-b", save_key() + ".commit")]
    assert (store / "a.bin").read_bytes() == b"from b"
    assert sorted(f.name for f in a.save_store.iterdir()) == [save_key(), save_key() + ".lock"]


@pytest.mark.parametrize("step", ["copy", "replace"])
def test_a_commit_the_host_fails_keeps_the_last_commit(tmp_path, monkeypatch, step):
    p = process()
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    commit(p, {"a.bin": b"first", "b.bin": b"first"})
    store = p.save_store / save_key()
    save = Requests(p, opened(p, open_save(p)[1]))
    (save.session.obj.root / "a.bin").write_bytes(b"second")
    with monkeypatch.context() as patch:
        if step == "copy":  # the disk fills up after the first file of the new copy
            real, copied = shutil.copy2, []

            def copy2(source, target):
                if copied:
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))
                copied.append(real(source, target))

            patch.setattr(fs.shutil, "copy2", copy2)
        else:  # the new copy can't take the store folder's name, as when a file in it is open on Windows
            rename = Path.rename

            def denied(path, target):
                if path.name.endswith(".commit"):
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
                return rename(path, target)

            patch.setattr(fs.Path, "rename", denied)
        text, msg = save(10)
    expected = fs.RESULT_USABLE_SPACE_NOT_ENOUGH if step == "copy" else fs.RESULT_PERMISSION_DENIED
    assert response(msg)[0] == expected and "not committed" in text
    assert {f.name: f.read_bytes() for f in store.iterdir()} == {"a.bin": b"first", "b.bin": b"first"}
    assert sorted(f.name for f in p.save_store.iterdir()) == [save_key(), save_key() + ".lock"]
    assert response(save(10)[1])[0] == 0 and (store / "a.bin").read_bytes() == b"second"  # and the next one does


def failing(path, number, *methods):
    """path as a Path whose methods fail with the host error `number`, as on a full or read-only disk."""

    def fail(self, *args, **kw):
        raise OSError(number, os.strerror(number), str(self))

    return type("FailingPath", (type(path),), dict.fromkeys(methods, fail))(path)


def test_host_space_and_permission_errors_are_answered_with_fs_results(tmp_path, monkeypatch):
    space, denied = fs.RESULT_USABLE_SPACE_NOT_ENOUGH, fs.RESULT_PERMISSION_DENIED
    for number, result in [(errno.ENOSPC, space), (errno.EACCES, denied), (errno.EPERM, denied), (errno.EROFS, denied)]:
        assert fs.host_result(OSError(number, os.strerror(number))) == result
    if hasattr(errno, "EDQUOT"):
        assert fs.host_result(OSError(errno.EDQUOT, os.strerror(errno.EDQUOT))) == space

    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    root = save.session.obj.root
    (root / "a.bin").write_bytes(b"1234")
    file = Requests(p, opened(p, save(8, struct.pack("<I", fs.MODE_WRITE | fs.MODE_APPEND), "/a.bin")[1]))
    file.session.obj.path = failing(root / "a.bin", errno.ENOSPC, "open")
    data = save.base + 0x1000
    _, msg = file(1, struct.pack("<I4xqq", 0, 0, 4), sends=[ipc.Buffer(data, 4)])
    assert response(msg)[0] == space
    save.session.obj.root = failing(root, errno.EROFS, "open", "unlink", "mkdir")
    assert response(save(0, struct.pack("<I4xq", 0, 4), "/b.bin")[1])[0] == denied
    assert response(save(1, b"", "/a.bin")[1])[0] == denied
    assert response(save(2, b"", "/dir")[1])[0] == denied
    assert sorted(f.name for f in root.iterdir()) == ["a.bin"]

    # A save the host fails to copy from the store is answered too, and leaves no part of a copy.
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    (p.save_store / save_key()).mkdir(parents=True)
    (p.save_store / save_key() / "a.bin").write_bytes(b"saved")

    def copy2(source, target):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))

    with monkeypatch.context() as patch:
        patch.setattr(fs.shutil, "copy2", copy2)
        text, msg = open_save(p)
    assert response(msg)[0] == denied and "not opened" in text
    assert not (p.save_root / save_key()).exists()


def test_a_host_error_is_noted_by_its_errno_name_without_the_host_path(tmp_path, monkeypatch):
    # The save folder has a random name, so a note with the host path would differ from boot to boot.
    p = process()
    p.save_root, p.save_store = tmp_path / "work", tmp_path / "store"
    (p.save_store / save_key()).mkdir(parents=True)
    (p.save_store / save_key() / "a.bin").write_bytes(b"saved")

    def copy2(source, target):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))

    with monkeypatch.context() as patch:
        patch.setattr(fs.shutil, "copy2", copy2)
        text, _ = open_save(p)
    assert "not opened: EACCES" in text and str(tmp_path) not in text


def test_a_file_is_used_only_as_its_open_mode_allows(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    path = save.session.obj.root / "a.bin"
    path.write_bytes(b"12345678")
    data = save.base + 0x1000
    p.cpu.write(data, b"abcd")

    def file(mode):
        return Requests(p, opened(p, save(8, struct.pack("<I", mode), "/a.bin")[1]))

    def read(f, offset, size=4):
        return response(f(0, struct.pack("<I4xqq", 0, offset, size), receives=[ipc.Buffer(data + 0x100, 4)])[1])[0]

    def write(f, offset, size=4):
        return response(f(1, struct.pack("<I4xqq", 0, offset, size), sends=[ipc.Buffer(data, size)])[1])[0]

    def set_size(f, size):
        return response(f(3, struct.pack("<q", size))[1])[0]

    reader = file(fs.MODE_READ)
    assert write(reader, 0) == fs.RESULT_WRITE_NOT_PERMITTED
    assert set_size(reader, 2) == fs.RESULT_WRITE_NOT_PERMITTED
    assert read(reader, 4) == 0 and read(reader, 8) == 0  # at the end: nothing to read
    assert read(reader, 9) == fs.RESULT_OUT_OF_RANGE
    writer = file(fs.MODE_WRITE)
    assert read(writer, 0) == fs.RESULT_READ_NOT_PERMITTED
    assert write(writer, 4) == 0
    assert write(writer, 6) == fs.RESULT_APPEND_NOT_PERMITTED  # it would grow the file
    assert set_size(writer, -1) == fs.RESULT_OUT_OF_RANGE
    assert path.read_bytes() == b"1234abcd"
    appender = file(fs.MODE_WRITE | fs.MODE_APPEND)
    assert write(appender, 6) == 0 and path.read_bytes() == b"1234ababcd"
    assert set_size(appender, 2) == 0 and path.read_bytes() == b"12"


def test_host_errors_are_answered_with_the_results_a_console_gives(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    root = save.session.obj.root
    (root / "dir").mkdir()
    (root / "dir" / "inner.bin").write_bytes(b"x")
    (root / "a.bin").write_bytes(b"1234")

    assert response(save(1, b"", "/dir")[1])[0] == fs.RESULT_PATH_NOT_FOUND  # DeleteFile of a folder
    assert response(save(3, b"", "/a.bin")[1])[0] == fs.RESULT_PATH_NOT_FOUND  # DeleteDirectory of a file
    assert response(save(4, b"", "/a.bin")[1])[0] == fs.RESULT_PATH_NOT_FOUND
    assert response(save(13, b"", "/a.bin")[1])[0] == fs.RESULT_PATH_NOT_FOUND
    assert response(save(2, b"", "/a.bin/sub")[1])[0] == fs.RESULT_PATH_NOT_FOUND  # a folder in a file
    assert response(save(0, struct.pack("<I4xq", 0, 4), "/dir")[1])[0] == fs.RESULT_PATH_ALREADY_EXISTS
    assert response(save(3, b"", "/dir")[1])[0] == fs.RESULT_DIRECTORY_NOT_EMPTY

    file = Requests(p, opened(p, save(8, struct.pack("<I", 3), "/a.bin")[1]))
    (root / "a.bin").unlink()  # gone from under the open file
    assert response(file(4)[1])[0] == fs.RESULT_PATH_NOT_FOUND
    data = save.base + 0x1000
    _, msg = file(0, struct.pack("<I4xqq", 0, 0, 4), receives=[ipc.Buffer(data, 4)])
    assert response(msg)[0] == fs.RESULT_PATH_NOT_FOUND


def test_the_root_folder_can_be_emptied_but_not_deleted(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    root = save.session.obj.root
    (root / "dir").mkdir()
    (root / "a.bin").write_bytes(b"x")
    for command in (3, 4):  # DeleteDirectory and DeleteDirectoryRecursively
        for path in ("/", "", "/./"):
            assert response(save(command, b"", path)[1])[0] == fs.RESULT_DIRECTORY_NOT_DELETABLE, (command, path)
    assert sorted(f.name for f in root.iterdir()) == ["a.bin", "dir"]
    assert response(save(13, b"", "/")[1])[0] == 0  # CleanDirectoryRecursively
    assert root.is_dir() and list(root.iterdir()) == []


def test_sizes_and_entry_kinds_are_checked_before_anything_changes(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    root = save.session.obj.root
    assert response(save(0, struct.pack("<I4xq", 0, -1), "/a.bin")[1])[0] == fs.RESULT_INVALID_SIZE
    assert not (root / "a.bin").exists()

    (root / "a.bin").write_bytes(b"12345678")
    (root / "dir").mkdir()
    file = Requests(p, opened(p, save(8, struct.pack("<I", fs.MODE_WRITE), "/a.bin")[1]))
    data = save.base + 0x1000
    p.cpu.write(data, b"abcdefgh")
    _, msg = file(1, struct.pack("<I4xqq", 0, 0, 8), sends=[ipc.Buffer(data, 4)])  # 8 bytes asked, 4 sent
    assert response(msg)[0] == fs.RESULT_INVALID_SIZE and (root / "a.bin").read_bytes() == b"12345678"

    assert response(save(5, b"", "/dir", "/moved")[1])[0] == fs.RESULT_PATH_NOT_FOUND  # RenameFile of a folder
    assert response(save(6, b"", "/a.bin", "/moved")[1])[0] == fs.RESULT_PATH_NOT_FOUND  # and the other way
    assert (root / "dir").is_dir() and (root / "a.bin").is_file() and not (root / "moved").exists()
    assert response(save(6, b"", "/dir", "/moved")[1])[0] == 0 and (root / "moved").is_dir()
    assert response(save(5, b"", "/a.bin", "/b.bin")[1])[0] == 0 and (root / "b.bin").is_file()


def test_a_folder_lists_the_entries_it_had_when_it_was_opened(tmp_path):
    p = process()
    p.save_root = tmp_path
    save = Requests(p, opened(p, open_save(p)[1]))
    root = save.session.obj.root
    (root / "a.bin").write_bytes(b"123")
    (root / "b.bin").write_bytes(b"12345")
    (root / "sub").mkdir()
    directory = Requests(p, opened(p, save(9, struct.pack("<I", 3), "/")[1]))
    (root / "a.bin").unlink()  # deleted while the game reads the listing
    (root / "c.bin").write_bytes(b"new")

    data = save.base + 0x1000
    _, msg = directory(0, receives=[ipc.Buffer(data, 4 * 0x310)])
    assert response(msg)[0] == 0 and response(msg)[1][:8] == struct.pack("<q", 3)
    entries = [p.cpu.read(data + 0x310 * i, 0x310) for i in range(3)]
    assert [(e[: e.index(0)], *struct.unpack_from("<bxxxq", e, 0x304)) for e in entries] == [
        (b"a.bin", 1, 3), (b"b.bin", 1, 5), (b"sub", 0, 0)
    ]  # fmt: skip
