"""Tests for the save data file system of fsp-srv, with requests the tests build and a temporary folder."""

import struct

import pytest

from siicl import ipc, services
from siicl.services import fs
from tests.test_services import cmif, process, response, send

pytestmark = pytest.mark.usefixtures("cpu_backend")  # each test runs on Unicorn and on dynarmic

USER = (0x1111_2222_3333_4444, 0x5555_6666_7777_8888)


def opened(p, msg):
    assert response(msg)[0] == 0
    return services.Session(p.handles.get(msg.move_handles[0]).obj)


def open_save(p):
    attribute = struct.pack("<B7xQQQQBBH", 1, 0, *USER, 0, 1, 0, 0).ljust(0x48, b"\0")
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
    assert "user space, account save, program 0x0, user 55556666777788881111222233334444" in text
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


def save_key(user=USER):
    """The name of the folder that holds the save open_save opens, in the save root and in the store."""
    return f"1-1-{0:016x}-{user[1]:016x}{user[0]:016x}-{0:016x}-0"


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
    assert sorted(f.name for f in p.save_store.iterdir()) == [save_key()]  # no staging folders are left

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
