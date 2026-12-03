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
