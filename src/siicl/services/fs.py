"""The file system service, "fsp-srv": the game's romfs and its save data."""

from __future__ import annotations

import errno
import os
import shutil
import struct
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISDIR, S_ISREG

from siicl.services.base import Call, Service, command, service, stub


def fs_result(description: int) -> int:
    return (description << 9) | 2  # the fs module is 2


RESULT_PATH_NOT_FOUND = fs_result(1)
RESULT_PATH_ALREADY_EXISTS = fs_result(2)
RESULT_DIRECTORY_NOT_EMPTY = fs_result(8)
RESULT_USABLE_SPACE_NOT_ENOUGH = fs_result(30)
RESULT_DIRECTORY_NOT_DELETABLE = fs_result(6031)  # the root folder, which can be emptied but not deleted
RESULT_TARGET_NOT_FOUND = fs_result(1002)
RESULT_OUT_OF_RANGE = fs_result(3005)
RESULT_INVALID_PATH = fs_result(6001)
RESULT_INVALID_SIZE = fs_result(6062)  # a negative size, or a buffer shorter than the size
# A file used against its open mode: written past its end without the append bit, read without the
# read bit, written or resized without the write bit.
RESULT_APPEND_NOT_PERMITTED = fs_result(6201)
RESULT_READ_NOT_PERMITTED = fs_result(6202)
RESULT_WRITE_NOT_PERMITTED = fs_result(6203)
RESULT_PERMISSION_DENIED = fs_result(6400)

MODE_READ, MODE_WRITE, MODE_APPEND = 1, 2, 4

# The host's errors of a full disk or quota (EDQUOT, where the system has it), and of a permission it
# refuses or a read-only file system.
NO_SPACE_ERRORS = frozenset({errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})
DENIED_ERRORS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def host_result(error: OSError) -> int | None:
    """The FS result a console gives where the host file system raised `error`, or None for an error
    siicl does not expect. A file where a folder is expected, or the other way round, is not found, as
    the console looks a path up as the kind of entry the command works on. A full host disk is the
    console's lack of space, and a permission the host refuses is permission denied."""
    if isinstance(error, (FileNotFoundError, NotADirectoryError, IsADirectoryError)):
        return RESULT_PATH_NOT_FOUND
    if isinstance(error, FileExistsError):
        return RESULT_PATH_ALREADY_EXISTS
    if error.errno == errno.ENOTEMPTY:
        return RESULT_DIRECTORY_NOT_EMPTY
    if error.errno in NO_SPACE_ERRORS:
        return RESULT_USABLE_SPACE_NOT_ENOUGH
    if error.errno in DENIED_ERRORS:
        return RESULT_PERMISSION_DENIED
    return None


def answer_host_error(call: Call, error: OSError, what: str) -> int:
    """The FS result for a host error that stopped `what`, noted in the log by its errno name and not
    its text, which names a host path; an error siicl does not expect is raised again."""
    if (result := host_result(error)) is None:
        raise error
    call.note(f"{what}: {errno.errorcode.get(error.errno, error.errno)}")
    return result


class Storage(Service):
    """An IStorage over an image with read(offset, size) and size, such as the romfs."""

    name = "fs IStorage"

    def __init__(self, process, image, label: str) -> None:
        super().__init__(process)
        self.image = image
        self.label = label

    @command(0)
    def Read(self, call: Call) -> int:
        offset, size = call.args("qq")
        out = call.out_buffer(0)
        size = min(size, out.size)
        call.note(f"{self.label}, offset {offset:#x}, size {size:#x}")
        if offset < 0 or size < 0:
            return RESULT_OUT_OF_RANGE
        call.write(out, self.image.read(offset, size))
        return 0

    @command(4)
    def GetSize(self, call: Call) -> int:
        call.push("q", self.image.size)
        return 0

    Flush = stub(2, "Flush")


class File(Service):
    """An IFile over a host file. Its mode is a bit set: 1 read, 2 write, 4 append (writes may grow
    it). A command the mode does not allow fails with the result a console gives."""

    name = "fs IFile"

    def __init__(self, process, path: Path, mode: int, label: str) -> None:
        super().__init__(process)
        self.path, self.mode, self.label = path, mode, label

    def _run(self, action) -> int:
        """Run action(), answering a host error with the FS result for it."""
        try:
            return action() or 0
        except OSError as error:
            if (result := host_result(error)) is None:
                raise
            return result

    @command(0)
    def Read(self, call: Call) -> int:
        """Arguments: an option word, then the offset and size; the data goes to a receive buffer and
        the reply holds the number of bytes read."""
        _, offset, size = call.args("I4xqq")
        out = call.out_buffer(0)
        call.note(f"{self.label}, offset {offset:#x}, size {size:#x}")
        if not self.mode & MODE_READ:
            return RESULT_READ_NOT_PERMITTED
        if offset < 0 or size < 0:
            return RESULT_OUT_OF_RANGE

        def read() -> int | None:
            with self.path.open("rb") as f:
                if offset > f.seek(0, 2):
                    return RESULT_OUT_OF_RANGE
                f.seek(offset)
                data = f.read(min(size, out.size))
            call.write(out, data)
            call.note(f"read {len(data):#x}")
            call.push("q", len(data))
            return None

        return self._run(read)

    @command(1)
    def Write(self, call: Call) -> int:
        """Arguments: an option word, then the offset and size; the data comes in a send buffer,
        which must hold size bytes."""
        _, offset, size = call.args("I4xqq")
        data = call.in_buffer(0)[: max(size, 0)]
        call.note(f"{self.label}, offset {offset:#x}, size {size:#x}")
        if not self.mode & MODE_WRITE:
            return RESULT_WRITE_NOT_PERMITTED
        if offset < 0 or size < 0:
            return RESULT_OUT_OF_RANGE
        if len(data) < size:
            return RESULT_INVALID_SIZE

        def write() -> int | None:
            with self.path.open("r+b") as f:
                if offset + size > f.seek(0, 2) and not self.mode & MODE_APPEND:
                    return RESULT_APPEND_NOT_PERMITTED
                f.seek(offset)
                f.write(data)
            return None

        return self._run(write)

    Flush = stub(2, "Flush")

    @command(3)
    def SetSize(self, call: Call) -> int:
        (size,) = call.args("q")
        call.note(f"{self.label}, {size:#x}")
        if not self.mode & MODE_WRITE:
            return RESULT_WRITE_NOT_PERMITTED
        if size < 0:
            return RESULT_OUT_OF_RANGE

        def set_size() -> None:
            with self.path.open("r+b") as f:
                f.truncate(size)

        return self._run(set_size)

    @command(4)
    def GetSize(self, call: Call) -> int:
        return self._run(lambda: call.push("q", self.path.stat().st_size))


class Directory(Service):
    """An IDirectory: the entries of a host folder, read in 0x310-byte records (a NUL-terminated name
    of up to 0x300 bytes, an attribute byte, the type at 0x304, 0 for a folder and 1 for a file, and
    the size at 0x308). The filter is a bit set: 1 folders, 2 files. The entries are the folder's when
    it is opened, so that the game can delete entries as it reads them."""

    name = "fs IDirectory"
    ENTRY = 0x310

    def __init__(self, process, path: Path, filter: int) -> None:
        super().__init__(process)
        self.entries: list[tuple[str, int, int]] = []  # name, type, size
        for entry in sorted(path.iterdir()):
            try:
                info = entry.stat()
            except FileNotFoundError:
                continue  # removed while the folder was listed
            is_dir = S_ISDIR(info.st_mode)
            if (filter & 1 and is_dir) or (filter & 2 and S_ISREG(info.st_mode)):
                self.entries.append((entry.name, 0 if is_dir else 1, 0 if is_dir else info.st_size))
        self.next = 0

    @command(0)
    def Read(self, call: Call) -> int:
        out = call.out_buffer(0)
        records = []
        while self.next < len(self.entries) and (len(records) + 1) * self.ENTRY <= out.size:
            name, kind, size = self.entries[self.next]
            record = bytearray(self.ENTRY)
            encoded = name.encode()[:0x300]
            record[: len(encoded)] = encoded
            struct.pack_into("<bxxxq", record, 0x304, kind, size)
            records.append(bytes(record))
            self.next += 1
        call.write(out, b"".join(records))
        call.push("q", len(records))
        return 0

    @command(1)
    def GetEntryCount(self, call: Call) -> int:
        call.push("q", len(self.entries))
        return 0


class FileSystem(Service):
    """An IFileSystem over a host folder, for the game's save data. Paths come as NUL-terminated
    strings in send statics (0x301 bytes), absolute within the file system, such as "/data/a.bin"."""

    name = "fs IFileSystem"
    SPACE = 1 << 30  # the free and total space siicl reports, in bytes

    def __init__(self, process, root: Path, label: str, store: Path | None = None) -> None:
        super().__init__(process)
        self.root, self.label, self.store = root, label, store

    def _path(self, call: Call, index: int = 0) -> tuple[Path | None, str]:
        """The host path for the path in send static index, and the path as the game gave it; None if
        it leaves the file system."""
        text = call.in_buffer(index).split(b"\0", 1)[0].decode("utf-8", "replace")
        parts = [part for part in text.replace("\\", "/").split("/") if part not in ("", ".")]
        if ".." in parts:
            return None, text
        return self.root.joinpath(*parts), text

    def _run(self, call: Call, action, *, paths: int = 1) -> int:
        targets = [self._path(call, i) for i in range(paths)]
        call.note(f"{self.label} " + " -> ".join(repr(text) for _, text in targets))
        if any(path is None for path, _ in targets):
            return RESULT_INVALID_PATH
        try:
            return action(*(path for path, _ in targets)) or 0
        except OSError as error:
            if (result := host_result(error)) is None:
                raise
            return result

    @command(0)
    def CreateFile(self, call: Call) -> int:
        """Arguments: an option word (bit 0 asks for a large file) and the size."""
        _, size = call.args("I4xq")

        def create(path: Path) -> int | None:
            if size < 0:
                return RESULT_INVALID_SIZE  # before the file is created
            if not path.parent.is_dir():
                raise FileNotFoundError
            if path.is_dir():  # Windows refuses to open a folder as a permission, not EEXIST
                raise FileExistsError(path)
            with path.open("xb") as f:
                f.truncate(size)

        return self._run(call, create)

    @command(1)
    def DeleteFile(self, call: Call) -> int:
        def delete(path: Path) -> None:
            if path.is_dir() and not path.is_symlink():  # Windows refuses it as a permission, not EISDIR
                raise IsADirectoryError(path)
            path.unlink()

        return self._run(call, delete)

    @command(2)
    def CreateDirectory(self, call: Call) -> int:
        return self._run(call, lambda path: path.mkdir())

    def _delete_directory(self, call: Call, delete) -> int:
        """Delete the folder at the path with delete(path), unless it is the root folder: the console
        refuses that, and CleanDirectoryRecursively empties it."""

        def run(path: Path) -> int | None:
            if path == self.root:
                return RESULT_DIRECTORY_NOT_DELETABLE
            delete(path)
            return None

        return self._run(call, run)

    @command(3)
    def DeleteDirectory(self, call: Call) -> int:
        return self._delete_directory(call, Path.rmdir)

    @command(4)
    def DeleteDirectoryRecursively(self, call: Call) -> int:
        return self._delete_directory(call, shutil.rmtree)

    def _rename(self, call: Call, is_kind) -> int:
        """Rename the entry at the first path to the second when is_kind(entry) holds; the console
        looks the entry up as the kind the command renames, so another kind is not found."""

        def rename(old: Path, new: Path) -> None:
            if not is_kind(old):
                raise FileNotFoundError
            if new.exists():
                raise FileExistsError
            old.rename(new)

        return self._run(call, rename, paths=2)

    @command(5)
    def RenameFile(self, call: Call) -> int:
        return self._rename(call, Path.is_file)

    @command(6)
    def RenameDirectory(self, call: Call) -> int:
        return self._rename(call, Path.is_dir)

    @command(7)
    def GetEntryType(self, call: Call) -> int:
        def entry_type(path: Path) -> None:
            if not path.exists():
                raise FileNotFoundError
            call.push("I", 0 if path.is_dir() else 1)

        return self._run(call, entry_type)

    @command(8)
    def OpenFile(self, call: Call) -> int:
        (mode,) = call.args("I")

        def open_file(path: Path) -> None:
            if not path.is_file():
                raise FileNotFoundError
            call.push_object(File(self.process, path, mode, f"{self.label} {path.relative_to(self.root)}"))

        return self._run(call, open_file)

    @command(9)
    def OpenDirectory(self, call: Call) -> int:
        (filter,) = call.args("I")

        def open_directory(path: Path) -> None:
            if not path.is_dir():
                raise FileNotFoundError
            call.push_object(Directory(self.process, path, filter))

        return self._run(call, open_directory)

    @command(10)
    def Commit(self, call: Call) -> int:
        """Keep the files as they are now. The file system works on a copy of the save data (root);
        with a store, a commit replaces the store's folder with a copy of root, so that what the game
        commits stays for the next boot and what it writes without committing does not. A commit the
        host fails, on a full disk say, leaves the store's folder as the last commit that finished."""
        call.note(self.label)
        if self.store is not None:
            try:
                commit_folder(self.root, self.store)
            except OSError as error:  # the store keeps the last commit that finished
                return answer_host_error(call, error, "not committed")
        return 0

    @command(11)
    def GetFreeSpaceSize(self, call: Call) -> int:
        call.push("q", self.SPACE)
        return 0

    @command(12)
    def GetTotalSpaceSize(self, call: Call) -> int:
        call.push("q", self.SPACE)
        return 0

    @command(13)
    def CleanDirectoryRecursively(self, call: Call) -> int:
        def clean(path: Path) -> None:
            for entry in path.iterdir():
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()

        return self._run(call, clean)


SAVE_SPACES = {0: "system", 1: "user", 2: "SD system", 3: "temporary", 4: "SD user"}
SAVE_TYPES = {0: "system", 1: "account", 2: "BCAT", 3: "device", 4: "temporary", 5: "cache", 6: "system BCAT"}


def _commit_paths(target: Path) -> tuple[Path, Path]:
    """The folders a commit of target works with beside it: the new copy, and the copy it replaces."""
    return target.with_name(target.name + ".commit"), target.with_name(target.name + ".old")


if os.name == "nt":
    import msvcrt

    def _lock_file(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)  # msvcrt.locking locks from the file position
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:  # held by another handle: wait as flock does
                if error.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
                time.sleep(0.01)

    def _unlock_file(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_file(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock_file(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def save_lock(target: Path) -> Iterator[None]:
    """Hold the lock of the store folder target, waiting while another boot holds it. A boot holds it
    while it recovers, copies or replaces target, so that boots that share a store neither take each
    other's commit in progress for a stopped one nor move each other's copies. The lock is the file
    `<name>.lock` beside target, locked with flock on POSIX systems and msvcrt.locking on Windows;
    it stays, as removing it would let another boot lock a new file while one still holds the old.
    Each holder opens the file anew, so two holders in one process exclude each other too."""
    lock = target.with_name(target.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "ab") as f:
        _lock_file(f.fileno())
        try:
            yield
        finally:
            _unlock_file(f.fileno())


def recover_folder(target: Path) -> None:
    """Undo what a commit of target (commit_folder) that was stopped on the way left behind, so that
    target holds the last commit that finished. Without target, the .old copy is that commit: the run
    stopped between moving it aside and moving the new copy in. A leftover new copy is dropped, as the
    commit never answered the game, and so is a leftover .old copy beside target. The caller holds
    target's save_lock: without it, a commit in progress in another boot looks like a stopped one."""
    staged, old = _commit_paths(target)
    if not target.exists() and old.is_dir():
        old.rename(target)
    shutil.rmtree(staged, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)


def _copy_folder(source: Path, target: Path) -> None:
    """Copy the folder source to target, a new folder, as shutil.copytree does, but stop at the first
    host error and raise it as it is: copytree gathers them in a shutil.Error without their errno,
    which host_result needs."""

    def copy(source: Path, target: Path) -> None:
        target.mkdir(parents=True)
        for entry in source.iterdir():
            if entry.is_dir():
                copy(entry, target / entry.name)
            else:
                shutil.copy2(entry, target / entry.name)

    copy(source, target)


def copy_saved(target: Path, folder: Path) -> None:
    """Make folder a copy of the last commit in the store folder target, or an empty folder when
    target has none, holding target's lock while it recovers and copies target. A copy the host
    fails is removed, so that a later open does not take a part of the save for all of it."""
    with save_lock(target):
        recover_folder(target)  # a commit a run stopped in the middle of
        if target.is_dir():
            try:
                _copy_folder(target, folder)
            except OSError:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            return
    folder.mkdir(parents=True)


def commit_folder(source: Path, target: Path) -> None:
    """Replace the folder target with a copy of the folder source. The copy is written beside target
    first, and target is moved aside only until the copy takes its place, so that wherever a run stops
    on the way, recover_folder brings back either the last commit or this one, never a part of one.
    When the host fails a step, the last commit is put back at once and the error raised. It holds
    target's lock throughout, so the commits of two boots happen one after the other."""
    staged, old = _commit_paths(target)
    with save_lock(target):
        recover_folder(target)
        try:
            _copy_folder(source, staged)
            if target.exists():
                target.rename(old)
            staged.rename(target)
        except OSError:
            recover_folder(target)
            raise
        shutil.rmtree(old, ignore_errors=True)


@service("fsp-srv")
class FileSystemProxy(Service):
    name = "fsp-srv"

    SetCurrentProcess = stub(1, "SetCurrentProcess", "Q")
    DisableAutoSaveDataCreation = stub(1003, "DisableAutoSaveDataCreation")
    GetGlobalAccessLogMode = stub(1005, "GetGlobalAccessLogMode", None, "I", 0)
    OutputAccessLogToSdCard = stub(1006, "OutputAccessLogToSdCard")
    GetProgramIndexForAccessLog = stub(1011, "GetProgramIndexForAccessLog", None, "II", 0, 1)
    FlushAccessLogOnSdCard = stub(1016, "FlushAccessLogOnSdCard")

    @command(51)
    def OpenSaveDataFileSystem(self, call: Call) -> int:
        """Arguments: the save data space (a byte, padded to 8), then the save data attribute: the
        program ID (0 for the caller), the user ID (16 bytes), a system save data ID, the type, the
        rank and an index. siicl keeps each save in a folder of process.save_root named by the space
        and the attribute, with the caller's program ID for 0, and creates it when the game first
        opens it, as the console creates the save data a game declares when it starts. A save of the
        caller when its program ID is unknown (0) is not kept in process.save_store."""
        space, program, user_lo, user_hi, system_id, kind, rank, index = call.args("B7xQQQQBBH")
        name = f"{SAVE_TYPES.get(kind, f'type {kind}')} save"
        owner = program or getattr(self.process, "program_id", 0)
        key = f"{space}-{kind}-{owner:016x}-{user_hi:016x}{user_lo:016x}-{system_id:016x}-{rank}-{index}"
        call.note(
            f"{SAVE_SPACES.get(space, f'space {space}')} space, {name}, program {owner:#x}"
            + (" (the caller)" if not program else "")
            + f", user {user_hi:016x}{user_lo:016x}, system ID {system_id:#x}, rank {rank}, index {index}"
            + f": folder {key}"
        )
        root = getattr(self.process, "save_root", None)
        if root is None:
            return RESULT_TARGET_NOT_FOUND
        folder, store = root / key, getattr(self.process, "save_store", None)
        store = store / key if store is not None else None
        if store is not None and not owner:
            # Every title siicl does not know the program ID of, such as an extracted ExeFS without
            # main.npdm, would share this folder of the store: the save lasts for this boot only.
            call.note("the calling title's program ID is unknown, so the save is not kept in the --save folder")
            store = None
        try:
            if not folder.is_dir():
                if store is not None:
                    copy_saved(store, folder)
                else:
                    folder.mkdir(parents=True)
        except OSError as error:
            return answer_host_error(call, error, "not opened")
        call.push_object(FileSystem(self.process, folder, name, store))
        return 0

    @command(200)
    def OpenDataStorageByCurrentProcess(self, call: Call) -> int:
        romfs = getattr(self.process, "romfs", None)
        if romfs is None:
            return (1 << 9) | 2  # fs: path not found
        call.push_object(Storage(self.process, romfs, "romfs"))
        return 0

    @command(202)
    def OpenDataStorageWithProgramIndex(self, call: Call) -> int:
        call.note(f"program index {call.arg('B')}")
        return self.OpenDataStorageByCurrentProcess(call)
