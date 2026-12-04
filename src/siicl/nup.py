"""Reader for NUP dump containers.

The layout was worked out from three samples and is described in
docs/nup-format.md. Values this module does not understand are kept in
`Nup.unknown` so they can be compared across samples.
"""

from __future__ import annotations

import hashlib
import struct
from compression import zstd
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Self

MAGIC = b"NUP"
TOC_MAGIC = b"TOC"
HEADER_SIZE = 0x80
CONTENTS_OFFSET = 0x30
CONTENT_RECORD_SIZE = 0x40
DIR_RECORD_SIZE = 0x18
FILE_ENTRY_SIZE = 0x50

COMPRESSION_NONE = 0
COMPRESSION_ZSTD = 1
COMPRESSION_NAMES = {COMPRESSION_NONE: "none", COMPRESSION_ZSTD: "zstd"}

METADATA_KINDS = {1: "NPDM copy", 3: "JPEG image", 5: "text", 8: "text"}

DEFAULT_MAX_READ = 2 << 30


class NupError(ValueError):
    """The file is not a NUP container, or it is damaged."""


@dataclass(frozen=True)
class NupFile:
    path: str
    size: int
    offset: int
    stored_size: int
    sha256: bytes
    compression: int

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class MetadataRecord:
    kind: int
    data: bytes

    @property
    def description(self) -> str:
        return METADATA_KINDS.get(self.kind, "unknown")


@dataclass(frozen=True)
class NupContent:
    """One tree of files in the container: the game as released, or an update to it.

    Each content holds the whole game at its version (its own exefs and its whole romfs), so the
    newest one is the game the console runs. Contents share stored data that they have in common.
    """

    program_id: int
    version: int
    metadata_offset: int
    metadata_size: int
    files: list[NupFile]
    kind: int  # unknown: 0 for a first content, 1 for an update, 0x101 in a one-content sample


@dataclass
class Nup:
    version: int
    title_id: int
    toc_sha256: bytes
    data_offset: int
    file_size: int
    contents: list[NupContent]
    unknown: dict[str, int] = field(default_factory=dict)

    @property
    def current(self) -> NupContent:
        """The content the game runs from: the newest version, and the last of equal ones."""
        return max(reversed(self.contents), key=lambda c: c.version)

    @property
    def files(self) -> list[NupFile]:
        return self.current.files

    @property
    def metadata_offset(self) -> int:
        return self.current.metadata_offset

    @property
    def metadata_size(self) -> int:
        return self.current.metadata_size


def _u32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _u64(buf: bytes, off: int) -> int:
    return struct.unpack_from("<Q", buf, off)[0]


def parse(header: bytes, toc: bytes) -> Nup:
    """Parse the header and the table of contents."""
    try:
        return _parse(header, toc)
    except struct.error as e:
        raise NupError(f"truncated NUP structure: {e}") from None


def _parse(header: bytes, toc: bytes) -> Nup:
    if len(header) < HEADER_SIZE or header[:3] != MAGIC:
        raise NupError("not a NUP container (magic is not 'NUP')")
    toc_sha = header[0x18:0x38]
    if hashlib.sha256(toc).digest() != toc_sha:
        raise NupError("table of contents does not match its SHA-256 hash")
    if toc[:3] != TOC_MAGIC:
        raise NupError("table of contents magic is not 'TOC'")

    content_count = _u32(toc, 0x04)
    dir_count = _u32(toc, 0x08)
    file_count = _u64(toc, 0x10)
    str_off, str_size = _u64(toc, 0x18), _u64(toc, 0x20)
    dirs_off = CONTENTS_OFFSET + content_count * CONTENT_RECORD_SIZE
    if content_count < 1 or dir_count < content_count or str_off + str_size > len(toc):
        raise NupError("table of contents has bad counts or offsets")
    files_off = dirs_off + dir_count * DIR_RECORD_SIZE
    nodes_off = files_off + file_count * FILE_ENTRY_SIZE
    if nodes_off > str_off:
        raise NupError("file entries overlap the string table")
    # The children of every directory, in one list: each directory's run of it starts at its
    # first-child index. An item is a node number: below the number of directory records it is a
    # directory record, and from there on a file entry.
    node_count = dir_count + file_count - content_count  # every directory and file but the roots
    if nodes_off + 4 * node_count != str_off:
        raise NupError("the child list does not end where the string table starts")
    nodes = struct.unpack_from(f"<{node_count}I", toc, nodes_off)
    strings = toc[str_off : str_off + str_size]

    def name_at(off: int, length: int) -> str:
        if off + length > len(strings):
            raise NupError("name is outside the string table")
        return strings[off : off + length].decode("utf-8", "replace")

    dirs = []
    for i in range(dir_count):
        o = dirs_off + i * DIR_RECORD_SIZE
        noff, nlen, first, count = struct.unpack_from("<IIII", toc, o)
        dirs.append((name_at(noff, nlen), first, count))

    raw_files = []
    for i in range(file_count):
        o = files_off + i * FILE_ENTRY_SIZE
        noff, nlen, size, offset, stored = struct.unpack_from("<IIQQQ", toc, o)
        digest = toc[o + 0x20 : o + 0x40]
        compression = _u32(toc, o + 0x40)
        raw_files.append((name_at(noff, nlen), size, offset, stored, digest, compression))

    owner: dict[int, int] = {}  # directory record -> the content whose tree holds it
    placed: set[int] = set()  # file entries found in a tree

    def claim(dir_index: int, content: int) -> None:
        """Mark a directory as found, before its path is built: each is in one place."""
        if dir_index in owner:
            if owner[dir_index] == content:
                raise NupError("a directory is in two places in a content's tree")
            raise NupError("a directory is in the trees of two contents")
        owner[dir_index] = content

    def tree(content: int, root: int) -> list[NupFile]:
        """The files under a content's root directory, with paths from that root."""
        if root >= dir_count:
            raise NupError("content refers to a directory that does not exist")
        found: list[tuple[int, NupFile]] = []
        claim(root, content)
        todo: list[tuple[int, str | None]] = [(root, None)]  # a directory, and its parent's path
        while todo:
            dir_index, parent = todo.pop()
            prefix = "" if parent is None else f"{parent}{dirs[dir_index][0]}/"
            _, first, count = dirs[dir_index]
            if count and first + count > node_count:  # an empty directory's first child is unused
                raise NupError("directory refers to a node that does not exist")
            for node in nodes[first : first + count]:
                if node < dir_count:
                    claim(node, content)
                    todo.append((node, prefix))  # siblings share their parent's path until visited
                elif node - dir_count < file_count:
                    if node - dir_count in placed:
                        raise NupError("a file entry is in two places")
                    placed.add(node - dir_count)
                    name, size, offset, stored, digest, comp = raw_files[node - dir_count]
                    found.append((node, NupFile(prefix + name, size, offset, stored, digest, comp)))
                else:
                    raise NupError("directory refers to a node that does not exist")
        return [f for _, f in sorted(found, key=lambda x: x[0])]  # in the order of the file entries

    contents = []
    for i in range(content_count):
        o = CONTENTS_OFFSET + i * CONTENT_RECORD_SIZE
        program_id, root, exefs, romfs, version, kind = struct.unpack_from("<QIIIII", toc, o)
        meta_off, meta_size = struct.unpack_from("<QQ", toc, o + 0x20)
        contents.append(NupContent(program_id, version, meta_off, meta_size, tree(i, root), kind))
        if any(0 < d < dir_count and owner.get(d) != i for d in (exefs, romfs)):
            raise NupError("a content's exefs or romfs directory is not in its tree")
    if len(placed) < file_count:
        raise NupError("a file entry is in no content's tree")

    return Nup(
        version=header[3],
        title_id=contents[0].program_id,
        toc_sha256=toc_sha,
        data_offset=_u64(header, 0x38),
        file_size=_u64(header, 0x40),
        contents=contents,
        unknown={
            "header_0x06": struct.unpack_from("<H", header, 0x06)[0],
            "header_0x48": _u32(header, 0x48),
        },
    )


def parse_metadata(block: bytes) -> list[MetadataRecord]:
    records = []
    off = 0
    while off + 8 <= len(block):
        kind, size = struct.unpack_from("<II", block, off)
        if off + 8 + size > len(block):
            raise NupError("metadata record runs past the end of the block")
        records.append(MetadataRecord(kind, block[off + 8 : off + 8 + size]))
        off += 8 + size
    return records


class NupReader:
    """Open a NUP container and read its files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._f: BinaryIO = open(self.path, "rb")
        try:
            header = self._f.read(HEADER_SIZE)
            if len(header) < HEADER_SIZE or header[:3] != MAGIC:
                raise NupError(f"{self.path} is not a NUP container")
            toc_off, toc_size = _u64(header, 0x08), _u64(header, 0x10)
            if toc_size > 64 << 20:
                raise NupError("table of contents is implausibly large")
            self._f.seek(toc_off)
            self.info = parse(header, self._f.read(toc_size))
        except BaseException:
            self._f.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._f.close()

    @property
    def files(self) -> list[NupFile]:
        return self.info.files

    def find(self, path: str) -> NupFile:
        for entry in self.info.files:
            if entry.path == path:
                return entry
        raise KeyError(path)

    def read(self, entry: NupFile, *, max_size: int = DEFAULT_MAX_READ) -> bytes:
        """Return the file's data, decompressed and checked against its hash."""
        if entry.size > max_size or entry.stored_size > max_size:
            raise NupError(f"{entry.path} is {entry.size} bytes, over the {max_size}-byte read limit")
        self._f.seek(entry.offset)
        raw = self._f.read(entry.stored_size)
        if len(raw) != entry.stored_size:
            raise NupError(f"{entry.path} runs past the end of the container")
        if entry.compression == COMPRESSION_ZSTD:
            try:
                data = zstd.decompress(raw)
            except zstd.ZstdError as e:
                raise NupError(f"{entry.path}: zstd data is damaged: {e}") from None
        elif entry.compression == COMPRESSION_NONE:
            data = raw
        else:
            raise NupError(f"{entry.path} uses unknown compression {entry.compression}")
        if len(data) != entry.size:
            raise NupError(f"{entry.path} decompressed to {len(data)} bytes, expected {entry.size}")
        if hashlib.sha256(data).digest() != entry.sha256:
            raise NupError(f"{entry.path} does not match its SHA-256 hash")
        return data

    def read_range(self, entry: NupFile, offset: int, size: int) -> bytes:
        """Part of a file that is stored without compression, without checking its hash."""
        if entry.compression != COMPRESSION_NONE:
            raise NupError(f"{entry.path} is compressed, so it can only be read whole")
        size = max(0, min(size, entry.size - offset))
        self._f.seek(entry.offset + offset)
        return self._f.read(size)

    def peek(self, entry: NupFile, n: int) -> bytes:
        """Return the first `n` stored bytes of an entry, without decompressing or checking it."""
        self._f.seek(entry.offset)
        return self._f.read(min(n, entry.stored_size))

    def metadata(self) -> list[MetadataRecord]:
        if not self.info.metadata_size:
            return []
        self._f.seek(self.info.metadata_offset)
        return parse_metadata(self._f.read(self.info.metadata_size))
