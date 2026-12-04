"""Build synthetic NUP, NSO and NPDM files for tests.

Tests never use real game data (see CLAUDE.md); everything here is made up.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
import zlib
from compression import zstd
from pathlib import Path

from siicl import lz4, vzip

AS = shutil.which("aarch64-linux-gnu-as")
OBJCOPY = shutil.which("aarch64-linux-gnu-objcopy")
MARCH = (
    "armv9.5-a+sve2+sme+memtag+rng+ls64+mops+cssc+sm4+sha3+lse128+rcpc3+the+gcs+fp16fml+i8mm+bf16"
    "+crypto+flagm+predres+sb+ssbs+wfxt+hbc+fp16+dotprod+rcpc+lor+rdma+lse+crc+pauth+rcpc2+flagm2"
    "+frintts+jscvt+fcma"
)


def assemble(source: str, workdir: Path) -> bytes:
    """Assemble AArch64 source and return the raw bytes of its .text section."""
    src, obj, out = workdir / "t.s", workdir / "t.o", workdir / "t.bin"
    src.write_text(".text\n" + source + "\n", encoding="utf-8")
    done = subprocess.run([AS, f"-march={MARCH}", "-o", str(obj), str(src)], capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"the assembler refused the test program:\n{done.stderr}")
    subprocess.run([OBJCOPY, "-O", "binary", "-j", ".text", str(obj), str(out)], check=True)
    return out.read_bytes()


def build_nup(files, *, title_id=0x0400_0000_0000_1000, metadata=(), version=0x20000, kind=0x101, updates=()):
    """files: list of (path, data, zstd_compress). Paths are 'dir/name', or 'name' for a file at the root.

    updates: more contents after the first, each (program_id, version, files, metadata), as in a
    container that holds a game and an update to it.
    """
    contents = [(title_id, version, kind, files, metadata)]
    contents += [(pid, ver, 1, fs, meta) for pid, ver, fs, meta in updates]

    strings = bytearray()

    def add(name: str) -> tuple[int, int]:
        off = len(strings)
        strings.extend(name.encode())
        return off, len(name.encode())

    # Directory records and file entries: each content's tree in turn, depth first, each directory's
    # files before its subdirectories.
    dir_recs: list[tuple[tuple[int, int], list]] = []  # (name, children as ("dir", index) or ("file", index))
    file_recs: list[tuple[tuple[int, int], bytes, bool]] = []
    roots = []

    def emit(node: dict, name: tuple[int, int]) -> int:
        index = len(dir_recs)
        children: list = []
        dir_recs.append((name, children))
        for file_name, data, compress in node.get(None, []):
            children.append(("file", len(file_recs)))
            file_recs.append((add(file_name), data, compress))
        for sub, sub_node in node.items():
            if sub is not None:
                children.append(("dir", emit(sub_node, add(sub))))
        return index

    for _, _, _, fs, _ in contents:
        tree: dict = {}  # directory name -> its tree; None -> its files
        for path, data, compress in fs:
            *parts, name = path.split("/")
            node = tree
            for part in parts:
                node = node.setdefault(part, {})
            node.setdefault(None, []).append((name, data, compress))
        roots.append(emit(tree, (0, 0)))
    n_dirs = len(dir_recs)
    child_list, firsts = [], []
    for _, children in dir_recs:
        firsts.append(len(child_list))
        child_list += [i if what == "dir" else n_dirs + i for what, i in children]

    dirs_off = 0x30 + len(contents) * 0x40
    files_off = dirs_off + n_dirs * 0x18
    nodes_off = files_off + len(file_recs) * 0x50
    str_off = nodes_off + 4 * len(child_list)
    toc_size = (str_off + len(strings) + 15) & ~15
    data_off = 0x80 + toc_size

    pos = data_off
    stored_list = []
    for _, data, compress in file_recs:
        stored = zstd.compress(data) if compress else data
        stored_list.append((pos, stored))
        pos = (pos + len(stored) + 15) & ~15
    metas = []
    for _, _, _, _, meta in contents:
        block = b"".join(struct.pack("<II", k, len(d)) + d for k, d in meta)
        metas.append((pos if block else 0, block))
        pos += len(block)
    total = pos

    toc = bytearray(toc_size)
    toc[0:4] = b"TOC\x01"
    struct.pack_into("<III", toc, 4, len(contents), n_dirs, 0)
    struct.pack_into("<QQQ", toc, 0x10, len(file_recs), str_off, len(strings))
    for i, ((pid, ver, knd, _, _), root, (meta_off, block)) in enumerate(zip(contents, roots, metas, strict=True)):
        named = {
            strings[n[0] : n[0] + n[1]].decode(): j
            for what, j in dir_recs[root][1]
            if what == "dir"
            for n in [dir_recs[j][0]]
        }
        exefs, romfs = named.get("exefs", 0), named.get("romfs", 0)
        struct.pack_into("<QIIIII", toc, 0x30 + i * 0x40, pid, root, exefs, romfs, ver, knd)
        struct.pack_into("<QQ", toc, 0x30 + i * 0x40 + 0x20, meta_off, len(block))
    for i, ((name, children), first) in enumerate(zip(dir_recs, firsts, strict=True)):
        struct.pack_into("<IIII", toc, dirs_off + i * 0x18, *name, first, len(children))
    for i, ((name, data, compress), (off, stored)) in enumerate(zip(file_recs, stored_list, strict=True)):
        o = files_off + i * 0x50
        struct.pack_into("<IIQQQ", toc, o, *name, len(data), off, len(stored))
        toc[o + 0x20 : o + 0x40] = hashlib.sha256(data).digest()
        struct.pack_into("<I", toc, o + 0x40, 1 if compress else 0)
    for i, node in enumerate(child_list):
        struct.pack_into("<I", toc, nodes_off + 4 * i, node)
    toc[str_off : str_off + len(strings)] = strings

    header = bytearray(0x80)
    header[0:4] = b"NUP\x01"
    struct.pack_into("<HHQQ", header, 4, 0x80, 1, 0x80, toc_size)
    header[0x18:0x38] = hashlib.sha256(toc).digest()
    struct.pack_into("<QQI", header, 0x38, data_off, total, len(contents))

    out = bytearray(header + toc)
    for off, stored in stored_list:
        out.extend(b"\0" * (off - len(out)))
        out.extend(stored)
    for meta_off, block in metas:
        if block:
            out.extend(b"\0" * (meta_off - len(out)))
            out.extend(block)
    out.extend(b"\0" * (total - len(out)))
    return bytes(out)


def build_nso(
    text: bytes,
    rodata: bytes = b"ro",
    data: bytes = b"data",
    *,
    compress=True,
    zbic=False,
    hashed=True,
    bss=0x1000,
    module_id=b"\x11" * 32,
) -> bytes:
    segs = [text, rodata, data]
    pack = zbic_compress if zbic else lz4.compress_block
    stored = [pack(s) if compress else s for s in segs]
    header = bytearray(0x100)
    header[0:4] = b"NSO0"
    flags = (0b111 if compress else 0) | (0b111000 if hashed else 0) | (0x80 if zbic else 0)
    struct.pack_into("<I", header, 0x0C, flags)
    file_off, mem_off = 0x100, 0
    for i, s in enumerate(segs):
        struct.pack_into("<III", header, 0x10 + i * 0x10, file_off, mem_off, len(s))
        file_off += len(stored[i])
        mem_off += (len(s) + 0xFFF) & ~0xFFF
    struct.pack_into("<I", header, 0x3C, bss)
    header[0x40:0x60] = module_id
    struct.pack_into("<III", header, 0x60, *(len(s) for s in stored))
    for i, s in enumerate(segs):
        header[0xA0 + i * 0x20 : 0xC0 + i * 0x20] = hashlib.sha256(s).digest()
    return bytes(header) + b"".join(stored)


# ZBIC (NSO flag bit 7) is Zstandard whose FSE table descriptions use binary
# interpolative coding. The tests build ZBIC frames by compressing with the
# standard library's Zstandard and recoding each table description, with code
# kept apart from siicl.zbic so that a misreading of the format there can't
# cancel out here.


class _Bits:
    def __init__(self, data: bytes, pos: int):
        self.value = int.from_bytes(data[pos : pos + 64], "little")
        self.start = pos
        self.bit = 0

    def peek(self, n: int) -> int:
        return (self.value >> self.bit) & ((1 << n) - 1)

    def take(self, n: int) -> int:
        v = self.peek(n)
        self.bit += n
        return v

    def end(self) -> int:
        return self.start + (self.bit + 7) // 8


def read_zstd_counts(data: bytes, pos: int) -> tuple[list[int], int, int]:
    """Read a standard FSE table description: (counts, table log, end position)."""
    bits = _Bits(data, pos)
    table_log = bits.take(4) + 5
    remaining = (1 << table_log) + 1
    threshold = 1 << table_log
    nbits = table_log + 1
    counts: list[int] = []
    previous_zero = False
    while remaining > 1:
        if previous_zero:
            while True:
                repeat = bits.take(2)
                counts += [0] * repeat
                if repeat != 3:
                    break
        most = 2 * threshold - 1 - remaining
        if bits.peek(nbits - 1) < most:
            count = bits.take(nbits - 1)
        else:
            count = bits.take(nbits)
            if count >= threshold:
                count -= most
        count -= 1
        remaining -= abs(count)
        counts.append(count)
        previous_zero = count == 0
        while remaining < threshold:
            nbits -= 1
            threshold >>= 1
    return counts, table_log, bits.end()


def _bic_traversal(lo: int, hi: int) -> list[tuple[int, int, int]]:
    if hi - lo < 2:
        return []
    mid = (lo + hi) // 2
    return [(mid, lo, hi), *_bic_traversal(mid, hi), *_bic_traversal(lo, mid)]


def bic_counts(counts: list[int], table_log: int, low_prob: bool) -> bytes:
    """Code normalized counts as a ZBIC table description."""
    max_symbol = len(counts) - 1
    assert 1 <= max_symbol <= 52 and sum(abs(c) for c in counts) == 1 << table_log
    cum = [0]
    for c in counts:
        cum.append(cum[-1] + c + low_prob)
    size = 1 << max_symbol.bit_length()
    cum += [cum[-1]] * (size + 1 - len(cum))
    total = cum[-1] - (max_symbol + 1 if low_prob else 0)
    # Digits in the order the decoder takes them, each with its radix.
    digits = [(max_symbol - 1, 52), (table_log - 5, 8), (total - 1, 1 << table_log)]
    for mid, lo, hi in [*_bic_traversal(0, size), (0, 0, 1)]:
        if cum[lo] != cum[hi]:
            digits.append((cum[mid] - cum[lo], cum[hi] - cum[lo] + 1))
    # Encoders write the digits backward, spilling a byte whenever the state
    # would pass 2**48 + 2**32, as the encoder in Atmosphere's zstd does. That
    # rule loses a few tables (the decoder refills differently), so check each
    # result and try again from another final state, which the decoder ignores.
    for final in (0, *range(1 << 40, (1 << 40) + 64)):
        out = bytearray()
        state = final
        for digit, radix in reversed(digits):
            while (digit + radix * state) >> 32 > 0x10000:
                out.append(state & 0xFF)
                state >>= 8
            state = digit + radix * state
        while state:
            out.append(state & 0xFF)
            state >>= 8
        if len(out) < 128 and _read_digits(bytes(out), [r for _, r in digits]) == [d for d, _ in digits]:
            return bytes([low_prob << 7 | len(out)]) + bytes(out)
    raise ValueError(f"cannot code the counts {counts} at table log {table_log}")


def _read_digits(body: bytes, radices: list[int]) -> list[int] | None:
    """The digits a ZBIC decoder takes from a description's bytes, or None if bytes are left over."""
    left = len(body)

    def refill(value: int) -> int:
        nonlocal left
        while left and value < 1 << 40:
            left -= 1
            value = value << 8 | body[left]
        return value

    value = refill(0)
    digits = []
    for radix in radices:
        digits.append(value % radix)
        value = refill(value // radix)
    return None if left else digits


def _recode(data: bytes, pos: int, low_prob: bool, stats: dict) -> tuple[bytes, int]:
    counts, table_log, end = read_zstd_counts(data, pos)
    low_prob = low_prob or min(counts) < 0
    stats["low_prob"] = stats.get("low_prob", 0) + low_prob
    stats["zero_runs"] = stats.get("zero_runs", 0) + (0 in counts)
    return bic_counts(counts, table_log, low_prob), end


def _recode_block(b: bytes, stats: dict) -> bytes:
    out = bytearray()
    kind, fmt = b[0] & 3, (b[0] >> 2) & 3
    if kind < 2:
        head = (1, 2, 1, 3)[fmt]
        regen = int.from_bytes(b[:head], "little") >> (3 if fmt in (0, 2) else 4)
        pos = head + (regen if kind == 0 else 1)
        out += b[:pos]
    else:
        head, width = ((3, 10), (3, 10), (4, 14), (5, 18))[fmt]
        fields = int.from_bytes(b[:head], "little") >> 4
        regen, comp = fields & ((1 << width) - 1), fields >> width
        lits = b[head : head + comp]
        pos = head + comp
        if kind == 2 and lits[0] < 128:
            table, end = _recode(lits, 1, False, stats)
            stats["huffman"] = stats.get("huffman", 0) + 1
            weights = table + lits[end : 1 + lits[0]]
            assert len(weights) < 128
            lits = bytes([len(weights)]) + weights + lits[1 + lits[0] :]
        while fmt and max(regen, len(lits)) >= 1 << ((10, 10, 14, 18)[fmt]):
            fmt += 1
        head, width = ((3, 10), (3, 10), (4, 14), (5, 18))[fmt]
        out += (kind | fmt << 2 | regen << 4 | len(lits) << (4 + width)).to_bytes(head, "little")
        out += lits
    nseq = b[pos]
    if nseq == 0:
        return bytes(out + b[pos:])
    if nseq < 128:
        head = 1
    elif nseq < 255:
        head, nseq = 2, ((nseq - 128) << 8) + b[pos + 1]
    else:
        head, nseq = 3, b[pos + 1] + (b[pos + 2] << 8) + 0x7F00
    modes = b[pos + head]
    out += b[pos : pos + head + 1]
    pos += head + 1
    for shift in (6, 4, 2):
        mode = modes >> shift & 3
        if mode == 1:
            out += b[pos : pos + 1]
            pos += 1
        elif mode == 2:
            table, pos = _recode(b, pos, nseq >= 2048, stats)
            stats["sequence"] = stats.get("sequence", 0) + 1
            out += table
    return bytes(out + b[pos:])


def zbic_compress(data: bytes, level: int = 3, stats: dict | None = None) -> bytes:
    """Compress data as one ZBIC frame; stats counts the table descriptions recoded."""
    stats = {} if stats is None else stats
    src = zstd.compress(data, level)
    fhd = src[4]
    single = fhd & 0x20
    pos = 5 + (not single) + (0, 1, 2, 4)[fhd & 3] + (1 if single else 0, 2, 4, 8)[fhd >> 6]
    out = bytearray(b"ZBIC" + src[4:pos])
    while True:
        word = int.from_bytes(src[pos : pos + 3], "little")
        last, kind, size = word & 1, word >> 1 & 3, word >> 3
        body = src[pos + 3 : pos + 3 + (1 if kind == 1 else size)]
        if kind == 2:
            body = _recode_block(body, stats)
            stats["blocks"] = stats.get("blocks", 0) + 1
            out += (last | kind << 1 | len(body) << 3).to_bytes(3, "little") + body
        else:  # raw or RLE: an RLE block's size is the size it regenerates
            out += src[pos : pos + 3] + body
        pos += 3 + (1 if kind == 1 else size)
        if last:
            break
    return bytes(out + src[pos:])


def kac_svcs(svcs) -> list[int]:
    groups: dict[int, int] = {}
    for s in svcs:
        groups[s // 24] = groups.get(s // 24, 0) | (1 << (s % 24))
    return [(index << 29) | (mask << 5) | 0b1111 for index, mask in sorted(groups.items())]


def build_npdm(
    *,
    svcs=(0x01, 0x21, 0x80),
    services=(("fsp-srv", False), ("my:srv", True)),
    program_id=0x0400_0000_0000_1000,
    name="Application",
    acid_svcs=None,
) -> bytes:
    kac = [
        (3 << 24) | (0 << 16) | (24 << 10) | (59 << 4) | 0b0111,  # ThreadInfo
        *kac_svcs(svcs),
        (6 << 14) | 0x1FFF,  # MiscParams: program type 6
        (20 << 19) | (5 << 15) | 0x3FFF,  # KernelVersion 20.5
        (1023 << 16) | 0x7FFF,  # HandleTableSize
        (1 << 17) | 0xFFFF,  # MiscFlags
        0xFFFFFFFF,  # padding
    ]
    kac_raw = struct.pack(f"<{len(kac)}I", *kac)
    sac = b"".join(bytes([(len(n) - 1) | (0x80 if srv else 0)]) + n.encode() for n, srv in services)
    fac = struct.pack("<B3xQIIII", 1, 0x8000_0000_0000_0001, 0x1C, 0, 0x1C, 0)

    aci = bytearray(0x40)
    aci[0:4] = b"ACI0"
    struct.pack_into("<Q", aci, 0x10, program_id)
    fac_off = 0x40
    sac_off = fac_off + len(fac)
    kac_off = (sac_off + len(sac) + 15) & ~15
    struct.pack_into("<IIIIII", aci, 0x20, fac_off, len(fac), sac_off, len(sac), kac_off, len(kac_raw))
    aci.extend(fac + sac)
    aci.extend(b"\0" * (kac_off - len(aci)))
    aci.extend(kac_raw)

    acid_list = kac if acid_svcs is None else [kac[0], *kac_svcs(acid_svcs)]
    acid_kac = struct.pack(f"<{len(acid_list)}I", *acid_list)
    acid = bytearray(0x240)
    acid[0x200:0x204] = b"ACID"
    struct.pack_into("<IQQ", acid, 0x20C, 0, program_id, program_id)
    struct.pack_into("<IIIIII", acid, 0x220, 0x240, 0, 0x240, 0, 0x240, len(acid_kac))
    acid.extend(acid_kac)

    meta = bytearray(0x80)
    meta[0:4] = b"META"
    meta[0x0C] = 0x37
    meta[0x0E] = 44
    meta[0x0F] = 0
    struct.pack_into("<III", meta, 0x14, 0, 1, 0x100000)
    meta[0x20 : 0x20 + len(name)] = name.encode()
    aci_off = 0x80
    acid_off = (aci_off + len(aci) + 15) & ~15
    struct.pack_into("<IIII", meta, 0x70, aci_off, len(aci), acid_off, len(acid))
    meta.extend(aci)
    meta.extend(b"\0" * (acid_off - len(meta)))
    meta.extend(acid)
    return bytes(meta)


def build_vzip(files, *, aliases=None, keys=None, zip64_offsets=False) -> bytes:
    """files: list of (name, data, compress). aliases: {alias name: name of the file it shares data with}."""
    aliases = aliases or {}
    keys = keys or {}
    names = [n for n, _, _ in files] + list(aliases)
    strtab = bytearray()
    name_off = {}
    for n in names:
        name_off[n] = len(strtab)
        strtab += n.encode() + b"\0"
    index_size = vzip.HEADER_SIZE + vzip.RECORD_SIZE * len(names) + len(strtab)
    pos = (index_size + 15) & ~15

    body = bytearray()
    placed = {}  # name -> (data offset, stored, size, comp, crc, header offset)
    for name, data, compress in files:
        payload = b"".join(struct.pack("<I", len(blk)) + blk for blk in lz4.compress_linked(data)) if compress else data
        lho = pos + len(body)
        nb = name.encode()
        k = 2
        while (lho + 30 + len(nb) + 20 + 4 + k) % 16:
            k += 1
        extra = struct.pack("<HHQQ", 1, 16, len(data), len(payload)) + struct.pack("<HHH", 0xA11E, k, 16) + bytes(k - 2)
        body += struct.pack("<IHHHHHIIIHH", 0x04034B50, 45, 8, 0, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF, len(nb), len(extra))
        body += nb + extra
        data_off = pos + len(body)
        crc = zlib.crc32(data)
        body += payload
        body += struct.pack("<IIQQ", 0x08074B50, crc, len(payload), len(data))
        placed[name] = (data_off, len(payload), len(data), 1 if compress else 0, crc, lho)

    cd = bytearray()
    for name, _, _ in files:
        data_off, stored, size, comp, crc, lho = placed[name]
        nb = name.encode()
        z64 = struct.pack("<QQ", size, stored) + (struct.pack("<Q", lho) if zip64_offsets else b"")
        extra = struct.pack("<HH", 1, len(z64)) + z64 + struct.pack("<HHH", 0xA11E, 2, 16)
        field = 0xFFFFFFFF if zip64_offsets else lho
        cd += struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50,
            0x0A2D,
            45,
            8,
            0,
            0,
            0,
            crc,
            0xFFFFFFFF,
            0xFFFFFFFF,
            len(nb),
            len(extra),
            0,
            0,
            0,
            0,
            field,
        )
        cd += nb + extra
    cd_off = pos + len(body)
    z64_off = cd_off + len(cd)
    tail = struct.pack("<IQHHIIQQQQ", 0x06064B50, 44, 0x0A2D, 45, 0, 0, len(files), len(files), len(cd), cd_off)
    tail += struct.pack("<IIQI", 0x07064B50, 0, z64_off, 1)
    tail += struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 0xFFFF, 0xFFFF, len(cd), 0xFFFFFFFF, 0)

    records = []
    for n in names:
        data_off, stored, size, comp, _, _ = placed[aliases.get(n, n)]
        key = keys.get(n, vzip.key_for_name(n))
        records.append((key, struct.pack("<IIQQQII", name_off[n], 0x65FFFFFF, data_off, stored, size, comp, key)))
    records.sort(key=lambda kv: kv[0])
    index = struct.pack("<4sII", b"VZIP", len(names), len(strtab)) + b"".join(r for _, r in records) + strtab
    return index + bytes(pos - len(index)) + bytes(body) + bytes(cd) + tail
