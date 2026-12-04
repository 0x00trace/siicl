"""ZBIC, the compression of some NSO segments (NSO flag bit 7).

ZBIC is Zstandard with one change: each FSE table description, the normalized
counts in front of a Huffman weight stream or a sequence code table, is coded
with binary interpolative coding (BIC) instead of Zstandard's own count coding.
Frames start with the magic `ZBIC` in place of Zstandard's. Everything else, the
frame and block headers, literals, Huffman streams and the sequence bitstream,
is standard. docs/zbic-format.md describes the BIC table description.

`decompress` rewrites each BIC table description into Zstandard's coding of the
same counts, so the frame becomes a standard Zstandard frame, and decodes that
with the standard library's `compression.zstd`.
"""

from __future__ import annotations

from compression import zstd

MAGIC = b"ZBIC"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

# Largest symbol of each table: Huffman weights, literal lengths, offsets, match lengths.
_MAX_WEIGHT_SYMBOL = 255
_MAX_LL, _MAX_OF, _MAX_ML = 35, 31, 52
_MIN_TABLE_LOG = 5
_BLOCK_MAX = 128 << 10  # largest block content Zstandard allows
# libzstd's streaming decoder refuses windows over 2**27 bytes unless told otherwise.
_DEFAULT_WINDOW_LOG_MAX = 27
_WINDOW_LOG_MAX = zstd.DecompressionParameter.window_log_max.bounds()[1]
# The decoder keeps at least 40 bits of the BIC number while bytes remain.
_REFILL_BELOW = 1 << 40
_CHAR_NUM_RADIX = 0x34


class ZbicError(ValueError):
    """The data is not ZBIC, or it is damaged."""


def _bic_order() -> list[tuple[int, int, int]]:
    """(middle, first, last) cumulative-count indices in the order BIC codes them.

    The order for 2**n counts is the last 2**n entries: the middle of [0, 2**n],
    then the upper half before the lower, recursively, and a final (0, 0, 1).
    """
    order = []

    def visit(lo: int, hi: int) -> None:
        if hi - lo < 2:
            return
        mid = (lo + hi) // 2
        order.append((mid, lo, hi))
        visit(mid, hi)
        visit(lo, mid)

    visit(0, 256)
    order.append((0, 0, 1))
    return order


_BIC_ORDER = _bic_order()


def read_bic_counts(buf: bytes, pos: int, end: int, max_symbol: int) -> tuple[list[int], int, int]:
    """Read a BIC table description at buf[pos:end].

    Returns the normalized counts (a count of -1 marks a low-probability symbol),
    the table log and the description's length in bytes.
    """
    if pos >= end:
        raise ZbicError("table description is empty")
    head = buf[pos]
    left = head & 0x7F  # bytes of the BIC number after the head byte
    low_prob = head >> 7
    if left + 1 >= end - pos:
        raise ZbicError("table description runs past its section")

    # The number is read from its last byte toward its first, refilled a byte at
    # a time whenever it falls below 2**40.
    def refill(value: int) -> int:
        nonlocal left
        while left and value < _REFILL_BELOW:
            value = (value << 8) | buf[pos + left]
            left -= 1
        return value

    value = refill(0)
    char_num = value % _CHAR_NUM_RADIX + 1
    value = refill(value // _CHAR_NUM_RADIX)
    if char_num > max_symbol:
        raise ZbicError(f"table description has {char_num + 1} symbols, more than {max_symbol + 1}")
    table_log = (value & 7) + _MIN_TABLE_LOG
    value = refill(value >> 3)
    total = 1 << table_log
    last = value % total + 1
    if low_prob:
        last += char_num + 1
    value = refill(value // total)

    # Cumulative counts, decoded at the middles of ever smaller intervals.
    size = 1 << char_num.bit_length()  # the power of two above char_num
    cum = [0] * (size + 1)
    cum[size] = last
    for mid, first, final in _BIC_ORDER[256 - size :]:
        lo, hi = cum[first], cum[final]
        if lo == hi:
            for i in range(first + 1, final):
                cum[i] = lo
        elif lo > hi:
            raise ZbicError("table description is damaged")
        else:
            span = hi - lo + 1
            cum[mid] = value % span + lo
            value = refill(value // span)

    counts = []
    previous = 0
    remaining = total
    for i in range(1, char_num + 2):
        count = cum[i] - previous - low_prob
        previous = cum[i]
        counts.append(count)
        remaining -= abs(count)
    if remaining or left:
        raise ZbicError("table description is damaged")
    return counts, table_log, (head & 0x7F) + 1


def write_zstd_counts(counts: list[int], table_log: int) -> bytes:
    """Code normalized counts as a Zstandard FSE table description (RFC 8878 4.1.1)."""
    acc = 0
    nbits_out = 0

    def put(value: int, nbits: int) -> None:
        nonlocal acc, nbits_out
        acc |= value << nbits_out
        nbits_out += nbits

    size = 1 << table_log
    remaining = size + 1
    threshold = size
    nbits = table_log + 1
    put(table_log - _MIN_TABLE_LOG, 4)
    symbol = 0
    previous_zero = False
    while symbol < len(counts) and remaining > 1:
        if previous_zero:
            start = symbol
            while symbol < len(counts) and counts[symbol] == 0:
                symbol += 1
            if symbol == len(counts):
                raise ZbicError("counts do not fill the table")
            while symbol >= start + 24:
                start += 24
                put(0xFFFF, 16)
            while symbol >= start + 3:
                start += 3
                put(3, 2)
            put(symbol - start, 2)
        count = counts[symbol]
        symbol += 1
        most = 2 * threshold - 1 - remaining
        remaining -= abs(count)
        count += 1
        if count >= threshold:
            count += most
        put(count, nbits - (count < most))
        previous_zero = count == 1
        if remaining < 1:
            raise ZbicError("counts overfill the table")
        while remaining < threshold:
            nbits -= 1
            threshold >>= 1
    if remaining != 1:
        raise ZbicError("counts do not fill the table")
    return acc.to_bytes((nbits_out + 7) // 8, "little")


def _convert_table(buf: bytes, pos: int, end: int, max_symbol: int) -> tuple[bytes, int]:
    counts, table_log, length = read_bic_counts(buf, pos, end, max_symbol)
    return write_zstd_counts(counts, table_log), pos + length


# Bits of each size field and header bytes of a compressed literals section, by Size_Format.
_LIT_FIELD_BITS = (10, 10, 14, 18)
_LIT_HEADER_BYTES = (3, 3, 4, 5)


def _literals(buf: bytes, pos: int, end: int, out: list[bytes]) -> int:
    """Copy the literals section at pos to out, rewriting a Huffman table's counts."""
    if pos >= end:
        raise ZbicError("block has no literals section")
    kind = buf[pos] & 3
    size_format = (buf[pos] >> 2) & 3
    if kind < 2:  # raw or RLE: no table
        header = (1, 2, 1, 3)[size_format]
        if pos + header > end:
            raise ZbicError("literals section runs past its block")
        regen = int.from_bytes(buf[pos : pos + header], "little") >> (3 if header == 1 else 4)
        stop = pos + header + (regen if kind == 0 else 1)
        if stop > end:
            raise ZbicError("literals section runs past its block")
        out.append(buf[pos:stop])
        return stop
    header = _LIT_HEADER_BYTES[size_format]
    bits = _LIT_FIELD_BITS[size_format]
    if pos + header > end:
        raise ZbicError("literals section runs past its block")
    fields = int.from_bytes(buf[pos : pos + header], "little") >> 4
    regen = fields & ((1 << bits) - 1)
    comp = fields >> bits
    body = pos + header
    stop = body + comp
    if stop > end:
        raise ZbicError("literals section runs past its block")
    if kind == 2 and comp == 0:
        raise ZbicError("compressed literals section has no Huffman table")
    if kind == 3 or buf[body] >= 128:  # treeless, or weights stored directly: no counts
        out.append(buf[pos:stop])
        return stop
    weights_size = buf[body]
    weights_end = body + 1 + weights_size
    if weights_end > stop:
        raise ZbicError("Huffman table runs past its literals section")
    counts, rest = _convert_table(buf, body + 1, weights_end, _MAX_WEIGHT_SYMBOL)
    table = counts + buf[rest:weights_end]
    if len(table) >= 128:
        raise ZbicError("Huffman table is too long for a Zstandard header")
    new_comp = comp - weights_size + len(table)
    if size_format == 0:
        if new_comp >= 1 << 10:
            raise ZbicError("single-stream literals section is too long for a Zstandard header")
    else:
        while max(regen, new_comp) >= 1 << _LIT_FIELD_BITS[size_format]:
            size_format += 1
            if size_format > 3:
                raise ZbicError("literals section is too long for a Zstandard header")
    bits = _LIT_FIELD_BITS[size_format]
    fields = kind | (size_format << 2) | (regen << 4) | (new_comp << (4 + bits))
    out.append(fields.to_bytes(_LIT_HEADER_BYTES[size_format], "little"))
    out.append(bytes((len(table),)))
    out.append(table)
    out.append(buf[weights_end:stop])
    return stop


def _block(buf: bytes, pos: int, end: int) -> bytes:
    """Rewrite one compressed block's table descriptions in Zstandard's coding."""
    out: list[bytes] = []
    pos = _literals(buf, pos, end, out)
    if pos >= end:
        raise ZbicError("block has no sequences section")
    first = buf[pos]
    if first == 0:
        out.append(buf[pos:end])
        return b"".join(out)
    header = 1 if first < 128 else 2 if first < 255 else 3
    if pos + header >= end:
        raise ZbicError("sequences section runs past its block")
    modes = buf[pos + header]
    out.append(buf[pos : pos + header + 1])
    pos += header + 1
    for shift, max_symbol in ((6, _MAX_LL), (4, _MAX_OF), (2, _MAX_ML)):
        mode = (modes >> shift) & 3
        if mode == 1:  # RLE: one byte
            if pos >= end:
                raise ZbicError("sequences section runs past its block")
            out.append(buf[pos : pos + 1])
            pos += 1
        elif mode == 2:  # FSE table
            counts, pos = _convert_table(buf, pos, end, max_symbol)
            out.append(counts)
    out.append(buf[pos:end])
    return b"".join(out)


def to_zstd(data: bytes) -> bytes:
    """Rewrite ZBIC frames as standard Zstandard frames of the same content."""
    return b"".join(_frames(data))


def _frames(data: bytes) -> list[bytes]:
    """Rewrite each ZBIC frame in data as a standard Zstandard frame."""
    if not data:
        raise ZbicError("no ZBIC frame")
    frames: list[bytes] = []
    pos = 0
    while pos < len(data):
        out: list[bytes] = []
        if data[pos : pos + 4] != MAGIC:
            raise ZbicError("not ZBIC data (magic is not 'ZBIC')")
        if pos + 5 > len(data):
            raise ZbicError("frame header is cut off")
        descriptor = data[pos + 4]
        if descriptor & 0x08:
            raise ZbicError("frame header has its reserved bit set")
        single_segment = descriptor & 0x20
        content_size_bytes = (1 if single_segment else 0, 2, 4, 8)[descriptor >> 6]
        header = 5 + (0 if single_segment else 1) + (0, 1, 2, 4)[descriptor & 3] + content_size_bytes
        if pos + header > len(data):
            raise ZbicError("frame header is cut off")
        out.append(ZSTD_MAGIC)
        out.append(data[pos + 4 : pos + header])
        pos += header
        while True:
            if pos + 3 > len(data):
                raise ZbicError("block header is cut off")
            word = int.from_bytes(data[pos : pos + 3], "little")
            last, kind, size = word & 1, (word >> 1) & 3, word >> 3
            body = pos + 3
            stop = body + (1 if kind == 1 else size)
            if kind == 3:
                raise ZbicError("block has the reserved type")
            if size > _BLOCK_MAX:
                raise ZbicError(f"block is larger than {_BLOCK_MAX} bytes")
            if stop > len(data):
                raise ZbicError("block runs past the end of the data")
            if kind == 2:
                block = _block(data, body, stop)
                if len(block) > _BLOCK_MAX:
                    # Zstandard encoders leave a block uncompressed unless it saves at
                    # least 1/256 of its size, so this needs a frame made by hand.
                    raise ZbicError(f"block grows past {_BLOCK_MAX} bytes when its tables are recoded")
                out.append((last | (kind << 1) | (len(block) << 3)).to_bytes(3, "little"))
                out.append(block)
            else:
                out.append(data[pos:stop])
            pos = stop
            if last:
                break
        if descriptor & 0x04:  # content checksum
            if pos + 4 > len(data):
                raise ZbicError("frame checksum is cut off")
            out.append(data[pos : pos + 4])
            pos += 4
        frames.append(b"".join(out))
    return frames


def decompress(data: bytes, max_size: int | None = None) -> bytes:
    """Decompress ZBIC data, refusing to produce more than max_size bytes."""
    if max_size is None:
        window_log = _WINDOW_LOG_MAX
    else:  # a single-segment frame's window is its whole content
        window_log = min(_WINDOW_LOG_MAX, max(_DEFAULT_WINDOW_LOG_MAX, (max_size - 1).bit_length()))
    options = {zstd.DecompressionParameter.window_log_max: window_log}
    out: list[bytes] = []
    total = 0
    for frame in _frames(data):
        decoder = zstd.ZstdDecompressor(options=options)
        limit = -1 if max_size is None else max_size + 1 - total
        try:
            chunk = decoder.decompress(frame, max_length=limit)
        except zstd.ZstdError as e:
            raise ZbicError(f"ZBIC data is damaged: {e}") from None
        total += len(chunk)
        if max_size is not None and total > max_size:
            raise ZbicError(f"ZBIC data decodes to more than {max_size} bytes")
        if not decoder.eof:
            raise ZbicError("ZBIC data is cut off")
        out.append(chunk)
    return b"".join(out)
