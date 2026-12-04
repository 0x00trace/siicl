import random
import time
import tracemalloc
from compression import zstd

import pytest

from siicl import zbic
from tests.builders import bic_counts, read_zstd_counts, zbic_compress

RNG = random.Random(7)
WORDS = [bytes(RNG.choice(b"etaoinshrdlucmfw") for _ in range(RNG.randint(1, 8))) for _ in range(400)]


def words(n: int) -> bytes:
    return b" ".join(RNG.choice(WORDS) for _ in range(n // 4))[:n]


def records(n: int) -> bytes:
    """Little-endian records with small fields, like code and tables."""
    out = bytearray()
    while len(out) < n:
        out += RNG.choice((RNG.getrandbits(32), RNG.randint(0, 40), 0x1000 * RNG.randint(0, 9))).to_bytes(4, "little")
    return bytes(out[:n])


SAMPLES = {
    "empty": b"",
    "short": b"hello, ZBIC",
    "words": words(300_000),
    "records": records(200_000),
    "noise": RNG.randbytes(5000),
    "skewed": bytes(min(255, int(RNG.expovariate(0.08))) for _ in range(50_000)),
    "run": b"a" * 300_000,  # later blocks are RLE blocks
}


@pytest.mark.parametrize("level", [1, 3, 19])
@pytest.mark.parametrize("name", SAMPLES)
def test_decompresses_frames(name, level):
    data = SAMPLES[name]
    frame = zbic_compress(data, level)
    assert frame[:4] == b"ZBIC"
    assert zbic.decompress(frame) == data


def test_samples_use_every_kind_of_table_description():
    stats = {}
    for data in SAMPLES.values():
        zbic_compress(data, 19, stats)
    assert stats["huffman"] and stats["sequence"] and stats["low_prob"] and stats["zero_runs"]


def test_standard_decoder_refuses_zbic_tables():
    frame = zbic_compress(SAMPLES["words"])
    with pytest.raises(zstd.ZstdError):
        zstd.decompress(zbic.ZSTD_MAGIC + frame[4:])


@pytest.mark.parametrize("seed", range(40))
def test_reads_bic_table_descriptions(seed):
    rng = random.Random(seed)
    table_log = rng.randint(5, 9)
    nsym = rng.randint(2, 53)
    low_prob = rng.random() < 0.5
    counts = [0] * nsym
    left = 1 << table_log
    for i in rng.sample(range(nsym), min(nsym, left)):
        if low_prob and rng.random() < 0.3:
            counts[i] = -1
            left -= 1
    while left:
        i = rng.randrange(nsym)
        if counts[i] >= 0 and (rng.random() < 0.7 or not any(counts)):
            take = rng.randint(1, left)
            counts[i] += take
            left -= take
    while counts[-1] == 0:
        counts.pop()
    counts.append(0)  # a trailing zero still belongs to the alphabet
    if len(counts) > 53:
        counts = counts[:53]
    desc = bic_counts(counts, table_log, low_prob)
    padded = desc + b"\0"  # a description is always followed by more of its section
    got, log, length = zbic.read_bic_counts(padded, 0, len(padded), 52)
    assert (got, log, length) == (counts, table_log, len(desc))
    # The standard coding of the same counts reads back to them.
    std = zbic.write_zstd_counts(got, log) + bytes(8)
    back, back_log, _ = read_zstd_counts(std, 0)
    assert back_log == log and back == counts[: len(back)] and not any(counts[len(back) :])


@pytest.mark.parametrize(
    ("counts", "table_log"),
    [
        ([40, 41, 35, 38, 49, 50, 38, 53, 31, 42, 49, 46], 9),
        ([4, 2, 3, 5, 2, 4, 3, 4, 2, 3, 4, 4, 1, 3, 2, 3, 3, 8, 2, 3, 8, 4, 0, 4, 6, 1, 4, 5, 7, 3, 5, 3, 5, 4, 4], 7),
    ],
)
def test_codes_tables_that_the_plain_spill_rule_loses(counts, table_log):
    desc = bic_counts(counts, table_log, False) + b"\0"
    assert zbic.read_bic_counts(desc, 0, len(desc), 52)[:2] == (counts, table_log)


HEAD = b"ZBIC" + bytes([0x20, 0])  # single segment, content size 0


def block(body: bytes, *, kind: int = 2, size: int | None = None) -> bytes:
    return (1 | kind << 1 | (len(body) if size is None else size) << 3).to_bytes(3, "little") + body


@pytest.mark.parametrize(
    "frame",
    [
        HEAD + block(b""),  # compressed block with no literals section
        HEAD + block(bytes([0b0100])),  # raw literals with a cut-off 2-byte header
        HEAD + block(bytes([0b1100, 0])),  # raw literals with a cut-off 3-byte header
        HEAD + block((2 | 5 << 4).to_bytes(3, "little")),  # Huffman literals with no table
        HEAD + block(bytes([0])),  # empty raw literals and no sequences section
        HEAD + block(b"", size=9),  # block runs past the data
        HEAD + bytes(2),  # cut-off block header
    ],
)
def test_rejects_damaged_blocks(frame):
    with pytest.raises(zbic.ZbicError):
        zbic.decompress(frame)


def test_stops_at_the_size_limit():
    frame = zbic_compress(bytes(64 << 20))
    tracemalloc.start()
    try:
        with pytest.raises(zbic.ZbicError, match="more than 4096 bytes"):
            zbic.decompress(frame, 4096)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 << 20
    assert zbic.decompress(frame, 64 << 20) == bytes(64 << 20)


def test_decodes_windows_over_128_mib():
    size = (128 << 20) + (128 << 10)
    blocks = size // (128 << 10)
    frame = b"ZBIC" + bytes([0xA0]) + size.to_bytes(4, "little")  # single segment, 4-byte size
    for i in range(blocks):  # RLE blocks of 128 KiB of zeros
        frame += (int(i == blocks - 1) | 1 << 1 | (128 << 10) << 3).to_bytes(3, "little") + b"\0"
    out = zbic.decompress(frame, size)
    assert len(out) == size and not any(out[:: 1 << 20])


def test_decodes_small_frames_with_large_windows():
    window = bytes([18 << 3])  # 2**(10 + 18) bytes: 256 MiB
    frame = b"ZBIC" + bytes([0]) + window + (1 | 25 << 3).to_bytes(3, "little") + b"x" * 25  # one raw block
    assert zbic.decompress(frame, 25) == b"x" * 25


def test_stops_at_the_first_frame_over_the_limit():
    frame = zbic_compress(random.Random(14).randbytes(1 << 20))
    stream = frame * 16
    tracemalloc.start()
    try:
        with pytest.raises(zbic.ZbicError, match="more than 4096 bytes"):
            zbic.decompress(stream, 4096)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 << 20


def test_decodes_concatenated_frames_in_linear_time():
    frame = zbic_compress(b"abc" * 10)

    def seconds(n: int) -> float:
        best = float("inf")
        for _ in range(2):
            start = time.perf_counter()
            assert zbic.decompress(frame * n, 30 * n) == b"abc" * 10 * n
            best = min(best, time.perf_counter() - start)
        return best

    assert seconds(80_000) < 8 * seconds(20_000)


def sequences_block(literals: int, filler: int) -> bytes:
    """A block of raw literals and one sequence whose literal-length table is FSE-coded."""
    counts = [0, 1, 0, 4, 0, 1, 0, 1, 0, 1, 56]  # its standard coding is 3 bytes longer
    head = (0 | 3 << 2 | literals << 4).to_bytes(3, "little")
    return head + bytes(literals) + bytes([1, 0x80]) + bic_counts(counts, 6, False) + bytes(filler)


def test_rejects_blocks_over_128_kib():
    body = sequences_block((1 << 20) - 1, 0)
    body += bytes((1 << 21) - 1 - len(body))
    with pytest.raises(zbic.ZbicError, match="larger than"):
        zbic.decompress(HEAD + block(body))


def test_rejects_blocks_that_outgrow_128_kib_when_recoded():
    body = sequences_block((128 << 10) - 30, 0)
    body += bytes((128 << 10) - len(body))
    with pytest.raises(zbic.ZbicError, match="grows past"):
        zbic.decompress(HEAD + block(body))


def test_rejects_empty_data():
    with pytest.raises(zbic.ZbicError, match="no ZBIC frame"):
        zbic.decompress(b"", 0)


def test_rejects_too_many_symbols():
    desc = bic_counts([1] * 40 + [24], 6, False) + b"\0"
    with pytest.raises(zbic.ZbicError, match="symbols"):
        zbic.read_bic_counts(desc, 0, len(desc), 35)


def test_widens_literals_header_when_the_standard_table_is_longer():
    # Huffman weight counts whose standard coding is longer than their BIC coding.
    counts = [0, 1, 0, 4, 0, 1, 0, 1, 0, 1, 56]
    bic = bic_counts(counts, 6, False)
    std = zbic.write_zstd_counts(counts, 6)
    assert len(std) > len(bic)
    streams = bytes(1023 - 1 - len(bic) - 10)
    weights = bic + bytes(10)
    comp = 1 + len(weights) + len(streams)
    assert comp == 1023
    header = (2 | 1 << 2 | 1000 << 4 | comp << 14).to_bytes(3, "little")
    section = header + bytes([len(weights)]) + weights + streams
    out = []
    assert zbic._literals(section, 0, len(section), out) == len(section)
    new = b"".join(out)
    fields = int.from_bytes(new[:4], "little")
    assert fields & 0xF == 2 | 2 << 2  # four streams, 14-bit sizes
    assert (fields >> 4) & 0x3FFF == 1000
    assert fields >> 18 == len(new) - 4
    assert new[4:] == bytes([len(std) + 10]) + std + bytes(10) + streams


def test_rejects_other_data():
    with pytest.raises(zbic.ZbicError, match="ZBIC"):
        zbic.decompress(zstd.compress(b"standard zstd"))
    frame = zbic_compress(SAMPLES["words"])
    with pytest.raises(zbic.ZbicError):
        zbic.decompress(frame[: len(frame) // 2])
