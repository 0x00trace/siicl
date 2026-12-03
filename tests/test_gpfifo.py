"""Tests for the GPFIFO and pushbuffer reader, with entries and pushbuffers the tests build."""

import struct

from siicl import gpfifo
from siicl.gpfifo import (
    IMMEDIATE,
    INCREASE_ONCE,
    INCREASING,
    NON_INCREASING,
    Decoder,
    Entry,
    Release,
    Semaphores,
    Write,
    header,
)


def test_entries_round_trip_and_unpack_their_fields():
    entry = Entry(0x10_2345_6780, 97, subroutine=True, sync=True)
    raw = entry.pack()
    assert raw & 0xFFFF_FFFF == 0x2345_6780 and (raw >> 32) & 0xFF == 0x10
    assert (raw >> 42) & 0x1F_FFFF == 97 and raw >> 63 == 1
    data = struct.pack("<QQ", raw, Entry(0x1000, 5, False, False).pack())
    assert gpfifo.parse_entries(data) == [entry, Entry(0x1000, 5, False, False)]


def test_methods_of_each_opcode_write_the_right_registers():
    words = [
        header(INCREASING, 1, 0x200, 3), 10, 11, 12,
        header(NON_INCREASING, 2, 0x300, 2), 20, 21,
        header(INCREASE_ONCE, 3, 0x400, 3), 30, 31, 32,
        header(IMMEDIATE, 4, 0x500, 0x1ABC),
        0,  # a no-op
    ]  # fmt: skip
    writes = list(Decoder().decode(words))
    assert writes == [
        Write(1, 0x200, 10), Write(1, 0x204, 11), Write(1, 0x208, 12),
        Write(2, 0x300, 20), Write(2, 0x300, 21),
        Write(3, 0x400, 30), Write(3, 0x404, 31), Write(3, 0x404, 32),
        Write(4, 0x500, 0x1ABC),
    ]  # fmt: skip


def test_old_form_headers_and_the_end_of_a_segment():
    old_increasing = 2 << 18 | 5 << 13 | 0x600  # count in bits 18-28, byte address in bits 2-12
    old_non_increasing = 2 << 29 | 1 << 18 | 0x700
    subdevice_mask = 1 << 16 | 0xFFF0  # opcode 0 with bits 16-17 set
    words = [old_increasing, 1, 2, old_non_increasing, 3, subdevice_mask, 7 << 29, header(INCREASING, 0, 0x800, 1), 4]
    assert list(Decoder().decode(words)) == [Write(5, 0x600, 1), Write(5, 0x604, 2), Write(0, 0x700, 3)]


def test_a_method_may_continue_into_the_next_segment():
    decoder = Decoder()
    assert list(decoder.decode([header(INCREASING, 0, 0x200, 3), 1])) == [Write(0, 0x200, 1)]
    assert list(decoder.decode([2, 3, header(IMMEDIATE, 0, 0x300, 9)])) == [
        Write(0, 0x204, 2),
        Write(0, 0x208, 3),
        Write(0, 0x300, 9),
    ]


def test_set_object_binds_subchannels_and_counts_go_by_class_and_method():
    decoder = Decoder()
    words = [
        header(INCREASING, 0, 0x0, 1), 0xC797,  # SET_OBJECT: subchannel 0 is the 3D class
        header(INCREASING, 3, 0x0, 1), 0x902D,  # subchannel 3 is 2D
        header(NON_INCREASING, 0, 0x1234, 2), 1, 2,
        header(IMMEDIATE, 3, 0x290, 1),
        header(IMMEDIATE, 5, 0x290, 1),  # an unbound subchannel
        header(IMMEDIATE, 3, 0x8, 0),  # a host method (NOP), whatever the subchannel
        6 << 29,  # a reserved opcode stops the segment
        header(IMMEDIATE, 3, 0x290, 1),
    ]  # fmt: skip
    list(decoder.decode(words))
    assert decoder.bindings == {0: 0xC797, 3: 0x902D}
    assert decoder.counts == {(None, 0x0): 2, (0xC797, 0x1234): 2, (0x902D, 0x290): 1, (-1, 0x290): 1, (None, 0x8): 1}
    assert decoder.errors == ["reserved opcode in word 0xc0000000"]
    assert decoder.summary() == "host: 0x0 x2, 0x8 x1; unbound: 0x290 x1; 2D 0x902d: 0x290 x1; 3D 0xc797: 0x1234 x2"


def test_segments_are_read_through_a_gpu_address_space():
    memory = {0x1000: struct.pack("<3I", header(IMMEDIATE, 0, 0x0, 0xA140), 7, 8)}
    entries = [Entry(0x1000, 3, False, False), Entry(0x9000, 2, False, False)]
    segments = list(gpfifo.read_segments(entries, lambda address, size: memory.get(address, None)))
    assert segments == [(entries[0], [header(IMMEDIATE, 0, 0x0, 0xA140), 7, 8]), (entries[1], None)]


def test_semaphore_releases_of_the_host_3d_and_copy_classes():
    semaphores = Semaphores(Decoder(), timestamp=lambda: 0x1234_5678_9ABC)
    words = [
        header(INCREASING, 0, 0x0, 1), 0xC797,  # subchannel 0 is 3D, 4 is DMA
        header(INCREASING, 4, 0x0, 1), 0xC7B5,
        header(INCREASING, 0, 0x10, 4), 0x10, 0x2000_0004, 7, 2 | 1 << 24,  # host: release 4 bytes
        header(INCREASING, 0, 0x10, 4), 0x10, 0x2000_0010, 8, 2,  # host: release 16 bytes
        header(INCREASING, 0, 0x10, 4), 0x10, 0x2000_0010, 9, 1,  # host: acquire, which does nothing
        header(INCREASING, 0, 0x1B00, 4), 0x10, 0x2000_0020, 2, 1 << 28,  # 3D: release one word
        header(INCREASING, 0, 0x1B00, 4), 0x10, 0x2000_0030, 3, 0,  # 3D: release four words
        header(IMMEDIATE, 0, 0x1B0C, 2 | 1 << 12),  # 3D: report only, payload, four words
        header(INCREASING, 4, 0x240, 3), 0x10, 0x2000_0040, 5,
        header(IMMEDIATE, 4, 0x300, 1 << 3 | 1 << 8),  # DMA: release one word after a copy
        header(INCREASING, 0, 0x5C, 5), 0x2000_0050, 0x10, 0xAABB, 0x1, 1 | 1 << 24 | 1 << 25,  # host: 64-bit
    ]  # fmt: skip
    stamp = 0x1234_5678_9ABC
    assert list(semaphores.run(words)) == [
        Release(0x10_2000_0004, struct.pack("<I", 7), "host"),
        Release(0x10_2000_0010, struct.pack("<IIQ", 8, 0, stamp), "host"),
        Release(0x10_2000_0020, struct.pack("<I", 2), "3D"),
        Release(0x10_2000_0030, struct.pack("<IIQ", 3, 0, stamp), "3D"),
        Release(0x10_2000_0030, struct.pack("<IIQ", 3, 0, stamp), "3D"),
        Release(0x10_2000_0040, struct.pack("<I", 5), "DMA"),
        Release(0x10_2000_0050, struct.pack("<QQ", 0x1_0000_AABB, stamp), "host"),
    ]
    assert not semaphores.skipped
    assert str(Release(0x10_2000_0004, struct.pack("<I", 7), "host")) == "host 0x1020000004 <- 0x7"


def test_counters_siicl_does_not_keep_report_zero():
    semaphores = Semaphores(Decoder())
    words = [
        header(INCREASING, 1, 0x0, 1),
        0xC797,
        header(INCREASING, 1, 0x1B00, 4),
        0,
        0x100,
        9,
        2 | 5 << 23 | 1 << 28,
    ]
    assert list(semaphores.run(words)) == [Release(0x100, bytes(4), "3D")]
    assert semaphores.skipped == {"3D report 5": 1}
