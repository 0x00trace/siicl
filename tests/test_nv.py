"""Tests for the GPU driver service (nvsrv) and the GPU memory manager, with requests the tests build."""

import struct

import pytest

from siicl import ipc, services
from siicl.kernel import Unimplemented
from siicl.services import gfx, nv
from tests.test_services import process, response, send, tipc

pytestmark = pytest.mark.usefixtures("cpu_backend")  # each test runs on Unicorn and on dynarmic


def ioctl3(fd, request, data=b"", out_sizes=(0x100, 0x100)):
    """An Ioctl3 request: the argument in a send static, the two outputs in receive statics."""
    return ipc.build(
        type=4,
        data=struct.pack("<IIII", ipc.CMIF_IN, 0, 12, 0) + struct.pack("<II", fd, request),
        statics=[ipc.Buffer(0x4800_0000, len(data), 0)],
        receive_list=[ipc.Buffer(0x4800_1000, out_sizes[0]), ipc.Buffer(0x4800_2000, out_sizes[1])],
    )


def open_device(p, session, path):
    p.cpu.write(0x4800_3000, path.encode() + b"\0")
    msg = ipc.build(
        type=4,
        data=struct.pack("<IIII", ipc.CMIF_IN, 0, 0, 0),
        statics=[ipc.Buffer(0x4800_3000, len(path) + 1, 0)],
    )
    text, reply = send(p, session, msg)
    return text, struct.unpack_from("<II", response(reply)[1])


def call_ioctl(p, session, fd, request, data):
    p.cpu.write(0x4800_0000, data)
    text, reply = send(p, session, ioctl3(fd, request, data))
    error = struct.unpack_from("<I", response(reply)[1])[0]
    return text, error, p.cpu.read(0x4800_1000, len(data)), p.cpu.read(0x4800_2000, 0x100)


@pytest.fixture
def driver():
    p = process()
    p.space.map(0x4800_0000, 0x4000, 3, 5, "buffers")
    return p, services.Session(nv.NvService(p))


def test_open_hands_out_fds_and_refuses_the_profiler(driver):
    p, session = driver
    text, (fd, error) = open_device(p, session, "/dev/nvhost-ctrl-gpu")
    assert (fd, error, text) == (1, 0, "nvsrv Open('/dev/nvhost-ctrl-gpu', fd 1)")
    _, (fd, error) = open_device(p, session, "/dev/nvhost-prof-gpu")
    assert error == nv.NV_NOT_SUPPORTED
    with pytest.raises(Unimplemented, match='device "/dev/nothing" is not implemented'):
        open_device(p, session, "/dev/nothing")


def test_characteristics_describe_the_switch_2_gpu(driver):
    p, session = driver
    fd = open_device(p, session, "/dev/nvhost-ctrl-gpu")[1][0]
    _, error, arg, out2 = call_ioctl(p, session, fd, 0xC0E04705, bytes(0xE0))
    arch, impl = struct.unpack_from("<II", out2)
    assert (error, arch | impl) == (0, 0x17E)  # GA10F in NVN's chip table
    assert struct.unpack_from("<Q", arg)[0] == nv.CHARACTERISTICS_SIZE and arg[0x10:0xE0] == out2[:0xD0]
    levels = struct.unpack_from("<9h", out2, 0x70)
    assert levels[0] >= 0x13 and levels[4] >= 6  # SM mapping enabled, at least NVN's minimum
    flags = struct.unpack_from("<Q", out2, 0x50)[0]
    assert flags & (1 << 8)  # SUPPORT_TSG enables timeslice groups
    assert flags & (1 << 26)  # SUPPORT_SYNCPOINT_ADDRESS makes NvRmGpu ask for the syncpoint shim
    assert flags & (1 << 34)  # SUPPORT_MAPPING_MODIFY lets NVN give a render target its memory kind
    assert flags & (1 << 35)  # SUPPORT_REMAP: without it NVN's virtual memory pools never get memory
    assert (flags >> 40) & 0xF == 0xF  # 2D, 3D, Compute and I2M engine classes enabled
    assert struct.unpack_from("<IIII", out2, 0x58)[1:] == (0xC797, 0xC7C0, 0xC76F)
    # SUPPORT_TSG_SUBCONTEXTS and the subcontexts a group has: NvRmGpu gives a group one subcontext
    # without them, and NVN then can't make more than one compute queue.
    assert flags & (1 << 22) and struct.unpack_from("<I", out2, 0xB4)[0] >= 4


def test_gpu_time_is_the_guest_time_in_nanoseconds(driver):
    p, session = driver
    fd = open_device(p, session, "/dev/nvhost-ctrl-gpu")[1][0]
    p.ticks = 19_200_000  # one second
    text, error, arg, _ = call_ioctl(p, session, fd, 0xC010471C, bytes(range(16)))
    assert (error, struct.unpack_from("<QQ", arg)) == (0, (1_000_000_000, 0))
    assert text.endswith("1000000000 ns)")


def test_unknown_ioctls_end_the_run_with_their_request(driver):
    p, session = driver
    fd = open_device(p, session, "/dev/nvhost-ctrl-gpu")[1][0]
    with pytest.raises(Unimplemented, match=r"ioctl 0xc0084799 \(type 'G', number 153, size 0x8"):
        call_ioctl(p, session, fd, 0xC0084799, bytes(8))


def test_unified_va_address_space_reports_overlapping_full_range_regions(driver):
    p, session = driver
    fd = open_device(p, session, "/dev/nvhost-as-gpu")[1][0]
    start, end = 0x800_0000, 0xA0_0000_0000
    call_ioctl(p, session, fd, 0x40284109, struct.pack("<IiIIQQQ", 0x4, 1, 0, 0, start, end, 0))
    _, error, arg, out2 = call_ioctl(p, session, fd, 0xC0404108, bytes(0x40))
    buf_size = struct.unpack_from("<I", arg, 8)[0]
    small = struct.unpack_from("<QI4xQ", out2, 0)
    big = struct.unpack_from("<QI4xQ", out2, 0x18)
    assert error == 0 and buf_size == 0x30 and arg[0x10:0x40] == out2[:0x30]
    assert small == (start, 0x1000, (end - start) // 0x1000)
    assert big == (start, 0x20000, (end - start) // 0x20000)
    assert small[0] == big[0]  # unified VA requires matching region base offsets


def test_split_va_address_space_reports_disjoint_regions(driver):
    p, session = driver
    fd = open_device(p, session, "/dev/nvhost-as-gpu")[1][0]
    start, end, split, big_page = 0x800_0000, 0xC0_0000_0000, 0x8_0000_0000, 0x10000
    call_ioctl(p, session, fd, 0x40284109, struct.pack("<IiIIQQQ", 0, 1, big_page, 0, start, end, split))
    _, error, arg, out2 = call_ioctl(p, session, fd, 0xC0404108, bytes(0x40))
    small = struct.unpack_from("<QI4xQ", out2, 0)
    big = struct.unpack_from("<QI4xQ", out2, 0x18)
    assert error == 0 and arg[0x10:0x40] == out2[:0x30]
    assert small == (start, 0x1000, (split - start) // 0x1000)
    assert big == (split, big_page, (end - split) // big_page)


def test_the_syncpoint_shim_lies_at_the_top_of_the_address_space(driver):
    p, session = driver
    fd = open_device(p, session, "/dev/nvhost-as-gpu")[1][0]
    start, end = 0x800_0000, 0xA0_0000_0000
    call_ioctl(p, session, fd, 0x40284109, struct.pack("<IiIIQQQ", 0x4, 1, 0, 0, start, end, 0))
    _, error, _, _ = call_ioctl(p, session, fd, 0x8010410B, b"")  # a read ioctl may send no input
    base, size, count = struct.unpack_from("<QII", p.cpu.read(0x4800_1000, 0x10))
    assert error == 0 and size == 0x1000 and count > 0 and base == end - size * count


def test_the_supervisor_reports_partitions_that_hold_the_cpu_mirror():
    p = process()
    session = services.Session(gfx.Session497(p))
    send(p, session, tipc(203, b"Gpu\0"))
    present, low, high = struct.unpack_from("<QQQ", p.cpu.read(p.main_thread.tls, 40), 12)
    assert present and low <= 0x800_0000 and high > 0x80_0000_0000 + (4 << 30)
    send(p, session, tipc(202, struct.pack("<I", 1)))
    assert struct.unpack_from("<QQ", p.cpu.read(p.main_thread.tls, 28), 12) == gfx.GSV_PARTITION


def test_gpu_memory_is_created_mapped_and_signals_its_address_space():
    p = process()
    spaces = gfx.Session497(p)
    _, msg = send(p, services.Session(spaces), tipc(12, struct.pack("<I", 1)))
    sync = p.handles.get(msg.move_handles[0])
    manager = services.Session(gfx.GpuMemoryManager(p, spaces))
    send(p, manager, tipc(101, struct.pack("<QQ", 0x105_0000_0000, 0x105_0000_1FFF) + bytes(8)))
    handle = struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 16), 12)[0]
    send(p, manager, tipc(211, struct.pack("<IQQQQ", 1, 0x105_0000_0000, 0x105_0000_1FFF, handle, 0)))
    memory = gfx.gpu_memory(p)
    assert memory.cpu_address(1, 0x105_0000_0010) == 0x105_0000_0010
    assert memory.cpu_address(1, 0x105_0000_2000) is None
    assert sync.signaled


def test_gpu_memory_finds_the_mapping_of_an_address_among_many():
    memory = gfx.GpuMemory()
    handle = memory.create(0x1000_0000, 0x10_0000)
    for i in reversed(range(100)):  # mapped out of order
        memory.map(1, 0x100_0000 + i * 0x2000, 0x1000, handle, i * 0x1000)
    assert memory.extent(1, 0x100_0000 + 37 * 0x2000 + 0x10) == (0x1000_0000 + 37 * 0x1000 + 0x10, 0x1000 - 0x10)
    assert memory.cpu_address(1, 0x100_0000 + 99 * 0x2000) == 0x1000_0000 + 99 * 0x1000
    assert memory.extent(1, 0x100_0000 + 37 * 0x2000 + 0x1000) is None  # the gap after it
    assert memory.extent(1, 0xFF_FFFF) is None and memory.extent(2, 0x100_0000) is None
    memory.destroy(handle)
    assert memory.extent(1, 0x100_0000) is None


def test_mapping_over_mapped_addresses_replaces_that_part_of_the_mapping():
    memory = gfx.GpuMemory()
    a, b = memory.create(0x1000_0000, 0x1_0000), memory.create(0x2000_0000, 0x1_0000)
    memory.map(1, 0x10_0000, 0x4000, a, 0)
    memory.map(1, 0x10_1000, 0x1000, b, 0)
    assert memory.cpu_address(1, 0x10_0800) == 0x1000_0800
    assert memory.extent(1, 0x10_1800) == (0x2000_0800, 0x800)
    assert memory.extent(1, 0x10_2000) == (0x1000_2000, 0x2000)
    memory.unmap(1, 0x10_0000, 0x4000)
    assert memory.mappings[1] == {} and memory.extent(1, 0x10_1800) is None


def test_an_empty_gpu_mapping_leaves_the_mapping_under_it():
    memory = gfx.GpuMemory()
    a, b = memory.create(0x1000_0000, 0x1_0000), memory.create(0x2000_0000, 0x1_0000)
    memory.map(1, 0x10_0000, 0x4000, a, 0)
    memory.map(1, 0x10_1000, 0, b, 0)
    memory.unmap(1, 0x10_2000, 0)
    assert memory.mappings[1] == {0x10_0000: (0x4000, a, 0)}
    assert memory.extent(1, 0x10_1000) == (0x1000_1000, 0x3000)


def test_unmapping_many_mappings_keeps_the_parts_around_the_range():
    memory = gfx.GpuMemory()
    handle = memory.create(0x1000_0000, 0x100_0000)
    for i in range(1000):
        memory.map(1, i * 0x1000, 0x1000, handle, i * 0x1000)
    memory.unmap(1, 0x800, 998 * 0x1000)  # from inside the first mapping to inside the one before the last
    assert sorted(memory.mappings[1]) == [0, 998 * 0x1000 + 0x800, 999 * 0x1000]
    assert memory._starts[1] == sorted(memory.mappings[1])
    assert memory.extent(1, 0x7FF) == (0x1000_07FF, 1)
    assert memory.extent(1, 0x800) is None and memory.extent(1, 998 * 0x1000 + 0x7FF) is None
    assert memory.extent(1, 998 * 0x1000 + 0x800) == (0x1000_0000 + 998 * 0x1000 + 0x800, 0x800)


def test_gpu_memory_unmap_and_destroy_remove_mappings_and_signal():
    p = process()
    spaces = gfx.Session497(p)
    _, msg = send(p, services.Session(spaces), tipc(12, struct.pack("<I", 1)))
    sync = p.handles.get(msg.move_handles[0])
    manager = services.Session(gfx.GpuMemoryManager(p, spaces))
    send(p, manager, tipc(101, struct.pack("<QQ", 0x105_0000_0000, 0x105_0000_2FFF) + bytes(8)))
    handle = struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 16), 12)[0]
    send(p, manager, tipc(211, struct.pack("<IQQQQ", 1, 0x105_0000_0000, 0x105_0000_2FFF, handle, 0)))
    sync.event.clear()

    # Unmapping the middle page keeps the first and last mapped and answers the size of the range.
    send(p, manager, tipc(213, struct.pack("<IQQB3xI", 1, 0x105_0000_1000, 0x105_0000_1FFF, 1, 1)))
    unmapped = struct.unpack_from("<Q", p.cpu.read(p.main_thread.tls, 20), 12)[0]
    memory = gfx.gpu_memory(p)
    assert unmapped == 0x1000
    assert sync.signaled
    assert memory.cpu_address(1, 0x105_0000_0010) == 0x105_0000_0010
    assert memory.cpu_address(1, 0x105_0000_1010) is None
    assert memory.cpu_address(1, 0x105_0000_2010) == 0x105_0000_2010

    sync.event.clear()
    send(p, manager, tipc(102, struct.pack("<II", handle, 1)))
    assert sync.signaled
    assert memory.cpu_address(1, 0x105_0000_0010) is None
    assert handle not in memory.handles


def test_a_sparse_region_maps_nothing_and_signals_its_sync_event():
    p = process()
    spaces = gfx.Session497(p)
    _, msg = send(p, services.Session(spaces), tipc(12, struct.pack("<I", 3)))
    sync = p.handles.get(msg.move_handles[0])
    manager = services.Session(gfx.GpuMemoryManager(p, spaces))
    # The client leaves the padding after each byte as it found it, so the test fills it with junk.
    arguments = struct.pack(
        "<IQQB3sB3sB3sB3sI", 1, 0x81_0000_0000, 0x81_000F_FFFF, 12, b"abc", 1, b"def", 0, b"ghi", 1, b"jkl", 3
    )
    text, _ = send(p, manager, tipc(214, arguments))
    assert text == (
        "gsv GPU memory command 214 (create sparse region)"
        "(space 1, 0x8100000000-0x81000fffff, pages of 0x1000, mode 1, 0, sync 1, event 3)"
    )
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)
    assert sync.signaled
    assert gfx.gpu_memory(p).cpu_address(1, 0x81_0000_0000) is None


def test_sparse_map_requests_put_memory_behind_a_sparse_region_and_take_it_away():
    p = process()
    tls = p.main_thread.tls
    spaces = gfx.Session497(p)
    _, msg = send(p, services.Session(spaces), tipc(12, struct.pack("<I", 2)))
    sync = p.handles.get(msg.move_handles[0])
    manager = services.Session(gfx.GpuMemoryManager(p, spaces))
    send(p, manager, tipc(101, struct.pack("<QQ", 0x105_0000_0000, 0x105_0000_3FFF) + bytes(8)))
    handle = struct.unpack_from("<I", p.cpu.read(tls, 16), 12)[0]
    send(p, manager, tipc(214, struct.pack("<IQQB3xB3xB3xB3xI", 1, 0x81_0000_0000, 0x81_000F_FFFF, 12, 1, 0, 1, 2)))
    assert gfx.gpu_memory(p).cpu_address(1, 0x81_0000_0000) is None
    sync.event.clear()

    # Two requests: map two pages of the memory from its second page, then unmap the second of them. The
    # client fills the bytes and words siicl doesn't read; the test puts junk there.
    requests = struct.pack("<QQBBBBIIIQ", 0x81_0000_0000, 0x2000, 0, 1, 0, 6, 0xAAAA, handle, 0xBBBB, 0x1000)
    requests += struct.pack("<QQBBBBIIIQ", 0x81_0000_1000, 0x1000, 0, 1, 0, 6, 0xAAAA, 0, 0xBBBB, 0)
    buffer, results = tls + 0x400, tls + 0x500
    p.cpu.write(buffer, requests)
    p.cpu.write(results, b"\xff\xff")
    request = tipc(
        216,
        struct.pack("<QIQB3xI", 1, 1, 0x28, 1, 2),
        sends=[ipc.Buffer(buffer, len(requests), 0)],
        receives=[ipc.Buffer(results, 2, 0)],
    )
    text, _ = send(p, manager, request)
    assert "0x8100000000+0x2000 to handle 1 + 0x1000, kind 6" in text
    assert struct.unpack_from("<IQ", p.cpu.read(tls, 20), 8) == (0, 2)
    assert p.cpu.read(results, 2) == b"\0\0"
    memory = gfx.gpu_memory(p)
    assert memory.cpu_address(1, 0x81_0000_0010) == 0x105_0000_1010
    assert memory.cpu_address(1, 0x81_0000_1010) is None
    assert sync.signaled

    # A request naming memory that is gone fails, and leaves the page as it was.
    gone = memory.create(0x106_0000_0000, 0x1000)
    memory.destroy(gone)
    p.cpu.write(buffer, struct.pack("<QQBBBBIIIQ", 0x81_0000_0000, 0x1000, 0, 1, 0, 6, 0, gone, 0, 0))
    request = tipc(
        216,
        struct.pack("<QIQB3xI", 1, 1, 0x28, 1, 2),
        sends=[ipc.Buffer(buffer, 0x28, 0)],
        receives=[ipc.Buffer(results, 1, 0)],
    )
    send(p, manager, request)
    assert p.cpu.read(results, 1) != b"\0" and memory.cpu_address(1, 0x81_0000_0010) == 0x105_0000_1010
    # So does one that runs past the end of the memory: two pages from its last.
    p.cpu.write(buffer, struct.pack("<QQBBBBIIIQ", 0x81_0000_0000, 0x2000, 0, 1, 0, 6, 0, handle, 0, 0x3000))
    p.cpu.write(results, b"\0")
    send(p, manager, request)
    assert p.cpu.read(results, 1) != b"\0" and memory.cpu_address(1, 0x81_0000_0010) == 0x105_0000_1010


def test_gpu_memory_kind_change_answers_the_incompressible_kind_and_signals():
    p = process()
    spaces = gfx.Session497(p)
    _, msg = send(p, services.Session(spaces), tipc(12, struct.pack("<I", 1)))
    sync = p.handles.get(msg.move_handles[0])
    manager = services.Session(gfx.GpuMemoryManager(p, spaces))
    send(p, manager, tipc(101, struct.pack("<QQ", 0x105_0000_0000, 0x105_0000_2FFF) + bytes(8)))
    handle = struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 16), 12)[0]
    send(p, manager, tipc(211, struct.pack("<IQQQQ", 1, 0x105_0000_0000, 0x105_0000_2FFF, handle, 0)))
    sync.event.clear()

    # The client leaves the padding after each byte as it found it, so the test fills it with junk.
    arguments = struct.pack("<IQQB3sB3sB3sI", 1, 0x105_0000_1000, 0x105_0000_1FFF, 8, b"abc", 6, b"def", 1, b"ghi", 1)
    send(p, manager, tipc(212, arguments))
    result, applied = struct.unpack_from("<IB", p.cpu.read(p.main_thread.tls, 17), 8)
    memory = gfx.gpu_memory(p)
    assert (result, applied) == (0, 6)
    assert sync.signaled
    assert memory.cpu_address(1, 0x105_0000_1010) == 0x105_0000_1010


def request(direction, kind, number, size):
    """A Linux ioctl request: direction (1 write, 2 read, 3 both), size, type and number."""
    return direction << 30 | size << 16 | ord(kind) << 8 | number


def test_a_channel_binds_to_an_address_space_and_a_scheduling_group(driver):
    p, session = driver
    _, (as_fd, _) = open_device(p, session, "/dev/nvhost-as-gpu")
    _, (tsg_fd, _) = open_device(p, session, "/dev/nvhost-tsg-gpu")
    _, (channel_fd, _) = open_device(p, session, "/dev/nvhost-gpu")
    fds = nv.state(p)["fds"]
    tsg, channel = fds[tsg_fd], fds[channel_fd]

    _, error, _, _ = call_ioctl(p, session, channel_fd, request(1, "H", 32, 4), struct.pack("<I", 1))
    assert error == 0 and channel.runlist == 1
    _, error, _, _ = call_ioctl(p, session, as_fd, request(1, "A", 1, 4), struct.pack("<i", channel_fd))
    assert error == 0 and channel.address_space is fds[as_fd]
    _, error, _, _ = call_ioctl(p, session, as_fd, request(1, "A", 1, 4), struct.pack("<i", tsg_fd))
    assert error == nv.NV_BAD_PARAMETER

    bind_ex = struct.pack("<iI", channel_fd, 3) + bytes(16)
    text, error, _, _ = call_ioctl(p, session, tsg_fd, request(3, "T", 11, 0x18), bind_ex)
    assert error == 0 and tsg.channels == [channel_fd] and channel.tsg is tsg and channel.subcontext == 3
    assert text.endswith(f"channel fd {channel_fd}, subcontext 3)")
    _, error, _, _ = call_ioctl(p, session, tsg_fd, request(1, "T", 2, 4), struct.pack("<i", channel_fd))
    assert error == 0 and tsg.channels == []
    _, error, _, _ = call_ioctl(p, session, tsg_fd, request(1, "T", 2, 4), struct.pack("<i", channel_fd))
    assert error == nv.NV_BAD_PARAMETER
    _, error, _, _ = call_ioctl(p, session, tsg_fd, request(1, "T", 1, 4), struct.pack("<i", channel_fd))
    assert error == 0 and tsg.channels == [channel_fd]
    _, error, _, _ = call_ioctl(p, session, tsg_fd, request(1, "T", 1, 4), struct.pack("<i", as_fd))
    assert error == nv.NV_BAD_PARAMETER


def test_a_scheduling_group_keeps_its_timeslice_and_settings(driver):
    p, session = driver
    _, (fd, _) = open_device(p, session, "/dev/nvhost-tsg-gpu")
    tsg = nv.state(p)["fds"][fd]
    _, error, arg, _ = call_ioctl(p, session, fd, request(2, "T", 10, 4), bytes(4))
    assert error == 0 and struct.unpack("<I", arg)[0] == nv.NvHostTsgGpu.TIMESLICE_US
    call_ioctl(p, session, fd, request(1, "T", 9, 4), struct.pack("<I", 2000))
    _, _, arg, _ = call_ioctl(p, session, fd, request(2, "T", 10, 4), bytes(4))
    assert struct.unpack("<I", arg)[0] == 2000
    for number, value in ((8, 5), (13, 7)):
        _, error, _, _ = call_ioctl(p, session, fd, request(3, "T", number, 4), struct.pack("<I", value))
        assert error == 0
    _, error, _, _ = call_ioctl(p, session, fd, request(1, "T", 7, 8), struct.pack("<II", 1, 2))
    assert (error, tsg.interleave, tsg.l2_max_ways) == (0, 5, 7)


def test_channel_setup_allocates_a_gpfifo_with_a_syncpoint_and_engine_objects(driver):
    p, session = driver
    _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
    _, (other, _) = open_device(p, session, "/dev/nvhost-gpu")
    channel = nv.state(p)["fds"][fd]

    alloc = request(3, "H", 26, 0x20)
    _, error, arg, _ = call_ioctl(p, session, fd, alloc, struct.pack("<III", 64, 2, 1) + bytes(20))
    assert error == 0 and (channel.gpfifo_entries, channel.inflight_jobs, channel.gpfifo_flags) == (64, 2, 1)
    assert struct.unpack_from("<II", arg, 12) == (1, 0)  # the fence: the channel's syncpoint, at 0
    _, _, arg, _ = call_ioctl(p, session, other, alloc, struct.pack("<III", 16, 1, 0) + bytes(20))
    assert struct.unpack_from("<II", arg, 12) == (2, 0)
    _, error, _, _ = call_ioctl(p, session, other, alloc, bytes(0x20))
    assert error == nv.NV_BAD_PARAMETER

    for class_number, obj_id in ((0x1234, 1), (0x5678, 2)):
        _, error, arg, _ = call_ioctl(p, session, fd, request(3, "H", 9, 0x10), struct.pack("<IIQ", class_number, 0, 0))
        assert error == 0 and struct.unpack_from("<Q", arg, 8)[0] == obj_id
    assert channel.objects == [(0x1234, 0), (0x5678, 0)]


def test_channel_settings_are_recorded(driver):
    p, session = driver
    _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
    channel = nv.state(p)["fds"][fd]
    calls = [
        (request(3, "H", 12, 0x18), struct.pack("<QQII", 0x40, 0x1000, 9, 0)),
        (request(1, "G", 20, 8), struct.pack("<Q", 0x1234_5678_9000)),
        (request(1, "H", 3, 4), struct.pack("<I", 500)),
        (request(1, "H", 13, 4), struct.pack("<I", 2)),
        (request(3, "H", 31, 8), struct.pack("<II", 1, 4)),
        (request(3, "H", 11, 0x10), struct.pack("<QII", 0x10_0000_0000, 1, 0)),
    ]
    for req, data in calls:
        _, error, _, _ = call_ioctl(p, session, fd, req, data)
        assert error == 0
    assert channel.error_notifier == (9, 0x40, 0x1000)
    assert (channel.user_data, channel.timeout_ms, channel.priority) == (0x1234_5678_9000, 500, 2)
    assert channel.preemption_modes == (1, 4) and channel.zcull == (0x10_0000_0000, 1)
    _, error, arg, _ = call_ioctl(p, session, fd, request(2, "G", 21, 8), bytes(8))
    assert error == 0 and struct.unpack("<Q", arg)[0] == 0x1234_5678_9000


def test_a_submit_advances_the_channel_syncpoint_and_logs_the_methods_it_writes(driver):
    from siicl.gpfifo import INCREASING, Entry, header

    p, session = driver
    _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
    channel = nv.state(p)["fds"][fd]
    call_ioctl(p, session, fd, request(3, "H", 26, 0x20), struct.pack("<III", 64, 2, 0) + bytes(20))
    # A pushbuffer in GPU memory at 0x10_0000_0000, which is the CPU's 0x4800_2000.
    words = [header(INCREASING, 0, 0x0, 1), 0xC797, header(INCREASING, 0, 0x200, 2), 1, 2]
    p.cpu.write(0x4800_2000, struct.pack(f"<{len(words)}I", *words))
    memory = gfx.gpu_memory(p)
    memory.map(1, 0x10_0000_0000, 0x1000, memory.create(0x4800_2000, 0x1000), 0)
    entries = struct.pack(
        "<QQ", Entry(0x10_0000_0000, 2, False, False).pack(), Entry(0x10_0000_0008, 3, False, True).pack()
    )

    def submit(flags, fence):
        arg = struct.pack("<QIIII", 0, 2, flags, *fence)
        p.cpu.write(0x4800_0000, arg)
        p.cpu.write(0x4800_0100, entries)
        msg = ipc.build(
            type=4,
            data=struct.pack("<IIII", ipc.CMIF_IN, 0, 11, 0) + struct.pack("<II", fd, request(3, "H", 27, 0x18)),
            statics=[ipc.Buffer(0x4800_0000, len(arg), 0), ipc.Buffer(0x4800_0100, len(entries), 1)],
            receive_list=[ipc.Buffer(0x4800_1000, 0x18)],
        )
        text, reply = send(p, session, msg)
        error = struct.unpack_from("<I", response(reply)[1])[0]
        return text, error, struct.unpack_from("<II", p.cpu.read(0x4800_1000, 0x18), 0x10)

    text, error, fence = submit(0x104, (0, 3))  # the work increments the syncpoint 3 times
    assert error == 0 and fence == (channel.syncpoint, 3) and nv.state(p)["syncpoints"][channel.syncpoint] == 3
    assert "2 entries, 5 words; gpu: 0 clears, 0 draws, 0 dispatches; methods host: 0x0 x1; 3D 0xc797: 0x200 x1" in text
    _, error, fence = submit(0x6, (0, 0))  # the driver adds an increment of 2
    assert error == 0 and fence == (channel.syncpoint, 5)
    _, error, _ = submit(0x101, (1, 1))  # waiting and incrementing by the fence's value can't be combined
    assert error == nv.NV_BAD_PARAMETER


def test_a_submit_writes_the_semaphores_its_work_releases(driver):
    from siicl.gpfifo import INCREASING, Entry, header

    p, session = driver
    _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
    call_ioctl(p, session, fd, request(3, "H", 26, 0x20), struct.pack("<III", 64, 2, 0) + bytes(20))
    # The pushbuffer releases a one-word 3D semaphore at GPU 0x10_0000_0800 (the CPU's 0x4800_2800)
    # and a host one at 0x10_0000_2000, which is not mapped.
    words = [
        header(INCREASING, 0, 0x0, 1), 0xC797,
        header(INCREASING, 0, 0x1B00, 4), 0x10, 0x800, 2, 1 << 28,
        header(INCREASING, 0, 0x10, 4), 0x10, 0x2000, 1, 2 | 1 << 24,
    ]  # fmt: skip
    p.cpu.write(0x4800_2000, struct.pack(f"<{len(words)}I", *words))
    memory = gfx.gpu_memory(p)
    memory.map(1, 0x10_0000_0000, 0x1000, memory.create(0x4800_2000, 0x1000), 0)
    entries = Entry(0x10_0000_0000, len(words), False, False).pack().to_bytes(8, "little")
    arg = struct.pack("<QIIII", 0, 1, 0x6, 0, 0)
    p.cpu.write(0x4800_0000, arg)
    p.cpu.write(0x4800_0100, entries)
    msg = ipc.build(
        type=4,
        data=struct.pack("<IIII", ipc.CMIF_IN, 0, 11, 0) + struct.pack("<II", fd, request(3, "H", 27, 0x18)),
        statics=[ipc.Buffer(0x4800_0000, len(arg), 0), ipc.Buffer(0x4800_0100, len(entries), 1)],
        receive_list=[ipc.Buffer(0x4800_1000, 0x18)],
    )
    text, _ = send(p, session, msg)
    assert struct.unpack("<I", p.cpu.read(0x4800_2800, 4))[0] == 2
    assert "releases 3D 0x1000000800 <- 0x2, host 0x1000002000 <- 0x1 (not mapped)" in text


def submit_words(p, session, fd, words):
    """Submit one pushbuffer entry of words, which the test keeps at GPU 0x10_0000_0000."""
    from siicl.gpfifo import Entry

    p.cpu.write(0x4800_2000, struct.pack(f"<{len(words)}I", *words))
    entries = Entry(0x10_0000_0000, len(words), False, False).pack().to_bytes(8, "little")
    arg = struct.pack("<QIIII", 0, 1, 0x6, 0, 0)
    p.cpu.write(0x4800_0000, arg)
    p.cpu.write(0x4800_0100, entries)
    msg = ipc.build(
        type=4,
        data=struct.pack("<IIII", ipc.CMIF_IN, 0, 11, 0) + struct.pack("<II", fd, request(3, "H", 27, 0x18)),
        statics=[ipc.Buffer(0x4800_0000, len(arg), 0), ipc.Buffer(0x4800_0100, len(entries), 1)],
        receive_list=[ipc.Buffer(0x4800_1000, 0x18)],
    )
    return send(p, session, msg)[0]


def test_channels_in_a_scheduling_group_share_its_macros(driver):
    from siicl import gpu, mme
    from siicl.gpfifo import INCREASING, NON_INCREASING, header
    from siicl.mme import LOAD0, OUT_ALU0, OUT_IMM1, ZERO, Out
    from tests.test_mme import alu, emit_method, inst, program

    p, session = driver
    memory = gfx.gpu_memory(p)
    memory.map(1, 0x10_0000_0000, 0x1000, memory.create(0x4800_2000, 0x1000), 0)
    _, (tsg_fd, _) = open_device(p, session, "/dev/nvhost-tsg-gpu")
    fds = []
    for _ in range(3):
        _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
        call_ioctl(p, session, fd, request(3, "H", 26, 0x20), struct.pack("<III", 64, 2, 0) + bytes(20))
        fds.append(fd)
    for fd in fds[:2]:  # the third channel stays out of the group
        call_ioctl(p, session, tsg_fd, request(3, "T", 11, 0x18), struct.pack("<iI", fd, 0) + bytes(16))

    def w(method, *values):
        return [header(INCREASING, 0, method, len(values)), *values]

    # A macro that writes its parameter to 0x1A08. One channel uploads it, the other calls it.
    emit = alu(mme.ADD, imm=emit_method(0x1A08))
    macro = program(inst(alu(mme.ADD, ZERO, ZERO, LOAD0), emit, Out(OUT_IMM1, OUT_ALU0)))
    upload = [*w(0x114, 0), header(NON_INCREASING, 0, 0x118, len(macro)), *macro, *w(0x11C, 5), *w(0x120, 0)]
    submit_words(p, session, fds[0], w(0, gpu.THREE_D) + upload)
    submit_words(p, session, fds[1], w(0, gpu.THREE_D) + w(mme.CALL_MACRO + 8 * 5, 7))
    submit_words(p, session, fds[2], w(0, gpu.THREE_D))
    channels = [nv.state(p)["fds"][fd] for fd in fds]
    assert channels[1].executor.engine(gpu.THREE_D).state(0x1A08) == 7
    assert channels[1].executor.ram.words is channels[0].executor.ram.words is not channels[2].executor.ram.words
    assert channels[2].executor.ram.starts[5] == 0


def test_channels_in_a_scheduling_group_keep_their_own_macro_data(driver):
    """The channels of a group share its macros but not the macro data RAM: a game keeps the state of
    each of its queues there, such as where the queue's ring of QMDs has got to."""
    from siicl import gpu, mme
    from siicl.gpfifo import INCREASING, NON_INCREASING, header
    from siicl.mme import LOAD0, OUT_ALU0, OUT_IMM1, ZERO, Out
    from tests.test_mme import alu, emit_method, inst, program

    p, session = driver
    memory = gfx.gpu_memory(p)
    memory.map(1, 0x10_0000_0000, 0x1000, memory.create(0x4800_2000, 0x1000), 0)
    _, (tsg_fd, _) = open_device(p, session, "/dev/nvhost-tsg-gpu")
    fds = []
    for subcontext in range(2):
        _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
        call_ioctl(p, session, fd, request(3, "H", 26, 0x20), struct.pack("<III", 64, 2, 0) + bytes(20))
        call_ioctl(p, session, tsg_fd, request(3, "T", 11, 0x18), struct.pack("<iI", fd, subcontext) + bytes(16))
        fds.append(fd)

    def w(method, *values):
        return [header(INCREASING, 0, method, len(values)), *values]

    store = program(inst(alu(mme.DWRITE, ZERO, ZERO, LOAD0)))  # data word 0 = the parameter
    emit = alu(mme.ADD, imm=emit_method(0x1A08))
    show = program(inst(alu(mme.DREAD, ZERO, ZERO, ZERO), emit, Out(OUT_IMM1, OUT_ALU0)))  # 0x1A08 = word 0
    words = store + show
    upload = [*w(0x114, 0), header(NON_INCREASING, 0, 0x118, len(words)), *words]
    upload += [*w(0x11C, 5), header(NON_INCREASING, 0, 0x120, 2), 0, len(store) // 3]  # slots 5 and 6
    submit_words(p, session, fds[0], w(0, gpu.THREE_D) + upload + w(mme.CALL_MACRO + 8 * 5, 7))
    submit_words(p, session, fds[1], w(0, gpu.THREE_D) + w(mme.CALL_MACRO + 8 * 5, 9))
    for fd, stored in zip(fds, (7, 9), strict=True):
        submit_words(p, session, fd, w(mme.CALL_MACRO + 8 * 6, 0))
        assert nv.state(p)["fds"][fd].executor.engine(gpu.THREE_D).state(0x1A08) == stored


def test_a_channel_bound_to_another_group_uses_that_groups_macros(driver):
    from siicl import gpu
    from siicl.gpfifo import INCREASING, header

    p, session = driver
    memory = gfx.gpu_memory(p)
    memory.map(1, 0x10_0000_0000, 0x1000, memory.create(0x4800_2000, 0x1000), 0)
    groups = [open_device(p, session, "/dev/nvhost-tsg-gpu")[1][0] for _ in range(2)]
    channels = []
    for group in groups:
        _, (fd, _) = open_device(p, session, "/dev/nvhost-gpu")
        call_ioctl(p, session, fd, request(3, "H", 26, 0x20), struct.pack("<III", 64, 2, 0) + bytes(20))
        call_ioctl(p, session, group, request(1, "T", 1, 4), struct.pack("<i", fd))
        channels.append(fd)
    bind = [header(INCREASING, 0, 0, 1), gpu.THREE_D]
    for fd in channels:
        submit_words(p, session, fd, bind)
    submit_words(p, session, channels[0], [header(INCREASING, 0, 0x1A08, 1), 5])  # state the channel keeps
    fds = nv.state(p)["fds"]
    moved, other = fds[channels[0]], fds[channels[1]]
    call_ioctl(p, session, groups[0], request(1, "T", 2, 4), struct.pack("<i", channels[0]))
    submit_words(p, session, channels[0], bind)  # unbound: macros of its own
    assert moved.executor.ram.words is not fds[groups[0]].macro_ram.words
    call_ioctl(p, session, groups[1], request(1, "T", 1, 4), struct.pack("<i", channels[0]))
    submit_words(p, session, channels[0], bind)
    assert moved.executor.ram.words is other.executor.ram.words
    assert moved.executor.engine(gpu.THREE_D).state(0x1A08) == 5
    # Bound straight to the first group again, it is no longer the second's to unbind.
    call_ioctl(p, session, groups[0], request(1, "T", 1, 4), struct.pack("<i", channels[0]))
    assert channels[0] not in fds[groups[1]].channels


def test_gpu_memory_writes_across_mappings_or_not_at_all(driver):
    p, _ = driver
    memory = gfx.gpu_memory(p)
    memory.map(1, 0x10_0000_0000, 0x1000, memory.create(0x4800_2000, 0x1000), 0)
    memory.map(1, 0x10_0000_1000, 0x1000, memory.create(0x4800_3000, 0x1000), 0)
    assert memory.write(p.cpu, 0x10_0000_0FFC, b"abcdefgh")
    assert p.cpu.read(0x4800_2FFC, 4) == b"abcd" and p.cpu.read(0x4800_3000, 4) == b"efgh"
    assert not memory.write(p.cpu, 0x10_0000_1FFC, b"12345678")  # runs past the second mapping
    assert p.cpu.read(0x4800_3FFC, 4) == bytes(4)
    assert memory.read(p.cpu, 0x10_0000_0FFC, 8) == b"abcdefgh"
