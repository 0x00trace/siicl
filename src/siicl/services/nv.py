"""The GPU driver service, "nvsrv" on the Switch 2, which the graphics supervisor hands out.

In the sample it uses the commands of the Switch 1's "nvdrv" (see switchbrew's NV_services page):
Open a device by path, send it ioctls, Close it. An ioctl's request number has the Linux layout:
the direction in bits 30-31, the argument size in bits 16-29, a type byte in bits 8-15 and the
number in bits 0-7. siicl finds a device's handler by type and number, since argument sizes
differ between the Switch 1 and the Switch 2.

A device or ioctl that siicl does not implement ends the run, with its request and its input.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import ClassVar

from siicl import gpfifo, gpu, gpuvk, mme
from siicl.kernel import Event, Unimplemented
from siicl.services.base import Call, Service, command, stub

NV_OK = 0
NV_NOT_SUPPORTED = 2
NV_BAD_PARAMETER = 4


def describe_request(request: int) -> str:
    direction = ("none", "write", "read", "read and write")[request >> 30]
    kind = (request >> 8) & 0xFF
    label = chr(kind) if 0x20 <= kind < 0x7F else f"{kind:#x}"
    return f"{request:#010x} (type '{label}', number {request & 0xFF}, size {(request >> 16) & 0x3FFF:#x}, {direction})"


def ioctl(kind: str, number: int):
    """Mark a device method as the handler of ioctls with this type character and number."""

    def mark(fn):
        fn._ioctl = (ord(kind), number)
        return fn

    return mark


class Device:
    """An open device. Its ioctl handlers take (call, request, data) and return (error, data, data2):
    the argument written back, and for Ioctl3 a second output."""

    path: ClassVar[str] = "?"
    ioctls: ClassVar[dict[tuple[int, int], Callable]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.ioctls = {}
        for klass in reversed(cls.__mro__):
            for attr in vars(klass).values():
                if hasattr(attr, "_ioctl"):
                    cls.ioctls[attr._ioctl] = attr

    def __init__(self, process) -> None:
        self.process = process


DEVICES: dict[str, type[Device]] = {}

# Devices a game may not open, as on a retail console: Open fails. If the sample opens the GPU
# profiler, NVN closes it and every other device at once, so a retail console evidently refuses it.
UNAVAILABLE = {"/dev/nvhost-prof-gpu"}


def device(cls: type[Device]) -> type[Device]:
    DEVICES[cls.path] = cls
    return cls


def state(process) -> dict:
    st = process.services.setdefault("nv", {})
    if not st:
        st["fds"] = {}
        st["next_fd"] = 1
        st["syncpoints"] = [0]  # the value of each host1x syncpoint, by ID; ID 0 is reserved
    return st


def allocate_syncpoint(process) -> int:
    """A new syncpoint at value 0: the counter the GPU increments as it finishes work, which fences name."""
    syncpoints = state(process)["syncpoints"]
    syncpoints.append(0)
    return len(syncpoints) - 1


class NvService(Service):
    name = "nvsrv"

    @command(0)
    def Open(self, call: Call) -> int:
        path = call.in_buffer(0).split(b"\0", 1)[0].decode("ascii", "replace")
        call.note(repr(path))
        if path in UNAVAILABLE:
            call.note("not available")
            call.push("II", 0, NV_NOT_SUPPORTED)
            return 0
        cls = DEVICES.get(path)
        if cls is None:
            raise Unimplemented(f'the GPU driver device "{path}" is not implemented')
        st = state(self.process)
        fd = st["next_fd"]
        st["next_fd"] += 1
        st["fds"][fd] = cls(self.process)
        call.note(f"fd {fd}")
        call.push("II", fd, NV_OK)
        return 0

    def _ioctl(self, call: Call, outputs: int, inputs: int = 1) -> int:
        fd, request = call.args("II")
        dev = state(self.process)["fds"].get(fd)
        call.note(f"fd {fd}, {describe_request(request)}")
        if dev is None:
            call.push("I", NV_BAD_PARAMETER)
            return 0
        data = call.in_buffer(0)
        handler = dev.ioctls.get(((request >> 8) & 0xFF, request & 0xFF))
        if handler is None:
            second = f", second input {call.in_buffer(1).hex() or 'none'}" if inputs == 2 else ""
            raise Unimplemented(
                f"GPU driver ioctl {describe_request(request)} on {dev.path} is not implemented "
                f"(input {data.hex() or 'none'}{second})"
            )
        # A read-only ioctl may come with no input: the handler still gets the argument's full size.
        size = (request >> 16) & 0x3FFF
        error, out, out2 = handler(dev, call, request, bytearray(data).ljust(size, b"\0"))
        call.write(call.out_buffer(0), bytes(out))
        if outputs == 2 and out2 is not None:
            call.write(call.out_buffer(1), bytes(out2))
        call.push("I", error)
        return 0

    @command(1)
    def Ioctl(self, call: Call) -> int:
        return self._ioctl(call, 1)

    @command(2)
    def Close(self, call: Call) -> int:
        fd = call.arg("I")
        call.note(f"fd {fd}")
        state(self.process)["fds"].pop(fd, None)
        call.push("I", NV_OK)
        return 0

    @command(11)
    def Ioctl2(self, call: Call) -> int:
        return self._ioctl(call, 1, inputs=2)

    @command(12)
    def Ioctl3(self, call: Call) -> int:
        return self._ioctl(call, 2)

    # An event a device signals, such as an error notifier: the fd and the event's number.
    @command(4)
    def QueryEvent(self, call: Call) -> int:
        fd, number = call.args("II")
        call.note(f"fd {fd}, event {number}")
        events = state(self.process).setdefault("events", {})
        event = events.setdefault((fd, number), Event(f"GPU driver fd {fd} event {number}"))
        call.copy(event.readable)
        call.push("I", NV_OK)
        return 0

    SetAruid = stub(8, "SetAruid", None, "I", NV_OK)
    SetGraphicsFirmwareMemoryMarginEnabled = stub(13, "SetGraphicsFirmwareMemoryMarginEnabled", "B")


# The GPU siicl describes: the Switch 2's GA10F. The Switch 2's characteristics structure is 0xD0
# bytes. Up to 0x70 it has the fields of the Switch 1's 0xA0-byte structure (Linux nvgpu's
# nvgpu_gpu_characteristics). At 0x70 come nine signed 16-bit values that NVN reads and compares
# like nvgpu's interface levels (the last ioctl number of each driver interface): it refuses a value
# at 0x78 below 6 and enables features above 7, 0xA, 0x12, 0x1F, 0x24, 0x26 and 0x2A. siicl gives 0x40
# to all nine, and puts the Switch 1's remaining fields after them. See docs/boot.md.
CHARACTERISTICS = dict(
    arch=0x170,  # NVN looks up arch | impl in its chip table: 0x17E is GA10F, the Switch 2's GPU
    impl=0xE,
    rev=0xA1,
    num_gpc=1,
    l2_cache_size=0x100000,
    video_memory_size=0,
    num_tpc_per_gpc=6,
    bus_type=0x20,  # AXI
    big_page_size=0x20000,
    compression_page_size=0x20000,
    pde_coverage_bit_count=0x1B,
    available_big_page_sizes=0x30000,
    gpc_mask=1,
    sm_version=0x808,  # GA10F (Switch 2) is SM 8.8; NVN's internal shader lookup requires 0x808
    spa_version=0x808,
    warp_count=0x30,
    va_bit_count=0x28,
    # Bit 8 (SUPPORT_TSG) enables timeslice groups; bit 26 (SUPPORT_SYNCPOINT_ADDRESS) makes NvRmGpu
    # ask the address space for the syncpoint shim ('A' 11), without which it can't find a syncpoint's
    # GPU address and aborts; bits 40..43 enable the 2D, 3D, Compute and I2M engine classes in NvRmGpu's
    # class list. Bit 34 (SUPPORT_MAPPING_MODIFY) lets NvRmGpu change the memory kind of a mapping: without
    # it NVN can't initialize a texture in a compressible pool whose kind isn't the device's default (a
    # render target), and the texture's GPU address stays 0. Bit 22 (SUPPORT_TSG_SUBCONTEXTS) makes
    # NvRmGpu read max_subctx_count; see there. Bit 35 (SUPPORT_REMAP) gives NvRmGpu's device information
    # a batch of 256 remap operations: without it the batch is 0, and NVN's nvnMemoryPoolMapVirtual maps
    # nothing, so a virtual pool (a sparse region) never has memory behind it.
    flags=0x55 | (1 << 8) | (1 << 22) | (1 << 26) | (1 << 34) | (1 << 35) | (0xF << 40),
    twod_class=0x902D,
    threed_class=0xC797,  # AMPERE_B
    compute_class=0xC7C0,  # AMPERE_COMPUTE_B
    gpfifo_class=0xC76F,  # AMPERE_CHANNEL_GPFIFO_B
    inline_to_memory_class=0xA140,
    dma_copy_class=0xC7B5,  # AMPERE_DMA_COPY_B
    interface_levels=(0x40,) * 9,
    max_fbps_count=1,
    max_ltc_per_fbp=2,
    max_lts_per_ltc=2,
    max_gpc_count=1,
    rop_l2_en_mask=0x21D70,
    chipname=b"ga10f",
    # At 0xB4: the subcontexts (VEIDs) of a timeslice group, which NvRmGpu reads when bit 22 of the flags
    # is set. Without it a group has one subcontext, and NVN can make one compute queue: the
    # initialization of the next fails, and a game that ignores the failure submits to a queue that was
    # never set up. Ampere GPUs have 64.
    max_subctx_count=64,
)
CHARACTERISTICS_SIZE = 0xD0


def characteristics() -> bytes:
    c = CHARACTERISTICS
    raw = struct.pack(
        "<IIIIQQIIIIIIIIIIIIQIIIIII9hxxIIIIIIII8sQI",
        c["arch"], c["impl"], c["rev"], c["num_gpc"],
        c["l2_cache_size"], c["video_memory_size"],
        c["num_tpc_per_gpc"], c["bus_type"], c["big_page_size"], c["compression_page_size"],
        c["pde_coverage_bit_count"], c["available_big_page_sizes"], c["gpc_mask"],
        c["sm_version"], c["spa_version"], c["warp_count"], c["va_bit_count"], 0,
        c["flags"],
        c["twod_class"], c["threed_class"], c["compute_class"], c["gpfifo_class"],
        c["inline_to_memory_class"], c["dma_copy_class"],
        *c["interface_levels"],
        c["max_fbps_count"], 0, c["max_ltc_per_fbp"], c["max_lts_per_ltc"], 0, c["max_gpc_count"],
        c["rop_l2_en_mask"], 0,
        c["chipname"], 0, c["max_subctx_count"],
    )  # fmt: skip
    assert len(raw) <= CHARACTERISTICS_SIZE
    return raw.ljust(CHARACTERISTICS_SIZE, b"\0")


@device
class NvHostCtrlGpu(Device):
    """Queries about the GPU itself."""

    path = "/dev/nvhost-ctrl-gpu"

    # The two zcull queries answer what emulators of the Switch 1 answer for its GPU.
    @ioctl("G", 1)
    def ZcullGetCtxSize(self, call: Call, request: int, data: bytearray):
        return NV_OK, struct.pack("<I", 0x1), None

    @ioctl("G", 2)
    def ZcullGetInfo(self, call: Call, request: int, data: bytearray):
        info = struct.pack("<10I", 0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xC0, 0x20, 0x40, 0x10)
        return NV_OK, info, None

    # The argument is the buffer size and address, then the characteristics (on the Switch 1 the
    # same, with 0xA0 bytes); Ioctl3 also returns the characteristics in its second output.
    @ioctl("G", 5)
    def GetCharacteristics(self, call: Call, request: int, data: bytearray):
        info = characteristics()
        size = min(len(info), max(0, len(data) - 0x10))
        struct.pack_into("<Q", data, 0, size)
        data[0x10 : 0x10 + size] = info[:size]
        call.note(f"{size:#x} bytes")
        return NV_OK, data, info[:size]

    # As on the Switch 1 (VsmsMapping): Ioctl3 returns a (GPC, TPC) byte pair for each SM in its second
    # output. siicl spreads the SMs over the TPCs of GPC 0.
    @ioctl("G", 19)
    def VsmsMapping(self, call: Call, request: int, data: bytearray):
        tpcs = CHARACTERISTICS["num_tpc_per_gpc"]
        return NV_OK, data, b"".join(bytes((0, i % tpcs)) for i in range(call.out_buffer(1).size // 2))

    # As in Linux nvgpu (GetEngineInfo): the buffer size and address. The driver writes the size of
    # the engine list over the buffer size, and Ioctl3 returns the list in its second output: for each
    # engine its ID, instance and runlist, and a reserved word.
    @ioctl("G", 31)
    def GetEngineInfo(self, call: Call, request: int, data: bytearray):
        engines = (
            (0, 0, 0, 0),  # graphics and compute
            (1, 0, 0, 0),  # the copy engine on the graphics runlist
            (2, 0, 1, 0),  # an asynchronous copy engine on its own runlist
        )
        out2 = b"".join(struct.pack("<IIII", *e) for e in engines)
        buf_size = struct.unpack_from("<I", data, 0)[0]
        struct.pack_into("<I", data, 0, len(out2))
        return NV_OK, data, out2[:buf_size]

    # As in Linux nvgpu (GetGpuTime): the GPU's timestamp in nanoseconds, then a reserved u64. siicl
    # gives the guest time, the clock that the semaphore releases stamp too.
    @ioctl("G", 28)
    def GetGpuTime(self, call: Call, request: int, data: bytearray):
        stamp = self.process.ticks * 625 // 12
        struct.pack_into("<QQ", data, 0, stamp, 0)
        call.note(f"{stamp} ns")
        return NV_OK, data, None

    # The argument is the mask buffer's size and address, then the mask (as on the Switch 1); Ioctl3
    # also returns the mask in its second output. One GPC with six TPCs.
    @ioctl("G", 6)
    def GetTpcMasks(self, call: Call, request: int, data: bytearray):
        mask = (1 << CHARACTERISTICS["num_tpc_per_gpc"]) - 1
        size = struct.unpack_from("<I", data, 0)[0] or 4
        if len(data) >= 0x18:
            struct.pack_into("<Q", data, 0x10, mask)
        return NV_OK, data, mask.to_bytes(8, "little")[:size]


@device
class NvHostAsGpu(Device):
    """A GPU virtual address space: the range the game sets up, the parts it reserves, and what is mapped."""

    path = "/dev/nvhost-as-gpu"
    SMALL_PAGE, BIG_PAGE, SPLIT = 0x1000, 0x20000, 0x4_0000_0000
    ALLOC_UNIFIED_VA = 1 << 2
    SYNC_SIZE, NUM_SYNCPOINTS = 0x1000, 192  # one page per syncpoint, as many as the Switch 1's host1x

    def __init__(self, process) -> None:
        super().__init__(process)
        self.flags = 0
        self.big_page_size = self.BIG_PAGE
        self.start = self.end = self.split = 0
        self.next = 0
        self.mappings: dict[int, tuple[int, int]] = {}  # GPU address -> (size, what it maps)

    # As on the Switch 1 (InitializeEx): flags (bit 2 asks for one range shared by small and big pages),
    # the ctrl-gpu fd, the big page size (0 for the default), then the range of GPU addresses: start, end, split.
    # Linux nvgpu's nvgpu_alloc_as_args puts the big page size first instead.
    @ioctl("A", 9)
    def InitializeEx(self, call: Call, request: int, data: bytearray):
        flags, _, big_page_size, _, start, end, split = struct.unpack_from("<IiIIQQQ", data)
        self.flags = flags
        self.big_page_size = big_page_size or self.BIG_PAGE
        self.start, self.end, self.split = start, end, split
        self.next = start
        call.note(f"flags {flags:#x}, big pages {big_page_size:#x}, range {start:#x}-{end:#x}, split {split:#x}")
        return NV_OK, data, None

    # As on the Switch 1 (GetVaRegions): the buffer size, then two regions, each an offset, a page
    # size and a page count. With a unified range both regions cover all of it; otherwise siicl splits
    # the range where the game asked, or at 16 GiB: small pages below, big pages above.
    @ioctl("A", 8)
    def GetVaRegions(self, call: Call, request: int, data: bytearray):
        if self.flags & self.ALLOC_UNIFIED_VA:
            size = max(0, self.end - self.start)
            regions = (
                (self.start, self.SMALL_PAGE, size // self.SMALL_PAGE),
                (self.start, self.big_page_size, size // self.big_page_size),
            )
        else:
            split = min(max(self.split or self.SPLIT, self.start), self.end)
            regions = (
                (self.start, self.SMALL_PAGE, (split - self.start) // self.SMALL_PAGE),
                (split, self.big_page_size, (self.end - split) // self.big_page_size),
            )
        struct.pack_into("<QI4x", data, 0, 0, 0x30)
        for i, (offset, page, pages) in enumerate(regions):
            struct.pack_into("<QI4xQ", data, 0x10 + 0x18 * i, offset, page, pages)
        call.note(", ".join(f"{o:#x}+{p * n:#x} in {p:#x} pages" for o, p, n in regions))
        return NV_OK, data, bytes(data[0x10:0x40])  # Ioctl3 also returns the regions in its second output

    # As in Linux nvgpu (GET_SYNC_RO_MAP, number 11 here): the GPU address of the read-only syncpoint
    # shim, the size of each syncpoint's part and the number of syncpoints. siicl puts the shim at the
    # top of the range, where nothing else is mapped yet.
    @ioctl("A", 11)
    def GetSyncRoMap(self, call: Call, request: int, data: bytearray):
        size = self.SYNC_SIZE * self.NUM_SYNCPOINTS
        base = self.end - size
        self.mappings[base] = (size, "syncpoint shim")
        struct.pack_into("<QII", data, 0, base, self.SYNC_SIZE, self.NUM_SYNCPOINTS)
        call.note(f"shim {base:#x}, {self.NUM_SYNCPOINTS} syncpoints of {self.SYNC_SIZE:#x}")
        return NV_OK, data, None

    # As in Linux nvgpu (BIND_CHANNEL): the fd of a channel that is to use this address space.
    @ioctl("A", 1)
    def BindChannel(self, call: Call, request: int, data: bytearray):
        fd = struct.unpack_from("<i", data)[0]
        channel = device_at(self.process, fd)
        if not isinstance(channel, NvHostGpu):
            call.note(f"fd {fd} is not a channel")
            return NV_BAD_PARAMETER, data, None
        channel.address_space = self
        call.note(f"channel fd {fd}")
        return NV_OK, data, None


@device
class NvHostCtrl(Device):
    """The host1x control device. The game opens it; siicl answers none of its ioctls yet."""

    path = "/dev/nvhost-ctrl"


def device_at(process, fd: int) -> Device | None:
    return state(process)["fds"].get(fd)


@device
class NvHostTsgGpu(Device):
    """A task scheduling group (TSG): channels the GPU schedules together, sharing one timeslice.
    Opening the device makes a new group. Its ioctls have Linux nvgpu's TSG numbers (type 'T')."""

    path = "/dev/nvhost-tsg-gpu"
    TIMESLICE_US = 1024  # what siicl answers before the game sets one; the console's default is unknown

    def __init__(self, process) -> None:
        super().__init__(process)
        self.channels: list[int] = []  # the fds of the bound channels
        # The channels of a group share its graphics context, macros included: a game can upload its
        # macros on its 3D channel and call them from a compute channel of the same group. Each channel
        # has a macro data RAM of its own (see `MacroRam.sharing_code`): a game keeps the state of each
        # of its queues there, such as where the queue's ring of QMDs has got to.
        self.macro_ram = mme.MacroRam()
        self.timeslice_us = self.TIMESLICE_US
        self.interleave = 0
        self.l2_max_ways = 0

    def _bind(self, call: Call, fd: int, subcontext: int | None = None) -> int:
        channel = device_at(self.process, fd)
        if not isinstance(channel, NvHostGpu):
            call.note(f"fd {fd} is not a channel")
            return NV_BAD_PARAMETER
        if channel.tsg is not None and channel.tsg is not self and fd in channel.tsg.channels:
            channel.tsg.channels.remove(fd)  # a channel is in one group at a time
        if fd not in self.channels:
            self.channels.append(fd)
        channel.tsg = self
        if channel.executor is not None and channel.executor.ram.words is not self.macro_ram.words:
            channel.executor.use_macros(self.macro_ram.sharing_code())  # from another group, or none
        if subcontext is not None:
            channel.subcontext = subcontext
        call.note(f"channel fd {fd}" + ("" if subcontext is None else f", subcontext {subcontext}"))
        return NV_OK

    # BIND_CHANNEL: the channel's fd.
    @ioctl("T", 1)
    def BindChannel(self, call: Call, request: int, data: bytearray):
        return self._bind(call, struct.unpack_from("<i", data)[0]), data, None

    # UNBIND_CHANNEL: the channel's fd.
    @ioctl("T", 2)
    def UnbindChannel(self, call: Call, request: int, data: bytearray):
        fd = struct.unpack_from("<i", data)[0]
        if fd not in self.channels:
            return NV_BAD_PARAMETER, data, None
        self.channels.remove(fd)
        channel = device_at(self.process, fd)
        if isinstance(channel, NvHostGpu):
            channel.tsg = None
            if channel.executor is not None:  # macros of its own from now on
                channel.executor.use_macros(mme.MacroRam())
        call.note(f"channel fd {fd}")
        return NV_OK, data, None

    # EVENT_ID_CTRL: a command and an event ID. The game gets the events themselves from QueryEvent.
    @ioctl("T", 7)
    def EventIdControl(self, call: Call, request: int, data: bytearray):
        cmd, event_id = struct.unpack_from("<II", data)
        call.note(f"command {cmd}, event {event_id}")
        return NV_OK, data, None

    # SET_RUNLIST_INTERLEAVE: the interleave level.
    @ioctl("T", 8)
    def SetInterleave(self, call: Call, request: int, data: bytearray):
        self.interleave = struct.unpack_from("<I", data)[0]
        call.note(f"level {self.interleave}")
        return NV_OK, data, None

    # SET_TIMESLICE: the timeslice in microseconds.
    @ioctl("T", 9)
    def SetTimeslice(self, call: Call, request: int, data: bytearray):
        self.timeslice_us = struct.unpack_from("<I", data)[0]
        call.note(f"{self.timeslice_us} us")
        return NV_OK, data, None

    # GET_TIMESLICE: the timeslice in microseconds.
    @ioctl("T", 10)
    def GetTimeslice(self, call: Call, request: int, data: bytearray):
        out = bytearray(max(len(data), 4))
        struct.pack_into("<I", out, 0, self.timeslice_us)
        return NV_OK, out, None

    # BIND_CHANNEL_EX: the channel's fd, the subcontext (address space slot) it runs in, 16 reserved bytes.
    @ioctl("T", 11)
    def BindChannelEx(self, call: Call, request: int, data: bytearray):
        fd, subcontext = struct.unpack_from("<iI", data)
        return self._bind(call, fd, subcontext), data, None

    # SET_L2_MAX_WAYS_EVICT_LAST: how many L2 ways the group's evict-last data may use.
    @ioctl("T", 13)
    def SetL2MaxWaysEvictLast(self, call: Call, request: int, data: bytearray):
        self.l2_max_ways = struct.unpack_from("<I", data)[0]
        call.note(f"{self.l2_max_ways} ways")
        return NV_OK, data, None


@device
class NvHostGpu(Device):
    """A GPU channel: a GPFIFO the game fills with pushbuffer entries, and the engine objects bound to it.
    Its ioctls have the Switch 1's numbers (type 'H'), which differ from Linux nvgpu's."""

    path = "/dev/nvhost-gpu"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.tsg: NvHostTsgGpu | None = None
        self.address_space: NvHostAsGpu | None = None
        self.subcontext = 0
        self.runlist = 0
        self.gpfifo_entries = 0
        self.inflight_jobs = 0
        self.gpfifo_flags = 0
        self.syncpoint: int | None = None
        self.user_data = 0
        self.timeout_ms = 0
        self.priority = 0
        self.preemption_modes = (0, 0)  # (graphics, compute)
        self.zcull: tuple[int, int] | None = None  # (GPU address, mode)
        self.error_notifier: tuple[int, int, int] | None = None  # (nvmap handle, offset, size)
        self.objects: list[tuple[int, int]] = []  # the (class, flags) of each engine object, by ID - 1
        self.decoder = gpfifo.Decoder()  # the channel's pushbuffer state: subchannel bindings
        # The releases the work makes, at the guest's time (its counter runs at 19.2 MHz).
        self.semaphores = gpfifo.Semaphores(self.decoder, lambda: self.process.ticks * 625 // 12)
        self.executor: gpu.Executor | None = None  # the engines, made at the first submit unless --gpu off
        self.submits = 0

    # The runlist the channel runs on, a runlist ID of GetEngineInfo's list. NVN sends it only when the
    # interface levels are at least 0x20, which suggests a newer ioctl than the Switch 1's.
    @ioctl("H", 32)
    def SetRunlist(self, call: Call, request: int, data: bytearray):
        self.runlist = struct.unpack_from("<I", data)[0]
        call.note(f"runlist {self.runlist}")
        return NV_OK, data, None

    # ALLOC_GPFIFO_EX2: the number of GPFIFO entries, the number of jobs in flight and flags as in Linux
    # nvgpu's alloc_gpfifo_ex, then a fence (syncpoint ID, value) written back, which the channel's work
    # will increment. siicl allocates the channel's syncpoint here and keeps no GPFIFO of its own: the
    # entries the game submits will name its memory.
    @ioctl("H", 26)
    def AllocGpfifoEx2(self, call: Call, request: int, data: bytearray):
        self.gpfifo_entries, self.inflight_jobs, self.gpfifo_flags = struct.unpack_from("<III", data)
        if self.gpfifo_entries == 0:
            call.note("no entries")
            return NV_BAD_PARAMETER, data, None
        if self.syncpoint is None:
            self.syncpoint = allocate_syncpoint(self.process)
        value = state(self.process)["syncpoints"][self.syncpoint]
        struct.pack_into("<II", data, 12, self.syncpoint, value)
        call.note(
            f"{self.gpfifo_entries} entries, {self.inflight_jobs} jobs, flags {self.gpfifo_flags:#x}, "
            f"syncpoint {self.syncpoint}"
        )
        return NV_OK, data, None

    # ALLOC_OBJ_CTX, as in Linux nvgpu: an engine class number and flags, then a u64 object ID written
    # back. siicl numbers the objects of each channel from 1.
    @ioctl("H", 9)
    def AllocObjCtx(self, call: Call, request: int, data: bytearray):
        class_number, flags = struct.unpack_from("<II", data)
        self.objects.append((class_number, flags))
        struct.pack_into("<Q", data, 8, len(self.objects))
        call.note(f"class {class_number:#x}, flags {flags:#x}, object {len(self.objects)}")
        return NV_OK, data, None

    # SET_ERROR_NOTIFIER: a u64 offset and a u64 size in an nvmap buffer, then the buffer's handle. The
    # driver writes there when the channel faults; siicl's channels don't fault, so it only records it.
    @ioctl("H", 12)
    def SetErrorNotifier(self, call: Call, request: int, data: bytearray):
        offset, size, handle = struct.unpack_from("<QQI", data)
        self.error_notifier = (handle, offset, size)
        call.note(f"handle {handle:#x}, offset {offset:#x}, size {size:#x}")
        return NV_OK, data, None

    # SET_USER_DATA, a 'G' number on the channel as on the Switch 1: a u64 the driver keeps for the game.
    @ioctl("G", 20)
    def SetUserData(self, call: Call, request: int, data: bytearray):
        self.user_data = struct.unpack_from("<Q", data)[0]
        call.note(f"{self.user_data:#x}")
        return NV_OK, data, None

    # GET_USER_DATA: the u64 of SET_USER_DATA.
    @ioctl("G", 21)
    def GetUserData(self, call: Call, request: int, data: bytearray):
        struct.pack_into("<Q", data, 0, self.user_data)
        return NV_OK, data, None

    # SET_TIMEOUT: the milliseconds the channel may run one job before the driver counts it as hung.
    @ioctl("H", 3)
    def SetTimeout(self, call: Call, request: int, data: bytearray):
        self.timeout_ms = struct.unpack_from("<I", data)[0]
        call.note(f"{self.timeout_ms} ms")
        return NV_OK, data, None

    # SET_PRIORITY: a u32 priority level, as on the Switch 1.
    @ioctl("H", 13)
    def SetPriority(self, call: Call, request: int, data: bytearray):
        self.priority = struct.unpack_from("<I", data)[0]
        call.note(f"priority {self.priority}")
        return NV_OK, data, None

    # Two u32 whose shape and values fit Linux nvgpu's SET_PREEMPTION_MODE: a graphics and a compute
    # preemption mode, each one bit of a mode mask (compute: wait for idle, CTA, CILP) or 0 to keep the
    # current one. The meaning is inferred from how NVN builds it; it needs interface level 0x1f.
    @ioctl("H", 31)
    def SetPreemptionMode(self, call: Call, request: int, data: bytearray):
        self.preemption_modes = struct.unpack_from("<II", data)
        call.note(f"graphics {self.preemption_modes[0]:#x}, compute {self.preemption_modes[1]:#x}")
        return NV_OK, data, None

    # ZCULL_BIND, as in Linux nvgpu: the u64 GPU address of the buffer the zcull unit saves its state
    # to, then a mode.
    @ioctl("H", 11)
    def ZcullBind(self, call: Call, request: int, data: bytearray):
        address, mode = struct.unpack_from("<QI", data)
        self.zcull = (address, mode)
        call.note(f"address {address:#x}, mode {mode}")
        return NV_OK, data, None

    # SUBMIT_GPFIFO, as on the Switch 1: a u64 GPFIFO address (unused), the number of entries, flags and
    # a fence (syncpoint ID, value), which comes back as the fence the work signals. Through Ioctl2 the
    # entries are inline in the second input; otherwise they follow the 0x18 bytes of the argument.
    # Flags: bit 0 waits for the fence first, bit 1 has the driver add a syncpoint increment of 2 after
    # the work, bit 2 says the entries have the current format, bit 8 adds the fence's value to the
    # increment (the work increments the syncpoint itself that many times). siicl runs no GPU work yet:
    # it counts the work as finished at once, so the syncpoint reaches the returned value immediately.
    FENCE_WAIT, FENCE_GET, HW_FORMAT, INCREMENT_VALUE = 1 << 0, 1 << 1, 1 << 2, 1 << 8

    @ioctl("H", 27)
    def SubmitGpfifo(self, call: Call, request: int, data: bytearray):
        _, count, flags, fence_id, fence_value = struct.unpack_from("<QIIII", data)
        inline = call.in_buffer(1)
        raw = inline if len(inline) >= 8 * count else bytes(data[0x18:])
        entries = gpfifo.parse_entries(raw[: 8 * count])
        if len(entries) < count or self.syncpoint is None:
            call.note(
                f"{count} entries, flags {flags:#x}: " + ("too few" if self.syncpoint is not None else "no GPFIFO")
            )
            return NV_BAD_PARAMETER, data, None
        if flags & self.FENCE_WAIT and flags & self.INCREMENT_VALUE:
            return NV_BAD_PARAMETER, data, None
        syncpoints = state(self.process)["syncpoints"]
        if flags & self.FENCE_WAIT and fence_id < len(syncpoints) and syncpoints[fence_id] < fence_value:
            # The work would wait for a fence nothing will signal; siicl's earlier work has all finished.
            call.note(f"waits for syncpoint {fence_id} at {fence_value}, which is at {syncpoints[fence_id]}")
        increment = (2 if flags & self.FENCE_GET else 0) + (fence_value if flags & self.INCREMENT_VALUE else 0)
        syncpoints[self.syncpoint] = (syncpoints[self.syncpoint] + increment) & 0xFFFFFFFF
        struct.pack_into("<II", data, 0x10, self.syncpoint, syncpoints[self.syncpoint])
        for watch in state(self.process).get("watchers", ()):  # such as the supervisor's syncpoint queue
            watch()
        self.submits += 1
        call.note(
            f"submit {self.submits}, flags {flags:#x}, fence syncpoint {self.syncpoint} at {syncpoints[self.syncpoint]}"
        )
        call.note(self.read_pushbuffer(entries))
        return NV_OK, data, None

    def read_pushbuffer(self, entries: list[gpfifo.Entry]) -> str:
        """Decodes the entries' pushbuffer segments and describes them: their size and the methods they write."""
        from siicl.services.gfx import gpu_memory  # gfx imports this module

        memory = gpu_memory(self.process)
        self.decoder.counts.clear()
        words, unmapped, releases = 0, [], []

        def read(address: int, size: int) -> bytes | None:
            return memory.read(self.process.cpu, address, size)

        def write(address: int, data: bytes) -> bool:
            return memory.write(self.process.cpu, address, data)

        if self.executor is None and getattr(self.process, "gpu", "null") != "off":
            backend = gpuvk.process_backend(self.process)
            options = {"backend": backend} if backend is not None else {}
            if self.tsg is not None:
                options["ram"] = self.tsg.macro_ram.sharing_code()
            self.executor = gpu.Executor(self.decoder, self.semaphores, read=read, write=write, **options)
        if self.executor is not None:
            self.executor.read, self.executor.write = read, write
        for entry, segment in gpfifo.read_segments(entries, read):
            if segment is None:
                unmapped.append(f"{entry.address:#x}")
                continue
            words += len(segment)
            run = self.executor.run if self.executor is not None else self.semaphores.run
            for release in run(segment):
                if not memory.write(self.process.cpu, release.address, release.data):
                    release = f"{release} (not mapped)"
                releases.append(str(release))
        text = f"{len(entries)} entries, {words} words"
        if releases:
            text += ", releases " + ", ".join(releases)
        if self.semaphores.skipped:
            text += ", skipped " + ", ".join(f"{k} x{n}" for k, n in self.semaphores.skipped.items())
            self.semaphores.skipped.clear()
        if unmapped:
            text += ", not mapped: " + " ".join(unmapped)
        if self.decoder.errors:
            text += ", " + "; ".join(self.decoder.errors)
            self.decoder.errors.clear()
        if self.executor is not None:
            text += "; " + self.executor.stats()
        return f"{text}; methods {self.decoder.summary() or 'none'}"
