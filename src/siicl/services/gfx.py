"""The Switch 2's graphics services, as far as the sample has used them.

The SDK boots the graphics system (`nn::gs::sdk::BootGraphicsSystem`) through a graphics
supervisor session, which the applet's ISelfController GetGraphicsSupervisor (command 2000) hands
out as a copied handle. The supervisor speaks TIPC, and its client in the SDK (`nn::gsv`) writes
the messages by hand. No public documentation describes its commands, so siicl names them by
number and by what the sample sends:

- 4: the process ID, a u64 (0x8000000000000006 in the sample), zeros, and a copy of the process handle
- 11: a copy of the process handle
- 101: no arguments
- 1501, 1502: no arguments (from `nn::gsv::shim::detail::InitializeInterModuleImageContext`)
- 1402: no arguments; the response carries one handle, a session for the GPU driver service
  (`nn::nvsrv`)
- 1201, 1203: no arguments (the chat library, `nn::chat::gsv`, initializing and finalizing)
- 601, 603: no arguments (the camera library, `nn::camera::sdk`, creating and destroying its context)
- 602: a u64 (1 in the sample); the response carries one handle, a session for the camera service
- 1202: no arguments; the response carries one handle, the chat library's session
- 1510: an image preference (64 bytes) and a u32; the response carries the image's size and alignment
- 435: the same arguments; the response carries the image's size
- 111, 423: create a native memory object and bind it to a range of memory (for each window image)
- 429: create an image in a native memory object; the response carries the image's number
- 315: the image's number and a u32, after 429
- 126: no arguments; the response carries a u32. `nn::gsv::BootWithRemoteMemory` sends 120 (no arguments)
  next when it is 1, and skips 120 otherwise
"""

from __future__ import annotations

import bisect
import struct

from siicl import gpuvk
from siicl.kernel import Event
from siicl.services.base import Call, Service, Session, command
from siicl.services.nv import NvService
from siicl.services.nv import state as nv_state

# The header the supervisor writes at the start of the read-only transfer memory of command 204, which
# the SDK's syncpoint library reads: 1 (checked), a word the library keeps, the number of syncpoints,
# then where its arrays are. The 3rd, 5th and 7th words after the count are offsets into the read-only
# memory: the syncpoint values (a u64 each), the summary bits the supervisor acknowledged and the
# request bits it acknowledged. The 4th and 6th are offsets into the read-write memory: the summary
# bits the client sets (a bit per group of 64 syncpoints) and its request bits (a bit per syncpoint).
# The library supports fewer than 64 * 63 syncpoints; siicl lays out 256 so the arrays don't overlap.
SYNCPOINT_COUNT = 0x100
SYNCPOINT_VALUES, ACK_SUMMARY, ACK_BITS = 0x40, 0x1000, 0x1100  # in the read-only memory
REQUEST_SUMMARY, REQUEST_BITS = 0x0, 0x40  # in the read-write memory
QUEUE_HEADER = (1, 0, SYNCPOINT_COUNT, SYNCPOINT_VALUES, REQUEST_SUMMARY, ACK_SUMMARY, REQUEST_BITS, ACK_BITS)

INVALID_HANDLE = 0xE401  # the kernel's result for a handle its table doesn't hold

# What command 1510 assumes of every window image until siicl knows the formats (see there).
IMAGE_BYTES_PER_PIXEL = 4
IMAGE_ALIGNMENT = 0x1000


def image_size(call: Call) -> int:
    """Reads the image preference and the u32 of commands 1510 and 435, and returns the size siicl
    gives such an image: 4 bytes a pixel in the GPU's block-linear layout, rows of 64-byte multiples
    and the height rounded up to 128 rows, times the u32 (see command 1510)."""
    words = call.args("16II")
    extent, image_format, usage, count = words[2], words[4], words[5], words[16]
    width, height = (extent & 0xFFFF) + 1, (extent >> 16) + 1
    size = -(-width * IMAGE_BYTES_PER_PIXEL // 64) * 64 * -(-height // 128) * 128 * max(count, 1)
    call.note(f"{width}x{height}, format {image_format}, usage {usage:#x}, {count} -> {size:#x}")
    return size


# The partitions of the GPU address space the supervisor reports. NVN reserves the GPU addresses that
# mirror the CPU's (the 39-bit address space from 128 MiB) in the user partition, and then allocates
# more there (4 GiB at once in the sample), so it must be larger: siicl gives it everything up to
# 0xA000000000, and the supervisor the rest of the range the sample sets up (up to 0xC000000000).
USER_PARTITION = (0x0800_0000, 0xA0_0000_0000)
GSV_PARTITION = (0xA0_0000_0000, 0xC0_0000_0000)


class SupervisorObject(Service):
    """A placeholder for what a supervisor command hands out, until the sample shows what it is."""

    def __init__(self, process, number: int) -> None:
        super().__init__(process)
        self.name = f"gsv object from command {number}"


class SyncpointDoorbell(Event):
    """The event a syncpoint client signals to ask the supervisor about the syncpoints it waits on."""

    def __init__(self, queue: SyncpointQueue) -> None:
        super().__init__("syncpoint doorbell")
        self.queue = queue

    def signal(self, process) -> None:
        self.queue.answer()


class SyncpointQueue:
    """The syncpoint state the supervisor shares with the SDK's syncpoint library (command 204).

    The library reads a syncpoint's value from the read-only memory. When the value hasn't reached
    what it waits for, it flips the syncpoint's request bit and its group's summary bit in the
    read-write memory, signals the doorbell and waits on the reply event until the supervisor's
    acknowledged bit equals its request bit, then reads the value again. siicl keeps the values
    current from the GPU channels' syncpoints and acknowledges every request at once."""

    def __init__(self, process, shared, server) -> None:
        self.process, self.shared, self.server = process, shared, server
        self.groups = (SYNCPOINT_COUNT + 0x40) // 64 - 1
        self.reply = Event("syncpoint reply")
        self.doorbell = SyncpointDoorbell(self)
        self.answers = 0
        self.process.cpu.write(server.address, struct.pack("<8I", *QUEUE_HEADER))
        self.publish()

    def publish(self) -> None:
        values = nv_state(self.process)["syncpoints"][:SYNCPOINT_COUNT]
        self.process.cpu.write(self.server.address + SYNCPOINT_VALUES, struct.pack(f"<{len(values)}Q", *values))

    def answer(self) -> None:
        cpu = self.process.cpu
        self.publish()
        requests = cpu.read(self.shared.address + REQUEST_BITS, 8 * self.groups)
        cpu.write(self.server.address + ACK_BITS, requests)
        cpu.write(self.server.address + ACK_SUMMARY, cpu.read(self.shared.address + REQUEST_SUMMARY, 8))
        self.answers += 1
        self.reply.signal(self.process)


class Session202(Service):
    """The session supervisor command 202 hands out. It speaks TIPC. Its client reads a number from
    command 1 (it must be below 0x400), then sends it, capped at 63, with command 21. siicl answers 63."""

    name = "gsv session 202"

    @command(1, "command 1")
    def Command1(self, call: Call) -> int:
        call.push("I", 63)
        return 0

    @command(21, "command 21")
    def Command21(self, call: Call) -> int:
        call.note(f"{call.arg('I')}")
        return 0

    # Sent by the movie library's `VideoDecoderEventManager::RegisterImpl` with a slot number below 16; the
    # client reads one handle, the event of the slot, and then the result. Nothing signals them yet.
    @command(22, "command 22 (event)")
    def Event22(self, call: Call) -> int:
        slot = call.arg("I")
        call.note(f"slot {slot}")
        call.copy(self._event(slot).readable)
        return 0

    def _event(self, slot: int) -> Event:
        events = self.__dict__.setdefault("events", {})
        return events.setdefault(slot, Event(f"gsv session 202 event {slot}"))

    # `nn::syncpt::sdk::TryWaitSyncPoint`: a sync point's number (a u32). The client reads its value (a
    # u64) and a byte after the result; with the byte 0 it compares the low 32 bits with the value it
    # waits for. siicl answers the GPU channels' value of the sync point.
    @command(103, "command 103 (sync point value)")
    def SyncPointValue(self, call: Call) -> int:
        syncpoint = call.arg("I")
        values = nv_state(self.process)["syncpoints"]
        value = values[syncpoint] if syncpoint < len(values) else 0
        call.note(f"sync point {syncpoint}: {value:#x}")
        call.push("QB", value, 0)
        return 0

    # `nn::syncpt::sdk::RequestSyncPointEvent`: the slot of command 22 (a u32), then a sync point as a
    # u32 and its value as a u64, and a byte. The slot's event is to be signaled when the sync point
    # reaches the value. The client reads only the result. siicl's GPU work has finished by the time it is
    # submitted, so a value the sync point has reached signals the event at once; a later one waits for
    # the submit that reaches it.
    @command(201, "command 201 (sync point event)")
    def SyncPointEvent(self, call: Call) -> int:
        slot, syncpoint, value, flag = call.args("IIQB")
        call.note(f"slot {slot}, sync point {syncpoint}, {value:#x}, {flag}")
        requests = self.__dict__.setdefault("requests", {})
        if not requests and not self.__dict__.get("watching"):
            nv_state(self.process).setdefault("watchers", []).append(self._check_requests)
            self.watching = True
        requests[slot] = (syncpoint, value)
        self._check_requests()
        return 0

    def close(self) -> None:
        if self.__dict__.pop("watching", False):
            nv_state(self.process)["watchers"].remove(self._check_requests)

    def _check_requests(self) -> None:
        """Signals the events of the requests whose sync point has reached its value (compared as u32s,
        so that a value that wrapped around counts as later)."""
        values = nv_state(self.process)["syncpoints"]
        requests = self.__dict__.get("requests", {})
        for slot, (syncpoint, value) in list(requests.items()):
            current = values[syncpoint] if syncpoint < len(values) else 0
            if (current - value) & 0xFFFF_FFFF < 0x8000_0000:
                del requests[slot]
                self._event(slot).signal(self.process)

    # The slot of command 22 (a u32): it cancels the slot's request, before `SetFence` makes a new one. The
    # client reads only the result. siicl forgets the request and clears the slot's event.
    @command(202, "command 202 (cancel sync point event)")
    def CancelSyncPointEvent(self, call: Call) -> int:
        slot = call.arg("I")
        call.note(f"slot {slot}")
        self.__dict__.get("requests", {}).pop(slot, None)
        self._event(slot).clear()
        return 0


class VideoDecoderSession(Service):
    """The session supervisor command 906 hands out to the video codec library (`nn::codec::video`)."""

    name = "gsv video decoder"

    # Sent by `nn::codec::video::detail::CreateVideoDecoderService` with no arguments; the client reads one
    # handle, the session of a decoder, and then the result.
    @command(1, "command 1 (decoder service)")
    def DecoderService(self, call: Call) -> int:
        call.move(Session(VideoDecService(self.process)))
        return 0


class VideoDecService(Service):
    """A decoder's session (`nn::codec::video::ipc::VideoDecService`)."""

    name = "gsv video decoder service"

    # Sent by `nn::codec::InitializeAv1DecoderByTransferMemory`: the decoder's work memory as a copied
    # transfer memory, its size as a u64, then four u32s. The client reads only the result.
    @command(201, "command 201 (initialize with transfer memory)")
    def Initialize(self, call: Call) -> int:
        size, *values = call.args("Q4I")
        memory = self.process.handles.get(call.in_handle())
        self.close()  # a decoder initialized again lets go of its first work buffer
        if memory is not None:
            memory.kept = True
        self.memory = memory
        call.note(f"{size:#x} bytes, {values}")
        return 0

    def close(self) -> None:
        if self.__dict__.get("memory") is not None:
            self.memory.release(self.process)
            self.memory = None

    # Sent next by the same function: the width and height of the video as u32s, the frame rate, more
    # settings, and an A buffer of 10 bytes. The client reads only the result.
    @command(101, "command 101 (configure)")
    def Configure(self, call: Call) -> int:
        width, height, rate = call.args("3I")
        call.note(f"{width}x{height}, {rate} frames a second")
        return 0

    # Sent by `nn::codec::RegisterAv1DecoderBuffer` with the number supervisor command 911 gave the buffer
    # (a u64) and a zero u64. The client keeps the two u64s after the result with the buffer; what they
    # are is not known yet. siicl answers the buffer's number and 0.
    @command(311, "command 311 (register buffer)")
    def RegisterBuffer(self, call: Call) -> int:
        number = call.arg("Q")
        call.note(f"buffer {number}")
        call.push("QQ", number, 0)
        return 0

    # A buffer given back to the decoder: its number (a u32), a zero u32, the two u64s of command 311 and a
    # zero u64. The client keeps the two u64s after the result with the buffer again, as for 311. siicl
    # answers the two it was sent.
    @command(314, "command 314 (return buffer)")
    def ReturnBuffer(self, call: Call) -> int:
        number, _, first, second = call.args("IIQQ")
        call.note(f"buffer {number}, {first:#x}, {second:#x}")
        call.push("QQ", first, second)
        return 0

    # `nn::codec::SubmitAv1DecoderInputBuffer`: a u64 at the message's fourth byte, the time stamp in
    # microseconds as an unaligned u64 at its twelfth, a byte, and the input in an A buffer. The client
    # reads a u64 after the result, which it hands back to its caller. siicl numbers the inputs from 1,
    # decodes nothing yet, and signals the decoder's event.
    @command(109, "command 109 (submit input)")
    def SubmitInput(self, call: Call) -> int:
        stamp = call.arg("Q", 12)
        data = call.in_buffer(0)
        self.inputs = self.__dict__.get("inputs", 0) + 1
        call.note(f"{len(data):#x} bytes at {stamp} us -> {self.inputs}")
        if self.__dict__.get("event") is not None:
            self.event.signal(self.process)
        call.push("Q", self.inputs)
        return 0

    # `nn::codec::StartAv1Decoder`, with no arguments; the client reads only the result.
    @command(6, "command 6 (start)")
    def Start(self, call: Call) -> int:
        self.started = True
        return 0

    # No arguments; the client reads one handle, which it attaches to a system event, and then the result.
    @command(3, "command 3 (event)")
    def GetEvent(self, call: Call) -> int:
        self.event = self.__dict__.get("event") or Event("gsv video decoder service")
        call.copy(self.event.readable)
        return 0


class Session1002(Service):
    """The session supervisor command 1002 hands out to the video codec library, after the decoder's."""

    name = "gsv session 1002"


class ChatSession(Service):
    """The session supervisor command 1202 hands out for the chat library (`nn::chat::gsv`). It speaks
    TIPC. Its client reads a number from command 1 (it must be below 0x400) and sends it with command
    11, which returns an event's readable side. siicl answers 0 and never signals the event. Command
    103 sends a name of up to 8 bytes and the index of a slot the client has taken from a bitmap; the
    client reads only the result."""

    name = "gsv chat session"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.events: dict[int, Event] = {}

    @command(1, "command 1")
    def Command1(self, call: Call) -> int:
        call.push("I", 0)
        return 0

    @command(11, "command 11 (event)")
    def Command11(self, call: Call) -> int:
        index = call.arg("I")
        call.note(f"{index}")
        self.events.setdefault(index, Event(f"gsv chat event {index}"))
        call.move(self.events[index].readable)
        return 0

    @command(103, "command 103")
    def Command103(self, call: Call) -> int:
        name, index = call.args("8sI")
        call.note(f"{name.rstrip(b'\0').decode('ascii', 'replace')!r}, slot {index}")
        return 0


RESULT_NO_CAMERA_DEVICE = 0x7C4  # camera module (452), description 3: no camera is connected


class CameraUserInterface(Service):
    """The session supervisor command 602 hands out, the camera library's context. Its client is a CMIF
    proxy of `nn::camera::UserInterface`. siicl learns its commands as the sample sends them."""

    name = "camera UserInterface"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.connection_event: Event | None = None

    @command(3, "command 3 (open by name)")
    def OpenByName(self, call: Call) -> int:
        """`nn::camera::Initialize` sends a 16-byte name ("Default", zero-padded) and keeps the u64 of the
        response in a global, the camera library's number for the client. The client also accepts one
        error code here and goes on uninitialized, but siicl answers as a console whose camera service
        is there, with no camera in use: success and the number 1."""
        name = call.args("16s")[0].rstrip(b"\0").decode("ascii", "replace")
        call.note(f"{name!r}")
        call.push("Q", 1)
        return 0

    @command(4, "command 4 (close)")
    def Close(self, call: Call) -> int:
        """`nn::camera::Finalize` sends the client's number from command 3 and reads only the result."""
        (client,) = call.args("Q")
        call.note(f"client {client}")
        return 0

    @command(21, "command 21 (device connection event)")
    def GetDeviceConnectionChangedEvent(self, call: Call) -> int:
        """`nn::camera::GetDeviceConnectionChangedEvent` sends the client's number from command 3 and attaches
        the handle of the response to a system event. No camera is ever connected, so siicl never signals it."""
        (client,) = call.args("Q")
        call.note(f"client {client}")
        if self.connection_event is None:
            self.connection_event = Event("camera connection event")
        call.copy(self.connection_event.readable)
        return 0

    @command(29, "command 29 (query device connection)")
    def QueryDeviceConnection(self, call: Call) -> int:
        """`nn::camera::QueryDeviceConnection` sends a 40-byte device request and the client's number, and
        reads only the result. The library passes three error codes back to its caller instead of aborting;
        siicl answers the one a console gives when no camera is connected (camera module 452, description 3),
        which makes the game go on without a camera."""
        request, client = call.args("40sQ")
        call.note(f"client {client}, request {request.hex()}")
        return RESULT_NO_CAMERA_DEVICE


SPARSE_MAP_REQUEST = struct.Struct("<QQ3xB4xI4xQ")  # address, size, memory kind, handle, offset
SPARSE_MAP_FAILED = 1  # the result byte of a request siicl can't carry out (the value is a guess)
VSYNC_HZ = 60  # the display's refresh rate


class GpuMemory:
    """What the game has made GPU-accessible, and where it is mapped in each GPU address space."""

    def __init__(self) -> None:
        self.handles: dict[int, tuple[int, int]] = {}  # handle -> (CPU address, size)
        self.next_handle = 1
        self.mappings: dict[int, dict[int, tuple[int, int, int]]] = {}  # space -> GPU address -> (size, handle, offset)
        # space -> the GPU addresses its mappings start at, sorted. The mappings of a space never
        # overlap, so the one that holds an address is the last that starts at or before it.
        self._starts: dict[int, list[int]] = {}

    def create(self, address: int, size: int) -> int:
        handle = self.next_handle
        self.next_handle += 1
        self.handles[handle] = (address, size)
        return handle

    def destroy(self, handle: int) -> None:
        self.handles.pop(handle, None)

    def map(self, space: int, gpu_address: int, size: int, handle: int, offset: int) -> None:
        """Maps size bytes at a GPU address to the memory of a handle from offset. It replaces what was
        mapped there, as a new entry in the GPU's page tables does. An empty range maps nothing."""
        if size <= 0:
            return
        self.unmap(space, gpu_address, size)
        self.mappings.setdefault(space, {})[gpu_address] = (size, handle, offset)
        bisect.insort(self._starts.setdefault(space, []), gpu_address)

    def unmap(self, space: int, gpu_address: int, size: int) -> None:
        """Unmaps a range of GPU addresses, keeping the parts of mappings outside it."""
        if size <= 0:
            return
        mappings, starts = self.mappings.get(space, {}), self._starts.get(space, [])
        end = gpu_address + size
        # The mappings that overlap the range are next to each other in starts: the last that starts
        # at or before the range, if it reaches into it, and those that start inside it.
        lo, hi = max(bisect.bisect_right(starts, gpu_address) - 1, 0), bisect.bisect_left(starts, end)
        if lo < hi and starts[lo] + mappings[starts[lo]][0] <= gpu_address:
            lo += 1
        overlapping = starts[lo:hi]
        del starts[lo:hi]
        for start in overlapping:
            msize, handle, offset = mappings.pop(start)
            mend = start + msize
            if start < gpu_address:
                mappings[start] = (gpu_address - start, handle, offset)
                bisect.insort(starts, start)
            if mend > end:
                mappings[end] = (mend - end, handle, offset + end - start)
                bisect.insort(starts, end)

    def cpu_address(self, space: int, gpu_address: int) -> int | None:
        """The CPU address a GPU address maps to, or None."""
        extent = self.extent(space, gpu_address)
        return None if extent is None else extent[0]

    def extent(self, space: int, gpu_address: int) -> tuple[int, int] | None:
        """The CPU address of a GPU address and the bytes its mapping covers from there, or None."""
        starts = self._starts.get(space)
        if not starts:
            return None
        i = bisect.bisect_right(starts, gpu_address) - 1
        if i < 0:
            return None
        start = starts[i]
        size, handle, offset = self.mappings[space][start]
        if gpu_address >= start + size or handle not in self.handles:
            return None
        return self.handles[handle][0] + offset + gpu_address - start, start + size - gpu_address

    def read(self, cpu, gpu_address: int, size: int, space: int | None = None) -> bytes | None:
        """The bytes at a GPU address, read through the CPU's memory, or None if any of them is not
        mapped. Without a space, siicl uses the first space that maps the start: it does not yet know
        which space an nvhost-as-gpu address space is."""
        if space is None:
            space = next((s for s in sorted(self.mappings) if self.extent(s, gpu_address)), None)
            if space is None:
                return None
        out = bytearray()
        while len(out) < size:
            extent = self.extent(space, gpu_address + len(out))
            if extent is None:
                return None
            address, available = extent
            out += cpu.read(address, min(available, size - len(out)))
        return bytes(out)

    def write(self, cpu, gpu_address: int, data: bytes, space: int | None = None) -> bool:
        """Writes bytes at a GPU address through the CPU's memory, as read() reads them. Returns False,
        and writes nothing, if any of them is not mapped."""
        if space is None:
            space = next((s for s in sorted(self.mappings) if self.extent(s, gpu_address)), None)
            if space is None:
                return False
        pieces, done = [], 0
        while done < len(data):
            extent = self.extent(space, gpu_address + done)
            if extent is None:
                return False
            address, available = extent
            pieces.append((address, data[done : done + available]))
            done += len(pieces[-1][1])
        for address, piece in pieces:
            cpu.write(address, piece)
        return True


def gpu_memory(process) -> GpuMemory:
    return process.services.setdefault("gpu memory", GpuMemory())


class GpuMemoryManager(Service):
    """The session the 497 session's command 22 hands out. Its clients are in nn::gpu::sdk."""

    name = "gsv GPU memory"

    def __init__(self, process, spaces: Session497) -> None:
        super().__init__(process)
        self.spaces = spaces

    # From nn::gpu::sdk::CreateGpuAccessibleMemory: the first and last address of the memory, then
    # more arguments; the client reads a u32 memory handle after the result.
    @command(101, "command 101 (create GPU-accessible memory)")
    def CreateGpuAccessibleMemory(self, call: Call) -> int:
        first, last = call.args("QQ")
        handle = gpu_memory(self.process).create(first, last + 1 - first)
        call.note(f"{first:#x}-{last:#x}, handle {handle}")
        call.push("I", handle)
        return 0

    # From nn::gpu::sdk::DestroyGpuAccessibleMemory: the memory handle and the index of the sync event
    # to signal.
    @command(102, "command 102 (destroy GPU-accessible memory)")
    def DestroyGpuAccessibleMemory(self, call: Call) -> int:
        handle, event = call.args("II")
        gpu_memory(self.process).destroy(handle)
        call.note(f"handle {handle}, event {event}")
        self._signal(event)
        return 0

    # From nn::gpu::sdk::NormalMapGpuMemory4K: the GPU address space's index, the first and last GPU
    # address, the memory handle, the offset into it, then permissions, cacheability and flags. The
    # client then waits on that address space's sync event (the 497 session's event of the same index),
    # so siicl signals it once the mapping is recorded.
    @command(211, "command 211 (map GPU memory)")
    def MapGpuMemory4K(self, call: Call) -> int:
        space, first, last, handle, offset = call.args("IQQQQ")
        gpu_memory(self.process).map(space, first, last + 1 - first, handle, offset)
        call.note(f"space {space}, {first:#x}-{last:#x} to handle {handle} + {offset:#x}")
        self._signal(space)
        return 0

    # From nn::gpu::sdk::NormalUnmapGpuMemory4K: the GPU address space's index, the first and last GPU
    # address, a flag byte, and the index of the sync event to signal. The client reads a u64 after the
    # result; siicl answers the size of the range.
    @command(212, "command 212 (modify memory kind)")
    def ModifyMemoryKind4K(self, call: Call) -> int:
        # From nn::gpu::sdk::NormalModifyMemoryKind4K, which stands in for nvgpu's mapping-modify ioctl:
        # a range of mapped GPU addresses, and the memory kinds to give it when the GPU can compress it
        # and when it can't. The answer is the kind that was applied. siicl compresses nothing.
        space, first, last, compressible, incompressible, flag, event = call.args("IQQB3xB3xB3xI")
        call.note(
            f"space {space}, {first:#x}-{last:#x}, kinds {compressible} and {incompressible}, "
            f"flag {flag}, event {event}"
        )
        call.push("B", incompressible)
        self._signal(event)
        return 0

    @command(213, "command 213 (unmap GPU memory)")
    def UnmapGpuMemory4K(self, call: Call) -> int:
        space, first, last, flag, event = call.args("IQQB3xI")
        size = last + 1 - first
        gpu_memory(self.process).unmap(space, first, size)
        call.note(f"space {space}, {first:#x}-{last:#x}, flag {flag}, event {event}")
        call.push("Q", size)
        self._signal(event)
        return 0

    # From nn::gpu::sdk::CreateSparseRegion: the GPU address space's index, the first and last GPU address
    # of the region, the log2 of its page size (12 or 16), a byte below 2 (the page table allocation mode),
    # a byte of the address space's description, a byte below 2 (the sync flag) and the index of the sync
    # event, which the client waits on after the result. A sparse region reserves addresses with no memory
    # behind them; siicl has no page tables to allocate, and reads there find nothing mapped.
    @command(214, "command 214 (create sparse region)")
    def CreateSparseRegion(self, call: Call) -> int:
        space, first, last, page_log, mode, kind, sync, event = call.args("IQQB3xB3xB3xB3xI")
        call.note(
            f"space {space}, {first:#x}-{last:#x}, pages of {1 << page_log:#x}, mode {mode}, {kind}, "
            f"sync {sync}, event {event}"
        )
        self._signal(event)
        return 0

    # From nn::gpu::sdk::ExecuteSparseMapRequests, which maps memory into sparse regions (NVN's
    # nvnMemoryPoolMapVirtual, through NvRmGpu's remap): a u64 (1), the GPU address space's index, the size
    # of a request as an unaligned u64, the sync flag byte and the index of the sync event. The requests
    # are in an A buffer, and the client gets a result byte for each in a B buffer and reads a u64 after the
    # result: the requests carried out. A request (SPARSE_MAP_REQUEST) is the GPU address, the size, four
    # bytes (the last the memory kind), a u32, the memory handle (0 unmaps), a u32 and the offset into the
    # memory. siicl maps as command 211 does, and answers 0 for each request.
    @command(216, "command 216 (execute sparse map requests)")
    def ExecuteSparseMapRequests(self, call: Call) -> int:
        _, space, size, sync, event = call.args("QIQB3xI")
        data = call.in_buffer(0)
        count = len(data) // size if size >= SPARSE_MAP_REQUEST.size else 0
        memory = gpu_memory(self.process)
        failed = bytearray(count)
        for i in range(count):
            address, length, kind, handle, offset = SPARSE_MAP_REQUEST.unpack_from(data, i * size)
            if handle and (handle not in memory.handles or offset + length > memory.handles[handle][1]):
                failed[i] = SPARSE_MAP_FAILED  # memory that is gone, or too small: the pages stay as they were
            elif handle:
                memory.map(space, address, length, handle, offset)
            else:
                memory.unmap(space, address, length)
            if i < 4:
                call.note(f"{address:#x}+{length:#x} to handle {handle} + {offset:#x}, kind {kind}")
        call.note(f"space {space}, {count} requests, sync {sync}, event {event}")
        results = call.out_buffer(0)
        call.write(results, bytes(failed[: results.size]).ljust(results.size, b"\0"))
        call.push("Q", count)
        self._signal(event)
        return 0

    def _signal(self, index: int) -> None:
        """Signals the 497 session's event of this index, which the client waits on after the command."""
        event = self.spaces.events.get(index)
        if event is not None:
            event.signal(self.process)


class Session497(Service):
    """The session supervisor command 497 hands out. Its command 11 returns a range of bit positions,
    low then high; the client makes a 64-bit mask of the bits from low to high (low may not be above
    high or above 64). siicl offers the whole range, 0 to 63."""

    name = "gsv session 497"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.events: dict[int, Event] = {}

    @command(11, "command 11 (bit range)")
    def BitRange(self, call: Call) -> int:
        call.push("II", 0, 63)
        return 0

    # A u32 index. In the sample the client then waits on the event command 12 gave for that index,
    # so siicl signals it at once, as if the work had finished.
    @command(21, "command 21")
    def Command21(self, call: Call) -> int:
        index = call.arg("I")
        call.note(f"index {index}")
        if index in self.events:
            self.events[index].signal(self.process)
        return 0

    # No arguments; the client reads one handle, then the result: a session for the GPU memory manager.
    @command(22, "command 22 (GPU memory)")
    def Command22(self, call: Call) -> int:
        call.move(Session(GpuMemoryManager(self.process, self)))
        return 0

    # From nn::gpu::sdk::CreateGraphicsDevice: a device name ("NvRmGpu" in the sample); the client keeps
    # the byte after the result. siicl answers 0.
    @command(41, "command 41 (create graphics device)")
    def CreateGraphicsDevice(self, call: Call) -> int:
        call.note(repr(call.payload[:24].split(b"\0", 1)[0].decode("ascii", "replace")))
        call.push("B", 0)
        return 0

    # A u32 index; the client uses the u32 after the result as a count for what it sets up next.
    # siicl answers 1.
    @command(33, "command 33 (count)")
    def Count33(self, call: Call) -> int:
        call.note(f"index {call.arg('I')}")
        call.push("I", 1)
        return 0

    # A name ("Gpu" in the sample); three u64s after the result: the first must be below 5 and says
    # whether there is a range (0: none), then the range's lowest and highest GPU address. The SDK keeps
    # it as the user partition of the GPU address space (nn::gpu::sdk::GetUserPartitionGpuAddressMin
    # and Max), where NVN reserves the GPU addresses that mirror the CPU's. siicl gives the range
    # USER_PARTITION.
    @command(203, "command 203 (user partition)")
    def UserPartition(self, call: Call) -> int:
        call.note(repr(call.payload[:8].split(b"\0", 1)[0].decode("ascii", "replace")))
        call.push("QQQ", 1, *USER_PARTITION)
        return 0

    # A u32 index (1 in the sample); the client stores the two u64s after the result as the supervisor's
    # partition of the GPU address space (nn::gpu::sdk::GetGsvPartitionGpuAddressMin and Max). siicl
    # gives the rest of the game's GPU address range, GSV_PARTITION.
    @command(202, "command 202 (supervisor partition)")
    def GsvPartition(self, call: Call) -> int:
        call.note(f"index {call.arg('I')}")
        call.push("QQ", *GSV_PARTITION)
        return 0

    # A u32 index (0 in the sample); the client reads one handle, then the result. The game then
    # waits on the handle, so it is an event's readable side.
    @command(12, "command 12 (event)")
    def Command12(self, call: Call) -> int:
        index = call.arg("I")
        call.note(f"index {index}")
        self.events.setdefault(index, Event(f"gsv session 497 event {index}"))
        call.move(self.events[index].readable)
        return 0


class DisplaySession(Service):
    """The session supervisor command 305 hands out, which the SDK's display library (`nn::vi2`) uses."""

    name = "vi2 session"

    # The frame slots of a layer, as the bitmask command 212 answers. The client takes one at a time, so
    # a few are enough; how many the console has is unknown.
    FRAME_SLOTS = 0b1111

    def __init__(self, process) -> None:
        super().__init__(process)
        self.events: dict[int, Event] = {}
        self.presents = 0  # the frames presented

    # The client stores the u32 after the result and requires it to be below 0x400. siicl answers 1.
    @command(1, "command 1 (count)")
    def Count1(self, call: Call) -> int:
        call.push("I", 1)
        return 0

    # The client stores the u32 after the result and requires it to be below 8. siicl answers 1.
    @command(3, "command 3 (count)")
    def Count(self, call: Call) -> int:
        call.push("I", 1)
        return 0

    # The highest timestamp-recorder slot, a u32 below 8. The client passes it to command 51 and uses the
    # slots up to it. siicl answers 7, all eight slots.
    @command(5, "command 5 (timestamp recorder count)")
    def TimestampRecorderCount(self, call: Call) -> int:
        call.push("I", 7)
        return 0

    @command(21, "command 21")
    def Command21(self, call: Call) -> int:
        return 0

    # A u32 (0 in the sample); the client reads one handle, then the result. The game resets it with
    # ResetSignal, so it is an event.
    @command(31, "command 31 (event)")
    def Event31(self, call: Call) -> int:
        index = call.arg("I")
        call.note(f"{index}")
        event = self.events.setdefault(1000 + index, Event(f"vi2 event 31/{index}"))
        call.move(event.readable)
        return 0

    # Reserves the timestamp-recorder slots up to the one command 5 answered.
    @command(51, "command 51 (reserve timestamp recorders)")
    def ReserveTimestampRecorders(self, call: Call) -> int:
        call.note(f"{call.arg('I')}")
        return 0

    # Reads a timestamp recorder: the slot (a u32, below the count of command 5), a u64 mask of the
    # timestamps the client wants, one bit each, and the capacity of the B buffer in u64s. The client
    # expects one u64 per set bit, in bit order, and reads a u64 after the result, the bytes written, and
    # a u8, which is 1 while the recorder is still waiting for some of them; it asks again later then.
    # The SDK's frame history sends it for the frames the window has presented. siicl stamps them all
    # with the current guest time in nanoseconds, so no timestamp is ever pending.
    @command(53, "command 53 (read timestamp recorder)")
    def ReadTimestampRecorder(self, call: Call) -> int:
        slot, mask, capacity = call.args("IQQ")
        buffer = call.receive_buffer(0)
        count = min(mask.bit_count(), capacity, buffer.size // 8)
        call.note(f"slot {slot}, mask {mask:#x}, capacity {capacity}")
        call.write(buffer, struct.pack(f"<{count}Q", *[self.process.ticks * 625 // 12] * count))
        call.push("QB", count * 8, 0)
        return 0

    @command(263, "command 263")
    def Command263(self, call: Call) -> int:
        call.note(repr(call.payload[:12].split(b"\0", 1)[0].decode("ascii", "replace")))
        return 0

    # A display name and a u32, an id the client allocates from a bitmap and frees again when the result
    # is an error; the client has fetched the event of command 31 with the same id just before. The SDK
    # sends 269, 265 and then 267 when the game first asks for the display's largest buffer resolution, and
    # reads only the result, so they look like subscriptions to display properties.
    def _watch(self, call: Call) -> int:
        name = call.payload[:8].split(b"\0", 1)[0].decode("ascii", "replace")
        call.note(f"{name!r}, id {call.arg('I', 8)}")
        return 0

    @command(265, "command 265 (watch display)")
    def WatchDisplay265(self, call: Call) -> int:
        return self._watch(call)

    @command(267, "command 267 (watch display)")
    def WatchDisplay267(self, call: Call) -> int:
        return self._watch(call)

    @command(269, "command 269 (watch display)")
    def WatchDisplay269(self, call: Call) -> int:
        return self._watch(call)

    # Sent by the SDK's `QueryDisplayVrrSupported`.
    @command(271, "command 271 (watch display)")
    def WatchDisplay271(self, call: Call) -> int:
        return self._watch(call)

    # The same arguments, sent by the SDK's `GetDisplayVsyncEvent`: the event of command 31 with the id
    # is the display's vsync. siicl signals it 60 times a second of guest time from the first watch on.
    @command(261, "command 261 (watch vsync)")
    def WatchVsync(self, call: Call) -> int:
        index = call.arg("I", 8)
        watched = self.__dict__.setdefault("vsyncs", set())
        if index not in watched:  # the display's vsync, at 60 Hz of guest time
            watched.add(index)
            event = self.events.setdefault(1000 + index, Event(f"vi2 event 31/{index}"))
            self.__dict__.setdefault("timers", []).append(
                self.process.every(1 / VSYNC_HZ, lambda: event.signal(self.process))
            )
        return self._watch(call)

    def close(self) -> None:
        for timer in self.__dict__.pop("timers", ()):
            self.process.stop_timer(timer)
        self.__dict__.pop("vsyncs", None)

    # A u32 (the id of command 261) and a copy of the readable event of command 31 with that id. The
    # client reads one handle, then the result, and `GetDisplayVsyncEvent` gives the handle to the game
    # as its vsync event. siicl answers with the same event.
    @command(32, "command 32 (duplicate event)")
    def DuplicateEvent(self, call: Call) -> int:
        call.note(f"{call.arg('I')}")
        try:
            readable = self.process.handles.get(call.in_handle(0))
        except IndexError, KeyError:
            return INVALID_HANDLE
        call.move(readable)
        return 0

    # A display name and two u64s. The SDK's `SetDisplay120HzRefreshRateCapability` sends it with 0 and 2
    # to turn the capability off, so they look like capability bits and the mask of the bits it changes.
    # The client reads only the result.
    @command(301, "command 301 (refresh rate capability)")
    def RefreshRateCapability(self, call: Call) -> int:
        name = call.payload[:8].split(b"\0", 1)[0].decode("ascii", "replace")
        bits, mask = call.args("QQ", 8)
        call.note(f"{name!r}, bits {bits:#x}, mask {mask:#x}")
        return 0

    # A display name ("default" in the sample) and a u32 (1); the client reads only the result.
    @command(101, "command 101 (open display)")
    def OpenDisplay(self, call: Call) -> int:
        name = call.payload[:8].split(b"\0", 1)[0].decode("ascii", "replace")
        call.note(f"{name!r}, {call.arg('I', 8)}")
        return 0

    # Two names of 8 bytes, a display and an endpoint, and the client's layer handle (a u64). It shows the
    # layer on the display. The client reads only the result.
    @command(111, "command 111 (set display layer)")
    def SetDisplayLayer(self, call: Call) -> int:
        display = call.payload[:8].split(b"\0", 1)[0].decode("ascii", "replace")
        endpoint = call.payload[8:16].split(b"\0", 1)[0].decode("ascii", "replace")
        layer = call.arg("Q", 16)
        call.note(f"{display!r}, {endpoint!r}, layer {layer:#x}")
        return 0

    # The client's layer handle (a u64) and two ids the client allocates, each the lowest free bit of a
    # bitmap; it later drains the layer's events by the second. The client reads only the result.
    @command(201, "command 201 (create layer)")
    def CreateLayer(self, call: Call) -> int:
        layer, id_a, id_b = call.args("QII")
        call.note(f"layer {layer:#x}, ids {id_a}, {id_b}")
        return 0

    # The client's layer handle. The u64 after the result is a bitmask of the layer's free frame slots.
    # Before the client draws a frame it takes the lowest set bit that it doesn't hold already, and while
    # the mask has none it waits on the event of command 11 and asks again. siicl queues no frames, so
    # every slot is free.
    @command(212, "command 212 (free frame slots)")
    def FreeFrameSlots(self, call: Call) -> int:
        layer = call.arg("Q")
        call.note(f"layer {layer:#x}")
        call.push("Q", self.FRAME_SLOTS)
        return 0

    # The client's layer handle (a u64) and an endpoint name of 8 bytes. The client reads only the result.
    @command(251, "command 251 (attach layer)")
    def AttachLayer(self, call: Call) -> int:
        layer = call.arg("Q")
        endpoint = call.payload[8:16].split(b"\0", 1)[0].decode("ascii", "replace")
        call.note(f"layer {layer:#x}, {endpoint!r}")
        return 0

    # The client's layer handle (a u64) and two u32s. The SDK's `SetLayerNextExtendedSwapInterval`
    # sends it, so they are the swap interval of the layer's next frame; the window sends it just before
    # it presents a frame, when the game has changed the interval. The client reads only the result.
    @command(351, "command 351 (next swap interval)")
    def NextSwapInterval(self, call: Call) -> int:
        layer, first, second = call.args("QII")
        call.note(f"layer {layer:#x}, {first}, {second}")
        return 0

    # Presents a frame; the SDK's `NativeWindow::Present` sends it. The request holds the layer handle
    # (a u64), the frame slot (a u8 at 8), the timestamp-recorder slot of the frame (a u32 at 12, which
    # command 53 reads later), 64 bytes of present parameters at 16 (the size of
    # the image as width - 1 and height - 1, two u16s at 4 in them) and the 16-byte sync handle of the
    # rendering at 80. The reply holds a u64, which the client stores as the layer's free frame slots, and
    # 16 bytes, which it keeps with the frame as the fence that releases the slot. siicl doesn't pace the
    # frames: every slot stays free, and the slot is released when the rendering is done, so the fence is the
    # rendering's own.
    @command(229, "command 229 (present)")
    def Present(self, call: Call) -> int:
        layer, slot, value = call.args("QB3xI")
        width, height = call.args("HH", 16 + 4)
        sync = bytes(call.payload[80:96]).ljust(16, b"\0")
        self.presents += 1
        frame = ""
        backend = gpuvk.process_backend(self.process)
        if backend is not None:
            images = self.process.services.get("window images", [])
            frame = backend.present(self.presents, width + 1, height + 1, images, value)
        call.note(
            f"layer {layer:#x}, slot {slot}, recorder {value}, {width + 1}x{height + 1}, sync {sync.hex()}, "
            f"frame {self.presents}" + (f", {frame}" if frame else "")
        )
        call.push("Q", self.FRAME_SLOTS)
        call.push("16s", sync)
        return 0

    # A u32 (1 in the sample); the client reads one handle, then the result, and polls the handle until
    # it is signaled. siicl hands out an event that is already signaled.
    @command(11, "command 11 (event)")
    def Event11(self, call: Call) -> int:
        index = call.arg("I")
        call.note(f"{index}")
        event = self.events.setdefault(index, Event(f"vi2 event {index}"))
        event.signal(self.process)
        call.move(event.readable)
        return 0


class GraphicsSupervisor(Service):
    name = "gsv IGraphicsSupervisor"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.native_memory: dict[int, tuple] = {}  # command 111's numbers -> (kind, size, binding)
        self.native_images: dict[int, tuple] = {}  # command 429's numbers -> (preference, count, memory)

    @command(4, "command 4 (boot)")
    def Boot(self, call: Call) -> int:
        pid, region = call.args("QQ")
        call.note(f"process ID {pid:#x}, {region:#x}")
        return 0

    @command(11, "command 11 (process handle)")
    def ProcessHandle(self, call: Call) -> int:
        return 0

    @command(101, "command 101")
    def Command101(self, call: Call) -> int:
        return 0

    # No arguments; the client reads a u32 after the result, and sends command 120 next when it is 1.
    # siicl answers 1 and accepts 120, the path on which `nn::gsv::BootWithRemoteMemory` boots.
    @command(126, "command 126")
    def Command126(self, call: Call) -> int:
        call.push("I", 1)
        return 0

    # No arguments; the client reads only the result.
    @command(120, "command 120")
    def Command120(self, call: Call) -> int:
        return 0

    @command(901, "command 901 (video decoder)")
    def VideoDecoder901(self, call: Call) -> int:
        return 0

    @command(906, "command 906 (video decoder session)")
    def VideoDecoder906(self, call: Call) -> int:
        call.note(call.payload[:16].hex())
        call.move(Session(VideoDecoderSession(self.process)))
        return 0

    # Sent by the movie library's `VideoDecoderBuffer::CalculateBufferRequirement`: 64 bytes describing the
    # decoder (the second u64 holds the width and height less one, 16 bits each), then a u32 at 72. The
    # client reads the size of the decoder's buffer and its alignment, as u64s after the result. The size
    # is siicl's own estimate: four frames of 12 bits a pixel.
    @command(991, "command 991 (decoder buffer size)")
    def DecoderBufferSize(self, call: Call) -> int:
        dims = call.arg("Q", 8)
        width, height = (dims & 0xFFFF) + 1, (dims >> 16 & 0xFFFF) + 1
        frame = -(-width // 64) * 64 * (-(-height // 64) * 64) * 3 // 2
        size = -(-frame * 4 // 0x10000) * 0x10000
        call.note(f"{width}x{height}: {size:#x}")
        call.push("QQ", size, 0x1000)
        return 0

    # Sent by `VideoDecoderBuffer::Initialize` after it binds the buffer's native memory (114): the 64 bytes
    # of 991, a u32 and the native memory's number. The client reads a u32 after the result, the number
    # it names the buffer by. siicl numbers them from 1.
    @command(911, "command 911 (decoder buffer)")
    def DecoderBuffer(self, call: Call) -> int:
        value, memory = call.args("II", 64)
        buffers = self.__dict__.setdefault("decoder_buffers", {})
        number = len(buffers) + 1
        buffers[number] = memory
        call.note(f"{value}, native memory {memory} -> {number}")
        call.push("I", number)
        return 0

    # Sent next by `nn::codec::video::detail::InitializeServerContext`, with no arguments; the client
    # reads only the result.
    @command(1001, "command 1001")
    def Command1001(self, call: Call) -> int:
        return 0

    # No arguments; the client reads one handle and then the result.
    @command(1002, "command 1002")
    def Command1002(self, call: Call) -> int:
        call.move(Session(Session1002(self.process)))
        return 0

    @command(1501, "command 1501 (image context)")
    def ImageContext1(self, call: Call) -> int:
        return 0

    @command(1502, "command 1502 (image context)")
    def ImageContext2(self, call: Call) -> int:
        return 0

    @command(201, "command 201")
    def Command201(self, call: Call) -> int:
        return 0

    # The client of 202 reads its result after one handle, so the response carries one. What the
    # handle is for is not known yet: siicl gives a session to a placeholder interface.
    @command(202, "command 202")
    def Command202(self, call: Call) -> int:
        call.move(Session(Session202(self.process)))
        return 0

    # 204 takes two transfer memories (copied, read-write then read-only for the client) with their sizes,
    # and returns two moved handles, which its client reads at offsets 12 and 16 and the result at 20:
    # the doorbell event it signals and the reply event it waits on (see SyncpointQueue).
    @command(204, "command 204 (syncpoints)")
    def Command204(self, call: Call) -> int:
        call.note(call.payload[:24].hex())
        shared, server = (self.process.handles.get(h) for h in call.message.copy_handles[:2])
        shared.kept = server.kept = True
        self.queues = SyncpointQueue(self.process, shared, server)
        nv_state(self.process).setdefault("watchers", []).append(self.queues.publish)
        call.move(self.queues.doorbell)
        call.move(self.queues.reply.readable)
        return 0

    # From nn::gs::sdk::BootNativeMemoryManagement(MemoryBlockModeBits): the requested mode bits; the
    # client keeps the u64 after the result as the mode it may use (CreateNativeMemory tests its bit 1).
    # siicl grants what was asked.
    @command(115, "command 115 (memory block mode)")
    def MemoryBlockMode(self, call: Call) -> int:
        bits = call.arg("Q")
        call.note(f"mode bits {bits:#x}")
        call.push("Q", bits)
        return 0

    # From nn::gs::sdk::BootGraphicsFrameManagement: no arguments, only a result.
    @command(1101, "command 1101 (frame management)")
    def FrameManagement1(self, call: Call) -> int:
        return 0

    @command(1102, "command 1102 (frame management)")
    def FrameManagement2(self, call: Call) -> int:
        return 0

    # From nn::gpu::sdk::BootWithRemoteMemory: a u64 (4 in the sample); the client reads one handle,
    # then the result.
    @command(497, "command 497")
    def Command497(self, call: Call) -> int:
        call.note(f"{call.arg('Q'):#x}")
        call.move(Session(Session497(self.process)))
        return 0

    @command(401, "command 401")
    def Command401(self, call: Call) -> int:
        return 0

    @command(402, "command 402")
    def Command402(self, call: Call) -> int:
        return 0

    @command(301, "command 301")
    def Command301(self, call: Call) -> int:
        return 0

    # Two u32s (0x20000 and 3 in the sample); the client reads one handle, then the result: a session
    # for the display library.
    @command(305, "command 305 (display session)")
    def Command305(self, call: Call) -> int:
        a, b = call.args("II")
        call.note(f"{a:#x}, {b}")
        call.move(Session(DisplaySession(self.process)))
        return 0

    @command(434, "command 434")
    def Command434(self, call: Call) -> int:
        call.note(f"{call.arg('I')}")
        return 0

    # `nn::gs::sdk::CreateNativeMemoryWithGpukMemHandle` creates a native memory object for a range
    # of the game's memory that the GPU driver knows by a handle, which the window system does for
    # each window image. It sends 111 first: a byte (3 in the sample) and an unaligned u64 at the
    # message's fourth byte, the size. The client reads a u32 after the result, the number it then
    # names the object by. siicl numbers them from 1.
    @command(111, "command 111 (create native memory)")
    def CreateNativeMemory(self, call: Call) -> int:
        kind, size = call.args("B3xQ")
        number = len(self.native_memory) + 1
        self.native_memory[number] = (kind, size, None)
        call.note(f"kind {kind}, size {size:#x} -> {number}")
        call.push("I", number)
        return 0

    # Then 423 binds the object to the memory: the number from 111, the memory's address and size
    # (two unaligned u64s), the driver's handle (a u32), a u64 (the memory's offset in the driver's
    # memory) and two zero u64s. The response carries only the result.
    @command(423, "command 423 (bind native memory)")
    def BindNativeMemory(self, call: Call) -> int:
        number, address, size, handle, offset = call.args("IQQIQ")
        kind = self.native_memory.get(number, (None,))[0]
        self.native_memory[number] = (kind, size, (address, handle, offset))
        call.note(f"{number}: {address:#x} + {size:#x}, handle {handle}, offset {offset:#x}")
        return 0

    # `nn::gs::sdk::CreateNativeMemory` creates a native memory object for a range of the game's own
    # memory: 111 first, then 114 with the number from 111, the memory's address and size (two unaligned
    # u64s), a u64 (2 when the client asks for uncached memory, 0 otherwise) and a zero u64. The response
    # carries only the result.
    @command(114, "command 114 (bind native memory to process memory)")
    def BindNativeMemoryToProcess(self, call: Call) -> int:
        number, address, size, cache = call.args("IQQQ")
        kind = self.native_memory.get(number, (None,))[0]
        self.native_memory[number] = (kind, size, (address, None, 0))
        call.note(f"{number}: {address:#x} + {size:#x}, {cache}")
        return 0

    # `nn::gpu::sdk::CreateNativeImageArray` then makes the window image in that memory with 429: the
    # image preference of command 1510 (with 1 in the version word), a u32 (1 in the sample, probably
    # the number of array layers) and the native memory's number from command 111. The client reads
    # a u32 after the result, the image's number. siicl numbers the images from 1.
    @command(429, "command 429 (create native image)")
    def CreateNativeImage(self, call: Call) -> int:
        words = call.args("16III")
        preference, count, memory = words[:16], words[16], words[17]
        number = len(self.native_images) + 1
        self.native_images[number] = (preference, count, memory)
        extent = preference[2]
        width, height = (extent & 0xFFFF) + 1, (extent >> 16) + 1
        call.note(f"{width}x{height}, format {preference[4]}, {count}, memory {memory} -> {number}")
        call.push("I", number)
        return 0

    # The window system sends 315 for each window image it has made: the image's number from command
    # 429 and a u32 (1 in the sample). The response carries only the result.
    @command(315, "command 315 (window image)")
    def Command315(self, call: Call) -> int:
        image, value = call.args("II")
        call.note(f"image {image}, {value}")
        # The window images, in the order they come, for the presents to show.
        preference, _, memory = self.native_images.get(image, (None, 0, 0))
        binding = self.native_memory.get(memory, (None, 0, None))[2]
        if preference is not None and binding is not None:
            extent = preference[2]
            desc = gpuvk.window_image(binding[0], (extent & 0xFFFF) + 1, (extent >> 16) + 1)
            self.process.services.setdefault("window images", []).append(desc)
        return 0

    @command(1402, "command 1402 (GPU driver session)")
    def OpenNvService(self, call: Call) -> int:
        call.move(Session(NvService(self.process)))
        return 0

    @command(1201, "command 1201 (chat)")
    def Command1201(self, call: Call) -> int:
        return 0

    @command(1202, "command 1202 (chat session)")
    def OpenChatSession(self, call: Call) -> int:
        call.move(Session(ChatSession(self.process)))
        return 0

    @command(1203, "command 1203 (chat)")
    def Command1203(self, call: Call) -> int:
        return 0

    # The camera library's context (`nn::camera::sdk::CreateCameraContext`, from `nn::camera::Initialize`):
    # 601 with no arguments, then 602 with a u64 (1 in the sample), whose response carries one handle at
    # offset 12 and the result at 16. The client keeps the handle as a session to the camera service. When
    # 602 fails, and in DestroyCameraContext, the client sends 603 with no arguments.
    @command(601, "command 601 (camera context)")
    def CreateCameraContext(self, call: Call) -> int:
        return 0

    @command(602, "command 602 (camera session)")
    def OpenCameraSession(self, call: Call) -> int:
        (value,) = call.args("Q")
        call.note(f"{value}")
        call.move(Session(CameraUserInterface(self.process)))
        return 0

    @command(603, "command 603 (camera context)")
    def DestroyCameraContext(self, call: Call) -> int:
        return 0

    # The memory a window image needs, for the window system's image setup. The preference is 16 u32s:
    # 0, a version (2), (width - 1) | (height - 1) << 16, then a format code and a usage mask, flags and
    # zeros. A u32 follows (1 in the sample), probably the number of images. The client reads the size
    # and the alignment (u64s after the result), raises the alignment to at least 0x1000 and rounds the
    # size up to it. siicl does not know the formats yet, so it answers for 4 bytes a pixel in the GPU's
    # block-linear layout: rows of 64-byte multiples and the height rounded up to 128 rows.
    #
    # The alignment is one 4 KiB page. The window system checks each image the game hands it against
    # this answer, and refuses the window when the image's memory pool is smaller than the size or the
    # image's offset in the pool is not a multiple of the alignment. The sample puts its window images
    # one page into their pools, so the console's alignment is a page at most; with the GPU's big page
    # (128 KiB) the window was refused and the game read a window that did not exist.
    @command(1510, "command 1510 (image requirement)")
    def ImageRequirement(self, call: Call) -> int:
        call.push("QQ", image_size(call), IMAGE_ALIGNMENT)
        return 0

    # The memory one window image takes, for the window system's insert-texture
    # (the SDK's "calculate native image size"). The arguments are the same as those of command
    # 1510, with 1 for the version word. The client reads one u64 after the result, the size, and
    # makes the image from the game's memory with it. siicl answers the size of command 1510.
    @command(435, "command 435 (image size)")
    def ImageSize(self, call: Call) -> int:
        call.push("Q", image_size(call))
        return 0
