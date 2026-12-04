"""Audio services: the Switch 2's user audio session, through which a game reaches the audio managers."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from siicl.kernel import Event, TransferMemory
from siicl.services.base import Call, Service, command, service, stub


class AudioDevice(Service):
    """The audio output device. siicl reports stereo output whose events never fire: the device never changes."""

    name = "aud IAudioDevice"

    OUTPUT = b"AudioBuiltInSpeakerOutput"  # the console's own speakers, by the name the Switch 1 used

    GetActiveChannelCount = stub(5, "GetActiveChannelCount", "", "I", 2)

    def _name(self, call: Call) -> int:
        out = call.out_buffer(0)
        call.write(out, self.OUTPUT.ljust(out.size, b"\0"))
        call.note(self.OUTPUT.decode())
        return 0

    @command(3)
    def GetActiveAudioDeviceName(self, call: Call) -> int:
        return self._name(call)

    @command(10)
    def GetActiveAudioDeviceNameAuto(self, call: Call) -> int:
        return self._name(call)

    @command(13)
    def GetActiveAudioOutputDeviceName(self, call: Call) -> int:
        return self._name(call)

    @command(14)
    def ListAudioOutputDeviceName(self, call: Call) -> int:
        """The output devices' names, 0x100 bytes each, in a receive buffer, and their count: the speakers."""
        self._name(call)
        call.push("i", 1)
        return 0

    # The volume of the device a send static names, a float. siicl's output never changes it.
    @command(8)
    def GetAudioDeviceOutputVolumeAuto(self, call: Call) -> int:
        call.push("f", 1.0)
        return 0

    # A u64 (the SDK passes the address of its SystemEvent); the answer copies an event that never fires,
    # as the output device never changes.
    @command(17)
    def AcquireAudioOutputDeviceNotification(self, call: Call) -> int:
        return self._event(call, "audio output device notification")

    def _event(self, call: Call, key: str) -> int:
        call.copy(self.process.services.setdefault(key, Event(key)).readable)
        return 0

    auto_tune = False

    @command(19)
    def SetAudioDeviceOutputVolumeAutoTuneEnabled(self, call: Call) -> int:
        """Stores the auto-tune flag (a bool, the first byte of the arguments)."""
        (flag,) = call.args("B")
        self.auto_tune = bool(flag)
        call.note(str(self.auto_tune))
        return 0

    @command(20)
    def IsAudioDeviceOutputVolumeAutoTuneEnabled(self, call: Call) -> int:
        """Returns the stored auto-tune flag."""
        call.out += struct.pack("<B", self.auto_tune)
        return 0

    @command(4)
    def QueryAudioDeviceSystemEvent(self, call: Call) -> int:
        return self._event(call, "audio device system event")

    @command(11)
    def QueryAudioDeviceInputEvent(self, call: Call) -> int:
        return self._event(call, "audio device input event")

    @command(12)
    def QueryAudioDeviceOutputEvent(self, call: Call) -> int:
        return self._event(call, "audio device output event")


@dataclass(frozen=True)
class RendererParameter:
    """The renderer's parameter as the SDK sends it (its AudioRendererParameterInternal, 0x34 bytes): eight
    counts, the voice drop flag, two bytes, the splitter counts, a word and the revision ("REV" and a
    character). The SDK opens the renderer through this service when the third byte, the execution mode,
    is 0; with 1 it runs the renderer in the game's process instead."""

    sample_rate: int
    sample_count: int  # samples in a frame
    mix_buffers: int
    sub_mixes: int
    voices: int
    sinks: int
    effects: int
    performance_frames: int
    voice_drop: int
    execution_mode: int
    splitters: int
    splitter_sends: int
    revision: bytes

    SIZE = 0x34

    @classmethod
    def parse(cls, data: bytes) -> RendererParameter:
        w = struct.unpack_from("<8IBBBB3I4s", data.ljust(cls.SIZE, b"\0"))
        return cls(*w[:9], w[10], w[12], w[13], w[15])

    def __str__(self) -> str:
        return (
            f"{self.sample_rate} Hz, {self.sample_count} samples, {self.voices} voices, {self.effects} effects, "
            f"{self.sinks} sinks, {self.mix_buffers} mix buffers, {self.sub_mixes} sub-mixes, "
            f"{self.splitters} splitters, revision {self.revision.decode('ascii', 'replace')!r}"
        )

    def work_buffer_size(self) -> int:
        """siicl's own figure for the work buffer the game allocates and hands over: siicl keeps the
        renderer's state itself, so the memory is only set aside, but it grows with the counts, as the
        console's does."""
        objects = self.voices + self.effects + self.sinks + self.sub_mixes + self.splitters + 1
        size = (self.mix_buffers + 6) * self.sample_count * 4 + objects * 0x400 + 0x10000
        return -(-size // 0x1000) * 0x1000


class AudioRendererManager(Service):
    name = "aud IAudioRendererManager"

    # The renderer's parameter, then (8-aligned) the size of the work buffer and the applet resource user ID;
    # the work buffer's transfer memory and the process handle are copied. The answer is the renderer.
    @command(0)
    def OpenAudioRenderer(self, call: Call) -> int:
        parameter = RendererParameter.parse(call.payload[: RendererParameter.SIZE])
        size, applet_resource_user = call.args("QQ", 0x38)
        call.note(f"{parameter}, work buffer {size:#x}, applet resource user {applet_resource_user:#x}")
        renderer = AudioRenderer(self.process, parameter)
        try:
            renderer.memory = self.process.handles.get(call.in_handle(0))
        except IndexError, KeyError:
            pass
        if isinstance(renderer.memory, TransferMemory):  # the renderer holds it until it is closed
            renderer.memory.kept = True
        else:
            renderer.memory = None
        call.push_object(renderer)
        return 0

    # The renderer's parameter; the answer is the size of the work buffer, a u64.
    @command(1)
    def GetWorkBufferSize(self, call: Call) -> int:
        parameter = RendererParameter.parse(call.payload[: RendererParameter.SIZE])
        call.note(str(parameter))
        call.push("Q", parameter.work_buffer_size())
        return 0

    @command(4)
    def GetAudioDeviceServiceWithRevisionInfo(self, call: Call) -> int:
        revision, applet_resource_user, a, b = call.args("I4xQII")
        call.note(f"revision {revision:#x}, applet resource user {applet_resource_user:#x}, {a}, {b}")
        call.push_object(AudioDevice(self.process))
        return 0


# What the SDK expects in an update's output (nn::audio::RequestUpdateAudioRenderer): a header of 0x40
# bytes, then the statuses of the memory pools, the voices, the effects and the sinks, the performance
# status, the behavior status and the renderer's info. It checks each part's size against what its own
# manager reads, and the total (the header's last word) against the output buffer's size.
UPDATE_HEADER = 0x40
POOL_IN, POOL_OUT = 0x20, 0x10  # a memory pool's parameter: address, size, state; its status: state
VOICE_OUT, EFFECT_OUT, SINK_OUT = 0x10, 0x90, 0x20
PERFORMANCE_OUT, BEHAVIOR_OUT, RENDER_INFO_OUT = 0x10, 0xB0, 0x10
POOL_REQUEST_DETACH, POOL_DETACHED, POOL_REQUEST_ATTACH, POOL_ATTACHED = 2, 3, 4, 5
RENDERER_STARTED, RENDERER_STOPPED = 0, 1


class AudioRenderer(Service):
    """A renderer of the audio renderer manager. siicl renders nothing: it answers each update with the
    statuses the SDK checks (memory pools attach and detach when asked, everything else at rest) and, while
    the renderer runs, signals its event once a frame, as the console does when it has rendered one."""

    name = "aud IAudioRenderer"

    def __init__(self, process, parameter: RendererParameter) -> None:
        super().__init__(process)
        self.parameter = parameter
        self.state = RENDERER_STOPPED
        self.event = Event("audio renderer event")
        self.pools: list[int] = []  # each memory pool's state, as the updates left it
        self.frames = 0  # the updates answered, which the SDK reads as the frames rendered
        self.time_limit = 100
        self.voice_drop = 1.0
        self.timer = process.every(parameter.sample_count / parameter.sample_rate, self._frame)
        self.memory = None  # the work buffer

    def close(self) -> None:
        self.process.stop_timer(self.timer)
        if self.memory is not None:
            self.memory.release(self.process)
            self.memory = None

    def _frame(self) -> None:
        if self.state == RENDERER_STARTED:
            self.event.signal(self.process)

    @command(0)
    def GetSampleRate(self, call: Call) -> int:
        call.push("i", self.parameter.sample_rate)
        return 0

    @command(1)
    def GetSampleCount(self, call: Call) -> int:
        call.push("i", self.parameter.sample_count)
        return 0

    @command(2)
    def GetMixBufferCount(self, call: Call) -> int:
        call.push("i", self.parameter.mix_buffers)
        return 0

    @command(3)
    def GetState(self, call: Call) -> int:
        call.push("i", self.state)
        return 0

    def _update(self, call: Call, data: bytes, out, performance) -> int:
        """Reads the memory pools of an update's input and writes its output; see UPDATE_HEADER."""
        sizes = struct.unpack_from("<16I", data.ljust(UPDATE_HEADER, b"\0"))
        revision, behavior_in, pools_in = sizes[:3]
        count = pools_in // POOL_IN
        self.pools += [0] * (count - len(self.pools))
        pools = bytearray()
        start = UPDATE_HEADER + behavior_in
        for i in range(count):
            state = struct.unpack_from("<I", data.ljust(start + POOL_IN * (i + 1), b"\0"), start + POOL_IN * i + 16)[0]
            if state == POOL_REQUEST_ATTACH:
                self.pools[i] = POOL_ATTACHED
            elif state == POOL_REQUEST_DETACH:
                self.pools[i] = POOL_DETACHED
            pools += struct.pack("<I12x", self.pools[i])
        p = self.parameter
        voices, effects, sinks = p.voices * VOICE_OUT, p.effects * EFFECT_OUT, p.sinks * SINK_OUT
        parts = (len(pools), voices, effects, sinks, PERFORMANCE_OUT, BEHAVIOR_OUT, RENDER_INFO_OUT)
        total = UPDATE_HEADER + sum(parts)
        header = struct.pack(
            "<16I", revision, BEHAVIOR_OUT, len(pools), voices, 0, effects, 0, sinks, PERFORMANCE_OUT, 0,
            RENDER_INFO_OUT, 0, 0, 0, 0, total,
        )  # fmt: skip
        self.frames += 1
        body = bytes(pools) + bytes(voices + effects + sinks + PERFORMANCE_OUT + BEHAVIOR_OUT)
        call.write(out, header + body + struct.pack("<Q8x", self.frames))
        call.note(f"{count} memory pools, output {total:#x} bytes of {out.size:#x}")
        return 0

    @command(4)
    def RequestUpdate(self, call: Call) -> int:
        return self._update(call, call.read(call.send_buffer(0)), call.receive_buffer(0), call.receive_buffer(1))

    @command(5)
    def Start(self, call: Call) -> int:
        self.state = RENDERER_STARTED
        return 0

    @command(6)
    def Stop(self, call: Call) -> int:
        self.state = RENDERER_STOPPED
        return 0

    # The event the renderer signals once a frame while it runs; the answer copies it.
    @command(7)
    def QuerySystemEvent(self, call: Call) -> int:
        call.copy(self.event.readable)
        return 0

    # The share of the frame the renderer may spend, in percent.
    @command(8)
    def SetRenderingTimeLimit(self, call: Call) -> int:
        self.time_limit = call.arg("i")
        call.note(f"{self.time_limit}%")
        return 0

    @command(9)
    def GetRenderingTimeLimit(self, call: Call) -> int:
        call.push("i", self.time_limit)
        return 0

    @command(10)
    def RequestUpdateAuto(self, call: Call) -> int:
        return self._update(call, call.in_buffer(0), call.out_buffer(0), call.out_buffer(1))

    # How readily the renderer drops voices when it runs out of time, a float; siicl drops none.
    @command(12)
    def SetVoiceDropParameter(self, call: Call) -> int:
        self.voice_drop = call.arg("f")
        call.note(f"{self.voice_drop:g}")
        return 0

    @command(13)
    def GetVoiceDropParameter(self, call: Call) -> int:
        call.push("f", self.voice_drop)
        return 0


@service("aud:u")
class AudioUser(Service):
    """The user audio session, new on the Switch 2. The SDK opens it once and asks it for each audio
    manager (renderer, output, input) instead of opening the Switch 1's per-manager services."""

    name = "aud:u"

    @command(2)
    def CreateAudioRendererManager(self, call: Call) -> int:
        (value,) = call.args("Q")
        call.note(f"{value:#x}")
        call.push_object(AudioRendererManager(self.process))
        return 0


DECODERS = ("stub", "Opus", "Opus multistream", "none")


def decoder(data: bytes) -> str:
    """Describes a decoder parameter (0x120 bytes): a u64 kind (0 stub, 1 Opus, 2 Opus multistream,
    3 none), the sample rate, the channel count and the frame length in nanoseconds; a multistream
    decoder adds its stream counts and channel mapping."""
    if len(data) < 0x18:
        return f"{len(data):#x} bytes"
    kind, rate, channels, frame = struct.unpack_from("<QiiQ", data)
    name = DECODERS[kind] if kind < len(DECODERS) else f"kind {kind}"
    return f"{name}, {rate} Hz, {channels} channels, frame {frame} ns"


class HardwareAudioCodecManager(Service):
    """The object that runs a client's decoder instances, returned when the client starts. siicl
    accepts each instance and decodes nothing yet."""

    name = "hwopus manager"

    @command(0)
    def InitializeInstance(self, call: Call) -> int:
        (instance,) = call.args("I")
        call.note(f"instance {instance}: {decoder(call.in_buffer(0))}")
        return 0


class HardwareAudioCodecClient(Service):
    """A client session of the hardware audio codec. The SDK opens one before it sizes its work buffers."""

    name = "hwopus client"
    WORK_BUFFER = 0x1000  # bytes; the SDK adds it to the work buffer it asks the game for

    @command(0)
    def GetInstanceSize(self, call: Call) -> int:
        """The size of a decoder instance, for the decoder a send static describes (see decoder())."""
        call.note(f"{decoder(call.in_buffer(0))}: {self.WORK_BUFFER:#x}")
        call.push("I", self.WORK_BUFFER)
        return 0

    @command(10)
    def Initialize(self, call: Call) -> int:
        """Starts the codec manager. The arguments hold the work buffer layout the SDK computed (0x80 bytes
        in the sample) and come with the work buffer as transfer memory and the client's own process.
        The reply is a word, the manager object that runs the decoders and an event; siicl answers zero
        and an event that never fires."""
        handles = ", ".join(f"{h:#x}" for h in call.message.copy_handles)
        call.note(f"{len(call.payload):#x} bytes, handles {handles}")
        call.push("I", 0)
        call.push_object(HardwareAudioCodecManager(self.process))
        call.copy(self.process.services.setdefault("hwopus event", Event("hwopus event")).readable)
        return 0

    @command(1)
    def GetWorkBufferSize(self, call: Call) -> int:
        """The size of a work buffer for an argument the SDK passes (all bits of a byte set in the sample).
        Its meaning is unknown; siicl answers one page whatever it is."""
        (value,) = call.args("I")
        call.note(f"{value:#x}: {self.WORK_BUFFER:#x}")
        call.push("I", self.WORK_BUFFER)
        return 0


def opus_samples(packet: bytes, rate: int) -> int:
    """The samples per channel an Opus packet holds, at `rate`: the frame length its TOC byte's
    configuration gives, times its frame count (RFC 6716, section 3.1)."""
    if not packet:
        return 0
    toc = packet[0]
    config = toc >> 3
    if config < 12:  # SILK
        length = (100, 200, 400, 600)[config % 4]  # tenths of a millisecond
    elif config < 16:  # hybrid
        length = (100, 200)[config % 2]
    else:  # CELT
        length = (25, 50, 100, 200)[config % 4]
    code = toc & 3
    frames = 1 if code == 0 else 2 if code < 3 else (packet[1] & 0x3F if len(packet) > 1 else 0)
    return frames * length * rate // 10000


class HardwareOpusDecoder(Service):
    """A decoder hwopus command 4 opens."""

    name = "hwopus decoder"

    def __init__(self, process, rate: int, channels: int, memory=None) -> None:
        super().__init__(process)
        self.rate, self.channels, self.memory = rate, channels, memory

    def close(self) -> None:
        if self.memory is not None:
            self.memory.release(self.process)
            self.memory = None

    @command(8)
    def DecodeInterleaved(self, call: Call) -> int:
        """Decodes one packet in the hardware decoder's framing (its size and final range as big-endian
        u32s, then the packet) into interleaved 16-bit samples in a B buffer. The request's byte resets
        the decoder first. The reply is the bytes consumed, the samples per channel and the time taken (a
        u64). siicl decodes no Opus yet: it writes silence as long as the packet."""
        reset = call.arg("B")
        data = call.in_buffer(0)
        size = struct.unpack_from(">I", data)[0] if len(data) >= 8 else 0
        consumed = min(8 + size, len(data))  # a packet cut off by the buffer's end is decoded as far as it goes
        out = call.out_buffer(0)
        samples = min(opus_samples(data[8:consumed], self.rate), out.size // (2 * max(self.channels, 1)))
        call.write(out, bytes(samples * self.channels * 2))
        call.note(f"{size:#x} bytes: {samples} samples" + (", reset" if reset else ""))
        call.push("IIQ", consumed, samples, 0)
        return 0


@service("hwopus")
class HardwareAudioCodec(Service):
    """The hardware audio decoder manager (Opus on the Switch 1; the Switch 2's SDK reaches it through its
    hardware audio codec library)."""

    name = "hwopus"

    DECODER_WORK_BUFFER = 0x4000  # bytes for each channel: siicl's own figure, as it decodes nothing yet

    @command(8)
    def GetWorkBufferSizeExEx(self, call: Call) -> int:
        """The work buffer of a decoder for its parameter: the sample rate, the channel count, flags and a
        reserved word (nn::codec::GetHardwareOpusDecoderWorkBufferSize). The answer is a u32."""
        rate, channels, flags = call.args("III")
        size = self.DECODER_WORK_BUFFER * max(channels, 1)
        call.note(f"{rate} Hz, {channels} channels, flags {flags:#x}: {size:#x}")
        call.push("I", size)
        return 0

    @command(4)
    def OpenHardwareOpusDecoderEx(self, call: Call) -> int:
        """A decoder (nn::codec::InitializeHardwareOpusDecoder): the parameter of command 8 (the sample
        rate, the channel count and two words), the work buffer's size, and the work buffer as a copied
        transfer memory. The reply is the decoder's object."""
        rate, channels, flags, _, size = call.args("IIIII")
        memory = self.process.handles.get(call.in_handle())
        if memory is not None:
            memory.kept = True
        call.note(f"{rate} Hz, {channels} channels, flags {flags:#x}, work buffer {size:#x}")
        call.push_object(HardwareOpusDecoder(self.process, rate, channels, memory))
        return 0

    @command(100)
    def OpenClientSession(self, call: Call) -> int:
        """New on the Switch 2: the hardware audio codec library's shim opens its client session here."""
        call.push_object(HardwareAudioCodecClient(self.process))
        return 0


class AudioDeviceManagerSession(Service):
    """The session auddmg:u opens for a client."""

    name = "auddmg IAudioDeviceManager"

    NAME_SIZE = 0x100  # bytes per device name, a zero-terminated string
    DEVICES = (AudioDevice.OUTPUT,)  # one virtual output device, the speakers aud:u's device reports

    def __init__(self, process) -> None:
        super().__init__(process)
        self.attached: dict[int, str] = {}  # stream number -> device name

    @command(0)
    def ListVirtualDeviceNames(self, call: Call) -> int:
        """Lists the virtual devices that have a functionality (1 is output). The request holds a flag
        byte and the functionality; the names fill a receive buffer, 0x100 bytes each, and the reply is
        their count."""
        flag, functionality = call.args("B3xI")
        out = call.out_buffer(0)
        names = self.DEVICES[: out.size // self.NAME_SIZE] if functionality == 1 else ()
        call.write(out, b"".join(name.ljust(self.NAME_SIZE, b"\0") for name in names))
        call.note(f"functionality {functionality}, flag {flag}: {', '.join(n.decode() for n in names)}")
        call.push("I", len(names))
        return 0

    @command(300)
    def IsVirtualDeviceStreamFormatSupported(self, call: Call) -> int:
        """Whether a virtual device (named in a send buffer) takes a stream format. The request holds the
        stream format (sample format, channel count, sample rate) and the functionality; the answer is
        the result alone, and siicl takes every format."""
        sample_format, channels, rate, functionality = call.args("IIII")
        name = call.in_buffer(0).split(b"\0")[0].decode(errors="replace")
        call.note(f"{name}, functionality {functionality}: format {sample_format}, {channels} channels, {rate} Hz")
        return 0

    @command(700)
    def AttachStream(self, call: Call) -> int:
        """Attaches a system mixer stream (the number audsmx:u's CreateStream returned) to a virtual
        device (named in a send buffer) for a functionality. siicl notes the attachment."""
        stream, functionality = call.args("II")
        name = call.in_buffer(0).split(b"\0")[0].decode(errors="replace")
        self.attached[stream] = name
        call.note(f"{name}, stream {stream}, functionality {functionality}")
        return 0

    @command(800)
    def DetachStream(self, call: Call) -> int:
        """Undoes AttachStream for a stream number (and a value, the functionality). The reply is the
        result alone; siicl forgets the attachment."""
        stream, value = call.args("II")
        name = self.attached.pop(stream, None)
        call.note(f"stream {stream}, value {value}" + ("" if name is None else f", was on {name}"))
        return 0

    PROFILE_LATENCY = 0x218  # u64 nanoseconds of audio the device buffers at least
    PROFILE_ENDPOINT = 0x220  # u32 the SDK passes to the system mixer when it creates a stream; never zero

    @command(401)
    def GetVirtualDeviceProfile(self, call: Call) -> int:
        """The profile of a virtual device (named in a send buffer) for a functionality, written to a
        receive buffer (0x228 bytes). The output stream reads two fields: the latency, which sets the least
        frame count a stream may open with, and an endpoint word it hands to audsmx:u. siicl answers no
        latency and endpoint 1, and leaves the rest zero."""
        (functionality,) = call.args("I")
        out = call.out_buffer(0)
        profile = bytearray(out.size)
        if out.size >= self.PROFILE_ENDPOINT + 4:
            struct.pack_into("<Q", profile, self.PROFILE_LATENCY, 0)
            struct.pack_into("<I", profile, self.PROFILE_ENDPOINT, SystemMixerSession.ENDPOINT)
        call.write(out, bytes(profile))
        name = call.in_buffer(0).split(b"\0")[0].decode(errors="replace")
        call.note(f"{name}, functionality {functionality}")
        return 0


@service("auddmg:u")
class AudioDeviceManager(Service):
    """The user audio device manager, new on the Switch 2. The SDK's audio device manager library opens
    it to learn the audio output devices."""

    name = "auddmg:u"

    @command(0)
    def OpenAudioDeviceManager(self, call: Call) -> int:
        """Opens the device manager session. The request holds a word (2 in the sample, probably a
        revision), the applet resource user and a zero u64, and sends the process ID."""
        value, applet_resource_user, extra = call.args("I4xQQ")
        call.note(f"{value}, applet resource user {applet_resource_user:#x}, {extra:#x}")
        call.push_object(AudioDeviceManagerSession(self.process))
        return 0


class SystemMixerStream(Service):
    """A stream of the system mixer. siicl accepts the stream's format and its samples and plays nothing.

    The SDK waits on the stream's data event for room to write more samples. siicl discards what the game
    writes, so the stream always has room: the event is signaled when the SDK acquires it, and siicl
    never clears it (only the game's own ClearEvent does)."""

    name = "audsmx IExternalStreamSession"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.data_event = Event("audsmx stream data event")
        self.gain = 1.0
        self.closed = False

    @command(0)
    def OpenStream(self, call: Call) -> int:
        """Opens the stream with a stream format (sample format, channel count, sample rate), a frame count,
        a second count (zero in the sample) and open flags. The answer is the result alone."""
        sample_format, channels, rate, frames, count, flags = call.args("IIIiiI")
        call.note(f"format {sample_format}, {channels} channels, {rate} Hz, {frames} frames, {count}, flags {flags:#x}")
        return 0

    @command(1)
    def CloseStream(self, call: Call) -> int:
        """Closes the stream (sysmix::CloseStream, reached from OutputStreamImpl::Close). The request is
        empty and the answer the result alone. siicl marks the stream closed."""
        self.closed = True
        return 0

    @command(4)
    def SetStreamGain(self, call: Call) -> int:
        """Sets the stream's gain (a float), reached over a ramp time in nanoseconds."""
        gain, ramp = call.args("f4xQ")
        self.gain = gain
        call.note(f"{gain}, over {ramp} ns")
        return 0

    @command(8)
    def ReleaseStreamDataEvent(self, call: Call) -> int:
        """Tells the system mixer the SDK is done with the data event (sysmix::ReleaseStreamDataEvent,
        reached from OutputStreamImpl::Close). The request is empty and the answer the result alone."""
        return 0

    @command(11)
    def PurgeStream(self, call: Call) -> int:
        """Drops up to a frame count of the samples the stream holds but has not played (the SDK's
        sysmix::PurgeStream, which OutputStreamImpl::Stop calls with 0) and answers how many it dropped.
        siicl discards what the game writes, so it holds none: the answer is 0."""
        (frames,) = call.args("i")
        call.note(f"{frames} frames")
        call.push("i", 0)
        return 0

    @command(7)
    def AcquireStreamDataEvent(self, call: Call) -> int:
        """The event that tells the SDK about the stream's data, for a notification mode and a frame count
        (the room the SDK waits for). The answer copies the event, signaled (see the class)."""
        mode, frames = call.args("Ii")
        call.note(f"mode {mode}, {frames} frames")
        self.data_event.signal(self.process)
        call.copy(self.data_event.readable)
        return 0


class SystemMixerSession(Service):
    """The session audsmx:u opens for a client, in which the client creates its streams."""

    name = "audsmx IUserSession"

    ENDPOINT = 1  # the endpoint word auddmg:u's device profile reports

    def __init__(self, process) -> None:
        super().__init__(process)
        self.streams = 0

    @command(1)
    def CreateStream(self, call: Call) -> int:
        """Creates a stream. The request holds the endpoint word from the device profile, stream flags,
        the applet resource user and two more u64s, sends the process ID, and names the stream in a send
        buffer. The reply is a stream number, which the SDK keeps in its stream context, and the stream."""
        endpoint, flags, applet_resource_user, a, b = call.args("IIQQQ")
        self.streams += 1
        name = call.in_buffer(0).split(b"\0")[0].decode(errors="replace")
        call.note(
            f"{name}: endpoint {endpoint}, flags {flags:#x}, applet resource user {applet_resource_user:#x}, "
            f"{a:#x}, {b:#x}: stream {self.streams}"
        )
        call.push("I", self.streams)
        call.push_object(SystemMixerStream(self.process))
        return 0


@service("audsmx:u")
class SystemMixer(Service):
    """The user system mixer, new on the Switch 2. The SDK's output streams play through it: it opens a
    session, creates a stream in it and writes the samples to the stream."""

    name = "audsmx:u"

    @command(0)
    def OpenUserSession(self, call: Call) -> int:
        """Opens the client's session. The request holds a word (1 in the sample, probably a revision) and
        a zero u64, sends the process ID and copies the client's process handle."""
        value, extra = call.args("I4xQ")
        call.note(f"{value}, {extra:#x}")
        call.push_object(SystemMixerSession(self.process))
        return 0
