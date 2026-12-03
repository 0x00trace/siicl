"""Audio services: the Switch 2's user audio session, through which a game reaches the audio managers."""

from __future__ import annotations

import struct

from siicl.kernel import Event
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

    def _event(self, call: Call, key: str) -> int:
        call.copy(self.process.services.setdefault(key, Event(key)).readable)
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


class AudioRendererManager(Service):
    name = "aud IAudioRendererManager"

    @command(4)
    def GetAudioDeviceServiceWithRevisionInfo(self, call: Call) -> int:
        revision, applet_resource_user, a, b = call.args("I4xQII")
        call.note(f"revision {revision:#x}, applet resource user {applet_resource_user:#x}, {a}, {b}")
        call.push_object(AudioDevice(self.process))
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


@service("hwopus")
class HardwareAudioCodec(Service):
    """The hardware audio decoder manager (Opus on the Switch 1; the Switch 2's SDK reaches it through its
    hardware audio codec library)."""

    name = "hwopus"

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
