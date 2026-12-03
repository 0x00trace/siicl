"""Tests for the audio services (aud:u, auddmg:u and the hardware audio codec), with requests the tests build."""

import struct

import pytest

from siicl import ipc, services
from siicl.kernel import ReadableEvent
from siicl.services import audio
from tests.test_services import cmif, process, response, send

pytestmark = pytest.mark.usefixtures("cpu_backend")  # each test runs on Unicorn and on dynarmic


def opened(p, msg):
    return services.Session(p.handles.get(msg.move_handles[0]).obj)


def word(msg):
    result, payload, _ = response(msg)
    assert result == 0
    return struct.unpack_from("<I", payload)[0]


def parameter(kind, rate, channels, frame_ns):
    return struct.pack("<QiiQ", kind, rate, channels, frame_ns).ljust(0x120, b"\0")


def test_aud_u_reaches_a_stereo_device_with_events_that_never_fire():
    p = process()
    static = p.main_thread.stack_top - 0x1000  # buffers on the stack, below what the test uses
    out = static + 0x200
    text, msg = send(p, services.Session(audio.AudioUser(p)), cmif(2, struct.pack("<Q", 0x5)))
    assert text == "aud:u CreateAudioRendererManager(0x5) -> aud IAudioRendererManager"
    manager = opened(p, msg)
    text, msg = send(p, manager, cmif(4, struct.pack("<I4xQII", 0x10, 0x20, 1, 2)))
    assert text.startswith("aud IAudioRendererManager GetAudioDeviceServiceWithRevisionInfo(revision 0x10")
    device = opened(p, msg)
    _, msg = send(p, device, cmif(5))
    assert word(msg) == 2
    for command in (3, 10, 13):
        p.cpu.write(out, b"\xff" * 0x100)
        _, msg = send(p, device, cmif(command, receive_list=[ipc.Buffer(out, 0x100)]))
        assert response(msg)[0] == 0
        assert p.cpu.read(out, 0x100) == audio.AudioDevice.OUTPUT.ljust(0x100, b"\0")
    events = []
    for command in (4, 11, 12):
        _, msg = send(p, device, cmif(command))
        event = p.handles.get(msg.copy_handles[0])
        assert isinstance(event, ReadableEvent) and not event.signaled
        events.append(event)
    assert len(set(map(id, events))) == 3
    _, msg = send(p, device, cmif(20))
    assert word(msg) & 0xFF == 0
    _, msg = send(p, device, cmif(19, b"\x01" + b"\x4f\x43\x46" * 5))
    assert response(msg)[0] == 0
    _, msg = send(p, device, cmif(20))
    assert word(msg) & 0xFF == 1


def test_auddmg_u_lists_one_virtual_output_device():
    p = process()
    out = p.main_thread.stack_top - 0x1000  # a buffer on the stack, below what the test uses
    request = cmif(0, struct.pack("<I4xQQ", 2, 0x51, 0))
    text, msg = send(p, services.Session(audio.AudioDeviceManager(p)), request)
    assert text == "auddmg:u OpenAudioDeviceManager(2, applet resource user 0x51, 0x0) -> auddmg IAudioDeviceManager"
    manager = opened(p, msg)
    p.cpu.write(out, b"\xff" * 0x200)
    text, msg = send(p, manager, cmif(0, struct.pack("<B3xI", 0, 1), receive_list=[ipc.Buffer(out, 0x200)]))
    assert word(msg) == 1
    assert text.endswith("ListVirtualDeviceNames(functionality 1, flag 0: AudioBuiltInSpeakerOutput)")
    assert p.cpu.read(out, 0x200) == audio.AudioDevice.OUTPUT.ljust(0x100, b"\0") + b"\xff" * 0x100
    _, msg = send(p, manager, cmif(0, struct.pack("<B3xI", 0, 2), receive_list=[ipc.Buffer(out, 0x100)]))
    assert word(msg) == 0  # no input devices


def test_decoder_parameters_are_described():
    assert audio.decoder(parameter(1, 48000, 2, 20_000_000)) == "Opus, 48000 Hz, 2 channels, frame 20000000 ns"
    assert audio.decoder(parameter(7, 0, 0, 0)).startswith("kind 7,")
    assert audio.decoder(b"\0" * 8) == "0x8 bytes"


def test_the_codec_client_sizes_buffers_and_starts_a_manager_with_an_event():
    p = process()
    static = p.main_thread.stack_top - 0x1000  # buffers on the stack, below what the test uses
    text, msg = send(p, services.Session(audio.HardwareAudioCodec(p)), cmif(100))
    assert text == "hwopus OpenClientSession -> hwopus client"
    client = opened(p, msg)
    _, msg = send(p, client, cmif(1, struct.pack("<I", 0xFF)))
    assert word(msg) == 0x1000
    p.cpu.write(static, parameter(1, 48000, 1, 20_000_000))
    text, msg = send(p, client, cmif(0, statics=[ipc.Buffer(static, 0x120, 0)]))
    assert "Opus, 48000 Hz, 1 channels" in text and word(msg) == 0x1000
    text, msg = send(p, client, cmif(10, bytes(0x80), copy_handles=[0x1234, 0xFFFF8001]))
    assert "handles 0x1234, 0xffff8001" in text
    assert word(msg) == 0
    manager = opened(p, msg)
    assert isinstance(manager.obj, audio.HardwareAudioCodecManager)
    assert isinstance(p.handles.get(msg.copy_handles[0]), ReadableEvent)
    text, msg = send(p, manager, cmif(0, struct.pack("<I", 3), statics=[ipc.Buffer(static, 0x120, 0)]))
    assert "instance 3: Opus, 48000 Hz, 1 channels" in text and response(msg)[0] == 0


def test_auddmg_u_accepts_every_stream_format_and_reports_a_profile_without_latency():
    p = process()
    name, out = p.main_thread.stack_top - 0x1000, p.main_thread.stack_top - 0x800
    _, msg = send(p, services.Session(audio.AudioDeviceManager(p)), cmif(0, struct.pack("<I4xQQ", 2, 0x51, 0)))
    manager = opened(p, msg)
    p.cpu.write(name, audio.AudioDevice.OUTPUT + b"\0")
    statics = [ipc.Buffer(name, len(audio.AudioDevice.OUTPUT) + 1, 0)]
    text, msg = send(p, manager, cmif(300, struct.pack("<IIII", 5, 2, 48000, 1), sends=statics))
    assert response(msg)[0] == 0
    assert text.endswith("functionality 1: format 5, 2 channels, 48000 Hz)")
    p.cpu.write(out, b"\xff" * 0x228)
    request = cmif(401, struct.pack("<I", 1), sends=statics, receives=[ipc.Buffer(out, 0x228)])
    _, msg = send(p, manager, request)
    assert response(msg)[0] == 0
    profile = p.cpu.read(out, 0x228)
    assert struct.unpack_from("<QI", profile, audio.AudioDeviceManagerSession.PROFILE_LATENCY) == (0, 1)
    assert profile[: audio.AudioDeviceManagerSession.PROFILE_LATENCY] == bytes(0x218)
    text, msg = send(p, manager, cmif(700, struct.pack("<II", 3, 1), sends=statics))
    assert response(msg)[0] == 0
    assert text.endswith("AttachStream(AudioBuiltInSpeakerOutput, stream 3, functionality 1)")
    assert manager.obj.attached == {3: audio.AudioDevice.OUTPUT.decode()}
    text, msg = send(p, manager, cmif(800, struct.pack("<II", 3, 1)))
    assert response(msg)[0] == 0
    assert text.endswith("DetachStream(stream 3, value 1, was on AudioBuiltInSpeakerOutput)")
    assert manager.obj.attached == {}


def test_audsmx_u_opens_an_output_stream_whose_data_event_is_signaled():
    p = process()
    name = p.main_thread.stack_top - 0x1000
    request = cmif(0, struct.pack("<I4xQ", 1, 0), pid=0, copy_handles=[0xFFFF8001])
    text, msg = send(p, services.Session(audio.SystemMixer(p)), request)
    assert text.startswith("audsmx:u OpenUserSession(1, 0x0")
    session = opened(p, msg)
    p.cpu.write(name, b"stream\0")
    payload = struct.pack("<IIQQQ", audio.SystemMixerSession.ENDPOINT, 0, 0x51, 0, 0)
    _, msg = send(p, session, cmif(1, payload, sends=[ipc.Buffer(name, 7)]))
    assert word(msg) == 1
    stream = opened(p, msg)
    _, msg = send(p, stream, cmif(0, struct.pack("<IIIiiI", 5, 2, 48000, 0x600, 2, 0)))
    assert response(msg)[0] == 0
    _, msg = send(p, stream, cmif(4, struct.pack("<f4xQ", 0.5, 0)))
    assert response(msg)[0] == 0
    assert stream.obj.gain == 0.5
    _, msg = send(p, stream, cmif(7, struct.pack("<Ii", 2, 0x600)))
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, ReadableEvent) and event.signaled
    text, msg = send(p, stream, cmif(11, struct.pack("<i", 0)))
    result, payload, _ = response(msg, payload_size=4)
    assert result == 0 and payload[:4] == bytes(4)
    assert text.endswith("PurgeStream(0 frames)")
    _, msg = send(p, stream, cmif(8))
    assert response(msg)[0] == 0
    text, msg = send(p, stream, cmif(1))
    assert response(msg)[0] == 0
    assert text.endswith("CloseStream")
