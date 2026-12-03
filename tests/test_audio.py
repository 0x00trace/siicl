"""Tests for the audio services (aud:u and the hardware audio codec), with requests the tests build."""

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
