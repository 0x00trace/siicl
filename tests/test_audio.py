"""Tests for the audio services (aud:u, auddmg:u and the hardware audio codec), with requests the tests build."""

import struct

import pytest

from siicl import ipc, services
from siicl.kernel import ReadableEvent
from siicl.services import audio
from tests.test_services import cmif, process, response, send

pytestmark = pytest.mark.usefixtures("cpu_backend")  # each test runs on Unicorn and on dynarmic


def opened(p, msg):
    return p.handles.get(msg.move_handles[0])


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


def renderer_parameter(voices=4, effects=2, sinks=1, rate=48000, samples=240):
    """The renderer parameter the SDK sends: rate, frame, mix buffers, sub-mixes, voices, sinks, effects,
    performance frames, the voice drop flag and two bytes, splitters, splitter sends, a word, the revision."""
    return struct.pack("<8IBBBB3I4s", rate, samples, 8, 2, voices, sinks, effects, 0, 1, 0, 0, 0, 2, 8, 0, b"REV@")


def test_the_renderer_manager_answers_a_work_buffer_size():
    p = process()
    manager = services.Session(audio.AudioRendererManager(p))
    text, msg = send(p, manager, cmif(1, renderer_parameter()))
    result, payload, _ = response(msg)
    size = struct.unpack_from("<Q", payload)[0]
    assert result == 0 and size > 0 and size % 0x1000 == 0
    assert text.startswith("aud IAudioRendererManager GetWorkBufferSize(48000 Hz, 240 samples, 4 voices, 2 effects")


def open_renderer(p, **kw):
    manager = services.Session(audio.AudioRendererManager(p))
    request = renderer_parameter(**kw) + bytes(4) + struct.pack("<QQ", 0x10000, 0x51)
    text, msg = send(p, manager, cmif(0, request, copy_handles=[0x1234, 0xFFFF8001], pid=0))
    assert text.startswith("aud IAudioRendererManager OpenAudioRenderer(48000 Hz") and response(msg)[0] == 0
    return opened(p, msg)


def test_a_renderer_reports_its_parameter_and_state():
    p = process()
    renderer = open_renderer(p)
    for command, value in ((0, 48000), (1, 240), (2, 8), (3, 1)):  # stopped at first
        _, msg = send(p, renderer, cmif(command))
        assert word(msg) == value
    send(p, renderer, cmif(5))
    _, msg = send(p, renderer, cmif(3))
    assert word(msg) == 0
    send(p, renderer, cmif(6))
    _, msg = send(p, renderer, cmif(3))
    assert word(msg) == 1


def test_a_started_renderer_signals_its_event_each_frame():
    p = process()
    renderer = open_renderer(p)
    _, msg = send(p, renderer, cmif(7))
    event = p.handles.get(msg.copy_handles[0])
    p.ticks += 19_200_000 // 100  # 10 ms
    p._run_timers()
    assert not event.signaled  # not started
    send(p, renderer, cmif(5))
    p.ticks += 19_200_000 // 100
    p._run_timers()
    assert event.signaled


def test_a_closed_renderer_stops_its_frame_timer():
    p = process()
    timers = len(p.timers)
    renderer = open_renderer(p)
    _, msg = send(p, renderer, cmif(7))
    event = p.handles.get(msg.copy_handles[0])
    send(p, renderer, cmif(5))
    text, _ = send(p, renderer, ipc.build(type=ipc.TYPE_CLOSE))
    assert text == "aud IAudioRenderer close" and len(p.timers) == timers
    p.ticks += 19_200_000 // 100
    p._run_timers()
    assert not event.signaled


def test_a_renderer_with_another_open_session_keeps_its_timer_and_closes_with_the_last():
    from siicl import svcs

    p = process()
    timers = len(p.timers)
    renderer = open_renderer(p)
    _, msg = send(p, renderer, ipc.build(type=ipc.TYPE_CONTROL, data=struct.pack("<IIII", ipc.CMIF_IN, 0, 2, 0)))
    clone = msg.move_handles[0]
    send(p, renderer, ipc.build(type=ipc.TYPE_CLOSE))
    assert len(p.timers) == timers + 1  # the clone still leads to the renderer
    p.cpu.set_x(0, clone)
    svcs.close_handle(p, p.main_thread)  # the clone's last handle, closed with no close message
    assert len(p.timers) == timers


def test_a_renderer_holds_its_work_buffer_until_it_is_closed():
    from siicl import svcs
    from siicl.kernel import TransferMemory

    p = process()
    p.space.map(0x1000_0000, 0x10000, 0, 5, "lent")
    work = TransferMemory(0x1000_0000, 0x10000, 0)
    handle = p.handles.add(work)
    manager = services.Session(audio.AudioRendererManager(p))
    request = renderer_parameter() + bytes(4) + struct.pack("<QQ", 0x10000, 0x51)
    renderer = opened(p, send(p, manager, cmif(0, request, copy_handles=[handle, 0xFFFF8001], pid=0))[1])
    p.cpu.set_x(0, handle)
    svcs.close_handle(p, p.main_thread)
    assert p.space.query(0x1000_0000).perm == 0
    send(p, renderer, ipc.build(type=ipc.TYPE_CLOSE))
    assert p.space.query(0x1000_0000).perm == svcs.RW


def update_input(pools):
    """An update's input: the header, a behavior block of 0x20 bytes, then each memory pool's address,
    size and state."""
    pool_data = b"".join(struct.pack("<QQI12x", 0x1000 * (i + 1), 0x1000, state) for i, state in enumerate(pools))
    header = struct.pack("<16I", 0x40564552, 0x20, len(pool_data), *[0] * 12, 0x40 + 0x20 + len(pool_data))
    return header + bytes(0x20) + pool_data


def test_an_update_answers_the_statuses_the_sdk_counts_and_attaches_memory_pools():
    p = process()
    renderer = open_renderer(p, voices=4, effects=2, sinks=1)
    buffers = p.main_thread.stack_top - 0x4000
    data = update_input([4, 2, 1])  # attach, detach, and a pool the game holds
    p.cpu.write(buffers, data)
    out_size = 0x40 + 3 * 0x10 + 4 * 0x10 + 2 * 0x90 + 1 * 0x20 + 0x10 + 0xB0 + 0x10
    p.cpu.write(buffers + 0x1000, b"\xff" * 0x1000)
    request = cmif(
        4,
        sends=[ipc.Buffer(buffers, len(data), 0)],
        receives=[ipc.Buffer(buffers + 0x1000, out_size, 0), ipc.Buffer(buffers + 0x2000, 0x100, 0)],
    )
    _, msg = send(p, renderer, request)
    assert response(msg)[0] == 0
    out = p.cpu.read(buffers + 0x1000, out_size)
    header = struct.unpack_from("<16I", out)
    assert header[1:3] == (0xB0, 3 * 0x10) and header[3] == 4 * 0x10 and header[5] == 2 * 0x90
    assert header[7:9] == (0x20, 0x10) and header[10] == 0x10 and header[15] == out_size
    states = [struct.unpack_from("<I", out, 0x40 + 0x10 * i)[0] for i in range(3)]
    assert states == [5, 3, 0]  # attached, detached, untouched
    assert out[0x40 + 0x30 : out_size - 0x10] == bytes(out_size - 0x10 - 0x70)
    frames = struct.unpack_from("<Q", out, out_size - 0x10)[0]
    _, msg = send(p, renderer, request)
    assert struct.unpack_from("<Q", p.cpu.read(buffers + 0x1000, out_size), out_size - 0x10)[0] == frames + 1


def test_the_audio_device_lists_its_output_and_answers_its_volume_and_notification():
    p = process()
    device = services.Session(audio.AudioDevice(p))
    out = p.main_thread.stack_top - 0x1000
    p.cpu.write(out, b"\xff" * 0x300)
    text, msg = send(p, device, cmif(14, struct.pack("<I", 0), receives=[ipc.Buffer(out, 0x300, 0)]))
    assert word(msg) == 1 and text.startswith("aud IAudioDevice ListAudioOutputDeviceName(")
    assert p.cpu.read(out, 0x300) == audio.AudioDevice.OUTPUT.ljust(0x300, b"\0")
    _, msg = send(p, device, cmif(17, struct.pack("<Q", 0x51)))
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    p.cpu.write(out, audio.AudioDevice.OUTPUT.ljust(0x100, b"\0"))
    _, msg = send(p, device, cmif(8, statics=[ipc.Buffer(out, 0x100, 0)]))
    result, payload, _ = response(msg)
    assert result == 0 and struct.unpack_from("<f", payload)[0] == 1.0


def test_a_renderer_keeps_its_voice_drop_parameter():
    p = process()
    renderer = open_renderer(p)
    text, msg = send(p, renderer, cmif(12, struct.pack("<f", 0.5)))
    assert response(msg)[0] == 0 and text == "aud IAudioRenderer SetVoiceDropParameter(0.5)"
    _, msg = send(p, renderer, cmif(13))
    assert struct.unpack_from("<f", response(msg)[1])[0] == 0.5


def test_the_codec_sizes_a_decoders_work_buffer_by_its_channels():
    p = process()
    codec = services.Session(audio.HardwareAudioCodec(p))
    _, msg = send(p, codec, cmif(8, struct.pack("<IIII", 48000, 1, 0, 0)))
    mono = word(msg)
    _, msg = send(p, codec, cmif(8, struct.pack("<IIII", 48000, 2, 0, 0)))
    assert 0 < mono < word(msg)


def test_the_codec_opens_a_decoder_that_decodes_a_packet_to_silence_of_its_length():
    from siicl.kernel import TransferMemory

    p = process()
    packet, out = p.main_thread.stack_top - 0x1000, p.main_thread.stack_top - 0x800
    p.space.map(0x1000_0000, 0x4000, 3, 5, "lent")
    work = TransferMemory(0x1000_0000, 0x4000, 0)
    codec = services.Session(audio.HardwareAudioCodec(p))
    request = cmif(4, struct.pack("<5I", 48000, 1, 0, 0, 0x4000), copy_handles=[p.handles.add(work)])
    text, msg = send(p, codec, request)
    assert text.startswith("hwopus OpenHardwareOpusDecoderEx(48000 Hz, 1 channels") and work.kept
    decoder = opened(p, msg)
    # A packet in the hardware decoder's framing, its size and final range as big-endian u32s first. Its
    # TOC byte asks for one 20 ms CELT frame (configuration 31): 960 samples at 48 kHz.
    body = bytes([31 << 3]) + b"\x55" * 9
    p.cpu.write(packet, struct.pack(">II", len(body), 0) + body)
    p.cpu.write(out, b"\xaa" * 0x800)
    sends, receives = [ipc.Buffer(packet, 8 + len(body), 0)], [ipc.Buffer(out, 0x780, 0)]
    _, msg = send(p, decoder, cmif(8, b"\x01", sends=sends, receives=receives))
    result, payload, _ = response(msg)
    assert (result, struct.unpack_from("<IIQ", payload)) == (0, (8 + len(body), 960, 0))
    assert p.cpu.read(out, 0x800) == bytes(0x780) + b"\xaa" * 0x80


def test_opus_packets_hold_the_samples_their_toc_byte_gives():
    assert audio.opus_samples(bytes([3 << 3]), 48000) == 2880  # one 60 ms SILK frame
    assert audio.opus_samples(bytes([13 << 3 | 1]), 48000) == 1920  # two 20 ms hybrid frames
    assert audio.opus_samples(bytes([16 << 3 | 3, 5]), 48000) == 600  # five 2.5 ms CELT frames
    assert audio.opus_samples(bytes([31 << 3 | 2]), 24000) == 960  # two 20 ms frames at 24 kHz
    assert audio.opus_samples(b"", 48000) == 0


def test_the_decoder_counts_only_the_bytes_and_samples_it_was_given_room_for():
    from siicl.kernel import TransferMemory

    p = process()
    packet, out = p.main_thread.stack_top - 0x1000, p.main_thread.stack_top - 0x800
    p.space.map(0x1000_0000, 0x4000, 3, 5, "lent")
    codec = services.Session(audio.HardwareAudioCodec(p))
    request = cmif(
        4,
        struct.pack("<5I", 48000, 1, 0, 0, 0x4000),
        copy_handles=[p.handles.add(TransferMemory(0x1000_0000, 0x4000, 0))],
    )
    decoder = opened(p, send(p, codec, request)[1])
    p.cpu.write(packet, struct.pack(">II", 100, 0) + bytes([31 << 3]))  # says 100 bytes, holds 1
    sends, receives = [ipc.Buffer(packet, 9, 0)], [ipc.Buffer(out, 960, 0)]  # room for 480 of 960 samples
    _, msg = send(p, decoder, cmif(8, b"\0", sends=sends, receives=receives))
    result, payload, _ = response(msg)
    assert (result, struct.unpack_from("<IIQ", payload)) == (0, (9, 480, 0))


def test_closing_a_decoder_gives_back_its_work_buffer():
    """The game may close its transfer memory handle while the decoder still holds the memory: the pages
    come back when the decoder is closed."""
    from siicl import svcs
    from siicl.kernel import TransferMemory

    p = process()
    p.space.map(0x1000_0000, 0x4000, 0, 5, "lent")  # what CreateTransferMemory with no permission leaves
    work = TransferMemory(0x1000_0000, 0x4000, 0)
    handle = p.handles.add(work)
    codec = services.Session(audio.HardwareAudioCodec(p))
    decoder = opened(p, send(p, codec, cmif(4, struct.pack("<5I", 48000, 1, 0, 0, 0x4000), copy_handles=[handle]))[1])
    p.cpu.set_x(0, handle)
    svcs.close_handle(p, p.main_thread)
    assert p.space.query(0x1000_0000).perm == 0  # the decoder still holds it
    send(p, decoder, ipc.build(type=ipc.TYPE_CLOSE))
    assert p.space.query(0x1000_0000).perm == svcs.RW and not work.kept
