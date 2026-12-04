"""Tests for IPC messages and the service framework, with messages the tests build themselves."""

import struct

import pytest

from siicl import ipc, kernel, services
from siicl import npdm as npdm_mod
from siicl.kernel import Unimplemented
from siicl.services import applet, lm, time
from siicl.services.sm import ServiceManager
from tests.builders import build_npdm, build_nso

pytestmark = pytest.mark.usefixtures("cpu_backend")  # each test runs on Unicorn and on dynarmic

POINTER = 0x8000


def test_messages_survive_a_round_trip():
    raw = ipc.build(
        type=4,
        data=b"payload!",
        copy_handles=[0x1234],
        move_handles=[0x5678, 0x9ABC],
        pid=0,
        statics=[ipc.Buffer(0x12_3456_7890, 0x40, 3)],
        sends=[ipc.Buffer(0x4_0000_1000, 0x2_0000_0010, 1)],
        receives=[ipc.Buffer(0x3000, 0x20, 0)],
        receive_list=[ipc.Buffer(0x1_0000_8000, 0x100)],
    )
    msg = ipc.parse(raw.ljust(ipc.MESSAGE_SIZE, b"\0"))
    assert (msg.type, msg.pid, msg.copy_handles, msg.move_handles) == (4, 0, [0x1234], [0x5678, 0x9ABC])
    assert msg.statics == [ipc.Buffer(0x12_3456_7890, 0x40, 3)]
    assert msg.sends == [ipc.Buffer(0x4_0000_1000, 0x2_0000_0010, 1)]
    assert msg.receives == [ipc.Buffer(0x3000, 0x20, 0)]
    assert msg.receive_list == [ipc.Buffer(0x1_0000_8000, 0x100)]
    start = (-msg.data_offset) % 16
    assert msg.data[start : start + 8] == b"payload!"


def test_cmif_requests_with_and_without_a_domain_header():
    header = struct.pack("<IIII", ipc.CMIF_IN, 1, 42, 7) + b"\x01\x02"
    plain = ipc.parse_cmif(ipc.parse(ipc.build(type=4, data=header)), domain=False)
    assert (plain.command, plain.token, plain.payload[:2]) == (42, 7, b"\x01\x02")
    domain_header = struct.pack("<BBHI4xI", ipc.DOMAIN_SEND, 1, len(header), 5, 0)
    req = ipc.parse_cmif(ipc.parse(ipc.build(type=4, data=domain_header + header + struct.pack("<I", 9))), domain=True)
    assert (req.command, req.object_id, req.input_objects, req.payload) == (42, 5, [9], b"\x01\x02")


def test_cmif_responses_start_their_data_on_a_16_byte_boundary():
    raw = ipc.build_cmif_response(0xABC, b"\x55" * 4, copy_handles=[7], domain_objects=[3])
    msg = ipc.parse(raw.ljust(ipc.MESSAGE_SIZE, b"\0"))
    start = (msg.data_offset + (-msg.data_offset) % 16) - msg.data_offset
    count = struct.unpack_from("<I", msg.data, start)[0]
    magic, _, result, _ = struct.unpack_from("<IIII", msg.data, start + 16)
    assert (msg.copy_handles, count, magic, result) == ([7], 1, ipc.CMIF_OUT, 0xABC)
    assert msg.data[start + 32 : start + 36] == b"\x55" * 4
    assert struct.unpack_from("<I", msg.data, start + 36)[0] == 3


def process():
    return kernel.Process({"rtld": build_nso(b"\0" * 4)}, npdm_mod.parse(build_npdm()))


def send(p, session, raw):
    t = p.main_thread
    p.cpu.write(t.tls, raw.ljust(ipc.MESSAGE_SIZE, b"\0"))
    text = services.handle_request(p, t, session, t.tls, ipc.MESSAGE_SIZE)
    return text, ipc.parse(p.cpu.read(t.tls, ipc.MESSAGE_SIZE))


def cmif(command, payload=b"", *, domain_object=None, domain_command=ipc.DOMAIN_SEND, **kw):
    data = struct.pack("<IIII", ipc.CMIF_IN, 0, command, 0) + payload
    if domain_object is not None:
        data = struct.pack("<BBHI4xI", domain_command, 0, len(data), domain_object, 0) + data
    return ipc.build(type=4, data=data, **kw)


def response(msg, *, domain=False, payload_size=0):
    """(result, payload, domain object IDs) of a CMIF response. The IDs follow payload_size bytes of payload."""
    start = (-msg.data_offset) % 16
    ids = []
    if domain:
        count = struct.unpack_from("<I", msg.data, start)[0]
        start += 16
    magic, _, result, _ = struct.unpack_from("<IIII", msg.data, start)
    assert magic == ipc.CMIF_OUT
    payload = msg.data[start + 16 :]
    if domain and count:
        ids = list(struct.unpack_from(f"<{count}I", payload, payload_size))
    return result, payload, ids


def test_the_service_manager_hands_out_sessions_over_tipc():
    p = process()
    sm = services.Session(ServiceManager(p))
    text, msg = send(p, sm, ipc.build(type=ipc.TIPC_FIRST + 1, data=b"lm".ljust(8, b"\0"), align_data=False))
    assert text == "sm: GetServiceHandle('lm') -> lm"
    assert struct.unpack_from("<I", msg.data)[0] == 0
    session = p.handles.get(msg.move_handles[0])
    assert isinstance(session.obj, lm.LogService)
    with pytest.raises(Unimplemented, match='the service "no:such" is not implemented'):
        send(p, sm, ipc.build(type=ipc.TIPC_FIRST + 1, data=b"no:such", align_data=False))


def test_domains_hold_the_objects_commands_return():
    p = process()
    session = services.Session(lm.LogService(p))
    text, msg = send(p, session, ipc.build(type=ipc.TYPE_CONTROL, data=struct.pack("<IIII", ipc.CMIF_IN, 0, 3, 0)))
    assert text == "lm QueryPointerBufferSize" and response(msg)[1][:2] == struct.pack("<H", POINTER)
    _, msg = send(p, session, ipc.build(type=ipc.TYPE_CONTROL, data=struct.pack("<IIII", ipc.CMIF_IN, 0, 0, 0)))
    assert response(msg)[1][:4] == struct.pack("<I", 1)
    text, msg = send(p, session, cmif(0, domain_object=1))
    assert text == "lm OpenLogger -> lm ILogger"
    assert response(msg, domain=True)[2] == [2]
    assert isinstance(session.domain[2], lm.Logger)
    text, _ = send(p, session, cmif(0, domain_object=2, domain_command=ipc.DOMAIN_CLOSE))
    assert text == "lm ILogger close object 2" and 2 not in session.domain


def test_without_a_domain_returned_objects_get_their_own_sessions():
    p = process()
    session = services.Session(applet.AppletOE(p))
    text, msg = send(p, session, cmif(0, pid=0))
    assert text == "appletOE OpenApplicationProxy -> applet IApplicationProxy"
    assert isinstance(p.handles.get(msg.move_handles[0]).obj, applet.ApplicationProxy)
    _, msg = send(p, session, ipc.build(type=ipc.TYPE_CONTROL, data=struct.pack("<IIII", ipc.CMIF_IN, 0, 2, 0)))
    assert p.handles.get(msg.move_handles[0]).obj is session.obj


def test_unknown_commands_end_the_run_or_are_answered_when_asked():
    p = process()
    session = services.Session(lm.LogService(p))
    with pytest.raises(Unimplemented, match=r"lm command 77 is not implemented \(arguments 0102"):
        send(p, session, cmif(77, b"\x01\x02"))
    p.stub_unknown = True
    text, msg = send(p, session, cmif(77))
    assert text.endswith("-> not implemented, answered with success") and response(msg)[0] == 0
    assert p.stubbed == ["lm command 77"]


def test_the_application_starts_with_a_focus_message_and_then_has_none():
    p = process()
    session = services.Session(applet.CommonStateGetter(p))
    text, msg = send(p, session, cmif(1))
    assert text == "applet ICommonStateGetter ReceiveMessage(message 0xf)"
    assert response(msg)[1][:4] == struct.pack("<I", applet.MESSAGE_FOCUS_STATE_CHANGED)
    _, msg = send(p, session, cmif(1))
    assert response(msg)[0] == applet.RESULT_NO_MESSAGE


def test_log_packets_are_decoded_into_one_message():
    def field(key, data):
        return bytes([key, len(data)]) + data

    body = field(2, b"hello ") + field(3, struct.pack("<I", 12)) + field(4, b"a.cpp") + field(6, b"core")
    head = struct.pack("<QQBBBBI", 0, 0, 1, 0, 1, 0, len(body)) + body
    fields, flags, severity = lm.parse_packet(head)
    assert (fields, flags, severity) == ({"text": "hello ", "line": 12, "file": "a.cpp", "module": "core"}, 1, 1)


def test_time_shared_memory_has_the_switch_2_steady_clock_block():
    view = time.time_shared_memory().view
    assert struct.unpack_from("<q", view, 0x40)[0] == time.BOOT_POSIX_TIME  # user clock offset
    assert bytes(view[0x50:0x60]) == time.CLOCK_SOURCE_ID
    base, mult, shift, offset, bound = struct.unpack_from("<qqQqq", view, 0xD8)
    assert (base, mult, shift, offset, bound) == (0, 0, 0, 0, time.INT64_MAX)
    assert bytes(view[0x100:0x110]) == time.CLOCK_SOURCE_ID


def test_calendar_times_and_clock_snapshots():
    cal = time.calendar(time.BOOT_POSIX_TIME + 86400 + 3661)
    assert struct.unpack_from("<hbbbbb", cal) == (2026, 1, 2, 1, 1, 1)
    assert struct.unpack_from("<II", cal, 8) == (5, 1)  # Friday, the year's second day
    assert len(time.clock_snapshot(process(), 1)) == 0xD0


def tipc(command, data=b"", **kw):
    return ipc.build(type=ipc.TIPC_FIRST + command, data=data, align_data=False, **kw)


def test_the_graphics_supervisor_answers_with_the_handles_its_clients_read():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.GraphicsSupervisor(p))
    text, msg = send(
        p, session, tipc(4, struct.pack("<QQ", 0x51, 0x8000000000000006) + bytes(32), copy_handles=[0xFFFF8001])
    )
    assert text == "gsv IGraphicsSupervisor command 4 (boot)(process ID 0x51, 0x8000000000000006)"
    assert (msg.move_handles, struct.unpack_from("<I", msg.data)[0]) == ([], 0)
    _, msg = send(p, session, tipc(1402))
    assert isinstance(p.handles.get(msg.move_handles[0]).obj, gfx.NvService)
    _, msg = send(p, session, tipc(201))
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8)[0] == 0 and not msg.move_handles


def test_the_supervisor_boots_the_remote_memory_path():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.GraphicsSupervisor(p))
    text, _ = send(p, session, tipc(126))
    assert text == "gsv IGraphicsSupervisor command 126"
    assert struct.unpack_from("<II", p.cpu.read(p.main_thread.tls, 16), 8) == (0, 1)
    text, _ = send(p, session, tipc(120))
    assert text == "gsv IGraphicsSupervisor command 120"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)


def test_the_supervisor_writes_its_queue_header_and_keeps_the_transfer_memories():
    from siicl.kernel import TransferMemory
    from siicl.services import gfx

    p = process()
    p.space.map(0x1000_0000, 0x3000, 3, 5, "lent")
    shared, server = TransferMemory(0x1000_0000, 0x1000, 3), TransferMemory(0x1000_1000, 0x2000, 1)
    handles = [p.handles.add(shared), p.handles.add(server)]
    session = services.Session(gfx.GraphicsSupervisor(p))
    _, msg = send(p, session, tipc(204, struct.pack("<IIQQ", 1, 0x1FF, 0x1000, 0x2000), copy_handles=handles))
    raw = p.cpu.read(p.main_thread.tls, 24)  # two moved handles, then the result, at offsets 12, 16 and 20
    assert struct.unpack_from("<III", raw, 12) == (msg.move_handles[0], msg.move_handles[1], 0)
    assert struct.unpack("<8I", p.cpu.read(0x1000_1000, 32)) == gfx.QUEUE_HEADER
    assert shared.kept and server.kept


def test_the_syncpoint_queue_publishes_values_and_acknowledges_requests():
    from siicl.kernel import Event, ReadableEvent, TransferMemory
    from siicl.services import gfx, nv

    p = process()
    nv.allocate_syncpoint(p)
    nv.state(p)["syncpoints"][1] = 7
    p.space.map(0x1000_0000, 0x3000, 3, 5, "lent")
    rw, ro = 0x1000_0000, 0x1000_1000
    handles = [p.handles.add(TransferMemory(rw, 0x1000, 3)), p.handles.add(TransferMemory(ro, 0x2000, 1))]
    session = services.Session(gfx.GraphicsSupervisor(p))
    _, msg = send(p, session, tipc(204, struct.pack("<IIQQ", 1, 0x1FF, 0x1000, 0x2000), copy_handles=handles))
    doorbell, reply = (p.handles.get(h) for h in msg.move_handles)
    assert isinstance(doorbell, Event) and isinstance(reply, ReadableEvent) and not reply.signaled
    header = struct.unpack("<8I", p.cpu.read(ro, 32))
    count, values, request_summary, ack_summary, request_bits, ack_bits = header[2:]
    groups = (count + 0x40) // 64 - 1
    assert 0 < groups < 64 and values + 8 * count <= ack_summary and ack_bits + 8 * groups <= 0x2000
    assert request_summary + 8 <= request_bits
    assert struct.unpack_from("<QQ", p.cpu.read(ro + values, 16)) == (0, 7)

    nv.state(p)["syncpoints"][1] = 9  # the GPU's work moved on; a watcher of the channel would publish it
    p.cpu.write(rw + request_bits, struct.pack("<Q", 1 << 1))  # the client asks about syncpoint 1
    p.cpu.write(rw + request_summary, struct.pack("<Q", 1))
    doorbell.signal(p)
    assert reply.signaled
    assert struct.unpack_from("<Q", p.cpu.read(ro + ack_bits, 8))[0] == 1 << 1
    assert struct.unpack_from("<Q", p.cpu.read(ro + ack_summary, 8))[0] == 1
    assert struct.unpack_from("<Q", p.cpu.read(ro + values + 8, 8))[0] == 9


def test_supervisor_sessions_hand_out_events_and_signal_them():
    from siicl.kernel import ReadableEvent
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.Session497(p))
    _, msg = send(p, session, tipc(12, struct.pack("<I", 0)))
    event = p.handles.get(msg.move_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    send(p, session, tipc(21, struct.pack("<I", 0)))
    assert event.signaled
    _, msg = send(p, session, tipc(11))
    assert struct.unpack_from("<III", p.cpu.read(p.main_thread.tls, 20), 8) == (0, 0, 63)


def test_the_supervisor_answers_the_memory_a_window_image_needs():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.GraphicsSupervisor(p))
    preference = struct.pack("<16I", 0, 2, (100 - 1) | (50 - 1) << 16, 0, 3, 0x10, 1, 1, *[0] * 8)
    text, _ = send(p, session, tipc(1510, preference + struct.pack("<I", 2)))
    assert text.startswith("gsv IGraphicsSupervisor command 1510 (image requirement)(100x50, format 3")
    result, size, alignment = struct.unpack_from("<IQQ", p.cpu.read(p.main_thread.tls, 28), 8)
    assert (result, size, alignment) == (0, 448 * 128 * 2, 0x1000)


def test_the_supervisor_answers_the_size_of_a_window_image():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.GraphicsSupervisor(p))
    preference = struct.pack("<16I", 0, 1, (300 - 1) | (200 - 1) << 16, 0, 5, 0x20, 1, 1, *[0] * 8)
    text, _ = send(p, session, tipc(435, preference + struct.pack("<I", 1)))
    assert text.startswith("gsv IGraphicsSupervisor command 435 (image size)(300x200, format 5")
    result, size = struct.unpack_from("<IQ", p.cpu.read(p.main_thread.tls, 20), 8)
    assert (result, size) == (0, 1216 * 256)


def test_the_supervisor_makes_a_window_image_in_native_memory():
    from siicl.services import gfx

    p = process()
    supervisor = gfx.GraphicsSupervisor(p)
    session = services.Session(supervisor)
    tls = p.main_thread.tls

    send(p, session, tipc(111, struct.pack("<B3xQ", 3, 0x40000)))
    assert struct.unpack_from("<II", p.cpu.read(tls, 16), 8) == (0, 1)
    send(p, session, tipc(111, struct.pack("<B3xQ", 3, 0x40000)))
    assert struct.unpack_from("<II", p.cpu.read(tls, 16), 8) == (0, 2)

    text, _ = send(p, session, tipc(423, struct.pack("<IQQIQQQ", 2, 0x5000_1000, 0x40000, 7, 0x1000, 0, 0)))
    assert "2: 0x50001000 + 0x40000, handle 7, offset 0x1000" in text
    assert struct.unpack_from("<I", p.cpu.read(tls, 12), 8) == (0,)
    assert supervisor.native_memory[2] == (3, 0x40000, (0x5000_1000, 7, 0x1000))

    preference = struct.pack("<16I", 0, 1, (64 - 1) | (32 - 1) << 16, 0, 5, 0x20, 1, 1, *[0] * 8)
    text, _ = send(p, session, tipc(429, preference + struct.pack("<II", 1, 2)))
    assert "(64x32, format 5, 1, memory 2 -> 1)" in text
    assert struct.unpack_from("<II", p.cpu.read(tls, 16), 8) == (0, 1)
    assert supervisor.native_images[1][1:] == (1, 2)

    text, _ = send(p, session, tipc(315, struct.pack("<II", 1, 1)))
    assert "image 1, 1" in text
    assert struct.unpack_from("<I", p.cpu.read(tls, 12), 8) == (0,)


def test_the_supervisor_hands_the_video_codec_library_its_sessions():
    from siicl.services import gfx

    p = process()
    tls = p.main_thread.tls
    supervisor = services.Session(gfx.GraphicsSupervisor(p))
    send(p, supervisor, tipc(901))
    assert struct.unpack_from("<I", p.cpu.read(tls, 12), 8) == (0,)
    _, msg = send(p, supervisor, tipc(906, bytes(16)))
    decoder = p.handles.get(msg.move_handles[0]).obj
    assert isinstance(decoder, gfx.VideoDecoderSession)
    _, msg = send(p, services.Session(decoder), tipc(1))
    assert isinstance(p.handles.get(msg.move_handles[0]).obj, gfx.VideoDecService)
    send(p, supervisor, tipc(1001))
    assert struct.unpack_from("<I", p.cpu.read(tls, 12), 8) == (0,)
    _, msg = send(p, supervisor, tipc(1002))
    assert isinstance(p.handles.get(msg.move_handles[0]).obj, gfx.Session1002)


def test_the_supervisor_sizes_and_numbers_the_buffers_of_a_video_decoder():
    from siicl.services import gfx

    p = process()
    tls = p.main_thread.tls
    supervisor = services.Session(gfx.GraphicsSupervisor(p))
    description = struct.pack("<QQ", 0, (1920 - 1) | (1080 - 1) << 16).ljust(64, b"\0")
    text, _ = send(p, supervisor, tipc(991, description + bytes(16)))
    assert "1920x1080" in text
    # Four frames of 1920x1088 (rows rounded up to 64) at 12 bits a pixel, rounded up to 64 KiB.
    assert struct.unpack_from("<IQQ", p.cpu.read(tls, 28), 8) == (0, 0xC0_0000, 0x1000)
    for number in (1, 2):
        send(p, supervisor, tipc(911, description + struct.pack("<II", 0, 5)))
        assert struct.unpack_from("<II", p.cpu.read(tls, 16), 8) == (0, number)


def test_the_supervisor_binds_native_memory_to_the_process_memory_it_names():
    from siicl.services import gfx

    p = process()
    supervisor = gfx.GraphicsSupervisor(p)
    session = services.Session(supervisor)
    send(p, session, tipc(111, struct.pack("<B3xQ", 3, 0x40000)))
    text, _ = send(p, session, tipc(114, struct.pack("<IQQQQ", 1, 0x5000_0000, 0x40000, 2, 0)))
    assert "1: 0x50000000 + 0x40000, 2" in text
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)
    assert supervisor.native_memory[1] == (3, 0x40000, (0x5000_0000, None, 0))


def test_the_video_decoder_service_takes_its_input_and_signals_its_event():
    from siicl.kernel import ReadableEvent, TransferMemory
    from siicl.services import gfx

    p = process()
    tls = p.main_thread.tls
    p.space.map(0x1000_0000, 0x2000, 3, 5, "lent")
    work = TransferMemory(0x1000_0000, 0x1000, 0)
    service = services.Session(gfx.VideoDecService(p))
    send(p, service, tipc(201, struct.pack("<Q4I", 0x1000, 3, 3, 3, 1), copy_handles=[p.handles.add(work)]))
    assert work.kept and struct.unpack_from("<I", p.cpu.read(tls, 12), 8) == (0,)
    text, _ = send(p, service, tipc(101, struct.pack("<3I", 1920, 1080, 60) + bytes(20)))
    assert "1920x1080, 60 frames a second" in text
    _, msg = send(p, service, tipc(3))
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    send(p, service, tipc(6))
    send(p, service, tipc(311, struct.pack("<QQ", 1, 0)))
    assert struct.unpack_from("<IQQ", p.cpu.read(tls, 28), 8) == (0, 1, 0)
    send(p, service, tipc(314, struct.pack("<IIQQQ", 1, 0, 1, 0, 0)))
    assert struct.unpack_from("<IQQ", p.cpu.read(tls, 28), 8) == (0, 1, 0)
    p.cpu.write(0x1000_1000, b"\x12\x00\x0a")
    for number in (1, 2):
        stamp = 16_667 * number
        request = tipc(109, struct.pack("<IQQB", 0, 0, stamp, 0), sends=[ipc.Buffer(0x1000_1000, 3, 0)])
        text, _ = send(p, service, request)
        assert f"0x3 bytes at {stamp} us" in text
        assert struct.unpack_from("<IQ", p.cpu.read(tls, 20), 8) == (0, number)
        assert event.signaled
    send(p, service, ipc.build(type=ipc.TYPE_TIPC_CLOSE))
    assert not work.kept  # closing the game's handle now gives the pages back


def test_initializing_a_video_decoder_again_lets_go_of_its_first_work_buffer():
    from siicl.kernel import TransferMemory
    from siicl.services import gfx

    p = process()
    service = services.Session(gfx.VideoDecService(p))
    first, second = TransferMemory(0x1000_0000, 0x1000, 0), TransferMemory(0x1000_1000, 0x1000, 0)
    for work in (first, second):
        send(p, service, tipc(201, struct.pack("<Q4I", 0x1000, 3, 3, 3, 1), copy_handles=[p.handles.add(work)]))
    assert not first.kept and second.kept


def test_session_202_signals_a_sync_point_request_and_cancels_it():
    from siicl.kernel import ReadableEvent
    from siicl.services import gfx, nv

    p = process()
    tls = p.main_thread.tls
    nv.allocate_syncpoint(p)
    nv.state(p)["syncpoints"][1] = 7
    session = services.Session(gfx.Session202(p))
    _, msg = send(p, session, tipc(22, struct.pack("<I", 3)))
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    _, msg = send(p, session, tipc(22, struct.pack("<I", 4)))
    other = p.handles.get(msg.copy_handles[0])
    send(p, session, tipc(201, struct.pack("<IIQB", 3, 1, 7, 0)))  # a value the sync point has reached
    assert event.signaled and not other.signaled
    send(p, session, tipc(202, struct.pack("<I", 3)))
    assert not event.signaled
    send(p, session, tipc(103, struct.pack("<I", 1)))
    assert struct.unpack_from("<IQB", p.cpu.read(tls, 21), 8) == (0, 7, 0)


def test_session_202_signals_a_sync_point_event_once_the_gpu_reaches_its_value():
    from siicl.services import gfx, nv

    p = process()
    nv.allocate_syncpoint(p)
    nv.state(p)["syncpoints"][1] = 7
    session = services.Session(gfx.Session202(p))
    events = [p.handles.get(send(p, session, tipc(22, struct.pack("<I", slot)))[1].copy_handles[0]) for slot in (0, 1)]
    send(p, session, tipc(201, struct.pack("<IIQB", 0, 1, 8, 0)))
    send(p, session, tipc(201, struct.pack("<IIQB", 1, 1, 9, 0)))
    send(p, session, tipc(202, struct.pack("<I", 1)))  # cancelled before the GPU gets there
    assert not events[0].signaled

    def submit(value):  # what a channel's submit does: advance the sync point, then run the watchers
        nv.state(p)["syncpoints"][1] = value
        for watch in nv.state(p)["watchers"]:
            watch()

    submit(8)
    assert events[0].signaled
    submit(9)
    assert not events[1].signaled
    send(p, session, ipc.build(type=ipc.TYPE_TIPC_CLOSE))
    assert nv.state(p)["watchers"] == []  # a closed session isn't asked again


def test_the_supervisor_hands_the_chat_library_a_session_with_an_event():
    from siicl.kernel import ReadableEvent
    from siicl.services import gfx

    p = process()
    _, msg = send(p, services.Session(gfx.GraphicsSupervisor(p)), tipc(1202))
    chat = p.handles.get(msg.move_handles[0]).obj
    assert isinstance(chat, gfx.ChatSession)
    send(p, services.Session(chat), tipc(1))
    assert struct.unpack_from("<II", p.cpu.read(p.main_thread.tls, 16), 8) == (0, 0)
    _, msg = send(p, services.Session(chat), tipc(11, struct.pack("<I", 0)))
    event = p.handles.get(msg.move_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    text, _ = send(p, services.Session(chat), tipc(103, b"name\0\0\0\0" + struct.pack("<I", 1)))
    assert text == "gsv chat session command 103('name', slot 1)"


def test_the_supervisor_hands_the_camera_library_a_session_with_no_camera_connected():
    from siicl.kernel import ReadableEvent
    from siicl.services import gfx

    p = process()
    supervisor = services.Session(gfx.GraphicsSupervisor(p))
    send(p, supervisor, tipc(601))
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 16), 8) == (0,)
    _, msg = send(p, supervisor, tipc(602, struct.pack("<Q", 1)))
    camera = p.handles.get(msg.move_handles[0]).obj
    assert isinstance(camera, gfx.CameraUserInterface)
    text, msg = send(p, services.Session(camera), cmif(3, b"Name\0\0\0\0" + bytes(8)))
    assert text == "camera UserInterface command 3 (open by name)('Name')"
    result, payload, _ = response(msg)
    assert (result, struct.unpack_from("<Q", payload)) == (0, (1,))
    _, msg = send(p, services.Session(camera), cmif(21, struct.pack("<Q", 1)))
    assert response(msg)[0] == 0
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    _, msg = send(p, services.Session(camera), cmif(29, bytes(40) + struct.pack("<Q", 1)))
    assert response(msg)[0] == gfx.RESULT_NO_CAMERA_DEVICE
    text, msg = send(p, services.Session(camera), cmif(4, struct.pack("<Q", 1)))
    assert text == "camera UserInterface command 4 (close)(client 1)"
    assert response(msg)[0] == 0
    send(p, supervisor, tipc(603))
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 16), 8) == (0,)


def test_the_display_session_opens_the_default_display():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    text, _ = send(p, session, tipc(101, b"default\0" + struct.pack("<I", 1)))
    assert text == "vi2 session command 101 (open display)('default', 1)"
    _, msg = send(p, session, tipc(11, struct.pack("<I", 1)))
    assert p.handles.get(msg.move_handles[0]).signaled


def test_the_display_session_creates_and_attaches_a_layer():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))

    text, _ = send(p, session, tipc(201, struct.pack("<QII", 0x1000, 2, 3)))
    assert text == "vi2 session command 201 (create layer)(layer 0x1000, ids 2, 3)"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)

    text, _ = send(p, session, tipc(212, struct.pack("<Q", 0x1000)))
    # The client draws only when the layer has a free frame slot.
    text, _ = send(p, session, tipc(212, struct.pack("<Q", 0x1000)))
    assert text == "vi2 session command 212 (free frame slots)(layer 0x1000)"
    result, free = struct.unpack_from("<IQ", p.cpu.read(p.main_thread.tls, 20), 8)
    assert (result, free) == (0, gfx.DisplaySession.FRAME_SLOTS)
    assert free & 1

    text, _ = send(p, session, tipc(251, struct.pack("<Q", 0x1000) + b"default\0"))
    assert text == "vi2 session command 251 (attach layer)(layer 0x1000, 'default')"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)

    text, _ = send(p, session, tipc(111, b"default\0" + b"default\0" + struct.pack("<Q", 0x1000)))
    assert text == "vi2 session command 111 (set display layer)('default', 'default', layer 0x1000)"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)


def test_the_display_session_accepts_watches_of_display_properties():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    for command in (269, 265, 267, 271):
        text, _ = send(p, session, tipc(command, b"default\0" + struct.pack("<I", 4)))
        assert text == f"vi2 session command {command} (watch display)('default', id 4)"
        assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)


def test_the_display_session_hands_out_the_vsync_event_again():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    _, msg = send(p, session, tipc(31, struct.pack("<I", 0)))
    event = msg.move_handles[0]
    text, _ = send(p, session, tipc(261, b"default\0" + struct.pack("<I", 0)))
    assert text == "vi2 session command 261 (watch vsync)('default', id 0)"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)
    # The client copies the event back and keeps the handle of the reply, after which it reads the result.
    text, msg = send(p, session, tipc(32, struct.pack("<I", 0), copy_handles=[event]))
    assert text == f"vi2 session command 32 (duplicate event)(0) -> handles {msg.move_handles[0]:#x}"
    assert p.handles.get(msg.move_handles[0]) is p.handles.get(event)
    assert struct.unpack_from("<II", p.cpu.read(p.main_thread.tls, 20), 12) == (msg.move_handles[0], 0)
    _, msg = send(p, session, tipc(32, struct.pack("<I", 0), copy_handles=[0x1234]))
    assert msg.move_handles == [] and struct.unpack_from("<I", msg.data)[0] != 0


def test_the_vsync_event_is_signaled_at_each_vsync():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    event = p.handles.get(send(p, session, tipc(31, struct.pack("<I", 0)))[1].move_handles[0])
    for _ in range(2):  # watching it twice doesn't double the timer
        send(p, session, tipc(261, b"default\0" + struct.pack("<I", 0)))
    assert len(p.timers) == 1 and not event.signaled
    p.ticks += 19_200_000 // 60 + 1  # one display frame at 60 Hz
    p._run_timers()
    assert event.signaled
    send(p, session, ipc.build(type=ipc.TYPE_TIPC_CLOSE))
    assert p.timers == []


def test_the_display_session_takes_the_refresh_rate_capability():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    text, _ = send(p, session, tipc(301, b"default\0" + struct.pack("<QQ", 0, 2)))
    assert text == "vi2 session command 301 (refresh rate capability)('default', bits 0x0, mask 0x2)"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)


def test_the_display_session_takes_the_next_swap_interval():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    text, _ = send(p, session, tipc(351, struct.pack("<QII", 0x1234, 2, 0)))
    assert text == "vi2 session command 351 (next swap interval)(layer 0x1234, 2, 0)"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)


def test_the_display_session_presents_a_frame_and_hands_back_its_fence():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    params = struct.pack("<IHH", 0, 639, 359).ljust(64, b"\0")
    sync = struct.pack("<iIII", -2, 0, 5, 0)
    text, _ = send(p, session, tipc(229, struct.pack("<QB3xI", 0x1234, 2, 1) + params + sync))
    assert text == (
        f"vi2 session command 229 (present)(layer 0x1234, slot 2, recorder 1, 640x360, sync {sync.hex()}, frame 1)"
    )
    reply = p.cpu.read(p.main_thread.tls, 36)
    assert struct.unpack_from("<IQ", reply, 8) == (0, gfx.DisplaySession.FRAME_SLOTS)
    assert reply[20:36] == sync


def test_the_display_session_stamps_each_timestamp_a_recorder_is_asked_for():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))
    buffer = p.main_thread.stack_top - 0x1000
    p.cpu.write(buffer, b"\xff" * 0x40)
    request = tipc(53, struct.pack("<IQQ", 1, 0b10100, 8), receives=[ipc.Buffer(buffer, 0x40, 0)])
    text, _ = send(p, session, request)
    assert text == "vi2 session command 53 (read timestamp recorder)(slot 1, mask 0x14, capacity 8)"
    assert struct.unpack_from("<IQB", p.cpu.read(p.main_thread.tls, 0x20), 8) == (0, 16, 0)
    stamps = struct.unpack("<3Q", p.cpu.read(buffer, 24))
    assert stamps[0] == stamps[1] == p.ticks * 625 // 12 and stamps[2] == 2**64 - 1


def test_the_display_session_reserves_timestamp_recorders():
    from siicl.services import gfx

    p = process()
    session = services.Session(gfx.DisplaySession(p))

    text, _ = send(p, session, tipc(5))
    assert text == "vi2 session command 5 (timestamp recorder count)"
    result, max_index = struct.unpack_from("<II", p.cpu.read(p.main_thread.tls, 16), 8)
    assert result == 0 and max_index == 7

    text, _ = send(p, session, tipc(51, struct.pack("<I", max_index)))
    assert text == "vi2 session command 51 (reserve timestamp recorders)(7)"
    assert struct.unpack_from("<I", p.cpu.read(p.main_thread.tls, 12), 8) == (0,)


def test_hid_hands_out_shared_memory_that_takes_the_size_the_game_maps(tmp_path):
    from siicl.services import hid

    p = process()
    session = services.Session(hid.Hid(p))
    _, msg = send(p, session, cmif(0, struct.pack("<Q", 0x51), pid=0))
    resource = p.handles.get(msg.move_handles[0])
    _, msg = send(p, resource, cmif(0))
    shared = p.handles.get(msg.copy_handles[0])
    assert shared.size is None
    shared.allocate(0x40000)
    assert shared.size == 0x40000 and len(shared.view) == 0x40000


def test_hid_shows_one_connected_controller_in_the_npad_part_of_its_shared_memory():
    from siicl.services import hid

    p = process()
    session = services.Session(hid.Hid(p))
    text, msg = send(p, session, cmif(100, struct.pack("<IIQ", 0b11, 0, 0x51), pid=0))
    assert (response(msg)[0], text) == (0, "hid SetSupportedNpadStyleSet(0x3)")
    _, msg = send(p, session, cmif(101, struct.pack("<Q", 0x51), pid=0))
    result, payload, _ = response(msg, payload_size=4)
    assert (result, payload[:4]) == (0, struct.pack("<I", 0b11))

    shared = hid.state(p)["shared"]
    shared.allocate(0x40000)  # as MapSharedMemory does
    view = shared.view
    # The condition: player 1 last active, the hold type vertical until the game sets one.
    assert struct.unpack_from("<IBxxxIB", view, 0x3E200) == (0, 1, 0, 1)
    text, msg = send(p, session, cmif(120, struct.pack("<QQ", 0x51, 1), pid=0))
    assert (response(msg)[0], text) == (0, "hid SetNpadJoyHoldType(0x1)")
    assert struct.unpack_from("<IB", view, 0x3E208) == (1, 1)
    _, msg = send(p, session, cmif(121, struct.pack("<Q", 0x51), pid=0))
    result, payload, _ = response(msg, payload_size=8)
    assert (result, payload[:8]) == (0, struct.pack("<Q", 1))

    # Player 1 is a full-key controller: one state in each ring, connected in the full-key ring.
    player1 = 0x9A00
    assert struct.unpack_from("<I", view, player1) == (hid.STYLE_FULL_KEY,)
    assert struct.unpack_from("<I", view, player1 + 0x5000) == (0,)  # player 2
    full_key, handheld = player1 + 0x28, player1 + 0x378
    for ring, attributes in ((full_key, 1), (handheld, 0)):
        assert struct.unpack_from("<qq", view, ring + 0x10) == (0, 1)
        assert struct.unpack_from("<QQQ4iI", view, ring + 0x20) == (2, 1, 0, 0, 0, 0, 0, attributes)

    # A later state, with buttons and sticks, goes into the next entry of each ring.
    hid.npads(p).update(0, buttons=0b1001, sticks=(100, -100, 0, 50))
    assert struct.unpack_from("<qq", view, full_key + 0x10) == (1, 2)
    assert struct.unpack_from("<QQQ4iI", view, full_key + 0x50) == (4, 2, 0b1001, 100, -100, 0, 50, 1)
    for _ in range(16):
        hid.npads(p).update(0)
    assert struct.unpack_from("<qq", view, full_key + 0x10) == (0, 17)  # the ring wrapped around
    assert struct.unpack_from("<QQ", view, full_key + 0x20) == (36, 18)


def read_npad_states(view, npad_entry, ring_offset):
    """Read a ring of npad states as the SDK's reader does: newest first, each between even sequence words."""
    ring = npad_entry + ring_offset
    newest, count = struct.unpack_from("<qq", view, ring + 0x10)
    states = []
    for i in range(count):
        slot = ring + 0x20 + (newest - i) % 17 * 0x30
        seq, sampling, buttons, lx, ly, rx, ry, attributes = struct.unpack_from("<QQQ4iI", view, slot)
        assert seq % 2 == 0 and seq == sampling * 2  # not in the middle of a write
        states.append((sampling, buttons, (lx, ly, rx, ry), attributes))
    samplings = [state[0] for state in states]
    assert samplings == list(range(samplings[0], samplings[0] - count, -1))  # one apart, as the reader wants
    return states


def test_hid_parses_an_input_script_of_buttons_and_stick_tilts():
    from siicl.services import hid

    script = hid.InputScript.parse("A@8+0.2, start@12 LX=-1@14+0.5,ry=0.25@14")
    assert [(p.name, p.start, p.duration, p.value) for p in script.presses] == [
        ("A", 8.0, 0.2, 1.0),
        ("START", 12.0, hid.DEFAULT_DURATION, 1.0),
        ("LX", 14.0, 0.5, -1.0),
        ("RY", 14.0, hid.DEFAULT_DURATION, 0.25),
    ]
    assert hid.InputScript.parse("").presses == []
    for bad in ("A", "A@", "Q@1", "A@x", "A@1+0", "A@-1", "LX=2@1", "A=0.5@1", "LX=@1"):
        with pytest.raises(ValueError, match="bad input item"):
            hid.InputScript.parse(bad)


def test_an_input_script_holds_a_button_only_within_its_window():
    from siicl.services import hid

    script = hid.InputScript.parse("A@8+0.2,B@8.1,UP@9+1,LX=-1@9+0.5,LY=0.4@9+0.5")
    assert script.pad_at(7.99) == hid.Pad()
    assert script.pad_at(8.0) == hid.Pad(buttons=0b1)
    assert script.pad_at(8.15) == hid.Pad(buttons=0b11)  # overlapping items add up
    assert script.pad_at(8.19) == hid.Pad(buttons=0b11)
    assert script.pad_at(8.21) == hid.Pad()
    # A stick tilted past half way also holds its direction button; one tilted less does not.
    assert script.pad_at(9.2) == hid.Pad(buttons=1 << 13 | 1 << 16, sticks=(-0x7FFF, round(0.4 * 0x7FFF), 0, 0))
    assert script.pad_at(9.6) == hid.Pad(buttons=1 << 13)
    assert script.pad_at(10.0) == hid.Pad()


def test_hid_writes_a_new_controller_state_each_sixtieth_of_a_second_of_guest_time():
    from siicl.services import hid

    p = process()
    p.input_script = hid.InputScript.parse("A@0.1+0.04,LY=1@0.1+0.04")
    shared = hid.state(p)["shared"]
    shared.allocate(0x40000)  # as MapSharedMemory does, which writes the first state
    view, player1 = shared.view, 0x9A00
    assert read_npad_states(view, player1, 0x28) == [(1, 0, (0, 0, 0, 0), 1)]

    frame = kernel.TICK_HZ / 60
    pressed = []
    for n in range(1, 21):  # a third of a second, as the run loop calls the timers
        p.ticks = round(n * frame)
        p._run_timers()
        newest = read_npad_states(view, player1, 0x28)[0]
        assert newest[0] == n + 1 and newest[3] == hid.ATTRIBUTE_CONNECTED
        if newest[1]:
            pressed.append(n)
            assert newest[1:3] == (1 << 0 | 1 << 17, (0, 0x7FFF, 0, 0))
    assert pressed == [6, 7, 8]  # the frames from 0.1 s to before 0.14 s
    full_key = read_npad_states(view, player1, 0x28)
    assert len(full_key) == 17 and full_key[0][0] == 21  # the ring wrapped around
    handheld = read_npad_states(view, player1, 0x378)  # the same states, not connected in that layout
    assert [s[:3] for s in handheld] == [s[:3] for s in full_key] and {s[3] for s in handheld} == {0}

    # After a jump of guest time (all threads waiting), the timer writes one state, not one per frame missed.
    p.ticks += round(100 * frame)
    p._run_timers()
    assert read_npad_states(view, player1, 0x28)[0][0] == 22


def test_hid_accepts_vibration_and_the_mouse_sensor_of_a_controller():
    from siicl.services import hid

    p = process()
    session = services.Session(hid.Hid(p))
    _, msg = send(p, session, cmif(203))
    devices = p.handles.get(msg.move_handles[0])
    text, msg = send(p, devices, cmif(0, struct.pack("<I", 0x10003)))
    assert (response(msg)[0], text) == (0, "hid IActiveVibrationDeviceList ActivateVibrationDevice(0x10003)")
    text, msg = send(p, session, cmif(213, struct.pack("<II16xQ", 2, 3, 0x51), pid=0))
    assert response(msg)[0] == 0 and text.startswith("hid command 213 (SendVibrationValue)")
    text, msg = send(p, session, cmif(3112, struct.pack("<IIQ", 0, 0, 0x51), pid=0))
    assert (response(msg)[0], text) == (0, "hid command 3112 (StartJcms)(0x0)")


def test_hid_takes_vibration_values_by_the_switch_2_command():
    from siicl.services import hid

    p = process()
    values = p.main_thread.stack_top - 0x100
    request = cmif(
        214,
        struct.pack("<IIQQ", 2, 0, 0x51, 0),
        pid=0,
        statics=[ipc.Buffer(values, 8, 0), ipc.Buffer(values + 0x10, 0x20, 1)],
    )
    text, msg = send(p, services.Session(hid.Hid(p)), request)
    assert (response(msg)[0], text) == (0, "hid command 214 (SendVibrationValues)(0x2)")


def test_hid_accepts_the_gyroscope_zero_drift_mode():
    from siicl.services import hid

    p = process()
    session = services.Session(hid.Hid(p))
    text, msg = send(p, session, cmif(79, struct.pack("<IIQ", 0x20003, 2, 0x51), pid=0))
    assert (response(msg)[0], text) == (0, "hid SetGyroscopeZeroDriftMode(0x20003, 0x2)")


def test_hid_accepts_the_setup_of_the_mouse_the_touch_screen_and_a_work_memory():
    from siicl.services import hid

    p = process()
    session = services.Session(hid.Hid(p))
    text, msg = send(p, session, cmif(3150, struct.pack("<IIQ", 1, 0, 0x51), pid=0))
    assert (response(msg)[0], text) == (0, "hid command 3150 (mouse)(0x1)")
    text, msg = send(p, session, cmif(1004, struct.pack("<IIQ", 1920, 1080, 0x51), pid=0))
    assert (response(msg)[0], text) == (0, "hid SetTouchScreenResolution(0x780, 0x438)")
    memory = p.handles.add(kernel.TransferMemory(0x4800_0000, 0x4000, 0))
    text, msg = send(p, session, cmif(3110, struct.pack("<QQ", 0x51, 0x4000), pid=0, copy_handles=[memory]))
    assert (response(msg)[0], text) == (0, "hid command 3110 (work memory)(transfer memory of 0x4000 bytes)")


def test_the_application_gets_an_operation_mode_event_and_a_graphics_scale():
    p = process()
    functions = services.Session(applet.ApplicationFunctions(p))
    _, msg = send(p, functions, cmif(210))
    assert p.handles.get(msg.copy_handles[0]).signaled
    scaling = services.Session(applet.GraphicsScalingParametersFunctions(p))
    _, msg = send(p, scaling, cmif(10))
    assert response(msg)[1][:4] == struct.pack("<I", 10)


def test_bsd_sockets_connect_only_through_the_loopback():
    from siicl.services import net

    p = process()
    session = services.Session(net.Sockets(p))
    buffer = p.main_thread.stack_top - 0x100

    def call(command, payload, sockaddr=None):
        kw = {}
        if sockaddr is not None:
            p.cpu.write(buffer, sockaddr)
            kw["sends"] = [ipc.Buffer(buffer, len(sockaddr))]
        elif command in (12, 16):
            kw["receives"] = [ipc.Buffer(buffer, 16)]
        text, msg = send(p, session, cmif(command, payload, **kw))
        result, out, _ = response(msg)
        assert result == 0
        return text, out

    def sockaddr(address, port):
        return struct.pack(">BBH4s8x", 16, net.AF_INET, port, bytes(address))

    _, out = call(2, struct.pack("<iii", net.AF_INET, 1, 6))
    server = struct.unpack_from("<ii", out)[0]
    _, out = call(13, struct.pack("<i", server), sockaddr((0, 0, 0, 0), 0))
    assert struct.unpack_from("<ii", out) == (0, 0)
    call(18, struct.pack("<ii", server, 1))
    _, out = call(16, struct.pack("<i", server))
    assert struct.unpack_from("<iiI", out) == (0, 0, 16)
    port = struct.unpack(">H", p.cpu.read(buffer + 2, 2))[0]
    assert port >= 49152

    _, out = call(12, struct.pack("<i", server))
    assert struct.unpack_from("<ii", out) == (-1, net.BSD_EAGAIN)

    _, out = call(2, struct.pack("<iii", net.AF_INET, 1, 6))
    client = struct.unpack_from("<i", out)[0]
    _, out = call(14, struct.pack("<i", client), sockaddr((10, 0, 0, 1), port))
    assert struct.unpack_from("<ii", out) == (-1, net.BSD_ENETUNREACH)
    text, out = call(14, struct.pack("<i", client), sockaddr((127, 0, 0, 1), port))
    assert struct.unpack_from("<ii", out) == (0, 0)
    assert text == f"bsd Connect(fd {client}, loopback port {port})"

    def poll(*fds):
        pollfds = b"".join(struct.pack("<ihh", fd, net.POLLIN | net.POLLOUT, 0) for fd in fds)
        p.cpu.write(buffer, pollfds)
        out_address = buffer + 0x40
        request = cmif(
            6,
            struct.pack("<Ii", len(fds), 0),
            statics=[ipc.Buffer(buffer, len(pollfds))],
            receive_list=[ipc.Buffer(out_address, len(pollfds))],
        )
        _, msg = send(p, session, request)
        ready, errno = struct.unpack_from("<ii", response(msg)[1])
        revents = [struct.unpack_from("<h", p.cpu.read(out_address + 8 * i + 6, 2))[0] for i in range(len(fds))]
        return ready, errno, revents

    assert poll(server, client, 99) == (3, 0, [net.POLLIN, net.POLLOUT, net.POLLNVAL])

    _, out = call(12, struct.pack("<i", server))
    accepted, errno, size = struct.unpack_from("<iiI", out)
    assert accepted not in (-1, server, client) and errno == 0 and size == 16
    peer = p.cpu.read(buffer, 16)
    assert peer[4:8] == bytes((127, 0, 0, 1)) and struct.unpack(">H", peer[2:4])[0] not in (0, port)
    call(16, struct.pack("<i", accepted))
    assert struct.unpack(">H", p.cpu.read(buffer + 2, 2))[0] == port
    assert poll(server, accepted) == (1, 0, [0, net.POLLOUT])

    _, out = call(26, struct.pack("<i", server))
    assert struct.unpack_from("<ii", out) == (0, 0)
    _, out = call(26, struct.pack("<i", server))
    assert struct.unpack_from("<ii", out) == (-1, net.BSD_EBADF)
    _, out = call(14, struct.pack("<i", client), sockaddr((127, 0, 0, 1), port))
    assert struct.unpack_from("<ii", out) == (-1, net.BSD_ENETUNREACH)


def test_bsd_refuses_a_port_in_use_and_ephemeral_ports_skip_ports_in_use():
    from siicl.services import net

    p = process()
    session = services.Session(net.Sockets(p))
    buffer = p.main_thread.stack_top - 0x100

    def call(command, payload, sockaddr=None):
        kw = {}
        if sockaddr is not None:
            p.cpu.write(buffer, sockaddr)
            kw["sends"] = [ipc.Buffer(buffer, len(sockaddr))]
        elif command == 16:
            kw["receives"] = [ipc.Buffer(buffer, 16)]
        text, msg = send(p, session, cmif(command, payload, **kw))
        return text, struct.unpack_from("<ii", response(msg)[1])

    def socket():
        return call(2, struct.pack("<iii", net.AF_INET, 1, 6))[1][0]

    def bind(fd, port, address=(127, 0, 0, 1)):
        return call(13, struct.pack("<i", fd), struct.pack(">BBH4s8x", 16, net.AF_INET, port, bytes(address)))[1]

    def port_of(fd):
        call(16, struct.pack("<i", fd))
        return struct.unpack(">H", p.cpu.read(buffer + 2, 2))[0]

    first, second, third = socket(), socket(), socket()
    assert bind(first, 5000) == (0, 0)
    text, result = call(13, struct.pack("<i", second), struct.pack(">BBH4s8x", 16, net.AF_INET, 5000, bytes(4)))
    assert result == (-1, net.BSD_EADDRINUSE) and text.endswith("0.0.0.0:5000: EADDRINUSE)")
    assert call(18, struct.pack("<ii", first, 1))[1] == (0, 0)

    state = p.services["bsd"]
    state.next_port = 5000  # the next ephemeral port is held by the first socket: it is passed over
    assert bind(second, 0) == (0, 0) and port_of(second) == 5001
    assert call(18, struct.pack("<ii", third, 1))[1] == (0, 0) and port_of(third) == 5002  # listens unbound
    assert bind(socket(), 5002) == (-1, net.BSD_EADDRINUSE)

    assert call(26, struct.pack("<i", first))[1] == (0, 0)
    assert bind(socket(), 5000) == (0, 0)  # free again once closed


def test_bsd_bind_takes_a_loopback_address_once():
    from siicl.services import net

    p = process()
    session = services.Session(net.Sockets(p))
    buffer = p.main_thread.stack_top - 0x100

    def call(command, payload, sockaddr=None):
        kw = {}
        if sockaddr is not None:
            p.cpu.write(buffer, sockaddr.ljust(1, b"\0"))
            kw["sends"] = [ipc.Buffer(buffer, len(sockaddr))]
        elif command == 16:
            kw["receives"] = [ipc.Buffer(buffer, 16)]
        text, msg = send(p, session, cmif(command, payload, **kw))
        return text, struct.unpack_from("<ii", response(msg)[1])

    def socket():
        return call(2, struct.pack("<iii", net.AF_INET, net.SOCK_STREAM, 6))[1][0]

    def sockaddr(port, address=(127, 0, 0, 1), family=net.AF_INET):
        return struct.pack(">BBH4s8x", 16, family, port, bytes(address))

    def bind(fd, address):
        return call(13, struct.pack("<i", fd), address)[1]

    def port_of(fd):
        call(16, struct.pack("<i", fd))
        return struct.unpack(">H", p.cpu.read(buffer + 2, 2))[0]

    first = socket()
    assert bind(first, sockaddr(5000)) == (0, 0)
    state = p.services["bsd"]
    next_port = state.next_port
    for again in (sockaddr(5001), sockaddr(0), sockaddr(5000)):  # bound once only, and nothing changes
        assert bind(first, again) == (-1, net.BSD_EINVAL)
    assert port_of(first) == 5000 and state.next_port == next_port
    listener = socket()
    assert call(18, struct.pack("<ii", listener, 1))[1] == (0, 0)  # bound by Listen
    assert bind(listener, sockaddr(6000)) == (-1, net.BSD_EINVAL)

    # Addresses: siicl has only the loopback, which the any-address means too.
    sock = socket()
    assert bind(sock, sockaddr(5002, (10, 0, 0, 1))) == (-1, net.BSD_EADDRNOTAVAIL)
    assert bind(sock, sockaddr(5002)[:8]) == (-1, net.BSD_EINVAL)  # shorter than a sockaddr_in
    assert bind(sock, b"") == (-1, net.BSD_EINVAL)
    assert bind(sock, sockaddr(5002, family=28).ljust(28, b"\0")) == (-1, net.BSD_EAFNOSUPPORT)  # IPv6
    assert port_of(sock) == 0  # still unbound
    assert bind(sock, sockaddr(5002, (0, 0, 0, 0))) == (0, 0) and port_of(sock) == 5002


def test_bsd_tcp_and_udp_ports_are_apart():
    from siicl.services import net

    p = process()
    session = services.Session(net.Sockets(p))
    buffer = p.main_thread.stack_top - 0x100

    def call(command, payload, sockaddr=None):
        kw = {}
        if sockaddr is not None:
            p.cpu.write(buffer, sockaddr)
            kw["sends"] = [ipc.Buffer(buffer, len(sockaddr))]
        elif command == 16:
            kw["receives"] = [ipc.Buffer(buffer, 16)]
        _, msg = send(p, session, cmif(command, payload, **kw))
        return struct.unpack_from("<ii", response(msg)[1])

    def socket(kind):
        return call(2, struct.pack("<iii", net.AF_INET, kind, 0))[0]

    def sockaddr(port):
        return struct.pack(">BBH4s8x", 16, net.AF_INET, port, bytes((127, 0, 0, 1)))

    def bind(fd, port):
        return call(13, struct.pack("<i", fd), sockaddr(port))

    def port_of(fd):
        call(16, struct.pack("<i", fd))
        return struct.unpack(">H", p.cpu.read(buffer + 2, 2))[0]

    tcp, udp = socket(net.SOCK_STREAM), socket(net.SOCK_DGRAM | 0x20000000)  # a flag beside the type
    assert bind(tcp, 5000) == (0, 0) and bind(udp, 5000) == (0, 0)
    assert bind(socket(net.SOCK_STREAM), 5000) == (-1, net.BSD_EADDRINUSE)
    assert bind(socket(net.SOCK_DGRAM), 5000) == (-1, net.BSD_EADDRINUSE)

    # An ephemeral port is passed over only for the type that holds it.
    p.services["bsd"].next_port = 5000
    first, second = socket(net.SOCK_STREAM), socket(net.SOCK_STREAM)
    assert bind(first, 0) == (0, 0) and port_of(first) == 5001
    assert bind(second, 6000) == (0, 0)
    p.services["bsd"].next_port = 6000
    other = socket(net.SOCK_DGRAM)
    assert bind(other, 0) == (0, 0) and port_of(other) == 6000

    # A listener is found only by sockets of its type.
    assert call(18, struct.pack("<ii", tcp, 1)) == (0, 0)
    assert call(14, struct.pack("<i", socket(net.SOCK_DGRAM)), sockaddr(5000)) == (-1, net.BSD_ENETUNREACH)
    assert call(14, struct.pack("<i", socket(net.SOCK_STREAM)), sockaddr(5000)) == (0, 0)


def test_csrng_gives_the_same_random_bytes_in_every_run():
    from siicl.services import misc

    def draw(sizes):
        p = process()
        session = services.Session(misc.RandomNumbers(p))
        buffer = p.main_thread.stack_top - 0x100
        out = []
        for size in sizes:
            p.cpu.write(buffer, bytes(size))
            text, msg = send(p, session, cmif(0, receives=[ipc.Buffer(buffer, size)]))
            assert response(msg)[0] == 0 and text == f"csrng GetRandomBytes({size:#x} bytes)"
            out.append(p.cpu.read(buffer, size))
        return out

    first, second = draw([0x30, 0x10])
    assert len(set(first)) > 8 and first != bytes(0x30)
    assert second != first[:0x10]
    assert draw([0x30, 0x10]) == [first, second]


def test_ssl_takes_the_interface_version():
    from siicl.services import net

    p = process()
    session = services.Session(net.Ssl(p))
    text, msg = send(p, session, cmif(5, struct.pack("<I", 4)))
    assert text == "ssl SetInterfaceVersion(version 4)" and response(msg)[0] == 0
    assert p.services["ssl interface version"] == 4


def test_chat_makes_a_user_service_with_an_event_nobody_signals():
    from siicl.kernel import ReadableEvent
    from siicl.services import misc

    p = process()
    session = services.Session(misc.Chat(p))
    text, msg = send(p, session, cmif(0))
    assert text == "chat:u CreateUserService -> chat IUserService"
    user = services.Session(p.handles.get(msg.move_handles[0]).obj)
    assert isinstance(user.obj, misc.ChatUserService)
    _, msg = send(p, user, cmif(1))
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, ReadableEvent) and not event.signaled
    _, again = send(p, user, cmif(1))
    assert p.handles.get(again.copy_handles[0]) is event


def test_chat_makes_a_camera_service_from_a_u64_and_the_process_id():
    from siicl.services import misc

    p = process()
    session = services.Session(misc.Chat(p))
    text, msg = send(p, session, cmif(3, struct.pack("<Q", 0x12), pid=0))
    assert text == "chat:u CreateCameraService(0x12, process ID) -> chat camera service"
    assert response(msg)[0] == 0
    assert isinstance(p.handles.get(msg.move_handles[0]).obj, misc.ChatCameraService)


def test_chat_state_says_nobody_is_chatting():
    from siicl.services import misc

    p = process()
    session = services.Session(misc.Chat(p))
    buffer = p.main_thread.stack_top - 0x200
    p.cpu.write(buffer, b"\xff" * 0xF0)
    text, msg = send(p, session, cmif(11, receive_list=[ipc.Buffer(buffer, 0xF0)]))
    assert text == "chat:u GetChatState(0xf0 bytes, nobody chatting)"
    assert response(msg)[0] == 0
    assert p.cpu.read(buffer, 0xF0) == bytes(0xF0)


def test_beginning_to_use_the_camera_resource_is_answered_with_success():
    p = process()
    session = services.Session(applet.CommonStateGetter(p))
    text, msg = send(p, session, cmif(650))
    assert text.startswith("applet ICommonStateGetter BeginUsingCameraResource")
    assert response(msg)[0] == 0


def test_ending_use_of_the_camera_resource_is_answered_with_success():
    p = process()
    session = services.Session(applet.CommonStateGetter(p))
    text, msg = send(p, session, cmif(651))
    assert text.startswith("applet ICommonStateGetter EndUsingCameraResource")
    assert response(msg)[0] == 0


def test_play_report_discards_a_saved_report_and_answers_success():
    from siicl.services import misc

    p = process()
    session = services.Session(misc.PlayReport(p))
    text, msg = send(p, session, cmif(10107, bytes(range(16)), pid=0))
    assert text.startswith("prepo SaveReportWithUser(")
    assert response(msg)[0] == 0


def test_nsd_answers_the_environment_of_retail_consoles():
    from siicl.services import net

    p = process()
    out = p.main_thread.stack_top - 0x100
    p.cpu.write(out, b"\xff" * 8)
    text, msg = send(
        p, services.Session(net.NetworkServiceDiscovery(p)), cmif(11, bytes(4), receives=[ipc.Buffer(out, 8, 0)])
    )
    assert response(msg)[0] == 0 and text == "nsd GetEnvironmentIdentifier(lp1)"
    assert p.cpu.read(out, 8) == b"lp1".ljust(8, b"\0")


def test_bsd_event_fds_poll_by_their_counter_and_close():
    from siicl.services import net

    p = process()
    session = services.Session(net.Sockets(p))
    buffer = p.main_thread.stack_top - 0x100

    def poll(fd):
        p.cpu.write(buffer, struct.pack("<ihh", fd, net.POLLIN | net.POLLOUT, 0))
        request = cmif(
            6, struct.pack("<Ii", 1, 0), statics=[ipc.Buffer(buffer, 8)], receive_list=[ipc.Buffer(buffer + 0x40, 8)]
        )
        send(p, session, request)
        return struct.unpack_from("<h", p.cpu.read(buffer + 0x46, 2))[0]

    def rw(command, fd, value=None):
        if value is None:
            kw = {"receives": [ipc.Buffer(buffer + 0x80, 8, 0)]}
        else:
            p.cpu.write(buffer + 0x80, struct.pack("<Q", value))
            kw = {"sends": [ipc.Buffer(buffer + 0x80, 8, 0)]}
        _, msg = send(p, session, cmif(command, struct.pack("<i", fd), **kw))
        return struct.unpack_from("<ii", response(msg)[1])

    # The flags (bit 2: non-blocking), then the counter's first value.
    text, msg = send(p, session, cmif(31, struct.pack("<IIQ", 4, 0, 0)))
    fd, errno = struct.unpack_from("<ii", response(msg)[1])
    assert fd >= 0 and errno == 0 and text == f"bsd EventFd(0, flags 0x4: fd {fd})"
    assert poll(fd) == net.POLLOUT
    assert rw(25, fd) == (-1, net.BSD_EAGAIN)
    assert rw(24, fd, 3) == (8, 0) and rw(24, fd, 2) == (8, 0)
    assert poll(fd) == net.POLLIN | net.POLLOUT
    assert rw(25, fd) == (8, 0) and struct.unpack("<Q", p.cpu.read(buffer + 0x80, 8))[0] == 5
    assert poll(fd) == net.POLLOUT
    _, msg = send(p, session, cmif(31, struct.pack("<IIQ", 1, 0, 2)))  # a semaphore that starts at 2
    counted = struct.unpack_from("<i", response(msg)[1])[0]
    assert counted not in (-1, fd) and poll(counted) == net.POLLIN | net.POLLOUT
    assert rw(25, counted) == (8, 0) and struct.unpack("<Q", p.cpu.read(buffer + 0x80, 8))[0] == 1
    assert rw(25, counted) == (8, 0) and poll(counted) == net.POLLOUT
    # The counter holds at most 2^64 - 2: a write past it would block, so a non-blocking one fails.
    assert rw(24, counted, 0xFFFF_FFFF_FFFF_FFFE) == (8, 0) and rw(24, counted, 1) == (-1, net.BSD_EAGAIN)
    assert rw(24, counted, 0xFFFF_FFFF_FFFF_FFFF) == (-1, net.BSD_EINVAL)
    assert rw(25, 99) == (-1, net.BSD_EBADF)
    _, msg = send(p, session, cmif(26, struct.pack("<i", fd)))
    assert struct.unpack_from("<ii", response(msg)[1]) == (0, 0)
    assert poll(fd) == net.POLLNVAL


def test_nifm_has_no_network_profile_by_its_newer_command():
    from siicl.services import net

    p = process()
    out = p.main_thread.stack_top - 0x400
    _, msg = send(p, services.Session(net.GeneralService(p)), cmif(101, receive_list=[ipc.Buffer(out, 0x1B4)]))
    assert response(msg)[0] == net.RESULT_NO_NETWORK


def test_nfp_opens_a_user_interface_that_initializes():
    from siicl.services import net

    p = process()
    text, msg = send(p, services.Session(net.NfcUser(p)), cmif(0))
    assert response(msg)[0] == 0 and text == "nfp:user CreateUserInterface -> nfp IUser"
    user = p.handles.get(msg.move_handles[0])
    _, msg = send(p, user, cmif(19))
    assert struct.unpack_from("<I", response(msg)[1])[0] == 0  # not initialized
    text, msg = send(p, user, cmif(0, struct.pack("<QQ", 0x51, 0), pid=0))
    assert response(msg)[0] == 0 and text.startswith("nfp IUser Initialize")
    _, msg = send(p, user, cmif(19))
    assert struct.unpack_from("<I", response(msg)[1])[0] == 1
    _, msg = send(p, user, cmif(23))
    event = p.handles.get(msg.copy_handles[0])
    assert isinstance(event, kernel.ReadableEvent) and not event.signaled
