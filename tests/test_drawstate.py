"""The 3D draw state decoder, on register files the tests write."""

import struct

from siicl import drawstate as ds
from siicl import gpu, surfaces, vkdraw
from tests.test_gpu import THREE_D, run, three_d, write


def f(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def attribute(stream: int, offset: int, widths: int, kind: int, *, inactive=False, swap=False) -> int:
    return stream | inactive << 6 | offset << 7 | widths << 21 | kind << 27 | swap << 31


def target(regs: dict, index: int, address: int, width: int, height: int, fmt: int = 0xD5) -> None:
    base = surfaces.COLOR_TARGET_BASE + surfaces.COLOR_TARGET_STRIDE * index
    regs.update({base: address >> 32, base + 4: address & 0xFFFFFFFF, base + 8: width, base + 12: height})
    regs.update({base + 16: fmt, base + 20: 0x40})


def basic() -> dict[int, int]:
    """A vertex and a pixel program, one stream, a 64x32 colour target and its viewport."""
    regs = {
        ds.PIPELINE + 64 * 1: 1 | 1 << 4,
        ds.PIPELINE + 64 * 1 + 0x10: 0,
        ds.PIPELINE + 64 * 1 + 0x14: 0x1,
        ds.PIPELINE + 64 * 1 + 0x18: 0x2000,
        ds.PIPELINE + 64 * 5: 1 | 5 << 4,
        ds.PIPELINE + 64 * 5 + 0x10: 4,
        ds.PIPELINE + 64 * 5 + 0x18: 0x3000,
        ds.PIPELINE + 64 * 2: 0 | 2 << 4,  # not enabled
        ds.VERTEX_STREAM: 20 | 1 << 12,
        ds.VERTEX_STREAM + 4: 0x2,
        ds.VERTEX_STREAM + 8: 0x4000,
        ds.VERTEX_STREAM_SIZE + 4: 0x100,
        ds.VERTEX_STREAM + 16: 8,  # stream 1 not enabled
        ds.VERTEX_ATTRIBUTE: attribute(0, 0, 0x01, 7),  # R32G32B32A32 float
        ds.VERTEX_ATTRIBUTE + 4: attribute(0, 16, 0x0A, 2),  # R8G8B8A8 unorm
        ds.VERTEX_ATTRIBUTE + 8: attribute(0, 0, 0x01, 7, inactive=True),
        ds.VERTEX_ATTRIBUTE + 12: attribute(1, 0, 0x01, 7),  # stream 1 is off
        ds.VERTEX_ATTRIBUTE + 16: attribute(0, 4, 0x0F, 4),  # R16G16 uint
        ds.CT_SELECT: 1,
        ds.VIEWPORT_Z_CLIP: 1,
        ds.VIEWPORT_SCALE_OFFSET: 1,
        ds.VIEWPORT: f(32),
        ds.VIEWPORT + 4: f(16),
        ds.VIEWPORT + 8: f(1),
        ds.VIEWPORT + 12: f(32),
        ds.VIEWPORT + 16: f(16),
        ds.VIEWPORT + 20: f(0),
        ds.CT_WRITE: 0x1111,
    }
    target(regs, 0, 0x5_0000_0000, 64, 32)
    return regs


def test_programs_streams_and_attributes():
    state = ds.decode(basic(), 4)
    assert state.programs == [ds.Program(1, "vertex", 0x1_0000_2000, 0), ds.Program(5, "pixel", 0x3000, 4)]
    assert state.program("pixel").address == 0x3000
    assert state.program("geometry") is None
    assert state.streams == {0: ds.Stream(0, 0x2_0000_4000, 0x100, 20, False, 0)}
    assert sorted(state.attributes) == [0, 1, 4]
    assert state.attributes[0] == ds.Attribute(0, 0, 0, 109)  # R32G32B32A32_SFLOAT
    assert state.attributes[1] == ds.Attribute(1, 0, 16, 37)  # R8G8B8A8_UNORM
    assert state.attributes[4].format == 79 and "scaled" in state.attributes[4].note  # R16G16_USCALED
    assert state.topology == vkdraw.TOPOLOGY_TRIANGLE_LIST and state.conversion is None
    assert state.raster and state.notes == []


def test_programs_without_a_binding_use_their_stages_group():
    """A program whose SET_PIPELINE_BINDING was never written takes its stage's own bind group, so a
    pixel program reads the buffers bound in group 4 and not those of the vertex stage."""
    regs = basic()
    del regs[ds.PIPELINE + 64 * 1 + 0x10], regs[ds.PIPELINE + 64 * 5 + 0x10]
    regs[ds.PIPELINE + 64 * 4] = 1 | 4 << 4
    cbufs = {0: {2: (0x6000, 0x100)}, 4: {2: (0x7000, 0x100)}}
    state = ds.decode(regs, 4, cbufs)
    assert [(p.kind, p.group) for p in state.programs] == [("vertex", 0), ("geometry", 3), ("pixel", 4)]
    regs[ds.PIPELINE + 64 * 5 + 0x10] = 0  # a binding that was written is kept, even group 0
    assert ds.decode(regs, 4, cbufs).program("pixel").group == 0


def test_attribute_formats():
    assert ds.attribute_format(attribute(0, 0, 0x12, 7))[0] == 100  # R32_SFLOAT
    fmt, note = ds.attribute_format(attribute(0, 0, 0x04, 3))
    assert fmt == 103 and "bits" in note  # R32G32 sint as R32G32_SFLOAT
    assert ds.attribute_format(attribute(0, 0, 0x03, 7))[0] == 97  # R16G16B16A16_SFLOAT
    assert ds.attribute_format(attribute(0, 0, 0x0A, 1))[0] == 38  # R8G8B8A8_SNORM
    assert ds.attribute_format(attribute(0, 0, 0x0A, 2, swap=True))[0] == 44  # B8G8R8A8_UNORM
    assert ds.attribute_format(attribute(0, 0, 0x30, 2))[0] == 64  # A2B10G10R10_UNORM_PACK32
    assert ds.attribute_format(attribute(0, 0, 0x31, 7))[0] == 122  # B10G11R11_UFLOAT_PACK32
    assert ds.attribute_format(attribute(0, 0, 0x12, 2))[0] is None  # 32-bit unorm: no Vulkan format
    assert ds.attribute_format(attribute(0, 0, 0x0A, 7))[0] is None  # 8-bit float
    assert ds.attribute_format(attribute(0, 0, 0x34, 2))[0] is None  # A8


def test_targets_viewports_and_scissors():
    regs = basic()
    target(regs, 2, 0x6000, 16, 8)
    regs[ds.CT_SELECT] = 2 | 2 << 4 | 0 << 7  # output 0 -> target 2, output 1 -> target 0
    state = ds.decode(regs, 4)
    assert [c.address for c in state.colors] == [0x6000, 0x5_0000_0000]
    assert state.depth is None and not state.depth_test
    assert state.viewports[0] == (0.0, 0.0, 64.0, 32.0, 0.0, 1.0)
    assert state.scissors[0] == (0, 0, 16, 8)  # the first target's size

    regs[ds.CT_SELECT] = 1
    regs[ds.WINDOW_ORIGIN] = 1  # lower left: viewport and scissor are flipped in the target's height
    regs[ds.SCISSOR] = 1
    regs[ds.SCISSOR + 4] = 4 | 20 << 16
    regs[ds.SCISSOR + 8] = 2 | 40 << 16
    regs[ds.VIEWPORT_CLIP] = 0 | 60 << 16
    regs[ds.VIEWPORT_CLIP + 4] = 0 | 30 << 16
    state = ds.decode(regs, 4)
    assert state.viewports[0] == (0.0, 32.0, 64.0, -32.0, 0.0, 1.0)
    assert state.scissors[0] == (4, 2, 16, 28)
    regs[ds.VIEWPORT + 16] = f(24.0)  # offset y: 8..40 from the bottom, so -8..24 from the top
    state = ds.decode(regs, 4)
    assert state.viewports[0] == (0.0, 24.0, 64.0, -32.0, 0.0, 1.0)
    regs[ds.VIEWPORT + 16] = f(16.0)

    regs[ds.VIEWPORT_Z_CLIP] = 0  # -1..1: near = offset - scale
    regs[ds.VIEWPORT + 8], regs[ds.VIEWPORT + 20] = f(0.5), f(0.5)
    state = ds.decode(regs, 4)
    assert state.viewports[0][4:] == (0.0, 1.0)
    assert any("-1..1" in n for n in state.notes)


def test_topologies_and_index_conversion():
    assert ds.decode({}, 7).conversion == "quads"
    assert ds.convert_indices([0, 1, 2, 3, 4, 5, 6, 7], "quads") == [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
    assert ds.convert_indices([0, 1, 2, 3, 4, 5], "quad strip") == [0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]
    assert ds.convert_indices([5, 6, 7], "line loop") == [5, 6, 7, 5]
    regs = {ds.PRIMITIVE_RESTART: 1, ds.PRIMITIVE_RESTART_INDEX: 0xFFFF}
    assert ds.decode(regs, 5).primitive_restart and ds.decode(regs, 5).restart_index == 0xFFFF
    assert not ds.decode(regs, 4).primitive_restart  # a list does not restart
    assert ds.decode({}, 0x1F).topology == vkdraw.TOPOLOGY_TRIANGLE_LIST
    assert ds.decode({}, 0xE).topology == vkdraw.TOPOLOGY_PATCH_LIST


def test_blend_write_masks_cull_depth_and_stencil():
    regs = basic()
    target(regs, 1, 0x7000, 64, 32)
    regs[ds.CT_SELECT] = 2 | 0 << 4 | 1 << 7
    regs[ds.CT_WRITE + 4] = 0x0101  # red and blue
    regs.update({ds.BLEND_ENABLE: 1, ds.BLEND_GLOBAL + 4: 0x8006, ds.BLEND_GLOBAL + 8: 0x4302})
    regs[ds.BLEND_GLOBAL + 12] = 0x4303  # src alpha, one minus src alpha; alpha uses the same
    state = ds.decode(regs, 4)
    b0, b1 = state.blend
    assert b0 == vkdraw.Blend(
        True,
        vkdraw.BLEND_SRC_ALPHA,
        vkdraw.BLEND_ONE_MINUS_SRC_ALPHA,
        vkdraw.BLEND_OP_ADD,
        vkdraw.BLEND_SRC_ALPHA,
        vkdraw.BLEND_ONE_MINUS_SRC_ALPHA,
        vkdraw.BLEND_OP_ADD,
        0xF,
    )
    assert b1 == vkdraw.Blend(write_mask=vkdraw.WRITE_R | vkdraw.WRITE_B)
    regs[ds.SINGLE_CT_WRITE_CONTROL] = 1
    regs[ds.BLEND_STATE_PER_TARGET] = 1  # per target, Direct3D values
    regs.update({ds.BLEND_PER_TARGET: 1, ds.BLEND_PER_TARGET + 4: 3, ds.BLEND_PER_TARGET + 8: 2})
    regs.update({ds.BLEND_PER_TARGET + 12: 2, ds.BLEND_PER_TARGET + 16: 1, ds.BLEND_PER_TARGET + 20: 1})
    regs[ds.BLEND_PER_TARGET + 24] = 1
    b0, b1 = ds.decode(regs, 4).blend
    assert (b0.src_color, b0.dst_color, b0.color_op) == (
        vkdraw.BLEND_ONE,
        vkdraw.BLEND_ONE,
        vkdraw.BLEND_OP_REVERSE_SUBTRACT,
    )
    assert (b0.src_alpha, b0.dst_alpha, b0.alpha_op) == (vkdraw.BLEND_ZERO, vkdraw.BLEND_ZERO, vkdraw.BLEND_OP_ADD)
    assert b1.write_mask == 0xF  # target 0's mask

    regs.update({ds.OGL_CULL: 1, ds.OGL_CULL_FACE: 0x405, ds.OGL_FRONT_FACE: 0x900})
    state = ds.decode(regs, 4)
    assert (state.cull_mode, state.front_face) == (vkdraw.CULL_BACK, vkdraw.FRONT_CW)
    regs[ds.WINDOW_ORIGIN] = 0x10  # flip Y: the winding turns
    assert ds.decode(regs, 4).front_face == vkdraw.FRONT_CCW

    regs.update({surfaces.ZT_A: 0, surfaces.ZT_B: 0x9000, surfaces.ZT_FORMAT: 0x0A, ds.ZT_SELECT: 1})
    regs.update({surfaces.ZT_SIZE_A: 64, surfaces.ZT_SIZE_B: 32, ds.DEPTH_TEST: 1, ds.DEPTH_FUNC: 0x203})
    regs.update({ds.STENCIL_TEST: 1, ds.STENCIL: 0x1E00, ds.STENCIL + 4: 0x1E01, ds.STENCIL + 8: 0x8507})
    regs.update({ds.STENCIL + 12: 0x207, ds.STENCIL + 16: 3, ds.STENCIL + 20: 0xF0, ds.STENCIL + 24: 0x0F})
    state = ds.decode(regs, 4)
    assert (state.depth.address, state.depth.format.name) == (0x9000, "ZF32")
    assert state.depth_test and not state.depth_write
    assert state.depth_compare == vkdraw.COMPARE_LESS_OR_EQUAL
    assert state.stencil_test
    assert state.stencil_front == vkdraw.Stencil(
        vkdraw.STENCIL_KEEP, vkdraw.STENCIL_INCREMENT_WRAP, vkdraw.STENCIL_REPLACE, vkdraw.COMPARE_ALWAYS, 0xF0, 0x0F, 3
    )
    assert state.stencil_back == state.stencil_front


def test_the_engine_tracks_bound_constant_buffers_and_writes_their_loads():
    written = {}

    def store(address, data):
        written[address] = data
        return True

    executor, _ = run(
        write(THREE_D, gpu.SET_CONSTANT_BUFFER_SELECTOR_A, 0x100, 0x1, 0x8000),
        write(THREE_D, gpu.BIND_GROUP_CONSTANT_BUFFER + 32 * 4, 1 | 3 << 4),
        write(THREE_D, gpu.LOAD_CONSTANT_BUFFER_OFFSET, 0x10, 7, 8),  # two loads from offset 0x10
        write(THREE_D, gpu.BIND_GROUP_CONSTANT_BUFFER, 1 | 0 << 4),
        write(THREE_D, gpu.BIND_GROUP_CONSTANT_BUFFER + 32 * 4, 0 | 5 << 4),  # unbinding an empty slot
        write(THREE_D, gpu.BEGIN, 4),
        write(THREE_D, gpu.SET_VERTEX_ARRAY_START, 0, 3),
        write(THREE_D, gpu.END, 0),
        write=store,
    )
    assert written == {0x1_0000_8010: struct.pack("<I", 7), 0x1_0000_8014: struct.pack("<I", 8)}
    assert three_d(executor).state(gpu.LOAD_CONSTANT_BUFFER_OFFSET) == 0x18
    (draw,) = executor.backend.events
    assert draw.cbufs == {4: {3: (0x1_0000_8000, 0x100)}, 0: {0: (0x1_0000_8000, 0x100)}}
    assert draw.regs[gpu.BEGIN] == 4
    assert draw == gpu.Draw(4, 0, 3, False)  # the live state is not compared
