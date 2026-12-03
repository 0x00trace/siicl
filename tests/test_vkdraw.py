"""Tests of siicl.vkdraw on a Vulkan device (lavapipe is enough). They skip without one."""

import os
import struct

import pytest

from siicl import spirv, surfaces, vk, vkdraw
from siicl.surfaces import COLOR_TARGET_FORMATS, DEPTH_TARGET_FORMATS, SurfaceDesc


def _format(table, vk_format):
    return next(f for f in table.values() if f.vk == vk_format)


RGBA8 = _format(COLOR_TARGET_FORMATS, surfaces.VK_R8G8B8A8_UNORM)
RGBA32UI = _format(COLOR_TARGET_FORMATS, surfaces.VK_R32G32B32A32_UINT)
D32 = DEPTH_TARGET_FORMATS[0x0A]
D24S8 = DEPTH_TARGET_FORMATS[0x14]
D32S8 = DEPTH_TARGET_FORMATS[0x19]


@pytest.fixture(scope="module")
def renderer():
    try:
        gpu = vk.Gpu(validation=bool(os.environ.get("SIICL_VK_VALIDATION")))
    except vk.VulkanError as err:
        pytest.skip(f"no Vulkan GPU: {err}")
    r = vkdraw.Renderer(gpu)
    yield r
    r.close()
    gpu.close()


def _desc(fmt, width=13, height=7, address=0x10000, **kw):
    return SurfaceDesc(address, width, height, fmt, **kw)


def _fill(width, height, texel: bytes, rect=None, base=None):
    """Linear texels: base (or zeros) with rect (x, y, w, h) set to texel."""
    out = bytearray(base if base is not None else bytes(width * height * len(texel)))
    x0, y0, w, h = rect or (0, 0, width, height)
    n = len(texel)
    for y in range(y0, y0 + h):
        start = (y * width + x0) * n
        out[start : start + w * n] = texel * w
    return bytes(out)


def _supported(renderer, fmt):
    if not renderer.gpu.format_features(fmt.vk):
        pytest.skip(f"{renderer.gpu.name} has no {fmt.name}")


def test_clear_color_whole_and_rect(renderer):
    desc = _desc(RGBA8)
    renderer.clear_color(desc, (1.0, 0.0, 0.0, 1.0))
    whole = _fill(13, 7, b"\xff\x00\x00\xff")
    assert renderer.read_back(desc) == whole
    renderer.clear_color(desc, (0.0, 1.0, 0.0, 0.0), rect=(2, 3, 5, 4))
    assert renderer.read_back(desc) == _fill(13, 7, b"\x00\xff\x00\x00", (2, 3, 5, 4), whole)


def test_images_persist_per_surface(renderer):
    a, b = _desc(RGBA8, address=0x20000), _desc(RGBA8, address=0x30000)
    renderer.clear_color(a, (0.0, 0.0, 1.0, 1.0))
    renderer.clear_color(b, (1.0, 1.0, 1.0, 1.0))
    assert renderer.image(a) is renderer.image(_desc(RGBA8, address=0x20000))
    assert renderer.image(a) is not renderer.image(b)
    assert renderer.read_back(a) == _fill(13, 7, b"\x00\x00\xff\xff")
    assert renderer.read_back(b) == _fill(13, 7, b"\xff" * 4)


def test_clear_integer_color(renderer):
    desc = _desc(RGBA32UI, address=0x40000)
    renderer.clear_color(desc, (1, 0xFFFFFFFF, 7, 0x12345678), rect=(0, 0, 13, 1))
    texel = struct.pack("<4I", 1, 0xFFFFFFFF, 7, 0x12345678)
    data = renderer.read_back(desc)
    assert data[: 13 * 16] == texel * 13


def test_clear_depth_whole_and_rect(renderer):
    _supported(renderer, D32)
    desc = _desc(D32, address=0x50000)
    renderer.clear_depth_stencil(desc, 1.0, 0)
    whole = _fill(13, 7, struct.pack("<f", 1.0))
    assert renderer.read_back(desc) == whole
    renderer.clear_depth_stencil(desc, 0.25, 0, rect=(4, 1, 3, 6))
    assert renderer.read_back(desc) == _fill(13, 7, struct.pack("<f", 0.25), (4, 1, 3, 6), whole)


@pytest.mark.parametrize("fmt", [D24S8, D32S8], ids=["D24S8", "D32S8"])
def test_clear_depth_stencil(renderer, fmt):
    _supported(renderer, fmt)
    desc = _desc(fmt, address=0x60000 + fmt.vk)
    renderer.clear_depth_stencil(desc, 0.0, 0x5A)
    renderer.clear_depth_stencil(desc, 1.0, 0x0F, rect=(1, 1, 2, 2))
    if fmt is D24S8:
        outside, inside = struct.pack("<I", 0x5A << 24), struct.pack("<I", 0x0F << 24 | 0xFFFFFF)
    else:
        outside, inside = struct.pack("<fI", 0.0, 0x5A), struct.pack("<fI", 1.0, 0x0F)
    assert renderer.read_back(desc) == _fill(13, 7, inside, (1, 1, 2, 2), _fill(13, 7, outside))


@pytest.mark.parametrize("fmt", [D24S8, D32S8], ids=["D24S8", "D32S8"])
def test_clear_depth_or_stencil_only(renderer, fmt):
    _supported(renderer, fmt)
    desc = _desc(fmt, address=0x68000 + fmt.vk)
    renderer.clear_depth_stencil(desc, 0.0, 0x5A)
    renderer.clear_depth_stencil(desc, 1.0, 0x0F, rect=(1, 1, 2, 2), aspects=vk.ASPECT_DEPTH)
    renderer.clear_depth_stencil(desc, 0.0, 0x33, rect=(2, 2, 3, 3), aspects=vk.ASPECT_STENCIL)
    renderer.clear_depth_stencil(desc, 0.0, 0x77, rect=(0, 0, 1, 1), aspects=0)  # nothing

    def texel(depth, stencil):
        if fmt is D24S8:
            return struct.pack("<I", stencil << 24 | (0xFFFFFF if depth else 0))
        return struct.pack("<fI", depth, stencil)

    def inside(x, y, rect):
        return rect[0] <= x < rect[0] + rect[2] and rect[1] <= y < rect[1] + rect[3]

    expected = b"".join(
        texel(1.0 if inside(x, y, (1, 1, 2, 2)) else 0.0, 0x33 if inside(x, y, (2, 2, 3, 3)) else 0x5A)
        for y in range(7)
        for x in range(13)
    )
    assert renderer.read_back(desc) == expected
    renderer.clear_depth_stencil(desc, 0.0, 0x01, aspects=vk.ASPECT_STENCIL)
    assert renderer.read_back(desc) == b"".join(
        texel(1.0 if inside(x, y, (1, 1, 2, 2)) else 0.0, 0x01) for y in range(7) for x in range(13)
    )


def test_a_rectangle_of_one_aspect_is_cleared_only_after_its_scratch_image_is_filled(renderer, monkeypatch):
    _supported(renderer, D24S8)
    desc = _desc(D24S8, address=0x6C000)
    renderer.clear_depth_stencil(desc, 0.0, 0x5A)
    calls = []
    for name in ("CmdCopyImage", "CmdPipelineBarrier", "CmdClearDepthStencilImage"):
        real = getattr(renderer.gpu.vk, name)
        monkeypatch.setattr(
            renderer.gpu.vk, name, lambda *args, name=name, real=real: calls.append(name) or real(*args)
        )
    renderer.clear_depth_stencil(desc, 1.0, 0, rect=(1, 1, 2, 2), aspects=vk.ASPECT_DEPTH)
    fill, clear = calls.index("CmdCopyImage"), calls.index("CmdClearDepthStencilImage")
    assert fill < clear and "CmdPipelineBarrier" in calls[fill:clear]  # both write the scratch image


@pytest.mark.parametrize("fmt", [RGBA8, D32, D24S8, D32S8], ids=["RGBA8", "D32", "D24S8", "D32S8"])
def test_upload_read_back(renderer, fmt):
    _supported(renderer, fmt)
    desc = _desc(fmt, width=33, height=9, address=0x70000 + fmt.vk, levels=2, layers=2)
    count = desc.width * desc.height
    if fmt is RGBA8:
        data = bytes(i * 7 & 0xFF for i in range(count * 4))
    elif fmt is D32:
        data = struct.pack(f"<{count}f", *(i / count for i in range(count)))
    elif fmt is D24S8:
        data = struct.pack(f"<{count}I", *((i * 4099 & 0xFFFFFF) | (i & 0xFF) << 24 for i in range(count)))
    else:
        data = b"".join(struct.pack("<fI", i / count, i * 3 & 0xFF) for i in range(count))
    renderer.upload(desc, data, layer=1)
    assert renderer.read_back(desc, layer=1) == data
    small = vkdraw.linear_size(desc, 1)
    assert small == 16 * 4 * fmt.bytes
    renderer.upload(desc, data[:small], level=1)
    assert renderer.read_back(desc, level=1) == data[:small]
    assert renderer.read_back(desc, layer=1) == data  # the other subresources keep their contents


def test_bad_arguments(renderer):
    desc = _desc(RGBA8, address=0x80000)
    with pytest.raises(ValueError):
        renderer.clear_color(desc, (0, 0, 0, 0), rect=(10, 0, 4, 1))
    with pytest.raises(ValueError):
        renderer.upload(desc, b"\0" * 3)
    with pytest.raises(ValueError):
        renderer.clear_depth_stencil(desc, 1.0, 0)
    with pytest.raises(ValueError):
        renderer.read_back(desc, layer=1)


# -- draws, with shaders built by siicl.spirv


def _shader(model: str, build) -> bytes:
    """A module whose main runs build(m, v4); build returns the interface variables."""
    m = spirv.Module()
    m.capability("Shader")
    void, v4 = m.void(), m.vector(m.float(), 4)
    fn = m.val("OpFunction", void, 0, m.function_type(void))
    m.label()
    interface = build(m, v4)
    m.op("OpReturn")
    m.op("OpFunctionEnd")
    m.entry_point(fn, "main", interface, model=model)
    if model == "Fragment":
        m.execution_mode(fn, "OriginUpperLeft")
    return m.binary()


def _io(m, v4, storage, location=None, builtin=None):
    var = m.variable(m.pointer(storage, v4), storage)
    if builtin is not None:
        m.decorate(var, "BuiltIn", spirv.BUILTIN[builtin])
    else:
        m.decorate(var, "Location", location)
    return var


def _copy(m, v4, src, dst):
    m.op("OpStore", dst, m.val("OpLoad", v4, src))


def _vertex_shader(m, v4):
    """Position from location 0, and location 1 passed on to the fragment shader's location 0."""
    pos, col = _io(m, v4, "Input", 0), _io(m, v4, "Input", 1)
    out_pos, out_col = _io(m, v4, "Output", builtin="Position"), _io(m, v4, "Output", 0)
    _copy(m, v4, pos, out_pos)
    _copy(m, v4, col, out_col)
    return [pos, col, out_pos, out_col]


def _varying_shader(m, v4):
    col, out = _io(m, v4, "Input", 0), _io(m, v4, "Output", 0)
    _copy(m, v4, col, out)
    return [col, out]


def _uniform_shader(m, v4):
    """The colour is the first member of the uniform block at set 0, binding 0."""
    uniform = 2  # Uniform storage class
    block = m.struct(v4)
    m.decorate(block, "Block")
    m.member_decorate(block, 0, "Offset", 0)
    block_ptr = m._type(("ptr", "Uniform", block), "OpTypePointer", uniform, block)
    member_ptr = m._type(("ptr", "Uniform", v4), "OpTypePointer", uniform, v4)
    var = m.id()
    m.globals += spirv._encode(spirv.OPS["OpVariable"], [block_ptr, var, uniform])
    m.decorate(var, "DescriptorSet", 0)
    m.decorate(var, "Binding", 0)
    out = _io(m, v4, "Output", 0)
    _copy(m, v4, m.val("OpAccessChain", member_ptr, var, m.u32(0)), out)
    return [var, out]


def _texture_shader(m, v4):
    """Samples the combined image sampler at set 0, binding 1 at the xy of location 0."""
    f32 = m.float()
    image, sampled = m.id(), m.id()
    m.globals += spirv._encode(spirv.OPS["OpTypeImage"], [image, f32, 1, 0, 0, 0, 1, 0])  # 2D, sampled, Unknown
    m.globals += spirv._encode(27, [sampled, image])  # OpTypeSampledImage
    var = m.variable(m.pointer("UniformConstant", sampled), "UniformConstant")
    m.decorate(var, "DescriptorSet", 0)
    m.decorate(var, "Binding", 1)
    col, out = _io(m, v4, "Input", 0), _io(m, v4, "Output", 0)
    value = m.val("OpLoad", v4, col)
    uv = m.val("OpCompositeConstruct", m.vector(f32, 2), *(m.val("OpCompositeExtract", f32, value, i) for i in (0, 1)))
    texel = m.id()
    m.code += spirv._encode(87, [v4, texel, m.val("OpLoad", sampled, var), uv])  # OpImageSampleImplicitLod
    m.op("OpStore", out, texel)
    return [var, col, out]


VS = _shader("Vertex", _vertex_shader)
FS_VARYING = _shader("Fragment", _varying_shader)
FS_UNIFORM = _shader("Fragment", _uniform_shader)
FS_TEXTURE = _shader("Fragment", _texture_shader)
VEC4 = surfaces.VK_R32G32B32A32_SFLOAT
QUAD = (0, 1, 2, 2, 1, 3)
RED, GREEN, BLUE = (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)


@pytest.fixture(scope="module")
def drawer(renderer):
    if not renderer.gpu.dynamic_rendering:
        pytest.skip(f"{renderer.gpu.name} can't draw with dynamic rendering")
    return renderer


def _vertices(points, z=0.0, rgba=RED) -> bytes:
    return b"".join(struct.pack("<8f", x, y, z, 1.0, *rgba) for x, y in points)


def _rect(x0, y0, x1, y1, z=0.0, rgba=RED) -> bytes:
    """A quad in normalized device coordinates (y down), corners in QUAD's order."""
    return _vertices([(x0, y0), (x1, y0), (x0, y1), (x1, y1)], z, rgba)


def _key(fragment=FS_VARYING, **kw):
    kw.setdefault("color_formats", (RGBA8.vk,))
    attributes = (vkdraw.VertexAttribute(0, 0, VEC4, 0), vkdraw.VertexAttribute(1, 0, VEC4, 16))
    return vkdraw.PipelineKey(VS, fragment, bindings=(vkdraw.VertexBinding(0, 32),), attributes=attributes, **kw)


def _target(drawer, width=16, height=16, address=0x100000, rgba=(0.0, 0.0, 0.0, 1.0)):
    desc = _desc(RGBA8, width, height, address)
    drawer.clear_color(desc, rgba)
    return desc


def _pixel(data, width, x, y):
    return tuple(data[(y * width + x) * 4 : (y * width + x) * 4 + 4])


def _count(data, rgba):
    return sum(_pixel(data, 1, i, 0) == rgba for i in range(len(data) // 4))


def test_draw_triangle(drawer):
    target = _target(drawer)
    tri = _vertices([(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)])
    drawer.draw(_key(), count=3, colors=[target], vertices={0: tri})
    data = drawer.read_back(target)
    assert _pixel(data, 16, 2, 2) == (255, 0, 0, 255)  # inside, the upper left half
    assert _pixel(data, 16, 13, 13) == (0, 0, 0, 255)  # outside
    assert _count(data, (255, 0, 0, 255)) in (120, 136)  # x + y < 15, and the diagonal by the tie-break rule


@pytest.mark.parametrize("index_size", [1, 2, 4])
def test_draw_indexed_quad(drawer, index_size):
    target = _target(drawer)
    dummy = _vertices([(0.9, 0.9)], rgba=BLUE)  # skipped by base_vertex
    quad = dummy + _rect(-0.5, -0.5, 0.5, 0.5, rgba=GREEN)
    indices = struct.pack(f"<6{'BHI'[index_size // 2]}", *QUAD)
    key = _key()
    drawer.draw(
        key, count=6, colors=[target], vertices={0: quad}, indices=indices, index_size=index_size, base_vertex=1
    )
    data = drawer.read_back(target)
    green = (0, 255, 0, 255)
    assert _pixel(data, 16, 8, 8) == green and _pixel(data, 16, 4, 4) == green and _pixel(data, 16, 11, 11) == green
    assert _pixel(data, 16, 3, 8) == (0, 0, 0, 255) and _pixel(data, 16, 12, 12) == (0, 0, 0, 255)
    assert _count(data, green) == 64
    assert drawer.pipeline(key) == drawer.pipelines[key]


def test_draw_uniform_colour(drawer):
    target = _target(drawer, 8, 4)
    key = _key(FS_UNIFORM, descriptors=(vkdraw.Descriptor(0, 0, "uniform"),))
    uniform = struct.pack("<4f", 0.0, 0.0, 1.0, 1.0)
    full = _rect(-1.0, -1.0, 1.0, 1.0)
    indices = struct.pack("<6H", *QUAD)
    drawer.draw(key, count=6, colors=[target], vertices={0: full}, indices=indices, uniforms={(0, 0): uniform})
    assert drawer.read_back(target) == bytes([0, 0, 255, 255]) * 32


def test_draw_depth_test(drawer):
    target = _target(drawer)
    depth = _desc(D32, 16, 16, 0x200000)
    drawer.clear_depth_stencil(depth, 1.0, 0)
    key = _key(depth_format=D32.vk, depth_test=True, depth_write=True, depth_compare=vkdraw.COMPARE_LESS)
    indices = struct.pack("<6H", *QUAD)

    def quad(x0, x1, z, rgba):
        verts = _rect(x0, -1.0, x1, 1.0, z, rgba)
        drawer.draw(key, count=6, colors=[target], depth=depth, vertices={0: verts}, indices=indices)

    quad(-1.0, 1.0, 0.5, RED)
    quad(-1.0, 0.0, 0.75, GREEN)  # behind: fails
    quad(0.0, 1.0, 0.25, BLUE)  # in front: passes
    data = drawer.read_back(target)
    assert _pixel(data, 16, 3, 5) == (255, 0, 0, 255)
    assert _pixel(data, 16, 12, 5) == (0, 0, 255, 255)
    depths = struct.unpack("<256f", drawer.read_back(depth))
    assert depths[16 * 5 + 3] == 0.5 and depths[16 * 5 + 12] == 0.25


def test_draw_alpha_blend(drawer):
    target = _target(drawer, rgba=(0.0, 0.0, 1.0, 1.0))
    blend = vkdraw.Blend(True, vkdraw.BLEND_SRC_ALPHA, vkdraw.BLEND_ONE_MINUS_SRC_ALPHA)
    key = _key(blend=(blend,))
    verts = _rect(-1.0, -1.0, 1.0, 1.0, rgba=(1.0, 0.0, 0.0, 0.25))
    drawer.draw(key, count=6, colors=[target], vertices={0: verts}, indices=struct.pack("<6H", *QUAD))
    r, g, b, _ = _pixel(drawer.read_back(target), 16, 7, 7)
    assert abs(r - 64) <= 1 and g == 0 and abs(b - 191) <= 1


def test_draw_texture(drawer):
    texture = _desc(RGBA8, 2, 2, 0x300000)
    texels = bytes([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255])
    drawer.upload(texture, texels)
    target = _target(drawer, 4, 4)
    corners = [(-1.0, -1.0, 0.0, 0.0), (1.0, -1.0, 1.0, 0.0), (-1.0, 1.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)]
    verts = b"".join(struct.pack("<8f", x, y, 0.0, 1.0, u, v, 0.0, 0.0) for x, y, u, v in corners)
    sampler = vkdraw.Sampler(vkdraw.FILTER_NEAREST, vkdraw.FILTER_NEAREST)
    key = _key(FS_TEXTURE, descriptors=(vkdraw.Descriptor(0, 1, "texture"),))
    indices = struct.pack("<6H", *QUAD)
    drawer.draw(
        key, count=6, colors=[target], vertices={0: verts}, indices=indices, textures={(0, 1): (texture, sampler)}
    )
    data = drawer.read_back(target)
    assert [_pixel(data, 4, x, y) for x, y in ((0, 0), (3, 0), (0, 3), (3, 3))] == [
        tuple(texels[i : i + 4]) for i in (0, 4, 8, 12)
    ]


def test_draw_checks_targets(drawer):
    target = _target(drawer)
    with pytest.raises(ValueError):
        drawer.draw(_key(), count=3, colors=[], vertices={0: _vertices([(0, 0)] * 3)})
    with pytest.raises(ValueError):
        drawer.draw(_key(depth_format=D32.vk), count=3, colors=[target], vertices={0: _vertices([(0, 0)] * 3)})
