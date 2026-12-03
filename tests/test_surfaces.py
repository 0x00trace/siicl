"""Surface formats, descriptions, headers and the block-linear layout, on synthetic data."""

import random
import struct

import pytest

from siicl import surfaces as s

R8 = s.COLOR_TARGET_FORMATS[0xF3]
RGBA8 = s.COLOR_TARGET_FORMATS[0xD5]
RGBA16F = s.COLOR_TARGET_FORMATS[0xCA]
DXT1 = s.texture_format(0x24, s.UNORM)


def reference_offset(desc: s.SurfaceDesc, level: int, x: int, y: int, z: int) -> int:
    """Byte offset in a level of byte column `x`, block row `y` and slice `z`, straight from the
    documented layout, one byte at a time."""
    lv = s.level_info(desc, level)
    bh, bd = lv.block_height_log2, lv.block_depth_log2
    gx, gy = x // 64, y // 8
    block = (z >> bd) * lv.blocks_y * lv.gobs_x + (gy >> bh) * lv.gobs_x + gx
    gob = ((z & ((1 << bd) - 1)) << bh) | (gy & ((1 << bh) - 1))
    if s.legacy_gob(desc):  # 3D and depth: the older generation's order
        inner = (x % 64 // 32) * 256 + (y % 8 // 2) * 64 + (x % 32 // 16) * 32 + (y % 2) * 16 + x % 16
    else:
        inner = (x % 64 // 32) * 256 + (y % 8 // 4) * 128 + (x % 32 // 16) * 64 + (y % 4) * 16 + x % 16
    return block * (512 << (bh + bd)) + gob * 512 + inner


def reference_swizzle(linear: bytes, desc: s.SurfaceDesc, level: int) -> bytes:
    lv = s.level_info(desc, level)
    out = bytearray(lv.size)
    i = 0
    for z in range(lv.depth):
        for y in range(lv.rows):
            for x in range(lv.row_bytes):
                out[reference_offset(desc, level, x, y, z)] = linear[i]
                i += 1
    return bytes(out)


def noise(n: int, seed: int = 1) -> bytes:
    return random.Random(seed).randbytes(n)


def test_gob_layout():
    assert [s.gob_offset(x, 0) for x in (0, 15, 16, 31, 32, 48, 63)] == [0, 15, 64, 79, 256, 320, 335]
    assert [s.gob_offset(0, y) for y in range(8)] == [0, 16, 32, 48, 128, 144, 160, 176]
    offsets = {s.gob_offset(x, y) for x in range(64) for y in range(8)}
    assert offsets == set(range(512))


def test_legacy_gob_layout():
    assert [s.gob_offset(x, 0, True) for x in (0, 15, 16, 31, 32, 48, 63)] == [0, 15, 32, 47, 256, 288, 303]
    assert [s.gob_offset(0, y, True) for y in range(8)] == [0, 16, 64, 80, 128, 144, 192, 208]
    offsets = {s.gob_offset(x, y, True) for x in range(64) for y in range(8)}
    assert offsets == set(range(512))
    # The two orders differ only in swapping offset bits 5 and 6.
    for x in range(64):
        for y in range(8):
            new = s.gob_offset(x, y)
            assert s.gob_offset(x, y, True) == new & ~0x60 | (new >> 1 & 0x20) | (new << 1 & 0x40)


def test_numbered_gob_tiles():
    """A GOB of numbered bytes (row * 64 + column, modulo a prime): 128 bytes hold 16 columns
    by 4 rows, then the next 16 columns of the same rows."""
    desc = s.SurfaceDesc(0x1000, 64, 8, R8)
    linear = bytes((y * 64 + x) % 251 for y in range(8) for x in range(64))
    tiled = s.swizzle(linear, desc)
    row = [linear[y * 64 : y * 64 + 64] for y in range(8)]
    assert tiled[0:16] == row[0][0:16]
    assert tiled[16:32] == row[1][0:16]
    assert tiled[32:48] == row[2][0:16]
    assert tiled[48:64] == row[3][0:16]
    assert tiled[64:80] == row[0][16:32]
    assert tiled[112:128] == row[3][16:32]
    assert tiled[128:144] == row[4][0:16]
    assert tiled[256:272] == row[0][32:48]
    assert tiled[496:512] == row[7][48:64]
    assert s.deswizzle(tiled, desc) == linear


def test_bc7_round_trip():
    bc7 = s.texture_format(0x17, s.UNORM)
    desc = s.SurfaceDesc(0x1000, 256, 128, bc7, levels=3, block_height_log2=2)
    for level in range(3):
        lv = s.level_info(desc, level)
        linear = noise(lv.row_bytes * lv.rows, level)
        out = s.swizzle(linear, desc, level)
        assert s.deswizzle(out, desc, level) == linear
    # Block (1, 2) of 16 bytes: byte column 16 of row 2 lands at offset 64 + 32.
    linear = bytes(range(256)) * (16 * 32 * 16 // 256)
    tiled = s.swizzle(linear, s.SurfaceDesc(0x1000, 64, 32, bc7))
    assert tiled[96:112] == linear[2 * 256 + 16 : 2 * 256 + 32]


def test_legacy_gob_for_3d_and_depth():
    assert not s.legacy_gob(s.SurfaceDesc(0x1000, 64, 8, R8, layers=4))
    assert s.legacy_gob(s.SurfaceDesc(0x1000, 64, 8, R8, depth=4, block_depth_log2=2))
    assert s.legacy_gob(s.SurfaceDesc(0x1000, 64, 8, R8, volume=True))
    assert s.legacy_gob(s.SurfaceDesc(0x1000, 64, 8, s.texture_format(0x2F, s.UNORM)))
    volume = s.SurfaceDesc(0x1000, 64, 8, R8, depth=2, block_depth_log2=1)
    linear = noise(64 * 8 * 2, 3)
    tiled = s.swizzle(linear, volume)
    for y in range(8):
        for x in range(64):
            assert tiled[s.gob_offset(x, y, True)] == linear[y * 64 + x]
    assert s.deswizzle(tiled, volume) == linear


def test_one_gob_swizzle():
    desc = s.SurfaceDesc(0x1000, 64, 8, R8)
    linear = bytes(range(256)) * 2
    tiled = s.swizzle(linear, desc)
    for y in range(8):
        for x in range(64):
            assert tiled[s.gob_offset(x, y)] == linear[y * 64 + x]


@pytest.mark.parametrize(
    ("width", "height", "fmt", "bh"),
    [
        (64, 8, R8, 0),
        (17, 5, R8, 0),
        (100, 37, RGBA8, 1),
        (33, 70, RGBA8, 3),
        (300, 129, R8, 4),
        (21, 260, RGBA16F, 5),
        (40, 40, DXT1, 2),
    ],
)
def test_matches_reference_and_round_trips(width, height, fmt, bh):
    desc = s.SurfaceDesc(0, width, height, fmt, block_height_log2=bh)
    lv = s.level_info(desc)
    linear = noise(lv.row_bytes * lv.rows)
    tiled = s.swizzle(linear, desc)
    assert bytes(tiled) == reference_swizzle(linear, desc, 0)
    assert s.deswizzle(tiled, desc) == linear


def test_3d_with_block_depth():
    desc = s.SurfaceDesc(0, 70, 20, RGBA8, depth=5, block_height_log2=1, block_depth_log2=1)
    lv = s.level_info(desc)
    assert (lv.block_height_log2, lv.block_depth_log2, lv.blocks_z) == (1, 1, 3)
    linear = noise(lv.row_bytes * lv.rows * 5)
    tiled = s.swizzle(linear, desc)
    assert bytes(tiled) == reference_swizzle(linear, desc, 0)
    assert s.deswizzle(tiled, desc) == linear


def test_layers_and_mips_round_trip():
    desc = s.SurfaceDesc(0, 50, 30, RGBA8, layers=3, levels=4, block_height_log2=2)
    surface = bytearray(s.surface_size(desc))
    levels = []
    for level in range(desc.levels):
        lv = s.level_info(desc, level)
        levels.append(noise(lv.row_bytes * lv.rows * desc.layers, seed=level))
        s.swizzle(levels[-1], desc, level, out=surface)
    stride = s.layer_stride(desc)
    for level, linear in enumerate(levels):
        assert s.deswizzle(surface, desc, level) == linear
        packed = len(linear) // desc.layers
        start = s.level_offset(desc, level) + stride
        one = s.SurfaceDesc(0, 50, 30, RGBA8, levels=4, block_height_log2=2)
        ref = reference_swizzle(linear[packed : 2 * packed], one, level)
        assert bytes(surface[start : start + len(ref)]) == ref


def test_short_data_reads_zero():
    desc = s.SurfaceDesc(0, 64, 16, R8, block_height_log2=1)
    linear = noise(64 * 16)
    tiled = s.swizzle(linear, desc)
    out = s.deswizzle(tiled[:512], desc)
    assert out[: 64 * 8] == linear[: 64 * 8] and out[64 * 8 :] == bytes(64 * 8)


def test_pitch_linear():
    desc = s.SurfaceDesc(0, 10, 4, RGBA8, pitch=64)
    linear = noise(40 * 4)
    surface = s.swizzle(linear, desc)
    assert len(surface) == 256
    assert all(surface[y * 64 : y * 64 + 40] == linear[y * 40 : (y + 1) * 40] for y in range(4))
    assert s.deswizzle(surface, desc) == linear


def test_sizes():
    assert s.layer_size(s.SurfaceDesc(0, 1920, 1080, RGBA8, block_height_log2=4)) == 0x870000
    assert s.layer_size(s.SurfaceDesc(0, 3840, 2160, RGBA8, block_height_log2=4)) == 0x1FE0000
    desc = s.SurfaceDesc(0, 256, 256, R8, levels=3, block_height_log2=4)
    assert [s.layer_size(desc, n) for n in range(3)] == [65536, 16384, 4096]
    assert [s.level_offset(desc, n) for n in range(3)] == [0, 65536, 81920]
    assert s.level_info(desc, 2).block_height_log2 == 3
    assert s.surface_size(desc) == 86016
    # Layers align to the block of level 0 (bh 3, 4096 bytes) after 16384 + 4096 + 1024 bytes.
    arr = s.SurfaceDesc(0, 64, 64, RGBA8, layers=2, levels=3, block_height_log2=3)
    assert s.layer_stride(arr) == 24576
    assert s.surface_size(arr) == 24576 + 21504
    assert s.layer_stride(s.SurfaceDesc(0, 64, 64, RGBA8, layers=2, array_pitch=0x10000)) == 0x10000
    # Compressed: 40x40 DXT1 is 10x10 blocks of 8 bytes, 80 bytes wide (2 GOBs), 10 rows.
    lv = s.level_info(s.SurfaceDesc(0, 40, 40, DXT1, block_height_log2=4))
    assert (lv.rows, lv.row_bytes, lv.block_height_log2, lv.size) == (10, 80, 1, 2048)


def test_texture_formats():
    assert s.texture_format(0x08, s.UNORM).vk == s.VK_R8G8B8A8_UNORM
    assert s.texture_format(0x08, s.UNORM, srgb=True).vk == s.VK_R8G8B8A8_SRGB
    assert s.texture_format(0x08, s.UNORM_FORCE_FP16).vk == s.VK_R8G8B8A8_UNORM
    assert s.texture_format(0x03, s.FLOAT).vk == s.VK_R16G16B16A16_SFLOAT
    astc = s.texture_format(0x44, s.UNORM, srgb=True)
    assert (astc.vk, astc.block_w, astc.block_h, astc.bytes) == (172, 8, 8, 16)
    assert s.texture_format(0x46, s.UNORM).vk == 183
    depth = s.texture_format(0x2F, s.UNORM)
    assert depth.vk == s.VK_D32_SFLOAT and depth.depth
    # The other D32 + S8 layout: the depth is FLOAT and the stencil UINT, the same Vulkan format.
    stencil = s.texture_format(0x05, s.FLOAT)
    assert stencil.vk == s.VK_D32_SFLOAT_S8_UINT and stencil.depth and stencil.bytes == 8
    assert s.texture_format(0x7F, s.UNORM) is None
    assert s.texture_format(0x09, s.FLOAT) is None


def bits(fields: dict[tuple[int, int], int]) -> bytes:
    value = 0
    for (hi, lo), v in fields.items():
        assert v < 1 << (hi - lo + 1)
        value |= v << lo
    return value.to_bytes(32, "little")


def test_texture_header_parse():
    address = 0x12_3456_7A00
    data = bits({
        (6, 0): 0x08, (9, 7): s.UNORM, (12, 10): s.UNORM, (15, 13): s.UNORM, (18, 16): s.UNORM,
        (21, 19): s.SOURCE_R, (24, 22): s.SOURCE_G, (27, 25): s.SOURCE_B, (30, 28): s.SOURCE_ONE_FLOAT,
        (63, 41): address >> 9 & 0x7FFFFF, (79, 64): address >> 32, (87, 85): s.HEADER_BLOCKLINEAR,
        (101, 99): 4, (127, 124): 5, (143, 128): 639, (150, 150): 1, (154, 151): s.TEX_2D_ARRAY,
        (175, 160): 359, (189, 176): 2, (191, 191): 1, (231, 228): 5,
    })  # fmt: skip
    h = s.TextureHeader.parse(data)
    assert (h.address, h.width, h.height, h.depth_or_layers) == (address, 640, 360, 3)
    assert h.swizzle == (2, 3, 4, 7) and h.data_types == (2, 2, 2, 2)
    assert (h.block_height_log2, h.max_mip_level, h.max_view_level) == (4, 5, 5)
    assert h.srgb and h.normalized_coords and h.plausible
    assert h.format.vk == s.VK_R8G8B8A8_SRGB
    desc = h.desc()
    assert (desc.address, desc.width, desc.height, desc.depth, desc.layers, desc.levels) == (
        address, 640, 360, 1, 3, 6,
    )  # fmt: skip
    assert desc.block_height_log2 == 4
    cube = s.TextureHeader.parse(
        bits({(6, 0): 0x24, (9, 7): s.UNORM, (63, 41): 1, (87, 85): 3, (154, 151): s.TEX_CUBE})
    )
    assert cube.desc().layers == 6 and cube.desc().format.vk == s.VK_BC1_RGBA_UNORM
    assert not s.TextureHeader.parse(bytes(32)).plausible
    with pytest.raises(ValueError):
        s.TextureHeader.parse(bytes(31))


def test_pitch_texture_header_parse():
    address = 0x12_3456_7A20  # 32-byte aligned
    data = bits({
        (6, 0): 0x08, (9, 7): s.UNORM, (12, 10): s.UNORM, (15, 13): s.UNORM, (18, 16): s.UNORM,
        (63, 37): address >> 5 & 0x7FFFFFF, (79, 64): address >> 32, (87, 85): s.HEADER_PITCH,
        (111, 96): 0x500 >> 5, (143, 128): 319, (154, 151): s.TEX_2D, (175, 160): 179,
    })  # fmt: skip
    h = s.TextureHeader.parse(data)
    assert (h.address, h.pitch, h.block_height_log2) == (address, 0x500, 0) and h.plausible
    desc = h.desc()
    assert (desc.address, desc.width, desc.height, desc.pitch) == (address, 320, 180, 0x500)
    assert not s.TextureHeader.parse(data[:12] + bytes(4) + data[16:]).plausible  # no pitch


def test_sampler_parse():
    w0 = 2 | 3 << 3 | 0 << 6 | 1 << 9 | 3 << 10 | 4 << 20
    w1 = 2 | 3 << 4 | 3 << 6 | (0x2000 - 0x80) << 12  # LOD bias -0.5
    w2 = 0x100 | 0xC00 << 12  # min LOD 1.0, max LOD 12.0
    sampler = s.SamplerDesc.parse(struct.pack("<4I4f", w0, w1, w2, 0, 0.0, 0.25, 0.5, 1.0))
    assert (sampler.address_u, sampler.address_v, sampler.address_p) == (2, 3, 0)
    assert sampler.depth_compare and sampler.compare_func == 3 and sampler.max_anisotropy == 4
    assert (sampler.mag_filter, sampler.min_filter, sampler.mip_filter) == (2, 3, 3)
    assert (sampler.lod_bias, sampler.min_lod, sampler.max_lod) == (-0.5, 1.0, 12.0)
    assert sampler.border_color == (0.0, 0.25, 0.5, 1.0)


def test_target_desc():
    base = 0x800 + 64 * 2
    regs = {base: 0x1, base + 4: 0x2340_0000, base + 8: 1280, base + 12: 720, base + 16: 0xCA}
    regs[base + 20] = 4 << 4
    regs[base + 24] = 1
    desc = s.target_desc(regs, 2)
    assert (desc.address, desc.width, desc.height, desc.format.vk) == (0x1_2340_0000, 1280, 720, 97)
    assert desc.block_linear and desc.block_height_log2 == 4 and desc.layers == 1
    regs[base + 20] = 1 << 12
    regs[base + 8] = 1280 * 8
    pitch = s.target_desc(regs, 2)
    assert (pitch.pitch, pitch.width) == (10240, 1280) and not pitch.block_linear
    assert s.target_desc(regs, 0) is None


def test_depth_desc():
    regs = {s.ZT_A: 0, s.ZT_B: 0x8000_0000, s.ZT_FORMAT: 0x0A, s.ZT_BLOCK_SIZE: 3 << 4}
    regs |= {s.ZT_SIZE_A: 800, s.ZT_SIZE_B: 600, s.ZT_SIZE_C: 1 << 16}
    desc = s.depth_desc(regs)
    assert (desc.address, desc.width, desc.height, desc.layers) == (0x8000_0000, 800, 600, 1)
    assert desc.format.vk == s.VK_D32_SFLOAT and desc.block_height_log2 == 3
    assert s.depth_desc({**regs, s.ZT_FORMAT: 0x1}) is None
