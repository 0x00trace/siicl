"""GPU surfaces: formats, render target and texture descriptions, and the block-linear layout.

Field positions come from NVIDIA's open class headers (clc797.h for the 3D class registers,
clb197tex.h and cl9097tex.h for texture headers and samplers; MIT).

Block-linear memory is made of GOBs (groups of bytes): 64 bytes wide by 8 rows, 512 bytes. Inside
a GOB of a 2D colour surface on this console's GPU the byte at (x, y) is at

    (x // 32) * 256 + (y % 8 // 4) * 128 + (x % 32 // 16) * 64 + (y % 4) * 16 + x % 16

(32-byte sectors of 16 bytes by 2 rows... see `gob_offset`). The older GPU generation (Tegra X1)
used another order, which this GPU keeps for 3D textures:

    (x // 32) * 256 + (y % 8 // 2) * 64 + (x % 32 // 16) * 32 + (y % 2) * 16 + x % 16

The two differ only in swapping offset bits 5 and 6 (x bit 4 and y bit 1). Either way the GOB
is 32 runs of 16 bytes. GOBs make blocks one GOB wide, 2**block_height GOBs tall and
2**block_depth GOBs deep (the GOBs of a block go down first, then into depth). Blocks follow each
other along a row of the surface, then down, then into depth. Each mip level shrinks the block
height and depth while the level fits in half of them, level 0 included; the levels of a layer
follow each other, and layers are aligned to the block size of level 0."""

import struct
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

GOB_WIDTH = 64
GOB_HEIGHT = 8
GOB_SIZE = GOB_WIDTH * GOB_HEIGHT


@dataclass(frozen=True)
class Format:
    """A pixel format: Vulkan format number, bytes per pixel or compressed block, block size."""

    name: str
    vk: int
    bytes: int
    block_w: int = 1
    block_h: int = 1
    depth: bool = False

    @property
    def compressed(self) -> bool:
        return self.block_w > 1 or self.block_h > 1


def _f(name, vk, size, bw=1, bh=1, depth=False):
    return Format(name, vk, size, bw, bh, depth)


# VkFormat numbers (vulkan_core.h).
VK_R8_UNORM, VK_R8_SNORM, VK_R8_UINT, VK_R8_SINT, VK_R8_SRGB = 9, 10, 13, 14, 15
VK_R8G8_UNORM, VK_R8G8_SNORM, VK_R8G8_UINT, VK_R8G8_SINT = 16, 17, 20, 21
VK_R8G8B8A8_UNORM, VK_R8G8B8A8_SNORM, VK_R8G8B8A8_UINT, VK_R8G8B8A8_SINT = 37, 38, 41, 42
VK_R8G8B8A8_SRGB, VK_B8G8R8A8_UNORM, VK_B8G8R8A8_SRGB = 43, 44, 50
VK_A2B10G10R10_UNORM_PACK32, VK_A2B10G10R10_UINT_PACK32 = 64, 68
VK_R16_UNORM, VK_R16_SNORM, VK_R16_UINT, VK_R16_SINT, VK_R16_SFLOAT = 70, 71, 74, 75, 76
VK_R16G16_UNORM, VK_R16G16_SNORM, VK_R16G16_UINT, VK_R16G16_SINT, VK_R16G16_SFLOAT = 77, 78, 81, 82, 83
VK_R16G16B16A16_UNORM, VK_R16G16B16A16_SNORM = 91, 92
VK_R16G16B16A16_UINT, VK_R16G16B16A16_SINT, VK_R16G16B16A16_SFLOAT = 95, 96, 97
VK_R32_UINT, VK_R32_SINT, VK_R32_SFLOAT = 98, 99, 100
VK_R32G32_UINT, VK_R32G32_SINT, VK_R32G32_SFLOAT = 101, 102, 103
VK_R32G32B32A32_UINT, VK_R32G32B32A32_SINT, VK_R32G32B32A32_SFLOAT = 107, 108, 109
VK_B10G11R11_UFLOAT_PACK32, VK_E5B9G9R9_UFLOAT_PACK32 = 122, 123
VK_D16_UNORM, VK_X8_D24_UNORM_PACK32, VK_D32_SFLOAT = 124, 125, 126
VK_S8_UINT, VK_D24_UNORM_S8_UINT, VK_D32_SFLOAT_S8_UINT = 127, 129, 130
VK_BC1_RGBA_UNORM, VK_BC1_RGBA_SRGB, VK_BC2_UNORM, VK_BC2_SRGB = 133, 134, 135, 136
VK_BC3_UNORM, VK_BC3_SRGB, VK_BC4_UNORM, VK_BC4_SNORM = 137, 138, 139, 140
VK_BC5_UNORM, VK_BC5_SNORM, VK_BC6H_UFLOAT, VK_BC6H_SFLOAT = 141, 142, 143, 144
VK_BC7_UNORM, VK_BC7_SRGB = 145, 146
VK_ASTC_4x4_UNORM = 157  # then SRGB, and the next sizes in ASTC_SIZES order, two numbers each

# Render target formats (SET_COLOR_TARGET_FORMAT).
COLOR_TARGET_FORMATS: dict[int, Format] = {
    0xC0: _f("RF32_GF32_BF32_AF32", VK_R32G32B32A32_SFLOAT, 16),
    0xC1: _f("RS32_GS32_BS32_AS32", VK_R32G32B32A32_SINT, 16),
    0xC2: _f("RU32_GU32_BU32_AU32", VK_R32G32B32A32_UINT, 16),
    0xC3: _f("RF32_GF32_BF32_X32", VK_R32G32B32A32_SFLOAT, 16),
    0xC4: _f("RS32_GS32_BS32_X32", VK_R32G32B32A32_SINT, 16),
    0xC5: _f("RU32_GU32_BU32_X32", VK_R32G32B32A32_UINT, 16),
    0xC6: _f("R16_G16_B16_A16", VK_R16G16B16A16_UNORM, 8),
    0xC7: _f("RN16_GN16_BN16_AN16", VK_R16G16B16A16_SNORM, 8),
    0xC8: _f("RS16_GS16_BS16_AS16", VK_R16G16B16A16_SINT, 8),
    0xC9: _f("RU16_GU16_BU16_AU16", VK_R16G16B16A16_UINT, 8),
    0xCA: _f("RF16_GF16_BF16_AF16", VK_R16G16B16A16_SFLOAT, 8),
    0xCB: _f("RF32_GF32", VK_R32G32_SFLOAT, 8),
    0xCC: _f("RS32_GS32", VK_R32G32_SINT, 8),
    0xCD: _f("RU32_GU32", VK_R32G32_UINT, 8),
    0xCE: _f("RF16_GF16_BF16_X16", VK_R16G16B16A16_SFLOAT, 8),
    0xCF: _f("A8R8G8B8", VK_B8G8R8A8_UNORM, 4),
    0xD0: _f("A8RL8GL8BL8", VK_B8G8R8A8_SRGB, 4),
    0xD1: _f("A2B10G10R10", VK_A2B10G10R10_UNORM_PACK32, 4),
    0xD2: _f("AU2BU10GU10RU10", VK_A2B10G10R10_UINT_PACK32, 4),
    0xD5: _f("A8B8G8R8", VK_R8G8B8A8_UNORM, 4),
    0xD6: _f("A8BL8GL8RL8", VK_R8G8B8A8_SRGB, 4),
    0xD7: _f("AN8BN8GN8RN8", VK_R8G8B8A8_SNORM, 4),
    0xD8: _f("AS8BS8GS8RS8", VK_R8G8B8A8_SINT, 4),
    0xD9: _f("AU8BU8GU8RU8", VK_R8G8B8A8_UINT, 4),
    0xDA: _f("R16_G16", VK_R16G16_UNORM, 4),
    0xDB: _f("RN16_GN16", VK_R16G16_SNORM, 4),
    0xDC: _f("RS16_GS16", VK_R16G16_SINT, 4),
    0xDD: _f("RU16_GU16", VK_R16G16_UINT, 4),
    0xDE: _f("RF16_GF16", VK_R16G16_SFLOAT, 4),
    0xE0: _f("BF10GF11RF11", VK_B10G11R11_UFLOAT_PACK32, 4),
    0xE3: _f("RS32", VK_R32_SINT, 4),
    0xE4: _f("RU32", VK_R32_UINT, 4),
    0xE5: _f("RF32", VK_R32_SFLOAT, 4),
    0xE6: _f("X8R8G8B8", VK_B8G8R8A8_UNORM, 4),
    0xE7: _f("X8RL8GL8BL8", VK_B8G8R8A8_SRGB, 4),
    0xEA: _f("G8R8", VK_R8G8_UNORM, 2),
    0xEB: _f("GN8RN8", VK_R8G8_SNORM, 2),
    0xEC: _f("GS8RS8", VK_R8G8_SINT, 2),
    0xED: _f("GU8RU8", VK_R8G8_UINT, 2),
    0xEE: _f("R16", VK_R16_UNORM, 2),
    0xEF: _f("RN16", VK_R16_SNORM, 2),
    0xF0: _f("RS16", VK_R16_SINT, 2),
    0xF1: _f("RU16", VK_R16_UINT, 2),
    0xF2: _f("RF16", VK_R16_SFLOAT, 2),
    0xF3: _f("R8", VK_R8_UNORM, 1),
    0xF4: _f("RN8", VK_R8_SNORM, 1),
    0xF5: _f("RS8", VK_R8_SINT, 1),
    0xF6: _f("RU8", VK_R8_UINT, 1),
    0xF9: _f("X8B8G8R8", VK_R8G8B8A8_UNORM, 4),
    0xFA: _f("X8BL8GL8RL8", VK_R8G8B8A8_SRGB, 4),
}

# Depth target formats (SET_ZT_FORMAT).
DEPTH_TARGET_FORMATS: dict[int, Format] = {
    0x0A: _f("ZF32", VK_D32_SFLOAT, 4, depth=True),
    0x13: _f("Z16", VK_D16_UNORM, 2, depth=True),
    0x14: _f("Z24S8", VK_D24_UNORM_S8_UINT, 4, depth=True),
    0x15: _f("X8Z24", VK_X8_D24_UNORM_PACK32, 4, depth=True),
    0x16: _f("S8Z24", VK_D24_UNORM_S8_UINT, 4, depth=True),
    0x17: _f("S8", VK_S8_UINT, 1, depth=True),
    0x19: _f("ZF32_X24S8", VK_D32_SFLOAT_S8_UINT, 8, depth=True),
}

# Texture header component data types (R_DATA_TYPE and the others).
SNORM, UNORM, SINT, UINT, SNORM_FORCE_FP16, UNORM_FORCE_FP16, FLOAT = 1, 2, 3, 4, 5, 6, 7
_TYPE_NAMES = {SNORM: "SNORM", UNORM: "UNORM", SINT: "SINT", UINT: "UINT", FLOAT: "FLOAT"}
_TYPE_NAMES[SNORM_FORCE_FP16] = "SNORM"
_TYPE_NAMES[UNORM_FORCE_FP16] = "UNORM"


@dataclass(frozen=True)
class TextureFormat:
    """A texture header component layout: size, block, and the Vulkan format per data type."""

    name: str
    bytes: int
    vk: Mapping[int, int]  # data type of the R component -> VkFormat
    srgb: int = 0  # VkFormat of the sRGB variant of UNORM, 0 when there is none
    block_w: int = 1
    block_h: int = 1
    depth: bool = False


def _t(name, size, srgb=0, bw=1, bh=1, depth=False, **types):
    vk = {globals()[t]: v for t, v in types.items()}
    return TextureFormat(name, size, vk, srgb, bw, bh, depth)


ASTC_SIZES = ((4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (8, 5), (8, 6), (8, 8))
ASTC_SIZES += ((10, 5), (10, 6), (10, 8), (10, 10), (12, 10), (12, 12))
_ASTC_CODES = (0x40, 0x50, 0x41, 0x51, 0x42, 0x55, 0x52, 0x44, 0x56, 0x57, 0x53, 0x45, 0x54, 0x46)

# Texture header formats (COMPONENTS_SIZES).
TEXTURE_FORMATS: dict[int, TextureFormat] = {
    0x01: _t("R32_G32_B32_A32", 16, FLOAT=109, UINT=107, SINT=108),
    0x03: _t("R16_G16_B16_A16", 8, UNORM=91, SNORM=92, UINT=95, SINT=96, FLOAT=97),
    0x04: _t("R32_G32", 8, FLOAT=103, UINT=101, SINT=102),
    0x05: _t("R32_B24G8", 8, depth=True, FLOAT=VK_D32_SFLOAT_S8_UINT),
    0x08: _t("A8B8G8R8", 4, VK_R8G8B8A8_SRGB, UNORM=37, SNORM=38, UINT=41, SINT=42),
    0x09: _t("A2B10G10R10", 4, UNORM=64, UINT=68),
    0x0C: _t("R16_G16", 4, UNORM=77, SNORM=78, UINT=81, SINT=82, FLOAT=83),
    0x0F: _t("R32", 4, FLOAT=100, UINT=98, SINT=99),
    0x10: _t("BC6H_SF16", 16, 0, 4, 4, FLOAT=VK_BC6H_SFLOAT),
    0x11: _t("BC6H_UF16", 16, 0, 4, 4, FLOAT=VK_BC6H_UFLOAT),
    0x17: _t("BC7U", 16, VK_BC7_SRGB, 4, 4, UNORM=VK_BC7_UNORM),
    0x18: _t("G8R8", 2, UNORM=16, SNORM=17, UINT=20, SINT=21),
    0x1B: _t("R16", 2, UNORM=70, SNORM=71, UINT=74, SINT=75, FLOAT=76),
    0x1D: _t("R8", 1, VK_R8_SRGB, UNORM=9, SNORM=10, UINT=13, SINT=14),
    0x20: _t("E5B9G9R9_SHAREDEXP", 4, FLOAT=VK_E5B9G9R9_UFLOAT_PACK32),
    0x21: _t("BF10GF11RF11", 4, FLOAT=VK_B10G11R11_UFLOAT_PACK32),
    0x24: _t("DXT1", 8, VK_BC1_RGBA_SRGB, 4, 4, UNORM=VK_BC1_RGBA_UNORM),
    0x25: _t("DXT23", 16, VK_BC2_SRGB, 4, 4, UNORM=VK_BC2_UNORM),
    0x26: _t("DXT45", 16, VK_BC3_SRGB, 4, 4, UNORM=VK_BC3_UNORM),
    0x27: _t("DXN1", 8, 0, 4, 4, UNORM=VK_BC4_UNORM, SNORM=VK_BC4_SNORM),
    0x28: _t("DXN2", 16, 0, 4, 4, UNORM=VK_BC5_UNORM, SNORM=VK_BC5_SNORM),
    0x29: _t("Z24S8", 4, depth=True, UNORM=VK_D24_UNORM_S8_UINT, UINT=VK_D24_UNORM_S8_UINT),
    0x2A: _t("X8Z24", 4, depth=True, UNORM=VK_X8_D24_UNORM_PACK32),
    0x2B: _t("S8Z24", 4, depth=True, UNORM=VK_D24_UNORM_S8_UINT, UINT=VK_D24_UNORM_S8_UINT),
    0x2F: _t("ZF32", 4, depth=True, FLOAT=VK_D32_SFLOAT),
    0x30: _t("ZF32_X24S8", 8, depth=True, FLOAT=VK_D32_SFLOAT_S8_UINT),
    0x3A: _t("Z16", 2, depth=True, UNORM=VK_D16_UNORM),
}
for _i, (_code, (_bw, _bh)) in enumerate(zip(_ASTC_CODES, ASTC_SIZES, strict=True)):
    _vk = VK_ASTC_4x4_UNORM + 2 * _i
    TEXTURE_FORMATS[_code] = _t(f"ASTC_2D_{_bw}X{_bh}", 16, _vk + 1, _bw, _bh, UNORM=_vk)


def texture_format(components: int, data_type: int, srgb: bool = False) -> Format | None:
    """The format a texture header names: its component sizes, the data type of its R component
    and its sRGB bit. Depth formats take their only type whatever the header says. None when
    the table has no such combination."""
    tf = TEXTURE_FORMATS.get(components)
    if tf is None:
        return None
    if data_type in (SNORM_FORCE_FP16, UNORM_FORCE_FP16):
        data_type -= 4
    vk = tf.vk.get(data_type)
    if vk is None and (tf.depth or len(tf.vk) == 1):
        data_type, vk = next(iter(tf.vk.items()))
    if vk is None:
        return None
    name = f"{tf.name}_{_TYPE_NAMES[data_type]}"
    if srgb and data_type == UNORM and tf.srgb:
        vk, name = tf.srgb, f"{tf.name}_SRGB"
    return Format(name, vk, tf.bytes, tf.block_w, tf.block_h, tf.depth)


# --- Surface descriptions -------------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceDesc:
    """Where a surface is and how it is laid out. `address` is the GPU virtual address of level 0
    of layer 0 (the pools seen map GPU addresses to the same CPU addresses). `pitch` is the row
    pitch in bytes of a pitch-linear surface and 0 for a block-linear one. `array_pitch` is the
    byte distance between layers when the registers give it, 0 to compute it. `volume` marks a
    3D surface whose depth may be 1, as a 3D texture header names it."""

    address: int
    width: int
    height: int
    format: Format
    depth: int = 1
    layers: int = 1
    levels: int = 1
    block_height_log2: int = 0
    block_depth_log2: int = 0
    pitch: int = 0
    array_pitch: int = 0
    volume: bool = False
    key: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        key = (self.address, self.width, self.height, self.format.vk, self.format.bytes)
        key += (self.block_height_log2, self.block_depth_log2, self.pitch)
        object.__setattr__(self, "key", key)

    @property
    def block_linear(self) -> bool:
        return self.pitch == 0

    @property
    def is_3d(self) -> bool:
        """A 3D surface: deeper than one slice, or a 3D texture of any depth."""
        return self.depth > 1 or self.volume

    def with_address(self, address: int) -> SurfaceDesc:
        return replace(self, address=address)


# 3D class registers (method byte offsets, clc797.h).
COLOR_TARGET_BASE = 0x800
COLOR_TARGET_STRIDE = 64
ZT_A, ZT_B, ZT_FORMAT, ZT_BLOCK_SIZE, ZT_ARRAY_PITCH = 0xFE0, 0xFE4, 0xFE8, 0xFEC, 0xFF0
ZT_SIZE_A, ZT_SIZE_B, ZT_SIZE_C = 0x1228, 0x122C, 0x1230


def target_desc(regs: Mapping[int, int], index: int) -> SurfaceDesc | None:
    """Colour target `index` from the 3D registers (method byte offset -> value). None when its
    format is disabled or unknown. A pitch-linear target's width register holds its pitch."""
    base = COLOR_TARGET_BASE + COLOR_TARGET_STRIDE * index
    reg = lambda n: regs.get(base + 4 * n, 0)  # noqa: E731
    fmt = COLOR_TARGET_FORMATS.get(reg(4) & 0xFF)
    if fmt is None:
        return None
    address = (reg(0) & 0xFF) << 32 | reg(1)
    width, height, memory = reg(2) & 0xFFFFFFF, reg(3) & 0x1FFFF, reg(5)
    third = max(1, reg(6) & 0xFFFFFFF)
    depth, layers = (third, 1) if memory >> 16 & 1 else (1, third)
    array_pitch = reg(7) * 4
    if memory >> 12 & 1:  # pitch layout
        return SurfaceDesc(address, width // fmt.bytes, height, fmt, pitch=width)
    return SurfaceDesc(
        address, width, height, fmt, depth, layers, 1, memory >> 4 & 0xF, memory >> 8 & 0xF,
        array_pitch=array_pitch if layers > 1 else 0,
    )  # fmt: skip


def depth_desc(regs: Mapping[int, int]) -> SurfaceDesc | None:
    """The depth target from the 3D registers. None when its format is unknown or address 0."""
    fmt = DEPTH_TARGET_FORMATS.get(regs.get(ZT_FORMAT, 0) & 0x1F)
    address = (regs.get(ZT_A, 0) & 0xFF) << 32 | regs.get(ZT_B, 0)
    if fmt is None or address == 0:
        return None
    block = regs.get(ZT_BLOCK_SIZE, 0)
    size_c = regs.get(ZT_SIZE_C, 0)
    layers = 1 if size_c >> 16 & 1 else max(1, size_c & 0xFFFF)
    return SurfaceDesc(
        address, regs.get(ZT_SIZE_A, 0) & 0xFFFFFFF, regs.get(ZT_SIZE_B, 0) & 0x3FFFF, fmt,
        1, layers, 1, block >> 4 & 0xF, block >> 8 & 0xF,
        array_pitch=regs.get(ZT_ARRAY_PITCH, 0) * 4 if layers > 1 else 0,
    )  # fmt: skip


# --- Texture headers and samplers -----------------------------------------------------------


def _bits(value: int, hi: int, lo: int) -> int:
    return value >> lo & ((1 << (hi - lo + 1)) - 1)


HEADER_ONE_D_BUFFER, HEADER_PITCH_COLOR_KEY, HEADER_PITCH = 0, 1, 2
HEADER_BLOCKLINEAR, HEADER_BLOCKLINEAR_COLOR_KEY = 3, 4

TEX_1D, TEX_2D, TEX_3D, TEX_CUBE, TEX_1D_ARRAY, TEX_2D_ARRAY = 0, 1, 2, 3, 4, 5
TEX_1D_BUFFER, TEX_2D_NO_MIPMAP, TEX_CUBE_ARRAY = 6, 7, 8

# Swizzle sources (X_SOURCE and the others).
SOURCE_ZERO, SOURCE_R, SOURCE_G, SOURCE_B, SOURCE_A, SOURCE_ONE_INT, SOURCE_ONE_FLOAT = 0, 2, 3, 4, 5, 6, 7


@dataclass(frozen=True)
class TextureHeader:
    """A 32-byte texture header in the block-linear layout (header version 3) or the pitch layout
    (header version 2, whose pitch replaces the block sizes)."""

    components: int
    data_types: tuple[int, int, int, int]  # R, G, B, A
    swizzle: tuple[int, int, int, int]  # sources of X, Y, Z, W
    address: int
    header_version: int
    block_width_log2: int
    block_height_log2: int
    block_depth_log2: int
    tile_width_spacing: int
    gob_3d: bool
    depth_texture: bool
    max_mip_level: int
    width: int
    height: int
    depth_or_layers: int
    texture_type: int
    srgb: bool
    normalized_coords: bool
    min_view_level: int
    max_view_level: int
    msaa_mode: int
    pitch: int = 0  # pitch layout: bytes from one row to the next

    SIZE = 32

    @classmethod
    def parse(cls, data: bytes) -> TextureHeader:
        if len(data) < cls.SIZE:
            raise ValueError(f"texture header needs {cls.SIZE} bytes, got {len(data)}")
        v = int.from_bytes(data[: cls.SIZE], "little")
        b = lambda hi, lo: _bits(v, hi, lo)  # noqa: E731
        pitch_layout = b(87, 85) == HEADER_PITCH
        return cls(
            components=b(6, 0),
            data_types=(b(9, 7), b(12, 10), b(15, 13), b(18, 16)),
            swizzle=(b(21, 19), b(24, 22), b(27, 25), b(30, 28)),
            address=(b(63, 37) << 5 if pitch_layout else b(63, 41) << 9) | b(79, 64) << 32,
            header_version=b(87, 85),
            block_width_log2=0 if pitch_layout else b(98, 96),
            block_height_log2=0 if pitch_layout else b(101, 99),
            block_depth_log2=0 if pitch_layout else b(104, 102),
            tile_width_spacing=0 if pitch_layout else b(108, 106),
            gob_3d=False if pitch_layout else bool(b(109, 109)),
            depth_texture=bool(b(123, 123)),
            max_mip_level=b(127, 124),
            width=b(143, 128) + 1,
            height=b(175, 160) + 1,
            depth_or_layers=b(189, 176) + 1,
            texture_type=b(154, 151),
            srgb=bool(b(150, 150)),
            normalized_coords=bool(b(191, 191)),
            min_view_level=b(227, 224),
            max_view_level=b(231, 228),
            msaa_mode=b(235, 232),
            pitch=b(111, 96) << 5 if pitch_layout else 0,
        )

    @property
    def format(self) -> Format | None:
        return texture_format(self.components, self.data_types[0], self.srgb)

    @property
    def plausible(self) -> bool:
        """True when the entry looks like a real block-linear or pitch header (pools hold stale bytes)."""
        return (
            (self.header_version == HEADER_BLOCKLINEAR or self.header_version == HEADER_PITCH and self.pitch != 0)
            and self.format is not None
            and self.address != 0
            and self.block_width_log2 == 0
            and self.block_height_log2 <= 5
            and self.block_depth_log2 <= 5
            and self.texture_type <= TEX_CUBE_ARRAY
            and self.max_mip_level < 16
        )

    def desc(self) -> SurfaceDesc:
        """The surface the header names, with every mip level and layer."""
        fmt = self.format
        if fmt is None:
            raise ValueError(f"texture format {self.components:#x}/{self.data_types[0]} unknown")
        width, height, depth, layers = self.width, self.height, 1, 1
        t = self.texture_type
        if t in (TEX_1D, TEX_1D_ARRAY, TEX_1D_BUFFER):
            height = 1
        if t == TEX_3D:
            depth = self.depth_or_layers
        elif t in (TEX_1D_ARRAY, TEX_2D_ARRAY):
            layers = self.depth_or_layers
        elif t == TEX_CUBE:
            layers = 6
        elif t == TEX_CUBE_ARRAY:
            layers = 6 * self.depth_or_layers
        volume = t == TEX_3D
        if self.header_version == HEADER_PITCH:
            return SurfaceDesc(self.address, width, height, fmt, depth, layers, 1, pitch=self.pitch, volume=volume)
        return SurfaceDesc(
            self.address, width, height, fmt, depth, layers, self.max_mip_level + 1,
            self.block_height_log2, self.block_depth_log2, volume=volume,
        )  # fmt: skip


def _fixed(value: int, bits: int, frac: int, signed: bool) -> float:
    if signed and value >> (bits - 1):
        value -= 1 << bits
    return value / (1 << frac)


@dataclass(frozen=True)
class SamplerDesc:
    """A 32-byte sampler entry."""

    address_u: int  # 0 wrap, 1 mirror, 2 clamp to edge, 3 border, 4 clamp, 5-7 mirror once
    address_v: int
    address_p: int
    depth_compare: bool
    compare_func: int  # 0 never, 1 less, 2 equal, 3 lequal, 4 greater, 5 notequal, 6 gequal, 7 always
    srgb_conversion: bool
    max_anisotropy: int  # 0 1:1, 1 2:1, 2 4:1, 3 6:1, 4 8:1, 5 10:1, 6 12:1, 7 16:1
    mag_filter: int  # 1 point, 2 linear
    min_filter: int  # 1 point, 2 linear, 3 aniso
    mip_filter: int  # 1 none, 2 point, 3 linear
    lod_bias: float
    min_lod: float
    max_lod: float
    border_color: tuple[float, float, float, float]

    SIZE = 32

    @classmethod
    def parse(cls, data: bytes) -> SamplerDesc:
        if len(data) < cls.SIZE:
            raise ValueError(f"sampler needs {cls.SIZE} bytes, got {len(data)}")
        w = struct.unpack_from("<4I4f", data)
        return cls(
            address_u=_bits(w[0], 2, 0),
            address_v=_bits(w[0], 5, 3),
            address_p=_bits(w[0], 8, 6),
            depth_compare=bool(_bits(w[0], 9, 9)),
            compare_func=_bits(w[0], 12, 10),
            srgb_conversion=bool(_bits(w[0], 13, 13)),
            max_anisotropy=_bits(w[0], 22, 20),
            mag_filter=_bits(w[1], 2, 0),
            min_filter=_bits(w[1], 5, 4),
            mip_filter=_bits(w[1], 7, 6),
            lod_bias=_fixed(_bits(w[1], 24, 12), 13, 8, True),
            min_lod=_fixed(_bits(w[2], 11, 0), 12, 8, False),
            max_lod=_fixed(_bits(w[2], 23, 12), 12, 8, False),
            border_color=tuple(w[4:8]),
        )


# --- Block-linear layout --------------------------------------------------------------------


def gob_offset(x: int, y: int, legacy: bool = False) -> int:
    """Byte offset inside a GOB of byte column `x` (0-63) on row `y` (0-7).

    The default is the order of 2D colour surfaces on this console's GPU: each 128 bytes hold 16
    bytes by 4 rows, then the next 16 bytes of the same 4 rows. `legacy` gives the older GPU
    generation's order (Tegra X1), where each 64 bytes hold 16 bytes by 2 rows; see
    `legacy_gob` for the surfaces that use it here."""
    if legacy:
        return (x // 32) * 256 + (y % 8 // 2) * 64 + (x % 32 // 16) * 32 + (y % 2) * 16 + x % 16
    return (x // 32) * 256 + (y % 8 // 4) * 128 + (x % 32 // 16) * 64 + (y % 4) * 16 + x % 16


def legacy_gob(desc: SurfaceDesc) -> bool:
    """Whether the surface's GOBs use the older generation's byte order: 3D textures do (CPU-
    written 3D textures are continuous only in that order), and so, by assumption, do depth and
    stencil surfaces, as desktop drivers for this GPU generation keep them. The depth case is
    unproven: siicl has seen no depth surface that the GPU did not write itself."""
    return desc.is_3d or desc.format.depth


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def _shrink(log2: int, extent: int, gob_extent: int) -> int:
    while log2 > 0 and extent <= (1 << (log2 - 1)) * gob_extent:
        log2 -= 1
    return log2


@dataclass(frozen=True)
class Level:
    """One mip level of one layer: its extent in pixels and blocks, and its layout."""

    width: int
    height: int
    depth: int
    rows: int  # rows of compressed blocks (pixel rows for uncompressed formats)
    row_bytes: int  # bytes of one row, packed
    block_height_log2: int
    block_depth_log2: int
    gobs_x: int
    blocks_y: int
    blocks_z: int
    size: int


def level_info(desc: SurfaceDesc, level: int = 0) -> Level:
    fmt = desc.format
    width = max(1, desc.width >> level)
    height = max(1, desc.height >> level)
    depth = max(1, desc.depth >> level)
    rows = _ceil(height, fmt.block_h)
    row_bytes = _ceil(width, fmt.block_w) * fmt.bytes
    if not desc.block_linear:
        size = desc.pitch * rows * depth
        return Level(width, height, depth, rows, row_bytes, 0, 0, 0, 0, 0, size)
    bh = _shrink(desc.block_height_log2, rows, GOB_HEIGHT)
    bd = _shrink(desc.block_depth_log2, depth, 1)
    gobs_x = _ceil(row_bytes, GOB_WIDTH)
    blocks_y = _ceil(rows, GOB_HEIGHT << bh)
    blocks_z = _ceil(depth, 1 << bd)
    size = gobs_x * blocks_y * blocks_z * (GOB_SIZE << (bh + bd))
    return Level(width, height, depth, rows, row_bytes, bh, bd, gobs_x, blocks_y, blocks_z, size)


def layer_size(desc: SurfaceDesc, level: int = 0) -> int:
    """Bytes of mip level `level` of one layer."""
    return level_info(desc, level).size


def level_offset(desc: SurfaceDesc, level: int) -> int:
    """Byte offset of mip level `level` from the start of its layer."""
    return sum(layer_size(desc, n) for n in range(level))


def layer_stride(desc: SurfaceDesc) -> int:
    """Bytes from one layer to the next: all the levels, aligned to the block size of level 0."""
    if desc.array_pitch:
        return desc.array_pitch
    size = level_offset(desc, desc.levels)
    if not desc.block_linear or desc.layers == 1:
        return size
    base = level_info(desc, 0)
    align = GOB_SIZE << (base.block_height_log2 + base.block_depth_log2)
    return _ceil(size, align) * align


def surface_size(desc: SurfaceDesc) -> int:
    """Bytes the surface covers from its address: every layer and level."""
    if desc.layers == 1:
        return level_offset(desc, desc.levels)
    return layer_stride(desc) * (desc.layers - 1) + level_offset(desc, desc.levels)


def copy_rows(src, src_pitch: int, dst, dst_pitch: int, row_bytes: int, rows: int) -> None:
    """Copy `rows` rows of `row_bytes` between buffers with different row pitches."""
    s, d = memoryview(src), memoryview(dst)
    for y in range(rows):
        d[y * dst_pitch : y * dst_pitch + row_bytes] = s[y * src_pitch : y * src_pitch + row_bytes]


def _gob_runs(legacy: bool) -> list[tuple[int, int, int]]:
    """(row, linear byte column, GOB offset) of the 64 eight-byte pieces of a GOB."""
    return [(y, x, gob_offset(x, y, legacy)) for y in range(GOB_HEIGHT) for x in range(0, GOB_WIDTH, 8)]


_RUNS = {False: _gob_runs(False), True: _gob_runs(True)}


def _blocklinear(tiled: memoryview, padded: memoryview, lv: Level, to_linear: bool, legacy: bool = False) -> None:
    """Copy one level of one layer between block-linear bytes `tiled` and `padded`, a linear
    image whose rows are `gobs_x` GOBs wide and whose height covers whole blocks. Both views are
    cast to 8-byte items: each GOB row moves as 64 strided slices across the row of blocks."""
    bh, bd, gx = lv.block_height_log2, lv.block_depth_log2, lv.gobs_x
    pitch = gx * GOB_WIDTH
    block_q = (GOB_SIZE << (bh + bd)) // 8
    gob_rows = lv.blocks_y << bh
    rows_per_slice = gob_rows * GOB_HEIGHT
    span = block_q * (gx - 1) + 1
    lspan = 8 * (gx - 1) + 1
    for z in range(lv.depth):
        bz, zz = z >> bd, z & ((1 << bd) - 1)
        for gy in range(gob_rows):
            by, g = gy >> bh, gy & ((1 << bh) - 1)
            t_base = ((bz * lv.blocks_y + by) * gx * block_q) + ((zz << bh | g) * GOB_SIZE) // 8
            l_base = ((z * rows_per_slice + gy * GOB_HEIGHT) * pitch) // 8
            for row, x, off in _RUNS[legacy]:
                t = t_base + off // 8
                lin = l_base + (row * pitch + x) // 8
                if to_linear:
                    padded[lin : lin + lspan : 8] = tiled[t : t + span : block_q]
                else:
                    tiled[t : t + span : block_q] = padded[lin : lin + lspan : 8]


def _span(gobs_x: int, blocks_y: int, bh: int, bd: int) -> Level:
    rows = (blocks_y * GOB_HEIGHT) << bh
    size = gobs_x * blocks_y * (GOB_SIZE << (bh + bd))
    return Level(gobs_x * GOB_WIDTH, rows, 1 << bd, rows, gobs_x * GOB_WIDTH, bh, bd, gobs_x, blocks_y, 1, size)


def untile(tiled: bytes, gobs_x: int, blocks_y: int, bh: int, bd: int, legacy: bool = False) -> bytearray:
    """`blocks_y` rows of whole blocks (`gobs_x` blocks wide, `1 << bh` GOBs high and `1 << bd`
    deep) as a linear image `gobs_x * 64` bytes wide and `blocks_y * 8 << bh` rows high per depth
    slice, slice after slice: the bytes a sub-rectangle copy reads or modifies. `legacy` chooses
    the older GOB order (see `gob_offset`)."""
    lv = _span(gobs_x, blocks_y, bh, bd)
    if len(tiled) != lv.size:
        raise ValueError(f"{len(tiled)} block-linear bytes, {blocks_y} rows of blocks need {lv.size}")
    padded = bytearray(lv.size)
    _blocklinear(memoryview(bytes(tiled)).cast("Q"), memoryview(padded).cast("Q"), lv, True, legacy)
    return padded


def tile(padded: bytes, gobs_x: int, blocks_y: int, bh: int, bd: int, legacy: bool = False) -> bytearray:
    """The reverse of `untile`: the linear image back as rows of blocks."""
    lv = _span(gobs_x, blocks_y, bh, bd)
    if len(padded) != lv.size:
        raise ValueError(f"{len(padded)} linear bytes, {blocks_y} rows of blocks need {lv.size}")
    tiled = bytearray(lv.size)
    _blocklinear(memoryview(tiled).cast("Q"), memoryview(bytes(padded)).cast("Q"), lv, False, legacy)
    return tiled


def _padded_pitch(lv: Level) -> tuple[int, int]:
    return lv.gobs_x * GOB_WIDTH, (lv.blocks_y * GOB_HEIGHT) << lv.block_height_log2


def deswizzle(data: bytes, desc: SurfaceDesc, level: int = 0) -> bytes:
    """Mip level `level` of every layer as packed linear rows (layer, then depth slice, then row).
    `data` holds the surface from its address; missing bytes at the end read as zero."""
    lv = level_info(desc, level)
    stride, offset = layer_stride(desc), level_offset(desc, level)
    packed = lv.row_bytes * lv.rows * lv.depth
    out = bytearray(packed * desc.layers)
    pitch, rows_per_slice = _padded_pitch(lv)
    for layer in range(desc.layers):
        start = layer * stride + offset
        chunk = bytes(data[start : start + lv.size])
        if len(chunk) < lv.size:
            chunk += bytes(lv.size - len(chunk))
        dst = memoryview(out)[layer * packed : (layer + 1) * packed]
        if not desc.block_linear:
            copy_rows(chunk, desc.pitch, dst, lv.row_bytes, lv.row_bytes, lv.rows * lv.depth)
            continue
        padded = bytearray(pitch * rows_per_slice * lv.depth)
        _blocklinear(memoryview(chunk).cast("Q"), memoryview(padded).cast("Q"), lv, True, legacy_gob(desc))
        for z in range(lv.depth):
            copy_rows(
                memoryview(padded)[z * pitch * rows_per_slice :], pitch,
                dst[z * lv.row_bytes * lv.rows :], lv.row_bytes, lv.row_bytes, lv.rows,
            )  # fmt: skip
    return bytes(out)


def swizzle(linear: bytes, desc: SurfaceDesc, level: int = 0, out: bytearray | None = None) -> bytearray:
    """Store packed linear rows of mip level `level` of every layer (the layout `deswizzle`
    returns) into `out`, the surface's bytes from its address (a new zeroed buffer of
    `surface_size` bytes by default), and return it."""
    lv = level_info(desc, level)
    stride, offset = layer_stride(desc), level_offset(desc, level)
    packed = lv.row_bytes * lv.rows * lv.depth
    if len(linear) < packed * desc.layers:
        raise ValueError(f"{len(linear)} linear bytes, level needs {packed * desc.layers}")
    if out is None:
        out = bytearray(surface_size(desc))
    pitch, rows_per_slice = _padded_pitch(lv)
    src_all = memoryview(linear)
    for layer in range(desc.layers):
        start = layer * stride + offset
        src = src_all[layer * packed : (layer + 1) * packed]
        if not desc.block_linear:
            dst = memoryview(out)[start : start + lv.size]
            copy_rows(src, lv.row_bytes, dst, desc.pitch, lv.row_bytes, lv.rows * lv.depth)
            continue
        padded = bytearray(pitch * rows_per_slice * lv.depth)
        for z in range(lv.depth):
            copy_rows(
                src[z * lv.row_bytes * lv.rows :], lv.row_bytes,
                memoryview(padded)[z * pitch * rows_per_slice :], pitch, lv.row_bytes, lv.rows,
            )  # fmt: skip
        tiled = bytearray(lv.size)
        _blocklinear(memoryview(tiled).cast("Q"), memoryview(padded).cast("Q"), lv, False, legacy_gob(desc))
        out[start : start + lv.size] = tiled
    return out
