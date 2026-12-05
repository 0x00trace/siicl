//! GPU surfaces: formats, render target and texture descriptions, and the block-linear layout.
//!
//! Field positions come from NVIDIA's open class headers (clc797.h for the 3D class registers,
//! clb197tex.h and cl9097tex.h for texture headers and samplers; MIT).
//!
//! Block-linear memory is made of GOBs (groups of bytes): 64 bytes wide by 8 rows, 512 bytes. Inside
//! a GOB of a 2D colour surface on this console's GPU the byte at (x, y) is at
//!
//! ```text
//! (x // 32) * 256 + (y % 8 // 4) * 128 + (x % 32 // 16) * 64 + (y % 4) * 16 + x % 16
//! ```
//!
//! (32-byte sectors of 16 bytes by 2 rows... see `gob_offset`). The older GPU generation (Tegra X1)
//! used another order, which this GPU keeps for 3D textures:
//!
//! ```text
//! (x // 32) * 256 + (y % 8 // 2) * 64 + (x % 32 // 16) * 32 + (y % 2) * 16 + x % 16
//! ```
//!
//! The two differ only in swapping offset bits 5 and 6 (x bit 4 and y bit 1). Either way the GOB
//! is 32 runs of 16 bytes. GOBs make blocks one GOB wide, 2**block_height GOBs tall and
//! 2**block_depth GOBs deep (the GOBs of a block go down first, then into depth). Blocks follow each
//! other along a row of the surface, then down, then into depth. Each mip level shrinks the block
//! height and depth while the level fits in half of them, level 0 included; the levels of a layer
//! follow each other, and layers are aligned to the block size of level 0.
//!
//! This is the Rust port of `siicl.surfaces`. What Python raises as `ValueError` is an `Err` with
//! the same text here.

use std::ops::Range;

pub const GOB_WIDTH: usize = 64;
pub const GOB_HEIGHT: usize = 8;
pub const GOB_SIZE: usize = GOB_WIDTH * GOB_HEIGHT;

// --- Formats ---------------------------------------------------------------------------------

/// A surface format: its name, the Vulkan format (`VkFormat` number) that holds it, and the bytes
/// of one texel, or of one compressed block of `block_w` by `block_h` texels. `depth` marks depth
/// and stencil formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Format {
    pub name: &'static str,
    pub vk: u32,
    pub bytes: usize,
    pub block_w: usize,
    pub block_h: usize,
    pub depth: bool,
}

impl Format {
    pub const fn new(name: &'static str, vk: u32, bytes: usize) -> Self {
        Self::block(name, vk, bytes, 1, 1, false)
    }

    pub const fn block(
        name: &'static str,
        vk: u32,
        bytes: usize,
        block_w: usize,
        block_h: usize,
        depth: bool,
    ) -> Self {
        Self {
            name,
            vk,
            bytes,
            block_w,
            block_h,
            depth,
        }
    }

    /// True for block-compressed formats.
    pub const fn compressed(&self) -> bool {
        self.block_w > 1 || self.block_h > 1
    }
}

// Vulkan format numbers the tables use.
pub const VK_R8_UNORM: u32 = 9;
pub const VK_R8_SNORM: u32 = 10;
pub const VK_R8_UINT: u32 = 13;
pub const VK_R8_SINT: u32 = 14;
pub const VK_R8_SRGB: u32 = 15;
pub const VK_R8G8_UNORM: u32 = 16;
pub const VK_R8G8_SNORM: u32 = 17;
pub const VK_R8G8_UINT: u32 = 20;
pub const VK_R8G8_SINT: u32 = 21;
pub const VK_R8G8B8A8_UNORM: u32 = 37;
pub const VK_R8G8B8A8_SNORM: u32 = 38;
pub const VK_R8G8B8A8_UINT: u32 = 41;
pub const VK_R8G8B8A8_SINT: u32 = 42;
pub const VK_R8G8B8A8_SRGB: u32 = 43;
pub const VK_B8G8R8A8_UNORM: u32 = 44;
pub const VK_B8G8R8A8_SRGB: u32 = 50;
pub const VK_A2B10G10R10_UNORM_PACK32: u32 = 64;
pub const VK_A2B10G10R10_UINT_PACK32: u32 = 68;
pub const VK_R16_UNORM: u32 = 70;
pub const VK_R16_SNORM: u32 = 71;
pub const VK_R16_UINT: u32 = 74;
pub const VK_R16_SINT: u32 = 75;
pub const VK_R16_SFLOAT: u32 = 76;
pub const VK_R16G16_UNORM: u32 = 77;
pub const VK_R16G16_SNORM: u32 = 78;
pub const VK_R16G16_UINT: u32 = 81;
pub const VK_R16G16_SINT: u32 = 82;
pub const VK_R16G16_SFLOAT: u32 = 83;
pub const VK_R16G16B16A16_UNORM: u32 = 91;
pub const VK_R16G16B16A16_SNORM: u32 = 92;
pub const VK_R16G16B16A16_UINT: u32 = 95;
pub const VK_R16G16B16A16_SINT: u32 = 96;
pub const VK_R16G16B16A16_SFLOAT: u32 = 97;
pub const VK_R32_UINT: u32 = 98;
pub const VK_R32_SINT: u32 = 99;
pub const VK_R32_SFLOAT: u32 = 100;
pub const VK_R32G32_UINT: u32 = 101;
pub const VK_R32G32_SINT: u32 = 102;
pub const VK_R32G32_SFLOAT: u32 = 103;
pub const VK_R32G32B32A32_UINT: u32 = 107;
pub const VK_R32G32B32A32_SINT: u32 = 108;
pub const VK_R32G32B32A32_SFLOAT: u32 = 109;
pub const VK_B10G11R11_UFLOAT_PACK32: u32 = 122;
pub const VK_E5B9G9R9_UFLOAT_PACK32: u32 = 123;
pub const VK_D16_UNORM: u32 = 124;
pub const VK_X8_D24_UNORM_PACK32: u32 = 125;
pub const VK_D32_SFLOAT: u32 = 126;
pub const VK_S8_UINT: u32 = 127;
pub const VK_D24_UNORM_S8_UINT: u32 = 129;
pub const VK_D32_SFLOAT_S8_UINT: u32 = 130;
pub const VK_BC1_RGBA_UNORM: u32 = 133;
pub const VK_BC1_RGBA_SRGB: u32 = 134;
pub const VK_BC2_UNORM: u32 = 135;
pub const VK_BC2_SRGB: u32 = 136;
pub const VK_BC3_UNORM: u32 = 137;
pub const VK_BC3_SRGB: u32 = 138;
pub const VK_BC4_UNORM: u32 = 139;
pub const VK_BC4_SNORM: u32 = 140;
pub const VK_BC5_UNORM: u32 = 141;
pub const VK_BC5_SNORM: u32 = 142;
pub const VK_BC6H_UFLOAT: u32 = 143;
pub const VK_BC6H_SFLOAT: u32 = 144;
pub const VK_BC7_UNORM: u32 = 145;
pub const VK_BC7_SRGB: u32 = 146;
pub const VK_ASTC_4X4_UNORM: u32 = 157;

/// Colour target formats (the `FORMAT` register of a colour target).
pub const COLOR_TARGET_FORMATS: &[(u32, Format)] = &[
    (
        0xC0,
        Format::new("RF32_GF32_BF32_AF32", VK_R32G32B32A32_SFLOAT, 16),
    ),
    (
        0xC1,
        Format::new("RS32_GS32_BS32_AS32", VK_R32G32B32A32_SINT, 16),
    ),
    (
        0xC2,
        Format::new("RU32_GU32_BU32_AU32", VK_R32G32B32A32_UINT, 16),
    ),
    (
        0xC3,
        Format::new("RF32_GF32_BF32_X32", VK_R32G32B32A32_SFLOAT, 16),
    ),
    (
        0xC4,
        Format::new("RS32_GS32_BS32_X32", VK_R32G32B32A32_SINT, 16),
    ),
    (
        0xC5,
        Format::new("RU32_GU32_BU32_X32", VK_R32G32B32A32_UINT, 16),
    ),
    (
        0xC6,
        Format::new("R16_G16_B16_A16", VK_R16G16B16A16_UNORM, 8),
    ),
    (
        0xC7,
        Format::new("RN16_GN16_BN16_AN16", VK_R16G16B16A16_SNORM, 8),
    ),
    (
        0xC8,
        Format::new("RS16_GS16_BS16_AS16", VK_R16G16B16A16_SINT, 8),
    ),
    (
        0xC9,
        Format::new("RU16_GU16_BU16_AU16", VK_R16G16B16A16_UINT, 8),
    ),
    (
        0xCA,
        Format::new("RF16_GF16_BF16_AF16", VK_R16G16B16A16_SFLOAT, 8),
    ),
    (0xCB, Format::new("RF32_GF32", VK_R32G32_SFLOAT, 8)),
    (0xCC, Format::new("RS32_GS32", VK_R32G32_SINT, 8)),
    (0xCD, Format::new("RU32_GU32", VK_R32G32_UINT, 8)),
    (
        0xCE,
        Format::new("RF16_GF16_BF16_X16", VK_R16G16B16A16_SFLOAT, 8),
    ),
    (0xCF, Format::new("A8R8G8B8", VK_B8G8R8A8_UNORM, 4)),
    (0xD0, Format::new("A8RL8GL8BL8", VK_B8G8R8A8_SRGB, 4)),
    (
        0xD1,
        Format::new("A2B10G10R10", VK_A2B10G10R10_UNORM_PACK32, 4),
    ),
    (
        0xD2,
        Format::new("AU2BU10GU10RU10", VK_A2B10G10R10_UINT_PACK32, 4),
    ),
    (0xD5, Format::new("A8B8G8R8", VK_R8G8B8A8_UNORM, 4)),
    (0xD6, Format::new("A8BL8GL8RL8", VK_R8G8B8A8_SRGB, 4)),
    (0xD7, Format::new("AN8BN8GN8RN8", VK_R8G8B8A8_SNORM, 4)),
    (0xD8, Format::new("AS8BS8GS8RS8", VK_R8G8B8A8_SINT, 4)),
    (0xD9, Format::new("AU8BU8GU8RU8", VK_R8G8B8A8_UINT, 4)),
    (0xDA, Format::new("R16_G16", VK_R16G16_UNORM, 4)),
    (0xDB, Format::new("RN16_GN16", VK_R16G16_SNORM, 4)),
    (0xDC, Format::new("RS16_GS16", VK_R16G16_SINT, 4)),
    (0xDD, Format::new("RU16_GU16", VK_R16G16_UINT, 4)),
    (0xDE, Format::new("RF16_GF16", VK_R16G16_SFLOAT, 4)),
    (
        0xE0,
        Format::new("BF10GF11RF11", VK_B10G11R11_UFLOAT_PACK32, 4),
    ),
    (0xE3, Format::new("RS32", VK_R32_SINT, 4)),
    (0xE4, Format::new("RU32", VK_R32_UINT, 4)),
    (0xE5, Format::new("RF32", VK_R32_SFLOAT, 4)),
    (0xE6, Format::new("X8R8G8B8", VK_B8G8R8A8_UNORM, 4)),
    (0xE7, Format::new("X8RL8GL8BL8", VK_B8G8R8A8_SRGB, 4)),
    (0xEA, Format::new("G8R8", VK_R8G8_UNORM, 2)),
    (0xEB, Format::new("GN8RN8", VK_R8G8_SNORM, 2)),
    (0xEC, Format::new("GS8RS8", VK_R8G8_SINT, 2)),
    (0xED, Format::new("GU8RU8", VK_R8G8_UINT, 2)),
    (0xEE, Format::new("R16", VK_R16_UNORM, 2)),
    (0xEF, Format::new("RN16", VK_R16_SNORM, 2)),
    (0xF0, Format::new("RS16", VK_R16_SINT, 2)),
    (0xF1, Format::new("RU16", VK_R16_UINT, 2)),
    (0xF2, Format::new("RF16", VK_R16_SFLOAT, 2)),
    (0xF3, Format::new("R8", VK_R8_UNORM, 1)),
    (0xF4, Format::new("RN8", VK_R8_SNORM, 1)),
    (0xF5, Format::new("RS8", VK_R8_SINT, 1)),
    (0xF6, Format::new("RU8", VK_R8_UINT, 1)),
    (0xF9, Format::new("X8B8G8R8", VK_R8G8B8A8_UNORM, 4)),
    (0xFA, Format::new("X8BL8GL8RL8", VK_R8G8B8A8_SRGB, 4)),
];

/// Depth target formats (`ZT_FORMAT`).
pub const DEPTH_TARGET_FORMATS: &[(u32, Format)] = &[
    (0x0A, Format::block("ZF32", VK_D32_SFLOAT, 4, 1, 1, true)),
    (0x13, Format::block("Z16", VK_D16_UNORM, 2, 1, 1, true)),
    (
        0x14,
        Format::block("Z24S8", VK_D24_UNORM_S8_UINT, 4, 1, 1, true),
    ),
    (
        0x15,
        Format::block("X8Z24", VK_X8_D24_UNORM_PACK32, 4, 1, 1, true),
    ),
    (
        0x16,
        Format::block("S8Z24", VK_D24_UNORM_S8_UINT, 4, 1, 1, true),
    ),
    (0x17, Format::block("S8", VK_S8_UINT, 1, 1, 1, true)),
    (
        0x19,
        Format::block("ZF32_X24S8", VK_D32_SFLOAT_S8_UINT, 8, 1, 1, true),
    ),
];

// Texture header component data types (R_DATA_TYPE and the others).
pub const SNORM: u32 = 1;
pub const UNORM: u32 = 2;
pub const SINT: u32 = 3;
pub const UINT: u32 = 4;
pub const SNORM_FORCE_FP16: u32 = 5;
pub const UNORM_FORCE_FP16: u32 = 6;
pub const FLOAT: u32 = 7;

/// The component sizes a texture header names (`COMPONENTS_SIZES`), with the Vulkan format of
/// each data type they come in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureFormat {
    pub name: &'static str,
    pub bytes: usize,
    /// (data type, Vulkan format, format name) in the reference table's order: the first one is
    /// the one a depth format, or sizes that come in one type only, take whatever the header says.
    pub types: &'static [(u32, u32, &'static str)],
    /// The sRGB Vulkan format of the UNORM type, 0 for none.
    pub srgb: u32,
    pub srgb_name: &'static str,
    pub block_w: usize,
    pub block_h: usize,
    pub depth: bool,
}

/// Texture header formats (COMPONENTS_SIZES).
pub const TEXTURE_FORMATS: &[(u32, TextureFormat)] = &[
    (
        0x01,
        TextureFormat {
            name: "R32_G32_B32_A32",
            bytes: 16,
            types: &[
                (FLOAT, VK_R32G32B32A32_SFLOAT, "R32_G32_B32_A32_FLOAT"),
                (UINT, VK_R32G32B32A32_UINT, "R32_G32_B32_A32_UINT"),
                (SINT, VK_R32G32B32A32_SINT, "R32_G32_B32_A32_SINT"),
            ],
            srgb: 0,
            srgb_name: "R32_G32_B32_A32_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x03,
        TextureFormat {
            name: "R16_G16_B16_A16",
            bytes: 8,
            types: &[
                (UNORM, VK_R16G16B16A16_UNORM, "R16_G16_B16_A16_UNORM"),
                (SNORM, VK_R16G16B16A16_SNORM, "R16_G16_B16_A16_SNORM"),
                (UINT, VK_R16G16B16A16_UINT, "R16_G16_B16_A16_UINT"),
                (SINT, VK_R16G16B16A16_SINT, "R16_G16_B16_A16_SINT"),
                (FLOAT, VK_R16G16B16A16_SFLOAT, "R16_G16_B16_A16_FLOAT"),
            ],
            srgb: 0,
            srgb_name: "R16_G16_B16_A16_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x04,
        TextureFormat {
            name: "R32_G32",
            bytes: 8,
            types: &[
                (FLOAT, VK_R32G32_SFLOAT, "R32_G32_FLOAT"),
                (UINT, VK_R32G32_UINT, "R32_G32_UINT"),
                (SINT, VK_R32G32_SINT, "R32_G32_SINT"),
            ],
            srgb: 0,
            srgb_name: "R32_G32_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x05,
        TextureFormat {
            name: "R32_B24G8",
            bytes: 8,
            types: &[(FLOAT, VK_D32_SFLOAT_S8_UINT, "R32_B24G8_FLOAT")],
            srgb: 0,
            srgb_name: "R32_B24G8_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x08,
        TextureFormat {
            name: "A8B8G8R8",
            bytes: 4,
            types: &[
                (UNORM, VK_R8G8B8A8_UNORM, "A8B8G8R8_UNORM"),
                (SNORM, VK_R8G8B8A8_SNORM, "A8B8G8R8_SNORM"),
                (UINT, VK_R8G8B8A8_UINT, "A8B8G8R8_UINT"),
                (SINT, VK_R8G8B8A8_SINT, "A8B8G8R8_SINT"),
            ],
            srgb: VK_R8G8B8A8_SRGB,
            srgb_name: "A8B8G8R8_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x09,
        TextureFormat {
            name: "A2B10G10R10",
            bytes: 4,
            types: &[
                (UNORM, VK_A2B10G10R10_UNORM_PACK32, "A2B10G10R10_UNORM"),
                (UINT, VK_A2B10G10R10_UINT_PACK32, "A2B10G10R10_UINT"),
            ],
            srgb: 0,
            srgb_name: "A2B10G10R10_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x0C,
        TextureFormat {
            name: "R16_G16",
            bytes: 4,
            types: &[
                (UNORM, VK_R16G16_UNORM, "R16_G16_UNORM"),
                (SNORM, VK_R16G16_SNORM, "R16_G16_SNORM"),
                (UINT, VK_R16G16_UINT, "R16_G16_UINT"),
                (SINT, VK_R16G16_SINT, "R16_G16_SINT"),
                (FLOAT, VK_R16G16_SFLOAT, "R16_G16_FLOAT"),
            ],
            srgb: 0,
            srgb_name: "R16_G16_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x0F,
        TextureFormat {
            name: "R32",
            bytes: 4,
            types: &[
                (FLOAT, VK_R32_SFLOAT, "R32_FLOAT"),
                (UINT, VK_R32_UINT, "R32_UINT"),
                (SINT, VK_R32_SINT, "R32_SINT"),
            ],
            srgb: 0,
            srgb_name: "R32_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x10,
        TextureFormat {
            name: "BC6H_SF16",
            bytes: 16,
            types: &[(FLOAT, VK_BC6H_SFLOAT, "BC6H_SF16_FLOAT")],
            srgb: 0,
            srgb_name: "BC6H_SF16_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x11,
        TextureFormat {
            name: "BC6H_UF16",
            bytes: 16,
            types: &[(FLOAT, VK_BC6H_UFLOAT, "BC6H_UF16_FLOAT")],
            srgb: 0,
            srgb_name: "BC6H_UF16_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x17,
        TextureFormat {
            name: "BC7U",
            bytes: 16,
            types: &[(UNORM, VK_BC7_UNORM, "BC7U_UNORM")],
            srgb: VK_BC7_SRGB,
            srgb_name: "BC7U_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x18,
        TextureFormat {
            name: "G8R8",
            bytes: 2,
            types: &[
                (UNORM, VK_R8G8_UNORM, "G8R8_UNORM"),
                (SNORM, VK_R8G8_SNORM, "G8R8_SNORM"),
                (UINT, VK_R8G8_UINT, "G8R8_UINT"),
                (SINT, VK_R8G8_SINT, "G8R8_SINT"),
            ],
            srgb: 0,
            srgb_name: "G8R8_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x1B,
        TextureFormat {
            name: "R16",
            bytes: 2,
            types: &[
                (UNORM, VK_R16_UNORM, "R16_UNORM"),
                (SNORM, VK_R16_SNORM, "R16_SNORM"),
                (UINT, VK_R16_UINT, "R16_UINT"),
                (SINT, VK_R16_SINT, "R16_SINT"),
                (FLOAT, VK_R16_SFLOAT, "R16_FLOAT"),
            ],
            srgb: 0,
            srgb_name: "R16_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x1D,
        TextureFormat {
            name: "R8",
            bytes: 1,
            types: &[
                (UNORM, VK_R8_UNORM, "R8_UNORM"),
                (SNORM, VK_R8_SNORM, "R8_SNORM"),
                (UINT, VK_R8_UINT, "R8_UINT"),
                (SINT, VK_R8_SINT, "R8_SINT"),
            ],
            srgb: VK_R8_SRGB,
            srgb_name: "R8_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x20,
        TextureFormat {
            name: "E5B9G9R9_SHAREDEXP",
            bytes: 4,
            types: &[(FLOAT, VK_E5B9G9R9_UFLOAT_PACK32, "E5B9G9R9_SHAREDEXP_FLOAT")],
            srgb: 0,
            srgb_name: "E5B9G9R9_SHAREDEXP_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x21,
        TextureFormat {
            name: "BF10GF11RF11",
            bytes: 4,
            types: &[(FLOAT, VK_B10G11R11_UFLOAT_PACK32, "BF10GF11RF11_FLOAT")],
            srgb: 0,
            srgb_name: "BF10GF11RF11_SRGB",
            block_w: 1,
            block_h: 1,
            depth: false,
        },
    ),
    (
        0x24,
        TextureFormat {
            name: "DXT1",
            bytes: 8,
            types: &[(UNORM, VK_BC1_RGBA_UNORM, "DXT1_UNORM")],
            srgb: VK_BC1_RGBA_SRGB,
            srgb_name: "DXT1_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x25,
        TextureFormat {
            name: "DXT23",
            bytes: 16,
            types: &[(UNORM, VK_BC2_UNORM, "DXT23_UNORM")],
            srgb: VK_BC2_SRGB,
            srgb_name: "DXT23_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x26,
        TextureFormat {
            name: "DXT45",
            bytes: 16,
            types: &[(UNORM, VK_BC3_UNORM, "DXT45_UNORM")],
            srgb: VK_BC3_SRGB,
            srgb_name: "DXT45_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x27,
        TextureFormat {
            name: "DXN1",
            bytes: 8,
            types: &[
                (UNORM, VK_BC4_UNORM, "DXN1_UNORM"),
                (SNORM, VK_BC4_SNORM, "DXN1_SNORM"),
            ],
            srgb: 0,
            srgb_name: "DXN1_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x28,
        TextureFormat {
            name: "DXN2",
            bytes: 16,
            types: &[
                (UNORM, VK_BC5_UNORM, "DXN2_UNORM"),
                (SNORM, VK_BC5_SNORM, "DXN2_SNORM"),
            ],
            srgb: 0,
            srgb_name: "DXN2_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x29,
        TextureFormat {
            name: "Z24S8",
            bytes: 4,
            types: &[
                (UNORM, VK_D24_UNORM_S8_UINT, "Z24S8_UNORM"),
                (UINT, VK_D24_UNORM_S8_UINT, "Z24S8_UINT"),
            ],
            srgb: 0,
            srgb_name: "Z24S8_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x2A,
        TextureFormat {
            name: "X8Z24",
            bytes: 4,
            types: &[(UNORM, VK_X8_D24_UNORM_PACK32, "X8Z24_UNORM")],
            srgb: 0,
            srgb_name: "X8Z24_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x2B,
        TextureFormat {
            name: "S8Z24",
            bytes: 4,
            types: &[
                (UNORM, VK_D24_UNORM_S8_UINT, "S8Z24_UNORM"),
                (UINT, VK_D24_UNORM_S8_UINT, "S8Z24_UINT"),
            ],
            srgb: 0,
            srgb_name: "S8Z24_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x2F,
        TextureFormat {
            name: "ZF32",
            bytes: 4,
            types: &[(FLOAT, VK_D32_SFLOAT, "ZF32_FLOAT")],
            srgb: 0,
            srgb_name: "ZF32_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x30,
        TextureFormat {
            name: "ZF32_X24S8",
            bytes: 8,
            types: &[(FLOAT, VK_D32_SFLOAT_S8_UINT, "ZF32_X24S8_FLOAT")],
            srgb: 0,
            srgb_name: "ZF32_X24S8_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x3A,
        TextureFormat {
            name: "Z16",
            bytes: 2,
            types: &[(UNORM, VK_D16_UNORM, "Z16_UNORM")],
            srgb: 0,
            srgb_name: "Z16_SRGB",
            block_w: 1,
            block_h: 1,
            depth: true,
        },
    ),
    (
        0x40,
        TextureFormat {
            name: "ASTC_2D_4X4",
            bytes: 16,
            types: &[(UNORM, VK_ASTC_4X4_UNORM, "ASTC_2D_4X4_UNORM")],
            srgb: 158,
            srgb_name: "ASTC_2D_4X4_SRGB",
            block_w: 4,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x50,
        TextureFormat {
            name: "ASTC_2D_5X4",
            bytes: 16,
            types: &[(UNORM, 159, "ASTC_2D_5X4_UNORM")],
            srgb: 160,
            srgb_name: "ASTC_2D_5X4_SRGB",
            block_w: 5,
            block_h: 4,
            depth: false,
        },
    ),
    (
        0x41,
        TextureFormat {
            name: "ASTC_2D_5X5",
            bytes: 16,
            types: &[(UNORM, 161, "ASTC_2D_5X5_UNORM")],
            srgb: 162,
            srgb_name: "ASTC_2D_5X5_SRGB",
            block_w: 5,
            block_h: 5,
            depth: false,
        },
    ),
    (
        0x51,
        TextureFormat {
            name: "ASTC_2D_6X5",
            bytes: 16,
            types: &[(UNORM, 163, "ASTC_2D_6X5_UNORM")],
            srgb: 164,
            srgb_name: "ASTC_2D_6X5_SRGB",
            block_w: 6,
            block_h: 5,
            depth: false,
        },
    ),
    (
        0x42,
        TextureFormat {
            name: "ASTC_2D_6X6",
            bytes: 16,
            types: &[(UNORM, 165, "ASTC_2D_6X6_UNORM")],
            srgb: 166,
            srgb_name: "ASTC_2D_6X6_SRGB",
            block_w: 6,
            block_h: 6,
            depth: false,
        },
    ),
    (
        0x55,
        TextureFormat {
            name: "ASTC_2D_8X5",
            bytes: 16,
            types: &[(UNORM, 167, "ASTC_2D_8X5_UNORM")],
            srgb: 168,
            srgb_name: "ASTC_2D_8X5_SRGB",
            block_w: 8,
            block_h: 5,
            depth: false,
        },
    ),
    (
        0x52,
        TextureFormat {
            name: "ASTC_2D_8X6",
            bytes: 16,
            types: &[(UNORM, 169, "ASTC_2D_8X6_UNORM")],
            srgb: 170,
            srgb_name: "ASTC_2D_8X6_SRGB",
            block_w: 8,
            block_h: 6,
            depth: false,
        },
    ),
    (
        0x44,
        TextureFormat {
            name: "ASTC_2D_8X8",
            bytes: 16,
            types: &[(UNORM, 171, "ASTC_2D_8X8_UNORM")],
            srgb: 172,
            srgb_name: "ASTC_2D_8X8_SRGB",
            block_w: 8,
            block_h: 8,
            depth: false,
        },
    ),
    (
        0x56,
        TextureFormat {
            name: "ASTC_2D_10X5",
            bytes: 16,
            types: &[(UNORM, 173, "ASTC_2D_10X5_UNORM")],
            srgb: 174,
            srgb_name: "ASTC_2D_10X5_SRGB",
            block_w: 10,
            block_h: 5,
            depth: false,
        },
    ),
    (
        0x57,
        TextureFormat {
            name: "ASTC_2D_10X6",
            bytes: 16,
            types: &[(UNORM, 175, "ASTC_2D_10X6_UNORM")],
            srgb: 176,
            srgb_name: "ASTC_2D_10X6_SRGB",
            block_w: 10,
            block_h: 6,
            depth: false,
        },
    ),
    (
        0x53,
        TextureFormat {
            name: "ASTC_2D_10X8",
            bytes: 16,
            types: &[(UNORM, 177, "ASTC_2D_10X8_UNORM")],
            srgb: 178,
            srgb_name: "ASTC_2D_10X8_SRGB",
            block_w: 10,
            block_h: 8,
            depth: false,
        },
    ),
    (
        0x45,
        TextureFormat {
            name: "ASTC_2D_10X10",
            bytes: 16,
            types: &[(UNORM, 179, "ASTC_2D_10X10_UNORM")],
            srgb: 180,
            srgb_name: "ASTC_2D_10X10_SRGB",
            block_w: 10,
            block_h: 10,
            depth: false,
        },
    ),
    (
        0x54,
        TextureFormat {
            name: "ASTC_2D_12X10",
            bytes: 16,
            types: &[(UNORM, 181, "ASTC_2D_12X10_UNORM")],
            srgb: 182,
            srgb_name: "ASTC_2D_12X10_SRGB",
            block_w: 12,
            block_h: 10,
            depth: false,
        },
    ),
    (
        0x46,
        TextureFormat {
            name: "ASTC_2D_12X12",
            bytes: 16,
            types: &[(UNORM, 183, "ASTC_2D_12X12_UNORM")],
            srgb: 184,
            srgb_name: "ASTC_2D_12X12_SRGB",
            block_w: 12,
            block_h: 12,
            depth: false,
        },
    ),
];

static COLOR_BY_CODE: [Option<Format>; 256] = {
    let mut table = [None; 256];
    let mut i = 0;
    while i < COLOR_TARGET_FORMATS.len() {
        let (code, format) = COLOR_TARGET_FORMATS[i];
        table[code as usize] = Some(format);
        i += 1;
    }
    table
};

static DEPTH_BY_CODE: [Option<Format>; 32] = {
    let mut table = [None; 32];
    let mut i = 0;
    while i < DEPTH_TARGET_FORMATS.len() {
        let (code, format) = DEPTH_TARGET_FORMATS[i];
        table[code as usize] = Some(format);
        i += 1;
    }
    table
};

/// Index into `TEXTURE_FORMATS` by components code, 0xFF for none.
static TEXTURE_BY_CODE: [u8; 128] = {
    let mut table = [0xFF; 128];
    let mut i = 0;
    while i < TEXTURE_FORMATS.len() {
        table[TEXTURE_FORMATS[i].0 as usize] = i as u8;
        i += 1;
    }
    table
};

/// The colour target format of a `FORMAT` register value, None when disabled or unknown.
pub fn color_target_format(code: u32) -> Option<Format> {
    COLOR_BY_CODE.get(code as usize).copied().flatten()
}

/// The depth target format of a `ZT_FORMAT` value.
pub fn depth_target_format(code: u32) -> Option<Format> {
    DEPTH_BY_CODE.get(code as usize).copied().flatten()
}

/// The component sizes of a texture header's components code.
pub fn texture_components(code: u32) -> Option<&'static TextureFormat> {
    match TEXTURE_BY_CODE.get(code as usize) {
        Some(&i) if i != 0xFF => Some(&TEXTURE_FORMATS[i as usize].1),
        _ => None,
    }
}

/// The format a texture header names: its component sizes, the data type of its R component
/// and its sRGB bit. Depth formats take their only type whatever the header says. None when
/// the table has no such combination.
pub fn texture_format(components: u32, data_type: u32, srgb: bool) -> Option<Format> {
    let tf = texture_components(components)?;
    let data_type = match data_type {
        SNORM_FORCE_FP16 | UNORM_FORCE_FP16 => data_type - 4,
        _ => data_type,
    };
    let &(data_type, vk, name) = match tf.types.iter().find(|t| t.0 == data_type) {
        Some(found) => found,
        None if tf.depth || tf.types.len() == 1 => tf.types.first()?,
        None => return None,
    };
    let (vk, name) = if srgb && data_type == UNORM && tf.srgb != 0 {
        (tf.srgb, tf.srgb_name)
    } else {
        (vk, name)
    };
    Some(Format::block(
        name, vk, tf.bytes, tf.block_w, tf.block_h, tf.depth,
    ))
}

// --- Surface descriptions -------------------------------------------------------------------

/// Where a surface is and how it is laid out. `address` is the GPU virtual address of level 0
/// of layer 0 (the pools seen map GPU addresses to the same CPU addresses). `pitch` is the row
/// pitch in bytes of a pitch-linear surface and 0 for a block-linear one. `array_pitch` is the
/// byte distance between layers when the registers give it, 0 to compute it. `volume` marks a
/// 3D surface whose depth may be 1, as a 3D texture header names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceDesc {
    pub address: u64,
    pub width: usize,
    pub height: usize,
    pub format: Format,
    pub depth: usize,
    pub layers: usize,
    pub levels: u32,
    pub block_height_log2: u32,
    pub block_depth_log2: u32,
    pub pitch: usize,
    pub array_pitch: usize,
    pub volume: bool,
}

/// What identifies a surface's contents: address, width, height, Vulkan format, bytes per
/// texel or block, block height and depth, and pitch.
pub type SurfaceKey = (u64, usize, usize, u32, usize, u32, u32, usize);

impl SurfaceDesc {
    /// A 2D block-linear surface of one layer and level, with blocks one GOB high.
    pub const fn new(address: u64, width: usize, height: usize, format: Format) -> Self {
        Self {
            address,
            width,
            height,
            format,
            depth: 1,
            layers: 1,
            levels: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
            pitch: 0,
            array_pitch: 0,
            volume: false,
        }
    }

    pub const fn key(&self) -> SurfaceKey {
        (
            self.address,
            self.width,
            self.height,
            self.format.vk,
            self.format.bytes,
            self.block_height_log2,
            self.block_depth_log2,
            self.pitch,
        )
    }

    pub const fn block_linear(&self) -> bool {
        self.pitch == 0
    }

    /// A 3D surface: deeper than one slice, or a 3D texture of any depth.
    pub const fn is_3d(&self) -> bool {
        self.depth > 1 || self.volume
    }

    pub const fn with_address(self, address: u64) -> Self {
        Self { address, ..self }
    }
}

// 3D class registers (method byte offsets, clc797.h).
pub const COLOR_TARGET_BASE: u32 = 0x800;
pub const COLOR_TARGET_STRIDE: u32 = 64;
pub const ZT_A: u32 = 0xFE0;
pub const ZT_B: u32 = 0xFE4;
pub const ZT_FORMAT: u32 = 0xFE8;
pub const ZT_BLOCK_SIZE: u32 = 0xFEC;
pub const ZT_ARRAY_PITCH: u32 = 0xFF0;
pub const ZT_SIZE_A: u32 = 0x1228;
pub const ZT_SIZE_B: u32 = 0x122C;
pub const ZT_SIZE_C: u32 = 0x1230;

/// Colour target `index` from the 3D registers (`reg` maps a method byte offset to its value).
/// None when its format is disabled or unknown. A pitch-linear target's width register holds
/// its pitch.
pub fn target_desc(reg: impl Fn(u32) -> u32, index: u32) -> Option<SurfaceDesc> {
    let base = COLOR_TARGET_BASE + COLOR_TARGET_STRIDE * index;
    let r = |n: u32| reg(base + 4 * n);
    let format = color_target_format(r(4) & 0xFF)?;
    let address = (u64::from(r(0) & 0xFF) << 32) | u64::from(r(1));
    let width = (r(2) & 0xFFF_FFFF) as usize;
    let height = (r(3) & 0x1_FFFF) as usize;
    let memory = r(5);
    let third = ((r(6) & 0xFFF_FFFF) as usize).max(1);
    let (depth, layers) = if (memory >> 16) & 1 != 0 {
        (third, 1)
    } else {
        (1, third)
    };
    if (memory >> 12) & 1 != 0 {
        // pitch layout
        let desc = SurfaceDesc::new(address, width / format.bytes, height, format);
        return Some(SurfaceDesc {
            pitch: width,
            ..desc
        });
    }
    Some(SurfaceDesc {
        depth,
        layers,
        block_height_log2: (memory >> 4) & 0xF,
        block_depth_log2: (memory >> 8) & 0xF,
        array_pitch: if layers > 1 { r(7) as usize * 4 } else { 0 },
        ..SurfaceDesc::new(address, width, height, format)
    })
}

/// The depth target from the 3D registers. None when its format is unknown or address 0.
pub fn depth_desc(reg: impl Fn(u32) -> u32) -> Option<SurfaceDesc> {
    let format = depth_target_format(reg(ZT_FORMAT) & 0x1F);
    let address = (u64::from(reg(ZT_A) & 0xFF) << 32) | u64::from(reg(ZT_B));
    let format = format.filter(|_| address != 0)?;
    let block = reg(ZT_BLOCK_SIZE);
    let size_c = reg(ZT_SIZE_C);
    let layers = if (size_c >> 16) & 1 != 0 {
        1
    } else {
        ((size_c & 0xFFFF) as usize).max(1)
    };
    let width = (reg(ZT_SIZE_A) & 0xFFF_FFFF) as usize;
    let height = (reg(ZT_SIZE_B) & 0x3_FFFF) as usize;
    Some(SurfaceDesc {
        layers,
        block_height_log2: (block >> 4) & 0xF,
        block_depth_log2: (block >> 8) & 0xF,
        array_pitch: if layers > 1 {
            reg(ZT_ARRAY_PITCH) as usize * 4
        } else {
            0
        },
        ..SurfaceDesc::new(address, width, height, format)
    })
}

// --- Texture headers and samplers -----------------------------------------------------------

/// Bits `hi` down to `lo` (at most 64 of them) of a 256-bit little-endian value.
fn bits(words: &[u64; 4], hi: u32, lo: u32) -> u64 {
    let width = hi - lo + 1;
    let (word, shift) = ((lo / 64) as usize, lo % 64);
    let mut value = words[word] >> shift;
    if shift + width > 64 {
        value |= words[word + 1] << (64 - shift);
    }
    if width < 64 {
        value & ((1 << width) - 1)
    } else {
        value
    }
}

pub const HEADER_ONE_D_BUFFER: u32 = 0;
pub const HEADER_PITCH_COLOR_KEY: u32 = 1;
pub const HEADER_PITCH: u32 = 2;
pub const HEADER_BLOCKLINEAR: u32 = 3;
pub const HEADER_BLOCKLINEAR_COLOR_KEY: u32 = 4;

pub const TEX_1D: u32 = 0;
pub const TEX_2D: u32 = 1;
pub const TEX_3D: u32 = 2;
pub const TEX_CUBE: u32 = 3;
pub const TEX_1D_ARRAY: u32 = 4;
pub const TEX_2D_ARRAY: u32 = 5;
pub const TEX_1D_BUFFER: u32 = 6;
pub const TEX_2D_NO_MIPMAP: u32 = 7;
pub const TEX_CUBE_ARRAY: u32 = 8;

// Swizzle sources (X_SOURCE and the others).
pub const SOURCE_ZERO: u32 = 0;
pub const SOURCE_R: u32 = 2;
pub const SOURCE_G: u32 = 3;
pub const SOURCE_B: u32 = 4;
pub const SOURCE_A: u32 = 5;
pub const SOURCE_ONE_INT: u32 = 6;
pub const SOURCE_ONE_FLOAT: u32 = 7;

/// A 32-byte texture header in the block-linear layout (header version 3) or the pitch layout
/// (header version 2, whose pitch replaces the block sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureHeader {
    pub components: u32,
    /// R, G, B, A
    pub data_types: [u32; 4],
    /// Sources of X, Y, Z, W.
    pub swizzle: [u32; 4],
    pub address: u64,
    pub header_version: u32,
    pub block_width_log2: u32,
    pub block_height_log2: u32,
    pub block_depth_log2: u32,
    pub tile_width_spacing: u32,
    pub gob_3d: bool,
    pub depth_texture: bool,
    pub max_mip_level: u32,
    pub width: usize,
    pub height: usize,
    pub depth_or_layers: usize,
    pub texture_type: u32,
    pub srgb: bool,
    pub normalized_coords: bool,
    pub min_view_level: u32,
    pub max_view_level: u32,
    pub msaa_mode: u32,
    /// Pitch layout: bytes from one row to the next. 0 in the block-linear layout.
    pub pitch: usize,
}

impl TextureHeader {
    pub const SIZE: usize = 32;

    pub fn parse(data: &[u8]) -> Result<Self, String> {
        let Some(bytes) = data.first_chunk::<32>() else {
            return Err(format!(
                "texture header needs {} bytes, got {}",
                Self::SIZE,
                data.len()
            ));
        };
        let (chunks, _) = bytes.as_chunks::<8>();
        let words: [u64; 4] = std::array::from_fn(|i| u64::from_le_bytes(chunks[i]));
        let b = |hi, lo| bits(&words, hi, lo);
        let b32 = |hi, lo| b(hi, lo) as u32;
        let pitch_layout = b32(87, 85) == HEADER_PITCH;
        let block = |hi, lo| if pitch_layout { 0 } else { b32(hi, lo) };
        let address = if pitch_layout {
            b(63, 37) << 5
        } else {
            b(63, 41) << 9
        };
        Ok(Self {
            components: b32(6, 0),
            data_types: [b32(9, 7), b32(12, 10), b32(15, 13), b32(18, 16)],
            swizzle: [b32(21, 19), b32(24, 22), b32(27, 25), b32(30, 28)],
            address: address | (b(79, 64) << 32),
            header_version: b32(87, 85),
            block_width_log2: block(98, 96),
            block_height_log2: block(101, 99),
            block_depth_log2: block(104, 102),
            tile_width_spacing: block(108, 106),
            gob_3d: block(109, 109) != 0,
            depth_texture: b(123, 123) != 0,
            max_mip_level: b32(127, 124),
            width: b(143, 128) as usize + 1,
            height: b(175, 160) as usize + 1,
            depth_or_layers: b(189, 176) as usize + 1,
            texture_type: b32(154, 151),
            srgb: b(150, 150) != 0,
            normalized_coords: b(191, 191) != 0,
            min_view_level: b32(227, 224),
            max_view_level: b32(231, 228),
            msaa_mode: b32(235, 232),
            pitch: if pitch_layout {
                (b(111, 96) as usize) << 5
            } else {
                0
            },
        })
    }

    pub fn format(&self) -> Option<Format> {
        texture_format(self.components, self.data_types[0], self.srgb)
    }

    /// True when the entry looks like a real block-linear or pitch header (pools hold stale bytes).
    pub fn plausible(&self) -> bool {
        (self.header_version == HEADER_BLOCKLINEAR
            || (self.header_version == HEADER_PITCH && self.pitch != 0))
            && self.format().is_some()
            && self.address != 0
            && self.block_width_log2 == 0
            && self.block_height_log2 <= 5
            && self.block_depth_log2 <= 5
            && self.texture_type <= TEX_CUBE_ARRAY
            && self.max_mip_level < 16
    }

    /// The surface the header names, with every mip level and layer.
    pub fn desc(&self) -> Result<SurfaceDesc, String> {
        let Some(format) = self.format() else {
            return Err(format!(
                "texture format {:#x}/{} unknown",
                self.components, self.data_types[0]
            ));
        };
        let (mut height, mut depth, mut layers) = (self.height, 1, 1);
        let t = self.texture_type;
        if matches!(t, TEX_1D | TEX_1D_ARRAY | TEX_1D_BUFFER) {
            height = 1;
        }
        match t {
            TEX_3D => depth = self.depth_or_layers,
            TEX_1D_ARRAY | TEX_2D_ARRAY => layers = self.depth_or_layers,
            TEX_CUBE => layers = 6,
            TEX_CUBE_ARRAY => layers = 6 * self.depth_or_layers,
            _ => {}
        }
        let desc = SurfaceDesc {
            depth,
            layers,
            volume: t == TEX_3D,
            ..SurfaceDesc::new(self.address, self.width, height, format)
        };
        if self.header_version == HEADER_PITCH {
            return Ok(SurfaceDesc {
                pitch: self.pitch,
                ..desc
            });
        }
        Ok(SurfaceDesc {
            levels: self.max_mip_level + 1,
            block_height_log2: self.block_height_log2,
            block_depth_log2: self.block_depth_log2,
            ..desc
        })
    }
}

fn fixed(value: u32, bits: u32, frac: u32, signed: bool) -> f32 {
    let mut value = value as i32;
    if signed && value >> (bits - 1) != 0 {
        value -= 1 << bits;
    }
    value as f32 / (1 << frac) as f32
}

/// A 32-byte sampler entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDesc {
    /// 0 wrap, 1 mirror, 2 clamp to edge, 3 border, 4 clamp, 5-7 mirror once
    pub address_u: u32,
    pub address_v: u32,
    pub address_p: u32,
    pub depth_compare: bool,
    /// 0 never, 1 less, 2 equal, 3 lequal, 4 greater, 5 notequal, 6 gequal, 7 always
    pub compare_func: u32,
    pub srgb_conversion: bool,
    /// 0 1:1, 1 2:1, 2 4:1, 3 6:1, 4 8:1, 5 10:1, 6 12:1, 7 16:1
    pub max_anisotropy: u32,
    /// 1 point, 2 linear
    pub mag_filter: u32,
    /// 1 point, 2 linear, 3 aniso
    pub min_filter: u32,
    /// 1 none, 2 point, 3 linear
    pub mip_filter: u32,
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: [f32; 4],
}

impl SamplerDesc {
    pub const SIZE: usize = 32;

    pub fn parse(data: &[u8]) -> Result<Self, String> {
        let Some(bytes) = data.first_chunk::<32>() else {
            return Err(format!(
                "sampler needs {} bytes, got {}",
                Self::SIZE,
                data.len()
            ));
        };
        let (chunks, _) = bytes.as_chunks::<4>();
        let w: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(chunks[i]));
        let b = |n: usize, hi: u32, lo: u32| (w[n] >> lo) & ((1u64 << (hi - lo + 1)) - 1) as u32;
        Ok(Self {
            address_u: b(0, 2, 0),
            address_v: b(0, 5, 3),
            address_p: b(0, 8, 6),
            depth_compare: b(0, 9, 9) != 0,
            compare_func: b(0, 12, 10),
            srgb_conversion: b(0, 13, 13) != 0,
            max_anisotropy: b(0, 22, 20),
            mag_filter: b(1, 2, 0),
            min_filter: b(1, 5, 4),
            mip_filter: b(1, 7, 6),
            lod_bias: fixed(b(1, 24, 12), 13, 8, true),
            min_lod: fixed(b(2, 11, 0), 12, 8, false),
            max_lod: fixed(b(2, 23, 12), 12, 8, false),
            border_color: std::array::from_fn(|i| f32::from_bits(w[4 + i])),
        })
    }
}

// --- Block-linear layout --------------------------------------------------------------------

/// Byte offset inside a GOB of byte column `x` (0-63) on row `y` (0-7).
///
/// The default is the order of 2D colour surfaces on this console's GPU: each 128 bytes hold 16
/// bytes by 4 rows, then the next 16 bytes of the same 4 rows. `legacy` gives the older GPU
/// generation's order (Tegra X1), where each 64 bytes hold 16 bytes by 2 rows; see
/// [`legacy_gob`] for the surfaces that use it here.
pub const fn gob_offset(x: usize, y: usize, legacy: bool) -> usize {
    if legacy {
        (x / 32) * 256 + (y % 8 / 2) * 64 + (x % 32 / 16) * 32 + (y % 2) * 16 + x % 16
    } else {
        (x / 32) * 256 + (y % 8 / 4) * 128 + (x % 32 / 16) * 64 + (y % 4) * 16 + x % 16
    }
}

/// Whether the surface's GOBs use the older generation's byte order: 3D textures do (CPU-
/// written 3D textures are continuous only in that order), and so, by assumption, do depth and
/// stencil surfaces, as desktop drivers for this GPU generation keep them. The depth case is
/// unproven: siicl has seen no depth surface that the GPU did not write itself.
pub const fn legacy_gob(desc: &SurfaceDesc) -> bool {
    desc.is_3d() || desc.format.depth
}

/// GOB offsets of the four 16-byte runs of each GOB row, in the current order and the legacy one.
const RUNS: [[[usize; 4]; GOB_HEIGHT]; 2] = {
    let mut table = [[[0; 4]; GOB_HEIGHT]; 2];
    let mut order = 0;
    while order < 2 {
        let mut y = 0;
        while y < GOB_HEIGHT {
            let mut k = 0;
            while k < 4 {
                table[order][y][k] = gob_offset(16 * k, y, order == 1);
                k += 1;
            }
            y += 1;
        }
        order += 1;
    }
    table
};

fn shrink(mut log2: u32, extent: usize, gob_extent: usize) -> u32 {
    while log2 > 0 && extent <= (1usize << (log2 - 1)) * gob_extent {
        log2 -= 1;
    }
    log2
}

/// One mip level of one layer: its extent in pixels and blocks, and its layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    /// Rows of compressed blocks (pixel rows for uncompressed formats).
    pub rows: usize,
    /// Bytes of one row, packed.
    pub row_bytes: usize,
    pub block_height_log2: u32,
    pub block_depth_log2: u32,
    pub gobs_x: usize,
    pub blocks_y: usize,
    pub blocks_z: usize,
    pub size: usize,
}

/// Mip level `level` of one layer. Sizes saturate instead of overflowing on garbage registers.
pub fn level_info(desc: &SurfaceDesc, level: u32) -> Level {
    let shr = |v: usize| v.checked_shr(level).unwrap_or(0).max(1);
    let format = desc.format;
    let (width, height, depth) = (shr(desc.width), shr(desc.height), shr(desc.depth));
    let rows = height.div_ceil(format.block_h);
    let row_bytes = width.div_ceil(format.block_w).saturating_mul(format.bytes);
    let mut lv = Level {
        width,
        height,
        depth,
        rows,
        row_bytes,
        block_height_log2: 0,
        block_depth_log2: 0,
        gobs_x: 0,
        blocks_y: 0,
        blocks_z: 0,
        size: desc.pitch.saturating_mul(rows).saturating_mul(depth),
    };
    if desc.block_linear() {
        let bh = shrink(desc.block_height_log2, rows, GOB_HEIGHT);
        let bd = shrink(desc.block_depth_log2, depth, 1);
        lv.block_height_log2 = bh;
        lv.block_depth_log2 = bd;
        lv.gobs_x = row_bytes.div_ceil(GOB_WIDTH);
        lv.blocks_y = rows.div_ceil(GOB_HEIGHT << bh);
        lv.blocks_z = depth.div_ceil(1 << bd);
        lv.size = (lv.gobs_x.saturating_mul(lv.blocks_y))
            .saturating_mul(lv.blocks_z)
            .saturating_mul(GOB_SIZE << (bh + bd));
    }
    lv
}

/// Bytes of mip level `level` of one layer.
pub fn layer_size(desc: &SurfaceDesc, level: u32) -> usize {
    level_info(desc, level).size
}

/// Byte offset of mip level `level` from the start of its layer.
pub fn level_offset(desc: &SurfaceDesc, level: u32) -> usize {
    (0..level).fold(0, |sum: usize, n| sum.saturating_add(layer_size(desc, n)))
}

/// Bytes from one layer to the next: all the levels, aligned to the block size of level 0.
pub fn layer_stride(desc: &SurfaceDesc) -> usize {
    if desc.array_pitch != 0 {
        return desc.array_pitch;
    }
    let size = level_offset(desc, desc.levels);
    if !desc.block_linear() || desc.layers == 1 {
        return size;
    }
    let base = level_info(desc, 0);
    let align = GOB_SIZE << (base.block_height_log2 + base.block_depth_log2);
    size.div_ceil(align).saturating_mul(align)
}

/// Bytes the surface covers from its address: every layer and level.
pub fn surface_size(desc: &SurfaceDesc) -> usize {
    let levels = level_offset(desc, desc.levels);
    if desc.layers == 1 {
        return levels;
    }
    layer_stride(desc)
        .saturating_mul(desc.layers.saturating_sub(1))
        .saturating_add(levels)
}

/// The most bytes a buffer can hold.
const MAX_BUFFER: usize = isize::MAX as usize;

/// A byte count for an error message: the count, or that it does not fit in usize.
fn bytes_text(n: Option<usize>) -> String {
    n.map_or_else(|| format!("more than {}", usize::MAX), |n| n.to_string())
}

/// Makes room in `buffer` for `len` bytes in all, or Err where Python raises MemoryError.
fn reserve(buffer: &mut Vec<u8>, len: usize) -> Result<(), String> {
    let more = len.saturating_sub(buffer.len());
    // Room to grow into first; just what is needed when that much isn't there.
    buffer
        .try_reserve(more)
        .or_else(|_| buffer.try_reserve_exact(more))
        .map_err(|_| format!("cannot allocate {len} bytes"))
}

/// A buffer of `n` zero bytes, or Err where Python raises MemoryError. The allocator hands the
/// memory over zeroed, so pages nothing writes are never touched.
pub(crate) fn zeroed(n: usize) -> Result<Vec<u8>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let failed = || format!("cannot allocate {n} bytes");
    let layout = std::alloc::Layout::array::<u8>(n).map_err(|_| failed())?;
    // SAFETY: the layout is not empty. A pointer alloc_zeroed returns holds n zero bytes, allocated
    // by the global allocator with the layout a Vec<u8> of capacity n has.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            return Err(failed());
        }
        Ok(Vec::from_raw_parts(ptr, n, n))
    }
}

/// Mip level `level` of one layer, and the bytes of its packed linear rows for one layer and for
/// every layer: None when they do not fit in usize. The converters check these before they
/// allocate anything.
fn packed_level(desc: &SurfaceDesc, level: u32) -> (Level, Option<(usize, usize)>) {
    let lv = level_info(desc, level);
    let packed = lv
        .row_bytes
        .checked_mul(lv.rows)
        .and_then(|n| n.checked_mul(lv.depth));
    let sizes = packed.and_then(|packed| Some((packed, packed.checked_mul(desc.layers)?)));
    (lv, sizes)
}

fn too_large(level: u32) -> String {
    format!("level {level} of the surface is larger than a buffer can hold")
}

/// Err unless the level's bytes in the surface, `lv.size` of each layer, fit in a buffer.
/// [`level_info`] saturates, so a size that overflowed does not.
fn check_level_size(lv: &Level, level: u32) -> Result<(), String> {
    if lv.size > MAX_BUFFER {
        return Err(too_large(level));
    }
    Ok(())
}

/// The part of `start..start + n` inside a buffer of `len` bytes, as a Python slice clamps it.
fn clamp(len: usize, start: usize, n: usize) -> Range<usize> {
    start.min(len)..start.saturating_add(n).min(len)
}

/// Copy `rows` rows of `row_bytes` between buffers with different row pitches. Rows are cut at
/// the end of either buffer as Python slices are, and a row cut to different lengths on the two
/// sides is the error Python's memoryview assignment gives (after the rows before it are copied).
pub fn copy_rows(
    src: &[u8],
    src_pitch: usize,
    dst: &mut [u8],
    dst_pitch: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<(), String> {
    for y in 0..rows {
        let s = clamp(src.len(), y.saturating_mul(src_pitch), row_bytes);
        let d = clamp(dst.len(), y.saturating_mul(dst_pitch), row_bytes);
        if s.len() != d.len() {
            return Err(
                "memoryview assignment: lvalue and rvalue have different structures".into(),
            );
        }
        dst[d].copy_from_slice(&src[s]);
    }
    Ok(())
}

/// Visit one level of one layer as 16-byte runs: `copy(tiled, linear, n)` for each run of `n`
/// bytes at offset `tiled` in the block-linear bytes and `linear` in a linear image of `lv.rows`
/// rows of `lv.row_bytes` per depth slice, rows `pitch` bytes apart and slices `slice_rows` rows
/// apart. Rows and bytes past the level's extent (the padding of its blocks) are skipped.
fn walk(
    lv: &Level,
    pitch: usize,
    slice_rows: usize,
    legacy: bool,
    mut copy: impl FnMut(usize, usize, usize),
) {
    let (bh, bd, gx) = (lv.block_height_log2, lv.block_depth_log2, lv.gobs_x);
    let block = GOB_SIZE << (bh + bd);
    let runs = &RUNS[legacy as usize];
    let (rows, width) = (lv.rows, lv.row_bytes);
    for z in 0..lv.depth {
        let (bz, zz) = (z >> bd, z & ((1 << bd) - 1));
        for gy in 0..lv.blocks_y << bh {
            let y0 = gy * GOB_HEIGHT;
            if y0 >= rows {
                break;
            }
            let (by, g) = (gy >> bh, gy & ((1 << bh) - 1));
            let t_base = (bz * lv.blocks_y + by) * gx * block + ((zz << bh) | g) * GOB_SIZE;
            for (row, run) in runs.iter().enumerate() {
                let y = y0 + row;
                if y >= rows {
                    break;
                }
                let l_row = (z * slice_rows + y) * pitch;
                for bx in 0..gx {
                    let (x0, t_gob) = (bx * GOB_WIDTH, t_base + bx * block);
                    for (k, &offset) in run.iter().enumerate() {
                        let x = x0 + 16 * k;
                        if x >= width {
                            break;
                        }
                        copy(t_gob + offset, l_row + x, (width - x).min(16));
                    }
                }
            }
        }
    }
}

/// `value << n`, None when bits would be lost.
fn shl(value: usize, n: u32) -> Option<usize> {
    value.checked_mul(1usize.checked_shl(n)?)
}

/// The level [`untile`] and [`tile`] work on; None when its sizes do not fit in usize.
fn span(gobs_x: usize, blocks_y: usize, bh: u32, bd: u32) -> Option<Level> {
    let rows = shl(blocks_y.checked_mul(GOB_HEIGHT)?, bh)?;
    let width = gobs_x.checked_mul(GOB_WIDTH)?;
    let block = shl(GOB_SIZE, bh.checked_add(bd)?)?;
    Some(Level {
        width,
        height: rows,
        depth: shl(1, bd)?,
        rows,
        row_bytes: width,
        block_height_log2: bh,
        block_depth_log2: bd,
        gobs_x,
        blocks_y,
        blocks_z: 1,
        size: gobs_x.checked_mul(blocks_y)?.checked_mul(block)?,
    })
}

/// `blocks_y` rows of whole blocks (`gobs_x` blocks wide, `1 << bh` GOBs high and `1 << bd`
/// deep) as a linear image `gobs_x * 64` bytes wide and `blocks_y * 8 << bh` rows high per depth
/// slice, slice after slice: the bytes a sub-rectangle copy reads or modifies. `legacy` chooses
/// the older GOB order (see [`gob_offset`]).
pub fn untile(
    tiled: &[u8],
    gobs_x: usize,
    blocks_y: usize,
    bh: u32,
    bd: u32,
    legacy: bool,
) -> Result<Vec<u8>, String> {
    let lv = match span(gobs_x, blocks_y, bh, bd) {
        Some(lv) if lv.size == tiled.len() => lv,
        lv => {
            return Err(format!(
                "{} block-linear bytes, {blocks_y} rows of blocks need {}",
                tiled.len(),
                bytes_text(lv.map(|lv| lv.size))
            ));
        }
    };
    let mut padded = vec![0; lv.size];
    walk(&lv, lv.row_bytes, lv.rows, legacy, |t, l, n| {
        padded[l..l + n].copy_from_slice(&tiled[t..t + n]);
    });
    Ok(padded)
}

/// The reverse of [`untile`]: the linear image back as rows of blocks.
pub fn tile(
    padded: &[u8],
    gobs_x: usize,
    blocks_y: usize,
    bh: u32,
    bd: u32,
    legacy: bool,
) -> Result<Vec<u8>, String> {
    let lv = match span(gobs_x, blocks_y, bh, bd) {
        Some(lv) if lv.size == padded.len() => lv,
        lv => {
            return Err(format!(
                "{} linear bytes, {blocks_y} rows of blocks need {}",
                padded.len(),
                bytes_text(lv.map(|lv| lv.size))
            ));
        }
    };
    let mut tiled = vec![0; lv.size];
    walk(&lv, lv.row_bytes, lv.rows, legacy, |t, l, n| {
        tiled[t..t + n].copy_from_slice(&padded[l..l + n]);
    });
    Ok(tiled)
}

/// Mip level `level` of every layer as packed linear rows (layer, then depth slice, then row).
/// `data` holds the surface from its address; missing bytes at the end read as zero. Err, before
/// anything is allocated, when the level is larger than a buffer can hold.
pub fn deswizzle(data: &[u8], desc: &SurfaceDesc, level: u32) -> Result<Vec<u8>, String> {
    let (lv, sizes) = packed_level(desc, level);
    let Some((packed, all)) = sizes.filter(|&(_, all)| all <= MAX_BUFFER) else {
        return Err(too_large(level));
    };
    check_level_size(&lv, level)?;
    let (stride, offset) = (layer_stride(desc), level_offset(desc, level));
    let mut out = zeroed(all)?;
    let legacy = legacy_gob(desc);
    let mut scratch = Vec::new();
    for (layer, dst) in out.chunks_exact_mut(packed.max(1)).enumerate() {
        let start = layer.saturating_mul(stride).saturating_add(offset);
        let whole = start
            .checked_add(lv.size)
            .and_then(|end| data.get(start..end));
        let chunk = match whole {
            Some(chunk) => chunk,
            None => {
                scratch.clear();
                reserve(&mut scratch, lv.size)?;
                scratch.extend_from_slice(data.get(start..).unwrap_or_default());
                scratch.resize(lv.size, 0);
                &scratch[..]
            }
        };
        if desc.block_linear() {
            walk(&lv, lv.row_bytes, lv.rows, legacy, |t, l, n| {
                dst[l..l + n].copy_from_slice(&chunk[t..t + n]);
            });
        } else {
            copy_rows(
                chunk,
                desc.pitch,
                dst,
                lv.row_bytes,
                lv.row_bytes,
                lv.rows * lv.depth,
            )?;
        }
    }
    Ok(out)
}

/// Store packed linear rows of mip level `level` of every layer (the layout [`deswizzle`]
/// returns) into a new zeroed buffer of [`surface_size`] bytes, the surface's bytes from its
/// address. It checks `linear` before it allocates the buffer, as Python does.
pub fn swizzle(linear: &[u8], desc: &SurfaceDesc, level: u32) -> Result<Vec<u8>, String> {
    let (lv, packed) = swizzle_sizes(linear, desc, level)?;
    let mut out = zeroed(surface_size(desc))?;
    swizzle_level(linear, desc, level, &lv, packed, &mut out)?;
    Ok(out)
}

/// The level a swizzle stores and the bytes of one layer of its packed rows, after checking that
/// `linear` holds every layer of them (the error Python gives) and that a block-linear level fits
/// in a buffer.
fn swizzle_sizes(linear: &[u8], desc: &SurfaceDesc, level: u32) -> Result<(Level, usize), String> {
    let (lv, sizes) = packed_level(desc, level);
    let packed = match sizes {
        Some((packed, all)) if linear.len() >= all => packed,
        _ => {
            return Err(format!(
                "{} linear bytes, level needs {}",
                linear.len(),
                bytes_text(sizes.map(|(_, all)| all))
            ));
        }
    };
    if desc.block_linear() {
        check_level_size(&lv, level)?;
    }
    Ok((lv, packed))
}

/// [`swizzle`] into `out`, the surface's bytes from its address. A block-linear level that runs
/// past the end of `out` replaces its tail and grows it, as Python's `bytearray` slice
/// assignment does; a pitch-linear one is cut at the end. Err, with `out` untouched, when
/// `linear` is too short or a block-linear level larger than a buffer can hold; a layer that
/// cannot grow `out` stops it with Err after the layers before it.
pub fn swizzle_into(
    linear: &[u8],
    desc: &SurfaceDesc,
    level: u32,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let (lv, packed) = swizzle_sizes(linear, desc, level)?;
    swizzle_level(linear, desc, level, &lv, packed, out)
}

/// [`swizzle_into`] once [`swizzle_sizes`] has checked the sizes.
fn swizzle_level(
    linear: &[u8],
    desc: &SurfaceDesc,
    level: u32,
    lv: &Level,
    packed: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let (stride, offset) = (layer_stride(desc), level_offset(desc, level));
    let legacy = legacy_gob(desc);
    for layer in 0..desc.layers {
        let start = layer.saturating_mul(stride).saturating_add(offset);
        let src = &linear[layer * packed..(layer + 1) * packed];
        let range = clamp(out.len(), start, lv.size);
        if !desc.block_linear() {
            copy_rows(
                src,
                lv.row_bytes,
                &mut out[range],
                desc.pitch,
                lv.row_bytes,
                lv.rows * lv.depth,
            )?;
            continue;
        }
        let s = range.start;
        if range.len() != lv.size {
            // No overflow: s and lv.size are each at most MAX_BUFFER.
            reserve(out, s + lv.size)?;
            out.truncate(s);
            out.resize(s + lv.size, 0);
        }
        let dst = &mut out[s..s + lv.size];
        dst.fill(0);
        walk(lv, lv.row_bytes, lv.rows, legacy, |t, l, n| {
            dst[t..t + n].copy_from_slice(&src[l..l + n]);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};

    fn r8() -> Format {
        color_target_format(0xF3).unwrap()
    }

    fn rgba8() -> Format {
        color_target_format(0xD5).unwrap()
    }

    fn rgba16f() -> Format {
        color_target_format(0xCA).unwrap()
    }

    fn dxt1() -> Format {
        texture_format(0x24, UNORM, false).unwrap()
    }

    /// Byte offset in a level of byte column `x`, block row `y` and slice `z`, straight from the
    /// documented layout, one byte at a time.
    fn reference_offset(desc: &SurfaceDesc, level: u32, x: usize, y: usize, z: usize) -> usize {
        let lv = level_info(desc, level);
        let (bh, bd) = (lv.block_height_log2, lv.block_depth_log2);
        let (gx, gy) = (x / 64, y / 8);
        let block = (z >> bd) * lv.blocks_y * lv.gobs_x + (gy >> bh) * lv.gobs_x + gx;
        let gob = ((z & ((1 << bd) - 1)) << bh) | (gy & ((1 << bh) - 1));
        let inner = if legacy_gob(desc) {
            // 3D and depth: the older generation's order
            (x % 64 / 32) * 256 + (y % 8 / 2) * 64 + (x % 32 / 16) * 32 + (y % 2) * 16 + x % 16
        } else {
            (x % 64 / 32) * 256 + (y % 8 / 4) * 128 + (x % 32 / 16) * 64 + (y % 4) * 16 + x % 16
        };
        block * (512 << (bh + bd)) + gob * 512 + inner
    }

    fn reference_swizzle(linear: &[u8], desc: &SurfaceDesc, level: u32) -> Vec<u8> {
        let lv = level_info(desc, level);
        let mut out = vec![0; lv.size];
        let mut i = 0;
        for z in 0..lv.depth {
            for y in 0..lv.rows {
                for x in 0..lv.row_bytes {
                    out[reference_offset(desc, level, x, y, z)] = linear[i];
                    i += 1;
                }
            }
        }
        out
    }

    /// Bytes that vary (xorshift64). The tests need varied bytes, not Python's exact ones.
    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn gob_layout() {
        let xs = [0, 15, 16, 31, 32, 48, 63];
        assert_eq!(
            xs.map(|x| gob_offset(x, 0, false)),
            [0, 15, 64, 79, 256, 320, 335]
        );
        let column: Vec<usize> = (0..8).map(|y| gob_offset(0, y, false)).collect();
        assert_eq!(column, [0, 16, 32, 48, 128, 144, 160, 176]);
        let offsets: BTreeSet<usize> = (0..64)
            .flat_map(|x| (0..8).map(move |y| gob_offset(x, y, false)))
            .collect();
        assert_eq!(offsets, (0..512).collect());
    }

    #[test]
    fn legacy_gob_layout() {
        let xs = [0, 15, 16, 31, 32, 48, 63];
        assert_eq!(
            xs.map(|x| gob_offset(x, 0, true)),
            [0, 15, 32, 47, 256, 288, 303]
        );
        let column: Vec<usize> = (0..8).map(|y| gob_offset(0, y, true)).collect();
        assert_eq!(column, [0, 16, 64, 80, 128, 144, 192, 208]);
        let offsets: BTreeSet<usize> = (0..64)
            .flat_map(|x| (0..8).map(move |y| gob_offset(x, y, true)))
            .collect();
        assert_eq!(offsets, (0..512).collect());
        // The two orders differ only in swapping offset bits 5 and 6.
        for x in 0..64 {
            for y in 0..8 {
                let new = gob_offset(x, y, false);
                let swapped = (new & !0x60) | ((new >> 1) & 0x20) | ((new << 1) & 0x40);
                assert_eq!(gob_offset(x, y, true), swapped);
            }
        }
    }

    /// A GOB of numbered bytes (row * 64 + column, modulo a prime): 128 bytes hold 16 columns
    /// by 4 rows, then the next 16 columns of the same rows.
    #[test]
    fn numbered_gob_tiles() {
        let desc = SurfaceDesc::new(0x1000, 64, 8, r8());
        let linear: Vec<u8> = (0..8)
            .flat_map(|y| (0..64).map(move |x| ((y * 64 + x) % 251) as u8))
            .collect();
        let tiled = swizzle(&linear, &desc, 0).unwrap();
        let row = |y: usize| &linear[y * 64..y * 64 + 64];
        assert_eq!(tiled[0..16], row(0)[0..16]);
        assert_eq!(tiled[16..32], row(1)[0..16]);
        assert_eq!(tiled[32..48], row(2)[0..16]);
        assert_eq!(tiled[48..64], row(3)[0..16]);
        assert_eq!(tiled[64..80], row(0)[16..32]);
        assert_eq!(tiled[112..128], row(3)[16..32]);
        assert_eq!(tiled[128..144], row(4)[0..16]);
        assert_eq!(tiled[256..272], row(0)[32..48]);
        assert_eq!(tiled[496..512], row(7)[48..64]);
        assert_eq!(deswizzle(&tiled, &desc, 0).unwrap(), linear);
    }

    #[test]
    fn bc7_round_trip() {
        let bc7 = texture_format(0x17, UNORM, false).unwrap();
        let desc = SurfaceDesc {
            levels: 3,
            block_height_log2: 2,
            ..SurfaceDesc::new(0x1000, 256, 128, bc7)
        };
        for level in 0..3 {
            let lv = level_info(&desc, level);
            let linear = noise(lv.row_bytes * lv.rows, level.into());
            let out = swizzle(&linear, &desc, level).unwrap();
            assert_eq!(deswizzle(&out, &desc, level).unwrap(), linear);
        }
        // Block (1, 2) of 16 bytes: byte column 16 of row 2 lands at offset 64 + 32.
        let linear: Vec<u8> = (0..16 * 32 * 16).map(|i| i as u8).collect();
        let tiled = swizzle(&linear, &SurfaceDesc::new(0x1000, 64, 32, bc7), 0).unwrap();
        assert_eq!(tiled[96..112], linear[2 * 256 + 16..2 * 256 + 32]);
    }

    #[test]
    fn legacy_gob_for_3d_and_depth() {
        let base = SurfaceDesc::new(0x1000, 64, 8, r8());
        assert!(!legacy_gob(&SurfaceDesc { layers: 4, ..base }));
        assert!(legacy_gob(&SurfaceDesc {
            depth: 4,
            block_depth_log2: 2,
            ..base
        }));
        assert!(legacy_gob(&SurfaceDesc {
            volume: true,
            ..base
        }));
        let depth = texture_format(0x2F, UNORM, false).unwrap();
        assert!(legacy_gob(&SurfaceDesc::new(0x1000, 64, 8, depth)));
        let volume = SurfaceDesc {
            depth: 2,
            block_depth_log2: 1,
            ..base
        };
        let linear = noise(64 * 8 * 2, 3);
        let tiled = swizzle(&linear, &volume, 0).unwrap();
        for y in 0..8 {
            for x in 0..64 {
                assert_eq!(tiled[gob_offset(x, y, true)], linear[y * 64 + x]);
            }
        }
        assert_eq!(deswizzle(&tiled, &volume, 0).unwrap(), linear);
    }

    #[test]
    fn one_gob_swizzle() {
        let desc = SurfaceDesc::new(0x1000, 64, 8, r8());
        let linear: Vec<u8> = (0..512).map(|i| i as u8).collect();
        let tiled = swizzle(&linear, &desc, 0).unwrap();
        for y in 0..8 {
            for x in 0..64 {
                assert_eq!(tiled[gob_offset(x, y, false)], linear[y * 64 + x]);
            }
        }
    }

    #[test]
    fn matches_reference_and_round_trips() {
        let cases = [
            (64, 8, r8(), 0),
            (17, 5, r8(), 0),
            (100, 37, rgba8(), 1),
            (33, 70, rgba8(), 3),
            (300, 129, r8(), 4),
            (21, 260, rgba16f(), 5),
            (40, 40, dxt1(), 2),
        ];
        for (width, height, format, bh) in cases {
            let desc = SurfaceDesc {
                block_height_log2: bh,
                ..SurfaceDesc::new(0, width, height, format)
            };
            let lv = level_info(&desc, 0);
            let linear = noise(lv.row_bytes * lv.rows, 1);
            let tiled = swizzle(&linear, &desc, 0).unwrap();
            assert_eq!(
                tiled,
                reference_swizzle(&linear, &desc, 0),
                "{width}x{height} {}",
                format.name
            );
            assert_eq!(deswizzle(&tiled, &desc, 0).unwrap(), linear);
        }
    }

    #[test]
    fn three_d_with_block_depth() {
        let desc = SurfaceDesc {
            depth: 5,
            block_height_log2: 1,
            block_depth_log2: 1,
            ..SurfaceDesc::new(0, 70, 20, rgba8())
        };
        let lv = level_info(&desc, 0);
        assert_eq!(
            (lv.block_height_log2, lv.block_depth_log2, lv.blocks_z),
            (1, 1, 3)
        );
        let linear = noise(lv.row_bytes * lv.rows * 5, 1);
        let tiled = swizzle(&linear, &desc, 0).unwrap();
        assert_eq!(tiled, reference_swizzle(&linear, &desc, 0));
        assert_eq!(deswizzle(&tiled, &desc, 0).unwrap(), linear);
    }

    #[test]
    fn layers_and_mips_round_trip() {
        let one = SurfaceDesc {
            levels: 4,
            block_height_log2: 2,
            ..SurfaceDesc::new(0, 50, 30, rgba8())
        };
        let desc = SurfaceDesc { layers: 3, ..one };
        let mut surface = vec![0; surface_size(&desc)];
        let mut levels = Vec::new();
        for level in 0..desc.levels {
            let lv = level_info(&desc, level);
            levels.push(noise(lv.row_bytes * lv.rows * desc.layers, level.into()));
            swizzle_into(&levels[level as usize], &desc, level, &mut surface).unwrap();
        }
        let stride = layer_stride(&desc);
        for (level, linear) in (0..).zip(&levels) {
            assert_eq!(deswizzle(&surface, &desc, level).unwrap(), *linear);
            let packed = linear.len() / desc.layers;
            let start = level_offset(&desc, level) + stride;
            let reference = reference_swizzle(&linear[packed..2 * packed], &one, level);
            assert_eq!(surface[start..start + reference.len()], reference);
        }
    }

    #[test]
    fn short_data_reads_zero() {
        let desc = SurfaceDesc {
            block_height_log2: 1,
            ..SurfaceDesc::new(0, 64, 16, r8())
        };
        let linear = noise(64 * 16, 1);
        let tiled = swizzle(&linear, &desc, 0).unwrap();
        let out = deswizzle(&tiled[..512], &desc, 0).unwrap();
        assert_eq!(out[..64 * 8], linear[..64 * 8]);
        assert_eq!(out[64 * 8..], [0; 64 * 8]);
    }

    #[test]
    fn pitch_linear() {
        let desc = SurfaceDesc {
            pitch: 64,
            ..SurfaceDesc::new(0, 10, 4, rgba8())
        };
        let linear = noise(40 * 4, 1);
        let surface = swizzle(&linear, &desc, 0).unwrap();
        assert_eq!(surface.len(), 256);
        for y in 0..4 {
            assert_eq!(surface[y * 64..y * 64 + 40], linear[y * 40..(y + 1) * 40]);
        }
        assert_eq!(deswizzle(&surface, &desc, 0).unwrap(), linear);
    }

    #[test]
    fn sizes() {
        let rgba8 = rgba8();
        let hd = SurfaceDesc {
            block_height_log2: 4,
            ..SurfaceDesc::new(0, 1920, 1080, rgba8)
        };
        assert_eq!(layer_size(&hd, 0), 0x870000);
        let uhd = SurfaceDesc {
            block_height_log2: 4,
            ..SurfaceDesc::new(0, 3840, 2160, rgba8)
        };
        assert_eq!(layer_size(&uhd, 0), 0x1FE0000);
        let desc = SurfaceDesc {
            levels: 3,
            block_height_log2: 4,
            ..SurfaceDesc::new(0, 256, 256, r8())
        };
        assert_eq!(
            (0..3).map(|n| layer_size(&desc, n)).collect::<Vec<_>>(),
            [65536, 16384, 4096]
        );
        assert_eq!(
            (0..3).map(|n| level_offset(&desc, n)).collect::<Vec<_>>(),
            [0, 65536, 81920]
        );
        assert_eq!(level_info(&desc, 2).block_height_log2, 3);
        assert_eq!(surface_size(&desc), 86016);
        // Layers align to the block of level 0 (bh 3, 4096 bytes) after 16384 + 4096 + 1024 bytes.
        let arr = SurfaceDesc {
            layers: 2,
            levels: 3,
            block_height_log2: 3,
            ..SurfaceDesc::new(0, 64, 64, rgba8)
        };
        assert_eq!(layer_stride(&arr), 24576);
        assert_eq!(surface_size(&arr), 24576 + 21504);
        let pitched = SurfaceDesc {
            layers: 2,
            array_pitch: 0x10000,
            ..SurfaceDesc::new(0, 64, 64, rgba8)
        };
        assert_eq!(layer_stride(&pitched), 0x10000);
        // Compressed: 40x40 DXT1 is 10x10 blocks of 8 bytes, 80 bytes wide (2 GOBs), 10 rows.
        let lv = level_info(
            &SurfaceDesc {
                block_height_log2: 4,
                ..SurfaceDesc::new(0, 40, 40, dxt1())
            },
            0,
        );
        assert_eq!(
            (lv.rows, lv.row_bytes, lv.block_height_log2, lv.size),
            (10, 80, 1, 2048)
        );
    }

    #[test]
    fn texture_formats() {
        let vk =
            |components, data_type, srgb| texture_format(components, data_type, srgb).unwrap().vk;
        assert_eq!(vk(0x08, UNORM, false), VK_R8G8B8A8_UNORM);
        assert_eq!(vk(0x08, UNORM, true), VK_R8G8B8A8_SRGB);
        assert_eq!(vk(0x08, UNORM_FORCE_FP16, false), VK_R8G8B8A8_UNORM);
        assert_eq!(vk(0x03, FLOAT, false), VK_R16G16B16A16_SFLOAT);
        let astc = texture_format(0x44, UNORM, true).unwrap();
        assert_eq!(
            (astc.vk, astc.block_w, astc.block_h, astc.bytes),
            (172, 8, 8, 16)
        );
        assert_eq!(vk(0x46, UNORM, false), 183);
        let depth = texture_format(0x2F, UNORM, false).unwrap();
        assert!(depth.vk == VK_D32_SFLOAT && depth.depth);
        // The other D32 + S8 layout: the depth is FLOAT and the stencil UINT, the same Vulkan format.
        let stencil = texture_format(0x05, FLOAT, false).unwrap();
        assert!(stencil.vk == VK_D32_SFLOAT_S8_UINT && stencil.depth && stencil.bytes == 8);
        assert_eq!(texture_format(0x7F, UNORM, false), None);
        assert_eq!(texture_format(0x09, FLOAT, false), None);
    }

    /// A 256-bit little-endian value from (hi, lo, value) fields.
    fn bits(fields: &[(u32, u32, u64)]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for &(hi, lo, value) in fields {
            assert!(value < 1 << (hi - lo + 1));
            for bit in lo..=hi {
                if (value >> (bit - lo)) & 1 != 0 {
                    out[bit as usize / 8] |= 1 << (bit % 8);
                }
            }
        }
        out
    }

    #[test]
    fn texture_header_parse() {
        let address: u64 = 0x12_3456_7A00;
        let (unorm, r, g, b) = (
            UNORM.into(),
            SOURCE_R.into(),
            SOURCE_G.into(),
            SOURCE_B.into(),
        );
        #[rustfmt::skip]
        let data = bits(&[
            (6, 0, 0x08), (9, 7, unorm), (12, 10, unorm), (15, 13, unorm), (18, 16, unorm),
            (21, 19, r), (24, 22, g), (27, 25, b), (30, 28, SOURCE_ONE_FLOAT.into()),
            (63, 41, (address >> 9) & 0x7FFFFF), (79, 64, address >> 32),
            (87, 85, HEADER_BLOCKLINEAR.into()), (101, 99, 4), (127, 124, 5), (143, 128, 639),
            (150, 150, 1), (154, 151, TEX_2D_ARRAY.into()), (175, 160, 359), (189, 176, 2),
            (191, 191, 1), (231, 228, 5),
        ]);
        let h = TextureHeader::parse(&data).unwrap();
        assert_eq!(
            (h.address, h.width, h.height, h.depth_or_layers),
            (address, 640, 360, 3)
        );
        assert_eq!((h.swizzle, h.data_types), ([2, 3, 4, 7], [2, 2, 2, 2]));
        assert_eq!(
            (h.block_height_log2, h.max_mip_level, h.max_view_level),
            (4, 5, 5)
        );
        assert!(h.srgb && h.normalized_coords && h.plausible());
        assert_eq!(h.format().unwrap().vk, VK_R8G8B8A8_SRGB);
        let desc = h.desc().unwrap();
        assert_eq!(
            (
                desc.address,
                desc.width,
                desc.height,
                desc.depth,
                desc.layers,
                desc.levels
            ),
            (address, 640, 360, 1, 3, 6)
        );
        assert_eq!(desc.block_height_log2, 4);
        let cube = TextureHeader::parse(&bits(&[
            (6, 0, 0x24),
            (9, 7, unorm),
            (63, 41, 1),
            (87, 85, 3),
            (154, 151, TEX_CUBE.into()),
        ]))
        .unwrap();
        let cube = cube.desc().unwrap();
        assert!(cube.layers == 6 && cube.format.vk == VK_BC1_RGBA_UNORM);
        assert!(!TextureHeader::parse(&[0; 32]).unwrap().plausible());
        assert_eq!(
            TextureHeader::parse(&[0; 31]),
            Err("texture header needs 32 bytes, got 31".to_string())
        );
    }

    #[test]
    fn pitch_texture_header_parse() {
        let address: u64 = 0x12_3456_7A20; // 32-byte aligned
        let unorm = UNORM.into();
        #[rustfmt::skip]
        let data = bits(&[
            (6, 0, 0x08), (9, 7, unorm), (12, 10, unorm), (15, 13, unorm), (18, 16, unorm),
            (63, 37, (address >> 5) & 0x7FFFFFF), (79, 64, address >> 32),
            (87, 85, HEADER_PITCH.into()), (111, 96, 0x500 >> 5), (143, 128, 319),
            (154, 151, TEX_2D.into()), (175, 160, 179),
        ]);
        let h = TextureHeader::parse(&data).unwrap();
        assert_eq!(
            (h.address, h.pitch, h.block_height_log2),
            (address, 0x500, 0)
        );
        assert!(h.plausible());
        let desc = h.desc().unwrap();
        assert_eq!(
            (desc.address, desc.width, desc.height, desc.pitch),
            (address, 320, 180, 0x500)
        );
        let mut no_pitch = data;
        no_pitch[12..16].fill(0);
        assert!(!TextureHeader::parse(&no_pitch).unwrap().plausible());
    }

    #[test]
    fn sampler_parse() {
        // address_p (bits 8..6) stays 0
        let w0: u32 = 2 | (3 << 3) | (1 << 9) | (3 << 10) | (4 << 20);
        let w1: u32 = 2 | (3 << 4) | (3 << 6) | ((0x2000 - 0x80) << 12); // LOD bias -0.5
        let w2: u32 = 0x100 | (0xC00 << 12); // min LOD 1.0, max LOD 12.0
        let mut data = Vec::new();
        for word in [w0, w1, w2, 0] {
            data.extend_from_slice(&word.to_le_bytes());
        }
        for value in [0.0f32, 0.25, 0.5, 1.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let sampler = SamplerDesc::parse(&data).unwrap();
        assert_eq!(
            (sampler.address_u, sampler.address_v, sampler.address_p),
            (2, 3, 0)
        );
        assert!(sampler.depth_compare && sampler.compare_func == 3 && sampler.max_anisotropy == 4);
        assert_eq!(
            (sampler.mag_filter, sampler.min_filter, sampler.mip_filter),
            (2, 3, 3)
        );
        assert_eq!(
            (sampler.lod_bias, sampler.min_lod, sampler.max_lod),
            (-0.5, 1.0, 12.0)
        );
        assert_eq!(sampler.border_color, [0.0, 0.25, 0.5, 1.0]);
        assert_eq!(
            SamplerDesc::parse(&data[..8]),
            Err("sampler needs 32 bytes, got 8".to_string())
        );
    }

    fn reader(regs: &HashMap<u32, u32>) -> impl Fn(u32) -> u32 + '_ {
        |method| regs.get(&method).copied().unwrap_or(0)
    }

    #[test]
    fn target_desc_reads_registers() {
        let base = 0x800 + 64 * 2;
        let mut regs = HashMap::from([
            (base, 0x1),
            (base + 4, 0x2340_0000),
            (base + 8, 1280),
            (base + 12, 720),
            (base + 16, 0xCA),
            (base + 20, 4 << 4),
            (base + 24, 1),
        ]);
        let desc = target_desc(reader(&regs), 2).unwrap();
        assert_eq!(
            (desc.address, desc.width, desc.height, desc.format.vk),
            (0x1_2340_0000, 1280, 720, 97)
        );
        assert!(desc.block_linear() && desc.block_height_log2 == 4 && desc.layers == 1);
        regs.insert(base + 20, 1 << 12);
        regs.insert(base + 8, 1280 * 8);
        let pitch = target_desc(reader(&regs), 2).unwrap();
        assert_eq!((pitch.pitch, pitch.width), (10240, 1280));
        assert!(!pitch.block_linear());
        assert_eq!(target_desc(reader(&regs), 0), None);
    }

    #[test]
    fn depth_desc_reads_registers() {
        let mut regs = HashMap::from([
            (ZT_A, 0),
            (ZT_B, 0x8000_0000),
            (ZT_FORMAT, 0x0A),
            (ZT_BLOCK_SIZE, 3 << 4),
            (ZT_SIZE_A, 800),
            (ZT_SIZE_B, 600),
            (ZT_SIZE_C, 1 << 16),
        ]);
        let desc = depth_desc(reader(&regs)).unwrap();
        assert_eq!(
            (desc.address, desc.width, desc.height, desc.layers),
            (0x8000_0000, 800, 600, 1)
        );
        assert!(desc.format.vk == VK_D32_SFLOAT && desc.block_height_log2 == 3);
        regs.insert(ZT_FORMAT, 0x1);
        assert_eq!(depth_desc(reader(&regs)), None);
    }

    /// The errors read as Python's ValueError messages do.
    #[test]
    fn errors_have_python_text() {
        let desc = SurfaceDesc::new(0, 64, 8, r8());
        assert_eq!(
            swizzle(&[0; 10], &desc, 0),
            Err("10 linear bytes, level needs 512".to_string())
        );
        assert_eq!(
            untile(&[0; 10], 1, 1, 0, 0, false),
            Err("10 block-linear bytes, 1 rows of blocks need 512".to_string())
        );
        assert_eq!(
            tile(&[0; 10], 1, 1, 0, 0, false),
            Err("10 linear bytes, 1 rows of blocks need 512".to_string())
        );
        let mut header = [0u8; 32];
        header[0] = 0x7F;
        assert_eq!(
            TextureHeader::parse(&header).unwrap().desc(),
            Err("texture format 0x7f/0 unknown".to_string())
        );
        // A pitch surface whose last row is cut short in the data.
        let pitched = SurfaceDesc {
            pitch: 64,
            ..SurfaceDesc::new(0, 64, 2, r8())
        };
        let mut out = vec![0; 100];
        assert_eq!(
            swizzle_into(&[1; 128], &pitched, 0, &mut out),
            Err("memoryview assignment: lvalue and rvalue have different structures".to_string())
        );
        assert_eq!(out[..64], [1; 64]);
    }

    /// Garbage render-target registers give sizes past usize or past what a buffer can hold: the
    /// converters return Err before they allocate, instead of panicking or overflowing.
    #[test]
    fn oversized_surfaces_are_errors() {
        let base = 0x800;
        let mut regs = HashMap::from([
            (base, 0x1),
            (base + 4, 0x2340_0000),
            (base + 8, 0xFFF_FFFF),
            (base + 12, 0x1_FFFF),
            (base + 16, 0xCA), // 8 bytes a texel
            (base + 20, 4 << 4),
            (base + 24, 0xFFF_FFFF), // layers
            (base + 28, 0x100),
        ]);
        let layered = target_desc(reader(&regs), 0).unwrap();
        // Each layer's packed rows fit in usize, but not those of every layer.
        assert_eq!(
            deswizzle(&[0; 64], &layered, 0),
            Err("level 0 of the surface is larger than a buffer can hold".to_string())
        );
        let too_short = format!("16 linear bytes, level needs more than {}", usize::MAX);
        assert_eq!(swizzle(&[0; 16], &layered, 0), Err(too_short.clone()));
        let mut out = vec![7; 8];
        assert_eq!(
            swizzle_into(&[0; 16], &layered, 0, &mut out),
            Err(too_short)
        );
        assert_eq!(out, [7; 8]);
        // A volume of 0x10000 slices: its packed rows fit in usize but are more than isize::MAX.
        regs.insert(base + 20, 4 << 4 | 1 << 16);
        regs.insert(base + 24, 0x1_0000);
        let volume = target_desc(reader(&regs), 0).unwrap();
        assert_eq!(volume.depth, 0x1_0000);
        assert!(deswizzle(&[], &volume, 0).is_err());
        assert!(swizzle(&[0; 16], &volume, 0).is_err());
        // One layer of 2**45 bytes: the short input is the error, before the surface is allocated.
        let wide = SurfaceDesc::new(0, 0xFFF_FFFF, 0x1_FFFF, r8());
        assert_eq!(
            swizzle(&[0; 10], &wide, 0),
            Err(format!(
                "10 linear bytes, level needs {}",
                0xFFF_FFFF_usize * 0x1_FFFF
            ))
        );
        // Rows of blocks whose size does not fit in usize, and a shift past usize.
        let need = format!("need more than {}", usize::MAX);
        assert_eq!(
            untile(&[0; 10], usize::MAX, 2, 0, 0, false),
            Err(format!("10 block-linear bytes, 2 rows of blocks {need}"))
        );
        assert_eq!(
            tile(&[0; 10], 1, 1, 64, 0, false),
            Err(format!("10 linear bytes, 1 rows of blocks {need}"))
        );
        assert!(untile(&[0; 10], 1, 1, 0, 70, true).is_err());
    }

    #[test]
    fn tile_and_untile_round_trip() {
        for legacy in [false, true] {
            let padded = noise(2 * 3 * (GOB_SIZE << 3), 5);
            let tiled = tile(&padded, 2, 3, 2, 1, legacy).unwrap();
            assert_eq!(untile(&tiled, 2, 3, 2, 1, legacy).unwrap(), padded);
        }
    }
}
