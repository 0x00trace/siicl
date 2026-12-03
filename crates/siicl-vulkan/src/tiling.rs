//! Block-linear tiling on the GPU: one compute shader (`shaders/tiling.comp`) moves a level of a
//! surface between the GPU's block-linear layout and a padded linear image, in either direction.
//!
//! The padded linear image is what `siicl.surfaces._blocklinear` reads and writes: its rows are
//! `gobs_x` GOBs (64 bytes each) wide, and each depth slice holds whole rows of blocks. A buffer
//! to image copy then reads it with a row length of that pitch, so no step on the CPU touches the
//! texels.

use std::sync::Arc;

use ash::vk;

use crate::device::{Gpu, Result, VulkanError};

const SPIRV: &[u8] = include_bytes!("../shaders/tiling.spv");
/// What `glslc --version` said when it built tiling.spv.
#[cfg(test)]
const GLSLC_VERSION: &str = include_str!("../shaders/tiling.glslc-version");
const LOCAL_SIZE: u32 = 64;
const MAX_GROUPS_X: u32 = 65535;
pub const GOB_WIDTH: u32 = 64;
pub const GOB_HEIGHT: u32 = 8;
pub const GOB_SIZE: u32 = 512;

/// The shape of the blocks of one level of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// GOBs across a row of blocks (each block is one GOB wide).
    pub gobs_x: u32,
    /// Rows of blocks in a depth slice.
    pub blocks_y: u32,
    /// log2 of the GOBs a block has vertically.
    pub block_height_log2: u32,
    /// log2 of the GOBs a block has in depth.
    pub block_depth_log2: u32,
    /// Depth slices of the level.
    pub depth: u32,
    /// The older GPU generation's order of bytes in a GOB (`siicl.surfaces.legacy_gob`).
    pub legacy: bool,
}

impl Span {
    /// Bytes from one row of the padded linear image to the next.
    pub fn pitch(&self) -> u64 {
        u64::from(self.gobs_x) * u64::from(GOB_WIDTH)
    }

    /// Rows of the padded linear image in one depth slice. These sizes saturate at u64::MAX; the
    /// block exponents must be at most 5, as `siicl.surfaces` allows.
    pub fn rows_per_slice(&self) -> u64 {
        saturate(self.wide_rows())
    }

    /// Bytes of the padded linear image.
    pub fn linear_size(&self) -> u64 {
        saturate(self.wide_linear())
    }

    /// Bytes of the block-linear level.
    pub fn tiled_size(&self) -> u64 {
        saturate(self.wide_tiled())
    }

    // The sizes in a type wide enough for any span with exponents up to 5.

    fn wide_rows(&self) -> u128 {
        (u128::from(self.blocks_y) * u128::from(GOB_HEIGHT)) << self.block_height_log2
    }

    fn wide_linear(&self) -> u128 {
        u128::from(self.pitch()) * self.wide_rows() * u128::from(self.depth)
    }

    fn wide_tiled(&self) -> u128 {
        let blocks_z = self.depth.div_ceil(1 << self.block_depth_log2);
        u128::from(self.gobs_x)
            * u128::from(self.blocks_y)
            * u128::from(blocks_z)
            * (u128::from(GOB_SIZE) << (self.block_height_log2 + self.block_depth_log2))
    }
}

fn saturate(n: u128) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// The largest block height and depth, in log2 of GOBs, as `siicl.surfaces` allows.
const MAX_BLOCK_LOG2: u32 = 5;

/// The most bytes the shader reaches in a buffer: Vulkan lets a driver compute the byte offset of
/// an array element in 32 bits, whatever the buffer's address.
const MAX_BUFFER_BYTES: u128 = 1 << 32;

/// The 16-byte pieces of the span's linear image, and the workgroups across and down that move
/// them; None when there is nothing to move. A span whose linear image or block-linear bytes are
/// past 4 GiB, which the shader's array offsets may not reach, is refused; so is one whose sizes
/// or invocations don't fit the shader's 32-bit integers.
fn dispatch_size(span: &Span) -> Result<Option<(u32, u32, u32)>> {
    let too_large = || VulkanError(format!("the GPU can't tile a span this large: {span:?}"));
    if span.block_height_log2 > MAX_BLOCK_LOG2 || span.block_depth_log2 > MAX_BLOCK_LOG2 {
        return Err(VulkanError(format!(
            "blocks of a span too high or deep: {span:?}"
        )));
    }
    let fits = |n: u128| u32::try_from(n).is_ok();
    let per_slice = u128::from(span.gobs_x) * 4 * span.wide_rows();
    let pieces = span.wide_linear() / 16;
    if span.wide_linear() > MAX_BUFFER_BYTES || span.wide_tiled() > MAX_BUFFER_BYTES {
        return Err(too_large());
    }
    if !fits(per_slice) || !fits(span.wide_tiled() / 16) || !fits(pieces) {
        return Err(too_large());
    }
    let total = pieces as u32;
    if total == 0 {
        return Ok(None);
    }
    let groups = total.div_ceil(LOCAL_SIZE);
    let x = groups.min(MAX_GROUPS_X);
    let y = groups.div_ceil(x);
    // The shader's invocation index must not wrap.
    if u64::from(x) * u64::from(y) * u64::from(LOCAL_SIZE) > 1 << 32 {
        return Err(too_large());
    }
    Ok(Some((total, x, y)))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    tiled: u64,
    linear: u64,
    gobs_x: u32,
    blocks_y: u32,
    bh: u32,
    bd: u32,
    total: u32,
    flags: u32,
}

/// The tiling pipeline of one device.
pub struct Tiler {
    gpu: Arc<Gpu>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Tiler {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Tiler> {
        let d = gpu.device();
        let words: Vec<u32> = SPIRV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Params>() as u32)];
        // SAFETY: a live device; the module is destroyed once the pipeline holds the code, and the
        // layout is destroyed if the pipeline can't be made.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|err| VulkanError(format!("vkCreateShaderModule failed: {err:?}")))?;
            let layout = match d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                None,
            ) {
                Ok(layout) => layout,
                Err(err) => {
                    d.destroy_shader_module(module, None);
                    return Err(VulkanError(format!(
                        "vkCreatePipelineLayout failed: {err:?}"
                    )));
                }
            };
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            d.destroy_shader_module(module, None);
            match made {
                Ok(pipelines) => Ok(Tiler {
                    gpu: gpu.clone(),
                    layout,
                    pipeline: pipelines[0],
                }),
                Err((_, err)) => {
                    d.destroy_pipeline_layout(layout, None);
                    Err(VulkanError(format!(
                        "vkCreateComputePipelines failed: {err:?}"
                    )))
                }
            }
        }
    }

    /// Record the move of one level between the block-linear bytes at device address `tiled` and
    /// the padded linear image at `linear`: into the linear image when `to_linear`, else back.
    /// Fails, recording nothing, for a span the shader can't address.
    ///
    /// # Safety
    /// - `cb` is a command buffer of this tiler's device, recording, outside a render pass.
    /// - `tiled` and `linear` are 16-byte aligned device addresses of this device, with
    ///   `span.tiled_size()` and `span.linear_size()` bytes of live buffers there, which don't
    ///   overlap.
    /// - The tiler and those buffers stay alive, and the CPU neither borrows nor writes the bytes
    ///   the move writes, nor writes the bytes it reads, until the GPU has run `cb`.
    /// - The caller orders the move against other work on those bytes with barriers, and adds a
    ///   barrier to the host before the CPU reads what it wrote.
    pub unsafe fn record(
        &self,
        cb: vk::CommandBuffer,
        tiled: vk::DeviceAddress,
        linear: vk::DeviceAddress,
        span: &Span,
        to_linear: bool,
    ) -> Result<()> {
        let Some((total, x, y)) = dispatch_size(span)? else {
            return Ok(());
        };
        let params = Params {
            tiled,
            linear,
            gobs_x: span.gobs_x,
            blocks_y: span.blocks_y,
            bh: span.block_height_log2,
            bd: span.block_depth_log2,
            total,
            flags: u32::from(to_linear) | u32::from(span.legacy) << 1,
        };
        let d = self.gpu.device();
        // SAFETY: Params is plain data of the push constant range's size; the caller promises the
        // rest.
        unsafe {
            let bytes =
                std::slice::from_raw_parts((&raw const params).cast::<u8>(), size_of::<Params>());
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(cb, x, y, 1);
        }
        Ok(())
    }
}

impl Drop for Tiler {
    fn drop(&mut self) {
        // SAFETY: the Arc keeps the device alive, and whoever recorded a move promised to keep the
        // tiler until the GPU had run it.
        unsafe {
            let d = self.gpu.device();
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Byte offset inside a GOB of byte column `x` (0-63) on row `y` (0-7), as `siicl.surfaces.gob_offset`.
pub fn gob_offset(x: u32, y: u32, legacy: bool) -> u32 {
    if legacy {
        (x / 32) * 256 + (y % 8 / 2) * 64 + (x % 32 / 16) * 32 + (y % 2) * 16 + x % 16
    } else {
        (x / 32) * 256 + (y % 8 / 4) * 128 + (x % 32 / 16) * 64 + (y % 4) * 16 + x % 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{GpuOptions, Memory};

    /// The padded linear image of `tiled`, one byte at a time.
    fn untile_reference(tiled: &[u8], s: &Span) -> Vec<u8> {
        let mut out = vec![0; s.linear_size() as usize];
        let (pitch, rows) = (s.pitch() as u32, s.rows_per_slice() as u32);
        let block = GOB_SIZE << (s.block_height_log2 + s.block_depth_log2);
        for z in 0..s.depth {
            for row in 0..rows {
                for x in 0..pitch {
                    let (gy, by) = (row / GOB_HEIGHT, (row / GOB_HEIGHT) >> s.block_height_log2);
                    let g = gy & ((1 << s.block_height_log2) - 1);
                    let (bz, zz) = (z >> s.block_depth_log2, z & ((1 << s.block_depth_log2) - 1));
                    let blocks = (bz * s.blocks_y + by) * s.gobs_x + x / GOB_WIDTH;
                    let t = blocks * block
                        + ((zz << s.block_height_log2) | g) * GOB_SIZE
                        + gob_offset(x % 64, row % 8, s.legacy);
                    out[((z * rows + row) * pitch + x) as usize] = tiled[t as usize];
                }
            }
        }
        out
    }

    fn gpu() -> Option<Arc<Gpu>> {
        // SIICL_VALIDATION=1 turns the validation layer on, which then fails the test on any message.
        let validation = std::env::var_os("SIICL_VALIDATION").is_some();
        match Gpu::new(GpuOptions {
            validation,
            window: false,
        }) {
            Ok(gpu) => Some(gpu),
            Err(err) => {
                eprintln!("skipped: no Vulkan device: {err}");
                None
            }
        }
    }

    #[test]
    fn the_shader_matches_its_source() {
        let Ok(out) = std::process::Command::new("glslc")
            .arg("--version")
            .output()
        else {
            eprintln!("skipped: no glslc");
            return;
        };
        assert!(out.status.success());
        // Other versions of glslc compile the same source to other bytes.
        let version = String::from_utf8_lossy(&out.stdout);
        if version.trim() != GLSLC_VERSION.trim() {
            eprintln!(
                "skipped: this glslc is {:?}, and {:?} built tiling.spv",
                version.trim(),
                GLSLC_VERSION.trim()
            );
            return;
        }
        let dir = env!("CARGO_MANIFEST_DIR");
        let path = std::env::temp_dir().join(format!("siicl-tiling-{}.spv", std::process::id()));
        let status = std::process::Command::new("glslc")
            .args([
                "-O",
                "--target-env=vulkan1.3",
                &format!("{dir}/shaders/tiling.comp"),
                "-o",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let built = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(
            built == SPIRV,
            "shaders/tiling.spv is older than tiling.comp: rebuild it as the source says"
        );
    }

    #[test]
    fn spans_the_shader_cannot_address_are_refused() {
        let span = |gobs_x, blocks_y, depth| Span {
            gobs_x,
            blocks_y,
            block_height_log2: 4,
            block_depth_log2: 0,
            depth,
            legacy: false,
        };
        // 4 GiB, as far as a 32-bit byte offset of an array element reaches
        let big = span(256, 256, 8);
        assert_eq!((big.tiled_size(), big.linear_size()), (4 << 30, 4 << 30));
        let (total, x, y) = dispatch_size(&big).unwrap().unwrap();
        assert_eq!(u64::from(total), big.linear_size() / 16);
        assert!(u64::from(x) * u64::from(y) * 64 >= u64::from(total));
        assert!(dispatch_size(&span(256, 256, 9)).is_err(), "4.5 GiB");
        assert!(dispatch_size(&span(256, 256, 16)).is_err(), "8 GiB");
        assert!(dispatch_size(&span(1, u32::MAX, 1)).is_err());
        assert!(
            dispatch_size(&Span {
                block_height_log2: 6,
                ..span(1, 1, 1)
            })
            .is_err()
        );
        assert_eq!(dispatch_size(&span(0, 1, 1)).unwrap(), None);
        // 2^64 bytes, which a u64 size wraps to 0
        let wraps = Span {
            block_height_log2: 0,
            ..span(1, 1 << 24, 1 << 31)
        };
        assert_eq!(wraps.linear_size(), u64::MAX);
        assert!(dispatch_size(&wraps).is_err());
    }

    #[test]
    fn levels_move_to_linear_and_back_on_the_gpu() {
        let Some(gpu) = gpu() else { return };
        let tiler = Tiler::new(&gpu).unwrap();
        let spans = [
            Span {
                gobs_x: 3,
                blocks_y: 2,
                block_height_log2: 1,
                block_depth_log2: 0,
                depth: 1,
                legacy: false,
            },
            Span {
                gobs_x: 2,
                blocks_y: 1,
                block_height_log2: 0,
                block_depth_log2: 1,
                depth: 2,
                legacy: true,
            },
            Span {
                gobs_x: 1,
                blocks_y: 3,
                block_height_log2: 4,
                block_depth_log2: 0,
                depth: 1,
                legacy: false,
            },
            Span {
                gobs_x: 5,
                blocks_y: 1,
                block_height_log2: 2,
                block_depth_log2: 2,
                depth: 4,
                legacy: true,
            },
        ];
        for s in spans {
            let mut tiled = gpu.buffer(s.tiled_size(), Memory::Upload).unwrap();
            for (i, b) in tiled.bytes_mut().iter_mut().enumerate() {
                *b = (i * 131 + i / 251) as u8;
            }
            let linear = gpu.buffer(s.linear_size(), Memory::Readback).unwrap();
            let back = gpu.buffer(s.tiled_size(), Memory::Readback).unwrap();
            let barrier = |cb, dst_stage, dst_access| {
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(dst_access)];
                // SAFETY: cb is recording.
                unsafe {
                    gpu.device().cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                }
            };
            gpu.submit(|cb| {
                // SAFETY: cb is recording; the buffers are this device's, of the span's sizes, and
                // outlive the submit, which waits for the GPU.
                unsafe {
                    let (t, l, b) = (tiled.address(), linear.address(), back.address());
                    tiler.record(cb, t, l, &s, true).unwrap();
                    barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_READ,
                    );
                    tiler.record(cb, b, l, &s, false).unwrap();
                }
                // the CPU reads both results
                barrier(cb, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
            })
            .unwrap();
            assert!(
                linear.bytes() == untile_reference(tiled.bytes(), &s),
                "{s:?}"
            );
            assert!(back.bytes() == tiled.bytes(), "{s:?}");
        }
        assert_eq!(crate::validation_errors(), 0);
    }
}
