//! siicl's Vulkan backend: the device, GPU-side surface work, the draws and the window.
//!
//! It runs on any Vulkan 1.3 device: on the reference host that is the RTX 5080 on Windows, and
//! Mesa's lavapipe in WSL, which renders right but on the CPU.

pub mod device;
pub mod tiling;
pub mod window;

pub use device::{Buffer, Gpu, GpuOptions, Image, Memory, VulkanError, validation_errors};
