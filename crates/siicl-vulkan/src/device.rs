//! The Vulkan device: one queue that does graphics and compute, buffers in the three kinds of
//! memory siicl needs, and one-shot command buffers.

use std::ffi::{CStr, c_char};
use std::fmt;

use ash::vk;

/// What went wrong in a Vulkan call, or why no device fits.
#[derive(Debug, Clone)]
pub struct VulkanError(pub String);

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VulkanError {}

pub type Result<T> = std::result::Result<T, VulkanError>;

trait Check<T> {
    fn check(self, what: &str) -> Result<T>;
}

impl<T> Check<T> for std::result::Result<T, vk::Result> {
    fn check(self, what: &str) -> Result<T> {
        self.map_err(|err| VulkanError(format!("{what} failed: {err:?}")))
    }
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Validation messages of severity error, from every device opened with validation.
static VALIDATION_ERRORS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many validation errors devices opened with `GpuOptions::validation` have reported.
pub fn validation_errors() -> usize {
    VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed)
}

unsafe extern "system" fn on_validation(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        VALIDATION_ERRORS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: the layer passes a valid message for the length of the call.
    let text = unsafe { data.as_ref() }
        .and_then(|d| unsafe { d.message_as_c_str() })
        .map(|m| m.to_string_lossy().into_owned())
        .unwrap_or_default();
    eprintln!("vulkan validation ({severity:?}): {text}");
    vk::FALSE
}

/// How to open the device.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuOptions {
    /// Turn the Khronos validation layer on.
    pub validation: bool,
    /// Turn on the extensions a window's swapchain needs, where the loader and device have them.
    pub window: bool,
}

/// Optional features that draws use when the device has them, as `siicl.vk.OPTIONAL_FEATURES`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Features {
    pub independent_blend: bool,
    pub depth_clamp: bool,
    pub fill_mode_non_solid: bool,
    pub multi_viewport: bool,
    pub vertex_pipeline_stores_and_atomics: bool,
    pub fragment_stores_and_atomics: bool,
    pub shader_clip_distance: bool,
}

/// Where a buffer's memory is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    /// Only the GPU reads and writes it.
    Device,
    /// The CPU writes it and the GPU reads it (write-combined is fine).
    Upload,
    /// The GPU writes it and the CPU reads it: cached where the device has such memory, since
    /// reading uncached memory, which NVIDIA's first host-visible type is, is many times slower.
    Readback,
}

/// A buffer with its own memory, mapped when the CPU can see it. Every buffer has a device
/// address, so shaders reach it through push constants with no descriptor sets.
pub struct Buffer {
    pub handle: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub address: vk::DeviceAddress,
    mapped: *mut u8,
}

impl Buffer {
    /// The mapped bytes; empty for device memory.
    pub fn bytes(&self) -> &[u8] {
        if self.mapped.is_null() {
            return &[];
        }
        // SAFETY: the mapping covers `size` bytes for as long as the buffer lives.
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }

    /// The mapped bytes, to write; empty for device memory.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        if self.mapped.is_null() {
            return &mut [];
        }
        // SAFETY: as in bytes(), and &mut self keeps the slice unique on the CPU side.
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size as usize) }
    }
}

/// An image with its own device memory.
pub struct Image {
    pub handle: vk::Image,
    pub memory: vk::DeviceMemory,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub layers: u32,
}

/// A Vulkan 1.3 device with one queue that does graphics and compute.
pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub name: String,
    /// The PCI vendor ID.
    pub vendor: u32,
    pub api_version: u32,
    /// In the vendor's own encoding.
    pub driver_version: u32,
    pub features: Features,
    /// Whether the device can present to a window (it was opened with `GpuOptions::window`).
    pub swapchain: bool,
    memory: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

impl Gpu {
    /// Open the best device: the first discrete GPU, or else the first device.
    pub fn new(options: GpuOptions) -> Result<Gpu> {
        // SAFETY: loading the system's Vulkan loader runs its initialisation, which is sound.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|err| VulkanError(format!("{} not found: {err}", loader_name())))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"siicl")
            .engine_name(c"siicl")
            .api_version(vk::API_VERSION_1_3);
        let layers: Vec<*const c_char> = if options.validation {
            vec![VALIDATION_LAYER.as_ptr()]
        } else {
            vec![]
        };
        let mut extensions: Vec<*const c_char> = Vec::new();
        if options.validation {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if options.window {
            // SAFETY: a plain query of the loader.
            let offered =
                unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
            let has = |name: &CStr| {
                offered
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(name))
            };
            for name in [
                ash::khr::surface::NAME,
                ash::khr::win32_surface::NAME,
                ash::khr::xlib_surface::NAME,
                ash::khr::xcb_surface::NAME,
                ash::khr::wayland_surface::NAME,
            ] {
                if has(name) {
                    extensions.push(name.as_ptr());
                }
            }
        }
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(on_validation));
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if options.validation {
            info = info.push_next(&mut messenger_info); // reports what instance creation itself finds
        }
        // SAFETY: the create info and what it points to outlive the call.
        let instance = unsafe { entry.create_instance(&info, None) }.check("vkCreateInstance")?;
        let messenger = if options.validation {
            let utils = ash::ext::debug_utils::Instance::new(&entry, &instance);
            // SAFETY: a live instance with the extension on.
            match unsafe { utils.create_debug_utils_messenger(&messenger_info, None) } {
                Ok(m) => Some((utils, m)),
                Err(err) => {
                    // SAFETY: nothing else was made from the instance.
                    unsafe { instance.destroy_instance(None) };
                    return Err(VulkanError(format!(
                        "vkCreateDebugUtilsMessengerEXT failed: {err:?}"
                    )));
                }
            }
        } else {
            None
        };
        match Self::open(entry, instance, options.window) {
            Ok(mut gpu) => {
                gpu.messenger = messenger;
                Ok(gpu)
            }
            Err((instance, err)) => {
                // SAFETY: nothing made from the instance is alive but the messenger.
                unsafe {
                    if let Some((utils, m)) = messenger {
                        utils.destroy_debug_utils_messenger(m, None);
                    }
                    instance.destroy_instance(None);
                }
                Err(err)
            }
        }
    }

    #[allow(clippy::result_large_err)] // the instance comes back to be destroyed, once
    fn open(
        entry: ash::Entry,
        instance: ash::Instance,
        window: bool,
    ) -> std::result::Result<Gpu, (ash::Instance, VulkanError)> {
        macro_rules! fail {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(err) => return Err((instance, err)),
                }
            };
        }
        // SAFETY: plain queries of a live instance.
        let devices = fail!(
            unsafe { instance.enumerate_physical_devices() }.check("vkEnumeratePhysicalDevices")
        );
        let mut best: Option<(vk::PhysicalDevice, vk::PhysicalDeviceProperties)> = None;
        for &dev in &devices {
            // SAFETY: as above.
            let props = unsafe { instance.get_physical_device_properties(dev) };
            if best.is_none() || props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                best = Some((dev, props));
            }
        }
        let Some((physical, props)) = best else {
            return Err((instance, VulkanError("no Vulkan device".into())));
        };
        if props.api_version < vk::API_VERSION_1_3 {
            return Err((
                instance,
                VulkanError("the Vulkan device has no Vulkan 1.3".into()),
            ));
        }
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        // SAFETY: as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let Some(family) = families.iter().position(|f| f.queue_flags.contains(both)) else {
            return Err((
                instance,
                VulkanError("the Vulkan device has no queue for graphics and compute".into()),
            ));
        };
        let family = family as u32;
        // SAFETY: as above.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let supported = unsafe { instance.get_physical_device_features(physical) };
        let on = |b: vk::Bool32| b == vk::TRUE;
        let features = Features {
            independent_blend: on(supported.independent_blend),
            depth_clamp: on(supported.depth_clamp),
            fill_mode_non_solid: on(supported.fill_mode_non_solid),
            multi_viewport: on(supported.multi_viewport),
            vertex_pipeline_stores_and_atomics: on(supported.vertex_pipeline_stores_and_atomics),
            fragment_stores_and_atomics: on(supported.fragment_stores_and_atomics),
            shader_clip_distance: on(supported.shader_clip_distance),
        };
        let enabled = vk::PhysicalDeviceFeatures {
            shader_int64: vk::TRUE,
            independent_blend: supported.independent_blend,
            depth_clamp: supported.depth_clamp,
            fill_mode_non_solid: supported.fill_mode_non_solid,
            multi_viewport: supported.multi_viewport,
            vertex_pipeline_stores_and_atomics: supported.vertex_pipeline_stores_and_atomics,
            fragment_stores_and_atomics: supported.fragment_stores_and_atomics,
            shader_clip_distance: supported.shader_clip_distance,
            ..Default::default()
        };
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let priority = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priority)];
        // SAFETY: a plain query of a live device.
        let offered =
            unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let swapchain = window
            && offered
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME));
        let device_extensions: Vec<*const c_char> = if swapchain {
            vec![ash::khr::swapchain::NAME.as_ptr()]
        } else {
            vec![]
        };
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled)
            .push_next(&mut v12)
            .push_next(&mut v13);
        // SAFETY: the create info and its chain outlive the call.
        let device =
            fail!(unsafe { instance.create_device(physical, &info, None) }.check("vkCreateDevice"));
        // SAFETY: family and index 0 were asked for above.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a live device.
        let pool = match unsafe { device.create_command_pool(&pool_info, None) }
            .check("vkCreateCommandPool")
        {
            Ok(pool) => pool,
            Err(err) => {
                // SAFETY: nothing else was made from the device.
                unsafe { device.destroy_device(None) };
                return Err((instance, err));
            }
        };
        Ok(Gpu {
            entry,
            instance,
            physical,
            device,
            queue,
            family,
            name,
            vendor: props.vendor_id,
            api_version: props.api_version,
            driver_version: props.driver_version,
            features,
            swapchain,
            memory,
            pool,
            messenger: None,
        })
    }

    /// The device's name, the Vulkan version it supports and its driver's version, for logs.
    pub fn description(&self) -> String {
        describe(
            &self.name,
            self.vendor,
            self.api_version,
            self.driver_version,
        )
    }

    /// The first memory type of `bits` with all of `flags`, and with `prefer` too if one has it.
    pub fn memory_type(
        &self,
        bits: u32,
        flags: vk::MemoryPropertyFlags,
        prefer: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        memory_type(&self.memory, bits, flags, prefer)
    }

    /// A buffer of `size` bytes in `memory`, usable for transfers, as storage and by address.
    pub fn buffer(&self, size: u64, memory: Memory) -> Result<Buffer> {
        self.buffer_with_usage(size, memory, vk::BufferUsageFlags::empty())
    }

    /// A buffer as `buffer` makes, with `usage` besides.
    pub fn buffer_with_usage(
        &self,
        size: u64,
        memory: Memory,
        usage: vk::BufferUsageFlags,
    ) -> Result<Buffer> {
        let d = &self.device;
        let usage = usage
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let info = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage);
        // SAFETY: a live device; each handle made here is freed on every failure path below.
        unsafe {
            let handle = d.create_buffer(&info, None).check("vkCreateBuffer")?;
            let reqs = d.get_buffer_memory_requirements(handle);
            use vk::MemoryPropertyFlags as F;
            let (flags, prefer) = match memory {
                Memory::Device => (F::DEVICE_LOCAL, F::empty()),
                Memory::Upload => (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
                Memory::Readback => (F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
            };
            let kind = match self.memory_type(reqs.memory_type_bits, flags, prefer) {
                Ok(kind) => kind,
                Err(err) => {
                    d.destroy_buffer(handle, None);
                    return Err(err);
                }
            };
            let mut address_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(kind)
                .push_next(&mut address_info);
            let memory_handle = match d.allocate_memory(&alloc, None).check("vkAllocateMemory") {
                Ok(m) => m,
                Err(err) => {
                    d.destroy_buffer(handle, None);
                    return Err(err);
                }
            };
            let mapped = if memory == Memory::Device {
                Ok(std::ptr::null_mut())
            } else {
                d.map_memory(
                    memory_handle,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
                .check("vkMapMemory")
                .map(|p| p.cast::<u8>())
            };
            let bound = d
                .bind_buffer_memory(handle, memory_handle, 0)
                .check("vkBindBufferMemory");
            let (mapped, ()) = match mapped.and_then(|m| bound.map(|()| (m, ()))) {
                Ok(ok) => ok,
                Err(err) => {
                    d.destroy_buffer(handle, None);
                    d.free_memory(memory_handle, None);
                    return Err(err);
                }
            };
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle));
            Ok(Buffer {
                handle,
                memory: memory_handle,
                size,
                address,
                mapped,
            })
        }
    }

    /// Free a buffer. The GPU must be done with it.
    pub fn destroy_buffer(&self, buffer: Buffer) {
        // SAFETY: the caller says the GPU no longer uses it; the handles came from this device.
        unsafe {
            self.device.destroy_buffer(buffer.handle, None);
            self.device.free_memory(buffer.memory, None);
        }
    }

    /// A 2D image of `layers` layers in device memory, in the undefined layout.
    pub fn image_2d(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        layers: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image> {
        let d = &self.device;
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: a live device; the image is destroyed on every failure path.
        unsafe {
            let handle = d.create_image(&info, None).check("vkCreateImage")?;
            let reqs = d.get_image_memory_requirements(handle);
            let memory = self
                .memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
                .and_then(|kind| {
                    let alloc = vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(kind);
                    d.allocate_memory(&alloc, None).check("vkAllocateMemory")
                });
            let memory = match memory {
                Ok(m) => m,
                Err(err) => {
                    d.destroy_image(handle, None);
                    return Err(err);
                }
            };
            if let Err(err) = d
                .bind_image_memory(handle, memory, 0)
                .check("vkBindImageMemory")
            {
                d.destroy_image(handle, None);
                d.free_memory(memory, None);
                return Err(err);
            }
            Ok(Image {
                handle,
                memory,
                format,
                extent,
                layers,
            })
        }
    }

    /// Free an image. The GPU must be done with it.
    pub fn destroy_image(&self, image: Image) {
        // SAFETY: the caller says the GPU no longer uses it; the handles came from this device.
        unsafe {
            self.device.destroy_image(image.handle, None);
            self.device.free_memory(image.memory, None);
        }
    }

    /// Record one command buffer with `record`, run it and wait for it.
    pub fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let d = &self.device;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        // SAFETY: a live device and pool; the command buffer and fence are freed before returning,
        // after the fence says the GPU is done (or after the device is idle, on a timeout).
        unsafe {
            let cb = d
                .allocate_command_buffers(&info)
                .check("vkAllocateCommandBuffers")?[0];
            let free = || d.free_command_buffers(self.pool, &[cb]);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if let Err(err) = d
                .begin_command_buffer(cb, &begin)
                .check("vkBeginCommandBuffer")
            {
                free();
                return Err(err);
            }
            record(cb);
            if let Err(err) = d.end_command_buffer(cb).check("vkEndCommandBuffer") {
                free();
                return Err(err);
            }
            let fence = match d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .check("vkCreateFence")
            {
                Ok(f) => f,
                Err(err) => {
                    free();
                    return Err(err);
                }
            };
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let mut result = d
                .queue_submit(self.queue, &submit, fence)
                .check("vkQueueSubmit");
            if result.is_ok() {
                result = match d.wait_for_fences(&[fence], true, 120_000_000_000) {
                    Ok(()) => Ok(()),
                    Err(err) => {
                        let _ = d.device_wait_idle();
                        Err(VulkanError(format!("the GPU work did not finish: {err:?}")))
                    }
                };
            }
            d.destroy_fence(fence, None);
            free();
            result
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: the device is idle before anything made from it is destroyed.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((utils, m)) = self.messenger.take() {
                utils.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// The file name of the system's Vulkan loader.
pub fn loader_name() -> &'static str {
    if cfg!(windows) {
        "vulkan-1.dll"
    } else {
        "libvulkan.so.1"
    }
}

/// A device's description for logs, as `siicl.vk.Gpu.description` writes it.
pub fn describe(name: &str, vendor: u32, api: u32, driver: u32) -> String {
    let api_text = format!(
        "Vulkan {}.{}.{}",
        api >> 22 & 0x7F,
        api >> 12 & 0x3FF,
        api & 0xFFF
    );
    let driver_text = if vendor == 0x10DE {
        // NVIDIA: 10 bits major, 8 minor, 8 secondary, 6 tertiary
        format!("{}.{:02}", driver >> 22, driver >> 14 & 0xFF)
    } else {
        format!(
            "{}.{}.{}",
            driver >> 22,
            driver >> 12 & 0x3FF,
            driver & 0xFFF
        )
    };
    format!("{name}, {api_text}, driver {driver_text}")
}

/// The first memory type of `bits` with all of `flags`, and with `prefer` too if one has it.
pub fn memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    flags: vk::MemoryPropertyFlags,
    prefer: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let wants: &[vk::MemoryPropertyFlags] = if prefer.is_empty() {
        &[flags]
    } else {
        &[flags | prefer, flags]
    };
    for &want in wants {
        for i in 0..props.memory_type_count {
            if bits >> i & 1 == 1 && props.memory_types[i as usize].property_flags.contains(want) {
                return Ok(i);
            }
        }
    }
    Err(VulkanError(format!(
        "no memory type with flags {:#x}",
        flags.as_raw()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_describes_itself_with_its_vulkan_and_driver_versions() {
        let api = (1 << 22) | (4 << 12) | 303;
        assert_eq!(
            describe("GPU", 0x10DE, api, (621 << 22) | (47 << 14)),
            "GPU, Vulkan 1.4.303, driver 621.47"
        );
        assert_eq!(
            describe("GPU", 0x10005, api, (25 << 22) | (3 << 12) | 1),
            "GPU, Vulkan 1.4.303, driver 25.3.1"
        );
    }

    #[test]
    fn host_buffers_prefer_cached_memory() {
        use vk::MemoryPropertyFlags as F;
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 3,
            ..Default::default()
        };
        // NVIDIA lists write-combined memory first
        for (i, f) in [
            F::DEVICE_LOCAL,
            F::HOST_VISIBLE | F::HOST_COHERENT,
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
        ]
        .into_iter()
        .enumerate()
        {
            props.memory_types[i].property_flags = f;
        }
        let visible = F::HOST_VISIBLE | F::HOST_COHERENT;
        assert_eq!(memory_type(&props, 0b111, visible, F::empty()).unwrap(), 1);
        assert_eq!(
            memory_type(&props, 0b111, visible, F::HOST_CACHED).unwrap(),
            2
        );
        assert_eq!(
            memory_type(&props, 0b011, visible, F::HOST_CACHED).unwrap(),
            1
        ); // none cached: any will do
        assert!(memory_type(&props, 0b001, visible, F::empty()).is_err());
    }
}
