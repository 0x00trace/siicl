//! The Vulkan device: one queue that does graphics and compute, buffers in the three kinds of
//! memory siicl needs, and one-shot command buffers.
//!
//! `Gpu::new` hands the device out in an `Arc`, and each buffer, image, pipeline and presenter made
//! from it holds one, so the device, its instance and the loader outlive what was made from them.

use std::ffi::{CStr, c_char};
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;

use crate::window::Window;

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
/// address, so shaders reach it through push constants with no descriptor sets. It is freed when
/// it is dropped: the GPU must be done with it by then, which the unsafe code that records its use
/// promises.
pub struct Buffer {
    gpu: Arc<Gpu>,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    address: vk::DeviceAddress,
    mapped: *mut u8,
}

impl Buffer {
    pub fn handle(&self) -> vk::Buffer {
        self.handle
    }

    /// The bytes asked for (the allocation may be larger).
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The address shaders reach the buffer at.
    pub fn address(&self) -> vk::DeviceAddress {
        self.address
    }

    /// The mapped bytes; empty for device memory.
    pub fn bytes(&self) -> &[u8] {
        if self.mapped.is_null() {
            return &[];
        }
        // SAFETY: the mapping covers `size` bytes for as long as the buffer lives, and the buffer's
        // Arc keeps the device, and so the mapping, alive.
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

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the handles came from this device, which the Arc keeps alive; whoever recorded
        // GPU work on the buffer promised to keep it until the GPU was done.
        unsafe {
            self.gpu.device.destroy_buffer(self.handle, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

/// An image with its own device memory, freed when it is dropped (as a `Buffer` is).
pub struct Image {
    gpu: Arc<Gpu>,
    handle: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    extent: vk::Extent3D,
    layers: u32,
}

impl Image {
    pub fn handle(&self) -> vk::Image {
        self.handle
    }

    pub fn format(&self) -> vk::Format {
        self.format
    }

    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }

    pub fn layers(&self) -> u32 {
        self.layers
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: as for a buffer.
        unsafe {
            self.gpu.device.destroy_image(self.handle, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

/// The queue and the command pool of `Gpu::submit`: Vulkan needs each used by one thread at a time.
struct Queue {
    handle: vk::Queue,
    pool: vk::CommandPool,
}

/// A Vulkan 1.3 device with one queue that does graphics and compute.
pub struct Gpu {
    entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    family: u32,
    pub name: String,
    /// The PCI vendor ID.
    pub vendor: u32,
    pub api_version: u32,
    /// In the vendor's own encoding.
    pub driver_version: u32,
    pub features: Features,
    swapchain: bool,
    /// Whether presents can signal fences (VK_EXT_swapchain_maintenance1).
    present_fences: bool,
    /// The instance extensions turned on.
    extensions: Vec<&'static CStr>,
    memory: vk::PhysicalDeviceMemoryProperties,
    queue: Mutex<Queue>,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

/// What `Gpu::open` made from the instance.
struct Opened {
    physical: vk::PhysicalDevice,
    props: vk::PhysicalDeviceProperties,
    family: u32,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    memory: vk::PhysicalDeviceMemoryProperties,
    features: Features,
    swapchain: bool,
    present_fences: bool,
}

/// A physical device that has what siicl needs.
struct Candidate {
    physical: vk::PhysicalDevice,
    props: vk::PhysicalDeviceProperties,
    family: u32,
    swapchain: bool,
    present_fences: bool,
}

/// The window's surface, made only to ask which devices and queues can present to it.
type Probe<'a> = (&'a ash::khr::surface::Instance, vk::SurfaceKHR);

impl Candidate {
    /// Better is greater: a device that can present when a window is wanted, then a discrete GPU.
    fn rank(&self) -> (bool, bool) {
        (
            self.swapchain,
            self.props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
        )
    }
}

const NEEDS: &str = "Vulkan 1.3, a queue for graphics and compute, 64-bit integers in shaders, buffer \
                     device addresses, dynamic rendering and synchronization2";

impl Gpu {
    /// Open the best device that has what siicl needs: the first that can present when
    /// `options.window` asks for that, and among those the first discrete GPU, or else the first.
    pub fn new(options: GpuOptions) -> Result<Arc<Gpu>> {
        Self::create(options, None)
    }

    /// Open the best device as `new` does with `GpuOptions::window`, where "can present" is asked
    /// of `window`'s surface: the device, and the queue family it uses, are ones that can show it.
    pub fn for_window(options: GpuOptions, window: &Window) -> Result<Arc<Gpu>> {
        Self::create(
            GpuOptions {
                window: true,
                ..options
            },
            Some(window),
        )
    }

    fn create(options: GpuOptions, window: Option<&Window>) -> Result<Arc<Gpu>> {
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
        let mut enabled: Vec<&'static CStr> = Vec::new();
        if options.validation {
            enabled.push(ash::ext::debug_utils::NAME);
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
                    enabled.push(name);
                }
            }
            // what the swapchain extension that gives presents fences needs of the instance
            let (caps2, maintenance) = (
                ash::khr::get_surface_capabilities2::NAME,
                ash::ext::surface_maintenance1::NAME,
            );
            if has(ash::khr::surface::NAME) && has(caps2) && has(maintenance) {
                enabled.extend([caps2, maintenance]);
            }
        }
        let extensions: Vec<*const c_char> = enabled.iter().map(|name| name.as_ptr()).collect();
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
        // A window needs the surface extension, besides one for its window system.
        let wanted = options.window && enabled.contains(&ash::khr::surface::NAME);
        let maintenance = enabled.contains(&ash::ext::surface_maintenance1::NAME);
        let surface_loader = wanted.then(|| ash::khr::surface::Instance::new(&entry, &instance));
        let probe = match (&surface_loader, window) {
            (Some(loader), Some(window)) => {
                match crate::window::create_surface(&entry, &instance, &enabled, window) {
                    Ok(surface) => Some((loader, surface)),
                    Err(err) => {
                        // SAFETY: nothing made from the instance is alive but the messenger.
                        unsafe {
                            if let Some((utils, m)) = messenger {
                                utils.destroy_debug_utils_messenger(m, None);
                            }
                            instance.destroy_instance(None);
                        }
                        return Err(err);
                    }
                }
            }
            _ => None,
        };
        let opened = Self::open(&instance, wanted, probe, maintenance);
        if let Some((loader, surface)) = probe {
            // SAFETY: nothing else uses the probe's surface.
            unsafe { loader.destroy_surface(surface, None) };
        }
        // The entry stays alive until the instance is destroyed: on success the Gpu holds both, and
        // on failure the instance goes below, before the entry.
        match opened {
            Ok(o) => {
                let name = o
                    .props
                    .device_name_as_c_str()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                Ok(Arc::new(Gpu {
                    entry,
                    instance,
                    physical: o.physical,
                    device: o.device,
                    family: o.family,
                    name,
                    vendor: o.props.vendor_id,
                    api_version: o.props.api_version,
                    driver_version: o.props.driver_version,
                    features: o.features,
                    swapchain: o.swapchain,
                    present_fences: o.present_fences,
                    extensions: enabled,
                    memory: o.memory,
                    queue: Mutex::new(Queue {
                        handle: o.queue,
                        pool: o.pool,
                    }),
                    messenger,
                }))
            }
            Err(err) => {
                // SAFETY: nothing made from the instance is alive but the messenger, and the entry
                // that loaded their functions is still here.
                unsafe {
                    if let Some((utils, m)) = messenger {
                        utils.destroy_debug_utils_messenger(m, None);
                    }
                    instance.destroy_instance(None);
                }
                drop(entry);
                Err(err)
            }
        }
    }

    /// Whether `physical` has what siicl needs, and its queue family for graphics and compute: one
    /// that can present to the probe's surface where one can. `maintenance` says whether the
    /// instance has what present fences need.
    ///
    /// # Safety
    /// `physical` must be a device of `instance`, and the probe's surface one of `instance`.
    unsafe fn candidate(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        window: bool,
        probe: Option<Probe<'_>>,
        maintenance: bool,
    ) -> Option<Candidate> {
        // SAFETY: plain queries of a live device; features2 is core in the Vulkan 1.3 checked
        // before it is called.
        unsafe {
            let props = instance.get_physical_device_properties(physical);
            if props.api_version < vk::API_VERSION_1_3 {
                return None;
            }
            let families = instance.get_physical_device_queue_family_properties(physical);
            let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
            let usable: Vec<u32> = (0..families.len() as u32)
                .filter(|&i| families[i as usize].queue_flags.contains(both))
                .collect();
            let &first = usable.first()?;
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut all = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut v12)
                .push_next(&mut v13);
            instance.get_physical_device_features2(physical, &mut all);
            let int64 = all.features.shader_int64;
            let needed = [
                int64,
                v12.buffer_device_address,
                v13.dynamic_rendering,
                v13.synchronization2,
            ];
            if needed.contains(&vk::FALSE) {
                return None;
            }
            let offered = instance
                .enumerate_device_extension_properties(physical)
                .unwrap_or_default();
            let offers = |name: &CStr| {
                offered
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(name))
            };
            let mut swapchain = window && offers(ash::khr::swapchain::NAME);
            let mut family = first;
            if let (true, Some((loader, surface))) = (swapchain, probe) {
                let presents = |&i: &u32| {
                    loader.get_physical_device_surface_support(physical, i, surface) == Ok(true)
                };
                match usable.iter().find(|i| presents(i)) {
                    Some(&i) => family = i,
                    None => swapchain = false,
                }
            }
            let present_fences =
                swapchain && maintenance && offers(ash::ext::swapchain_maintenance1::NAME) && {
                    let mut m1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
                    let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut m1);
                    instance.get_physical_device_features2(physical, &mut all);
                    m1.swapchain_maintenance1 == vk::TRUE
                };
            Some(Candidate {
                physical,
                props,
                family,
                swapchain,
                present_fences,
            })
        }
    }

    fn open(
        instance: &ash::Instance,
        window: bool,
        probe: Option<Probe<'_>>,
        maintenance: bool,
    ) -> Result<Opened> {
        // SAFETY: plain queries of a live instance.
        let devices =
            unsafe { instance.enumerate_physical_devices() }.check("vkEnumeratePhysicalDevices")?;
        if devices.is_empty() {
            return Err(VulkanError("no Vulkan device".into()));
        }
        let mut best: Option<Candidate> = None;
        for &dev in &devices {
            // SAFETY: the device and the probe's surface came from this instance.
            let Some(c) = (unsafe { Self::candidate(instance, dev, window, probe, maintenance) })
            else {
                continue;
            };
            if best.as_ref().is_none_or(|b| c.rank() > b.rank()) {
                best = Some(c);
            }
        }
        let Some(Candidate {
            physical,
            props,
            family,
            swapchain,
            present_fences,
        }) = best
        else {
            return Err(VulkanError(format!("no Vulkan device has {NEEDS}")));
        };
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
        let mut device_extensions: Vec<*const c_char> = Vec::new();
        if swapchain {
            device_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if present_fences {
            device_extensions.push(ash::ext::swapchain_maintenance1::NAME.as_ptr());
        }
        let mut m1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
            .swapchain_maintenance1(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled)
            .push_next(&mut v12)
            .push_next(&mut v13);
        if present_fences {
            info = info.push_next(&mut m1);
        }
        // SAFETY: the create info and its chain outlive the call.
        let device =
            unsafe { instance.create_device(physical, &info, None) }.check("vkCreateDevice")?;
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
                return Err(err);
            }
        };
        Ok(Opened {
            physical,
            props,
            family,
            device,
            queue,
            pool,
            memory,
            features,
            swapchain,
            present_fences,
        })
    }

    pub fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    pub fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// The device, to record commands with.
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// The queue family of the device's one queue.
    pub fn family(&self) -> u32 {
        self.family
    }

    /// Whether the device can present to a window (it was opened with `GpuOptions::window`).
    pub fn swapchain(&self) -> bool {
        self.swapchain
    }

    /// Whether presents can signal fences (VK_EXT_swapchain_maintenance1 is on).
    pub fn present_fences(&self) -> bool {
        self.present_fences
    }

    /// The instance extensions turned on.
    pub fn instance_extensions(&self) -> &[&'static CStr] {
        &self.extensions
    }

    /// Run `f` with the device's queue, which no other thread uses meanwhile: Vulkan needs submits
    /// and presents to a queue synchronized. `f` must not call `submit`, `with_queue` or
    /// `wait_idle`, which would wait for the queue it holds.
    pub fn with_queue<R>(&self, f: impl FnOnce(vk::Queue) -> R) -> R {
        let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        f(queue.handle)
    }

    /// Wait until the device has finished all its work.
    pub fn wait_idle(&self) -> Result<()> {
        // vkDeviceWaitIdle needs every queue of the device synchronized.
        let _queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: a live device, with its queue held.
        unsafe { self.device.device_wait_idle() }.check("vkDeviceWaitIdle")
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
    pub fn buffer(self: &Arc<Self>, size: u64, memory: Memory) -> Result<Buffer> {
        self.buffer_with_usage(size, memory, vk::BufferUsageFlags::empty())
    }

    /// A buffer as `buffer` makes, with `usage` besides.
    pub fn buffer_with_usage(
        self: &Arc<Self>,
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
            // Fresh memory holds no defined bytes, and bytes() lends them out as u8s: zeros, as
            // siicl.vk's host buffers start.
            if !mapped.is_null() {
                std::ptr::write_bytes(mapped, 0, size as usize);
            }
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle));
            Ok(Buffer {
                gpu: self.clone(),
                handle,
                memory: memory_handle,
                size,
                address,
                mapped,
            })
        }
    }

    /// A 2D image of `layers` layers in device memory, in the undefined layout.
    pub fn image_2d(
        self: &Arc<Self>,
        format: vk::Format,
        width: u32,
        height: u32,
        layers: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image> {
        let d = &self.device;
        // Vulkan doesn't check a request: an image it can't make is refused here.
        let refused = |why: &str| {
            Err(VulkanError(format!(
                "{} can't make a {width}x{height} image of {layers} layers in {format:?} for \
                 {usage:?}: {why}",
                self.name
            )))
        };
        if width == 0 || height == 0 || layers == 0 {
            return refused("it has no texels");
        }
        if format == vk::Format::UNDEFINED || usage.is_empty() {
            return refused("no format or no usage");
        }
        // SAFETY: a plain query of a live device.
        let limits = unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        };
        let Ok(limits) = limits else {
            return refused("the device doesn't support the format for that usage");
        };
        let max = limits.max_extent;
        if width > max.width || height > max.height || layers > limits.max_array_layers {
            return refused(&format!(
                "the device's largest is {}x{} of {} layers",
                max.width, max.height, limits.max_array_layers
            ));
        }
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
                gpu: self.clone(),
                handle,
                memory,
                format,
                extent,
                layers,
            })
        }
    }

    /// Record one command buffer with `record`, run it and wait for it. The queue stays held while
    /// `record` runs, so it must not call `submit`, `with_queue` or `wait_idle`.
    pub fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let d = &self.device;
        // The command pool and the queue are used by one thread at a time.
        let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        let pool = queue.pool;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .command_buffer_count(1);
        // SAFETY: a live device and pool; the command buffer and fence are freed before returning,
        // after the fence says the GPU is done (or after the device is idle, on a timeout).
        unsafe {
            let cb = d
                .allocate_command_buffers(&info)
                .check("vkAllocateCommandBuffers")?[0];
            let free = || d.free_command_buffers(pool, &[cb]);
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
                .queue_submit(queue.handle, &submit, fence)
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
        let pool = self
            .queue
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .pool;
        // SAFETY: what was made from the device holds an Arc of it, so nothing else is left; the
        // device is idle before its pool goes.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(pool, None);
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
    describe_on(name, vendor, api, driver, cfg!(windows))
}

/// `describe` on Windows (`windows`) or elsewhere, where Intel packs its driver version otherwise.
fn describe_on(name: &str, vendor: u32, api: u32, driver: u32, windows: bool) -> String {
    let api_text = format!(
        "Vulkan {}.{}.{}",
        api >> 22 & 0x7F,
        api >> 12 & 0x3FF,
        api & 0xFFF
    );
    let driver_text = if vendor == 0x10DE {
        // NVIDIA: 10 bits major, 8 minor, 8 secondary, 6 tertiary
        format!("{}.{:02}", driver >> 22, driver >> 14 & 0xFF)
    } else if vendor == 0x8086 && windows {
        // Intel on Windows: 18 bits major, 14 minor
        format!("{}.{}", driver >> 14, driver & 0x3FFF)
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
        // as tests/test_vk.py's test_the_driver_version_is_read_as_its_vendor_packs_it
        let (api, intel) = ((1 << 22) | (3 << 12) | 280, (101 << 14) | 5333);
        assert_eq!(
            describe_on("GPU", 0x8086, api, intel, true),
            "GPU, Vulkan 1.3.280, driver 101.5333"
        );
        assert_eq!(
            describe_on("GPU", 0x8086, api, intel, false),
            "GPU, Vulkan 1.3.280, driver 0.405.1237"
        );
    }

    #[test]
    fn images_the_device_cant_make_are_refused_before_vulkan_sees_them() {
        let validation = std::env::var_os("SIICL_VALIDATION").is_some();
        let gpu = match Gpu::new(GpuOptions {
            validation,
            window: false,
        }) {
            Ok(gpu) => gpu,
            Err(err) => {
                eprintln!("skipped: no Vulkan device: {err}");
                return;
            }
        };
        use vk::{Format as F, ImageUsageFlags as U};
        let usage = U::TRANSFER_SRC | U::TRANSFER_DST;
        let image = |format, width, height, layers, usage| {
            gpu.image_2d(format, width, height, layers, usage)
                .map(|image| image.extent())
        };
        assert!(image(F::R8G8B8A8_UNORM, 64, 36, 1, usage).is_ok());
        assert!(image(F::R8G8B8A8_UNORM, 0, 36, 1, usage).is_err());
        assert!(image(F::R8G8B8A8_UNORM, 64, 36, 0, usage).is_err());
        assert!(image(F::R8G8B8A8_UNORM, u32::MAX, 1, 1, usage).is_err());
        assert!(image(F::R8G8B8A8_UNORM, 1, 1, u32::MAX, usage).is_err());
        assert!(image(F::UNDEFINED, 64, 36, 1, usage).is_err());
        assert!(image(F::R8G8B8A8_UNORM, 64, 36, 1, U::empty()).is_err());
        // a color format as a depth buffer
        assert!(image(F::R8G8B8A8_UNORM, 64, 36, 1, U::DEPTH_STENCIL_ATTACHMENT).is_err());
        assert_eq!(validation_errors(), 0);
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
