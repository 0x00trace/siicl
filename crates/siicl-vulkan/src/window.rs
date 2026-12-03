//! The window siicl shows the game in, and its swapchain.
//!
//! The window is a winit window whose events are pumped by whoever owns it (the boot, between
//! guest time slices), so it needs no thread of its own. A present blits the game's image to the
//! swapchain on the GPU: no frame is read back to the CPU to be shown.
//!
//! On Linux, winit loads libxkbcommon for the keyboard, and on X11 libxkbcommon-x11 too (pacman
//! packages `libxkbcommon` and `libxkbcommon-x11`): `Window::open` fails when one is missing.

use std::cell::RefCell;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::platform::pump_events::EventLoopExtPumpEvents;
use winit::raw_window_handle::{
    HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use winit::window::{Window as WinitWindow, WindowId};

use crate::device::{Gpu, Result, VulkanError};

thread_local! {
    /// winit makes one event loop a process: a window opened after another is closed reuses it,
    /// on the thread that made it.
    static EVENT_LOOP: RefCell<Option<EventLoop<()>>> = const { RefCell::new(None) };
}

/// What happened to the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Close,
    Key { code: KeyCode, down: bool },
}

struct App {
    title: String,
    size: (u32, u32),
    /// Shared with the presenter, whose surface needs the native window alive.
    window: Option<Arc<WinitWindow>>,
    events: Vec<Event>,
    error: Option<String>,
    resized: bool,
}

impl App {
    fn make_window(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.error.is_some() {
            return;
        }
        let attributes = WinitWindow::default_attributes()
            .with_title(self.title.clone())
            .with_inner_size(LogicalSize::new(self.size.0, self.size.1));
        match event_loop.create_window(attributes) {
            Ok(window) => self.window = Some(Arc::new(window)),
            Err(err) => self.error = Some(err.to_string()),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.make_window(event_loop);
    }

    /// A reused event loop isn't resumed again: its next window is made here.
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.make_window(event_loop);
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|w| w.id() != id) {
            return; // a window closed before, on a reused event loop
        }
        match event {
            WindowEvent::CloseRequested => self.events.push(Event::Close),
            WindowEvent::Resized(_) => self.resized = true,
            WindowEvent::KeyboardInput { event, .. } if !event.repeat => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.events.push(Event::Key {
                        code,
                        down: event.state == ElementState::Pressed,
                    });
                }
            }
            _ => {}
        }
    }
}

/// A window, pumped by its owner.
pub struct Window {
    /// Always there but in Drop, which hands it on to the next window.
    event_loop: Option<EventLoop<()>>,
    app: App,
}

impl Drop for Window {
    fn drop(&mut self) {
        self.app.window = None; // the native window goes, unless a presenter still holds it
        if let Some(event_loop) = self.event_loop.take() {
            let _ = EVENT_LOOP.try_with(|slot| *slot.borrow_mut() = Some(event_loop));
        }
    }
}

impl Window {
    /// Open a window whose inner area is `width` by `height` logical pixels. Fails without a
    /// display (no DISPLAY or WAYLAND_DISPLAY on Linux), or without the libraries winit loads.
    /// Windows after the first open on the thread that opened the first (winit has one event loop
    /// a process).
    pub fn open(title: &str, width: u32, height: u32) -> std::result::Result<Window, String> {
        let event_loop = match EVENT_LOOP.with(|slot| slot.borrow_mut().take()) {
            Some(event_loop) => event_loop,
            None => Self::event_loop()?,
        };
        let mut window = Window {
            event_loop: Some(event_loop),
            app: App {
                title: title.into(),
                size: (width, height),
                window: None,
                events: Vec::new(),
                error: None,
                resized: false,
            },
        };
        for _ in 0..100 {
            window.pump(Duration::from_millis(10));
            if window.app.window.is_some() {
                return Ok(window);
            }
            if let Some(err) = window.app.error.take() {
                return Err(err);
            }
        }
        Err("the window did not open".into())
    }

    fn event_loop() -> std::result::Result<EventLoop<()>, String> {
        #[cfg(all(unix, not(target_os = "macos")))]
        check_libraries()?;
        let mut builder = EventLoop::builder();
        // The boot owns the window from whatever thread it runs on (and tests run on others).
        #[cfg(windows)]
        winit::platform::windows::EventLoopBuilderExtWindows::with_any_thread(&mut builder, true);
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            winit::platform::x11::EventLoopBuilderExtX11::with_any_thread(&mut builder, true);
            winit::platform::wayland::EventLoopBuilderExtWayland::with_any_thread(
                &mut builder,
                true,
            );
        }
        builder.build().map_err(|err| err.to_string())
    }

    fn pump(&mut self, timeout: Duration) {
        if let Some(event_loop) = &mut self.event_loop {
            let _ = event_loop.pump_app_events(Some(timeout), &mut self.app);
        }
    }

    /// Handle what the system sent the window; returns what happened since the last poll.
    pub fn poll(&mut self) -> Vec<Event> {
        self.pump(Duration::ZERO);
        std::mem::take(&mut self.app.events)
    }

    /// The inner area's size in physical pixels.
    pub fn size(&self) -> (u32, u32) {
        self.app.window.as_ref().map_or((0, 0), |w| {
            let s = w.inner_size();
            (s.width, s.height)
        })
    }

    fn handles(&self) -> std::result::Result<(RawDisplayHandle, RawWindowHandle), String> {
        let w = self.app.window.as_ref().ok_or("no window")?;
        let display = w.display_handle().map_err(|err| err.to_string())?.as_raw();
        let window = w.window_handle().map_err(|err| err.to_string())?.as_raw();
        Ok((display, window))
    }
}

/// Whether the system can load one of `names`.
#[cfg(all(unix, not(target_os = "macos")))]
fn loadable(names: &[&CStr]) -> bool {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    const RTLD_LAZY: c_int = 1;
    names.iter().any(|name| {
        // SAFETY: loading a system library runs its initialisers, as winit's own load of it would.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
        if handle.is_null() {
            return false;
        }
        // SAFETY: the handle came from dlopen, and nothing from the library was used.
        unsafe { dlclose(handle) };
        true
    })
}

/// Fail as winit's backend would panic: it loads xkbcommon (and on X11 xkbcommon-x11) when it
/// starts, and panics when a library is missing.
#[cfg(all(unix, not(target_os = "macos")))]
fn check_libraries() -> std::result::Result<(), String> {
    // winit picks Wayland when one of these is set, and X11 otherwise.
    let set = |var: &str| std::env::var_os(var).is_some_and(|v| !v.is_empty());
    let wayland = set("WAYLAND_DISPLAY") || set("WAYLAND_SOCKET");
    let mut needed: Vec<(&str, &[&CStr])> =
        vec![("libxkbcommon", &[c"libxkbcommon.so.0", c"libxkbcommon.so"])];
    if !wayland && set("DISPLAY") {
        needed.push((
            "libxkbcommon-x11",
            &[c"libxkbcommon-x11.so.0", c"libxkbcommon-x11.so"],
        ));
    }
    for (library, names) in needed {
        if !loadable(names) {
            return Err(format!(
                "the window needs {library} for the keyboard, and it is not installed"
            ));
        }
    }
    Ok(())
}

/// Make a Vulkan surface for the window, on an instance made with `extensions`.
pub(crate) fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    extensions: &[&CStr],
    window: &Window,
) -> Result<vk::SurfaceKHR> {
    let (display, handle) = window.handles().map_err(VulkanError)?;
    let failed =
        |err: vk::Result| VulkanError(format!("creating the window's surface failed: {err:?}"));
    // The loader may not have had the window system's extension, whose functions then panic.
    let need = |name: &CStr| {
        if extensions.contains(&name) {
            Ok(())
        } else {
            Err(VulkanError(format!(
                "the Vulkan loader has no {} for the window",
                name.to_string_lossy()
            )))
        }
    };
    // SAFETY: the extension of each call is on, and the handles are live for as long as the
    // window, which outlives the surface (the presenter keeps it for as long as its surface).
    unsafe {
        match (display, handle) {
            (_, RawWindowHandle::Win32(h)) => {
                need(ash::khr::win32_surface::NAME)?;
                let info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hinstance(h.hinstance.map_or(0, |i| i.get()))
                    .hwnd(h.hwnd.get());
                ash::khr::win32_surface::Instance::new(entry, instance)
                    .create_win32_surface(&info, None)
                    .map_err(failed)
            }
            (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) => {
                need(ash::khr::xlib_surface::NAME)?;
                let dpy = d.display.map_or(std::ptr::null_mut(), |p| p.as_ptr());
                let info = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(dpy.cast())
                    .window(w.window);
                ash::khr::xlib_surface::Instance::new(entry, instance)
                    .create_xlib_surface(&info, None)
                    .map_err(failed)
            }
            (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) => {
                need(ash::khr::xcb_surface::NAME)?;
                let connection = d.connection.map_or(std::ptr::null_mut(), |p| p.as_ptr());
                let info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(connection)
                    .window(w.window.get());
                ash::khr::xcb_surface::Instance::new(entry, instance)
                    .create_xcb_surface(&info, None)
                    .map_err(failed)
            }
            (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) => {
                need(ash::khr::wayland_surface::NAME)?;
                let info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(d.display.as_ptr())
                    .surface(w.surface.as_ptr());
                ash::khr::wayland_surface::Instance::new(entry, instance)
                    .create_wayland_surface(&info, None)
                    .map_err(failed)
            }
            _ => Err(VulkanError(
                "the window system has no Vulkan surface here".into(),
            )),
        }
    }
}

/// The formats a frame can be in: those the Python window shows (`siicl.gpuvk._PNG_ORDER`).
pub const FRAME_FORMATS: [vk::Format; 4] = [
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R8G8B8A8_SRGB,
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::B8G8R8A8_SRGB,
];

/// Whether a format's texels are sRGB-encoded, which a blit decodes from and encodes to.
pub fn is_srgb(format: vk::Format) -> bool {
    use vk::Format as F;
    [
        F::R8_SRGB,
        F::R8G8_SRGB,
        F::R8G8B8_SRGB,
        F::B8G8R8_SRGB,
        F::R8G8B8A8_SRGB,
        F::B8G8R8A8_SRGB,
        F::A8B8G8R8_SRGB_PACK32,
    ]
    .contains(&format)
}

/// Formats a blit from a frame (8-bit, UNORM or sRGB) can write besides the preferred ones:
/// normalized or float colors, which an integer format, the other numeric class, isn't.
const BLIT_TARGETS: [vk::Format; 12] = [
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::A2R10G10B10_UNORM_PACK32,
    vk::Format::R16G16B16A16_UNORM,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::B10G11R11_UFLOAT_PACK32,
    vk::Format::R5G6B5_UNORM_PACK16,
    vk::Format::B5G6R5_UNORM_PACK16,
    vk::Format::A1R5G5B5_UNORM_PACK16,
    vk::Format::R8G8B8_UNORM,
    vk::Format::B8G8R8_UNORM,
    vk::Format::R8G8B8_SRGB,
    vk::Format::B8G8R8_SRGB,
];

/// The swapchain format for frames in an sRGB format (`srgb`) or not. A blit converts between
/// sRGB and linear values where its two formats differ in that, so they must not: then the
/// frame's values reach the screen as they are, as the Python window shows a frame's bytes. Only
/// formats a blit can write (`blit_dst` says whether the device can) are taken. None when the
/// surface has no such format.
fn choose_format(
    formats: &[vk::SurfaceFormatKHR],
    srgb: bool,
    blit_dst: impl Fn(vk::Format) -> bool,
) -> Option<vk::SurfaceFormatKHR> {
    use vk::Format as F;
    let space = vk::ColorSpaceKHR::SRGB_NONLINEAR;
    let wanted = if srgb {
        [F::B8G8R8A8_SRGB, F::R8G8B8A8_SRGB, F::A8B8G8R8_SRGB_PACK32]
    } else {
        [
            F::B8G8R8A8_UNORM,
            F::R8G8B8A8_UNORM,
            F::A8B8G8R8_UNORM_PACK32,
        ]
    };
    // A lone UNDEFINED leaves the format to the application.
    if let [only] = formats
        && only.format == F::UNDEFINED
    {
        return wanted
            .into_iter()
            .find(|&f| blit_dst(f))
            .map(|format| vk::SurfaceFormatKHR {
                format,
                color_space: space,
            });
    }
    let usable = |f: &&vk::SurfaceFormatKHR| f.color_space == space && blit_dst(f.format);
    wanted
        .iter()
        .find_map(|w| formats.iter().filter(usable).find(|f| f.format == *w))
        .or_else(|| {
            formats
                .iter()
                .filter(usable)
                .find(|f| BLIT_TARGETS.contains(&f.format) && is_srgb(f.format) == srgb)
        })
        .copied()
}

/// Record the blit of `frame` to all of `target`, of `extent`, whose contents it replaces, and
/// which it leaves in `target_layout`. Nearest texels are taken, as the Python window does when it
/// scales a frame (and a linear filter would take texels outside the frame's rectangle at its
/// edges).
///
/// # Safety
/// `cb` is recording, on the device `d`; the frame is as `Presenter::present` requires, and
/// `target` an image of the device made with `TRANSFER_DST` usage in a blittable format.
unsafe fn record_blit(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    frame: &Frame,
    target: vk::Image,
    extent: vk::Extent2D,
    target_layout: vk::ImageLayout,
) {
    let Frame {
        image,
        layout,
        width,
        height,
        ..
    } = *frame;
    let color = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let to_blit = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(image)
            .subresource_range(color),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(target)
            .subresource_range(color),
    ];
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let corner = |w: u32, h: u32| vk::Offset3D {
        x: w as i32,
        y: h as i32,
        z: 1,
    };
    let region = [vk::ImageBlit::default()
        .src_subresource(layers)
        .src_offsets([vk::Offset3D::default(), corner(width, height)])
        .dst_subresource(layers)
        .dst_offsets([vk::Offset3D::default(), corner(extent.width, extent.height)])];
    let after = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BLIT)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(layout)
            .image(image)
            .subresource_range(color),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BLIT)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(target_layout)
            .image(target)
            .subresource_range(color),
    ];
    // SAFETY: the caller promises it.
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().image_memory_barriers(&to_blit),
        );
        d.cmd_blit_image(
            cb,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            target,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
            vk::Filter::NEAREST,
        );
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().image_memory_barriers(&after),
        );
    }
}

/// How the window shows the swapchain's alpha: not at all, as the Python window doesn't (a game
/// may leave it at 0). None when the surface can't do that.
fn choose_alpha(supported: vk::CompositeAlphaFlagsKHR) -> Option<vk::CompositeAlphaFlagsKHR> {
    [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ]
    .into_iter()
    .find(|&a| supported.contains(a))
}

struct Chain {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    format: vk::Format,
    srgb: bool,
    /// One semaphore per image, signalled when its blit is done and waited on by its present.
    done: Vec<vk::Semaphore>,
    /// With present fences: one per image, signalled when the presentation engine is done with
    /// the image's last present and its semaphore; and which of them a present is to signal.
    presented: Vec<vk::Fence>,
    pending: Vec<bool>,
}

/// What to show: `width` by `height` pixels from the top left of layer 0 of `image`, which is in
/// `layout` and goes back to it. `format` is the image's, one of `FRAME_FORMATS`: the swapchain
/// is chosen by it, so that the blit keeps the values of its texels.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub image: vk::Image,
    pub layout: vk::ImageLayout,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
}

/// Shows images in a window through a swapchain. It stays on the thread that made it, the window's:
/// on Windows, destroying a swapchain can wait for the window's thread to handle a message.
pub struct Presenter {
    gpu: Arc<Gpu>,
    /// The native window behind the surface, which must outlive it.
    _window: Arc<WinitWindow>,
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    chain: Option<Chain>,
    acquired: vk::Semaphore,
    fence: vk::Fence,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    /// The chain no longer fits the window as well as it could: make a new one before a frame.
    rebuild: bool,
    /// Why presenting failed in a way the presenter couldn't recover from.
    failed: Option<String>,
    _thread: PhantomData<*const ()>,
}

impl Presenter {
    /// A presenter for `window`; `gpu` must have been opened with `GpuOptions::window`.
    pub fn new(gpu: &Arc<Gpu>, window: &Window) -> Result<Presenter> {
        if !gpu.swapchain() {
            return Err(VulkanError(
                "the Vulkan device can't present to a window".into(),
            ));
        }
        let native = window
            .app
            .window
            .clone()
            .ok_or_else(|| VulkanError("no window".into()))?;
        let surface = create_surface(
            gpu.entry(),
            gpu.instance(),
            gpu.instance_extensions(),
            window,
        )?;
        let mut p = Presenter {
            gpu: gpu.clone(),
            _window: native,
            surface_loader: ash::khr::surface::Instance::new(gpu.entry(), gpu.instance()),
            swapchain_loader: ash::khr::swapchain::Device::new(gpu.instance(), gpu.device()),
            surface,
            chain: None,
            acquired: vk::Semaphore::null(),
            fence: vk::Fence::null(),
            pool: vk::CommandPool::null(),
            cb: vk::CommandBuffer::null(),
            rebuild: false,
            failed: None,
            _thread: PhantomData,
        };
        // From here an error drops p, which destroys what was made: Vulkan's destroy calls take
        // the null handles of what wasn't.
        let d = gpu.device();
        let check = |what: &'static str| {
            move |err: vk::Result| VulkanError(format!("{what} failed: {err:?}"))
        };
        // SAFETY: the surface was made for this device's instance; what is made here is this
        // device's, and Drop destroys it.
        unsafe {
            let supported = p.surface_loader.get_physical_device_surface_support(
                gpu.physical(),
                gpu.family(),
                surface,
            );
            if supported != Ok(true) {
                return Err(VulkanError(
                    "the Vulkan queue can't present to the window".into(),
                ));
            }
            p.acquired = d
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .map_err(check("vkCreateSemaphore"))?;
            p.fence = d
                .create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
                .map_err(check("vkCreateFence"))?;
            p.pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(check("vkCreateCommandPool"))?;
            p.cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(p.pool)
                        .command_buffer_count(1),
                )
                .map_err(check("vkAllocateCommandBuffers"))?[0];
        }
        Ok(p)
    }

    /// Retire the chain. Its blits are done once the device is idle. Its presents may still use
    /// their semaphores, which core Vulkan doesn't say a device wait covers: with present fences
    /// they are waited on; without, this relies on drivers finishing them first, as they do.
    fn drop_chain(&mut self) {
        if let Some(chain) = self.chain.take() {
            let _ = self.gpu.wait_idle();
            let d = self.gpu.device();
            let pending: Vec<vk::Fence> = chain
                .presented
                .iter()
                .zip(&chain.pending)
                .filter_map(|(&f, &p)| p.then_some(f))
                .collect();
            // SAFETY: the device is idle, the presents that were enqueued are done, and the
            // chain's objects are this device's.
            unsafe {
                if !pending.is_empty() {
                    let _ = d.wait_for_fences(&pending, true, u64::MAX);
                }
                for f in chain.presented {
                    d.destroy_fence(f, None);
                }
                for s in chain.done {
                    d.destroy_semaphore(s, None);
                }
                self.swapchain_loader
                    .destroy_swapchain(chain.swapchain, None);
            }
        }
    }

    /// Make the swapchain anew for a window of `size` and frames in an sRGB format or not; false
    /// when the surface has no area, and no chain is made.
    fn make_chain(&mut self, size: (u32, u32), srgb: bool) -> Result<bool> {
        let physical = self.gpu.physical();
        let failed = |what: &'static str| {
            move |err: vk::Result| VulkanError(format!("{what} failed: {err:?}"))
        };
        // SAFETY: queries and creation on live objects; the old chain goes once the new one is
        // asked for, which retires it.
        unsafe {
            let caps = self
                .surface_loader
                .get_physical_device_surface_capabilities(physical, self.surface)
                .map_err(failed("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))?;
            let formats = self
                .surface_loader
                .get_physical_device_surface_formats(physical, self.surface)
                .map_err(failed("vkGetPhysicalDeviceSurfaceFormatsKHR"))?;
            let modes = self
                .surface_loader
                .get_physical_device_surface_present_modes(physical, self.surface)
                .map_err(failed("vkGetPhysicalDeviceSurfacePresentModesKHR"))?;
            let instance = self.gpu.instance();
            let blit_dst = |format| {
                instance
                    .get_physical_device_format_properties(physical, format)
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::BLIT_DST)
            };
            let format = choose_format(&formats, srgb, blit_dst).ok_or_else(|| {
                VulkanError(format!(
                    "the window has no {} format, which the frames need to keep their colors",
                    if srgb { "sRGB" } else { "linear" }
                ))
            })?;
            // A present is a blit, to an image the window shows opaque.
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
            {
                return Err(VulkanError(
                    "the window's images can't be the target of a blit".into(),
                ));
            }
            let alpha = choose_alpha(caps.supported_composite_alpha)
                .ok_or_else(|| VulkanError("the window can't show opaque images".into()))?;
            // The boot isn't held to the display's refresh: mailbox, else immediate, else FIFO.
            let mode = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
                .into_iter()
                .find(|m| modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO);
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: size
                        .0
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: size
                        .1
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };
            if extent.width == 0 || extent.height == 0 {
                return Ok(false);
            }
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count > 0 {
                count = count.min(caps.max_image_count);
            }
            let old = self
                .chain
                .as_ref()
                .map_or(vk::SwapchainKHR::null(), |c| c.swapchain);
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            let made = self.swapchain_loader.create_swapchain(&info, None);
            // Asking for a swapchain retires the old one, whether or not the new one is made.
            self.drop_chain();
            let swapchain = made.map_err(failed("vkCreateSwapchainKHR"))?;
            let d = self.gpu.device();
            let fences = self.gpu.present_fences();
            let (mut done, mut presented) = (Vec::new(), Vec::new());
            let images = self
                .swapchain_loader
                .get_swapchain_images(swapchain)
                .map_err(failed("vkGetSwapchainImagesKHR"))
                .and_then(|images| {
                    for _ in &images {
                        done.push(
                            d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                                .map_err(failed("vkCreateSemaphore"))?,
                        );
                        if fences {
                            presented.push(
                                d.create_fence(&vk::FenceCreateInfo::default(), None)
                                    .map_err(failed("vkCreateFence"))?,
                            );
                        }
                    }
                    Ok(images)
                });
            let images = match images {
                Ok(images) => images,
                Err(err) => {
                    for s in done {
                        d.destroy_semaphore(s, None);
                    }
                    for f in presented {
                        d.destroy_fence(f, None);
                    }
                    self.swapchain_loader.destroy_swapchain(swapchain, None);
                    return Err(err);
                }
            };
            let pending = vec![false; presented.len()];
            self.chain = Some(Chain {
                swapchain,
                images,
                extent,
                format: format.format,
                srgb,
                done,
                presented,
                pending,
            });
        }
        self.rebuild = false;
        Ok(true)
    }

    /// Show `frame` in the window. Returns false when nothing was shown (the window has no area,
    /// as when it is minimised). Before it returns, the GPU has finished the blit of the frame
    /// before, whatever it returns.
    ///
    /// # Safety
    /// `frame.image` must be an image of this presenter's device, made with `frame.format` and
    /// `TRANSFER_SRC` usage and at least `width` by `height` texels, which is in `frame.layout`
    /// once the work submitted to the device's queue before is done. The GPU reads it after this
    /// returns: it must stay alive, and unwritten, until the next present returns or the
    /// presenter is dropped.
    pub unsafe fn present(&mut self, window: &mut Window, frame: &Frame) -> Result<bool> {
        self.finish_last()?;
        if !FRAME_FORMATS.contains(&frame.format) {
            return Err(VulkanError(format!(
                "frames in {:?} aren't shown",
                frame.format
            )));
        }
        let size = window.size();
        if size.0 == 0 || size.1 == 0 {
            return Ok(false);
        }
        let srgb = is_srgb(frame.format);
        if window.app.resized {
            window.app.resized = false;
            self.rebuild = true;
        }
        if (self.rebuild || self.chain.as_ref().is_none_or(|c| c.srgb != srgb))
            && !self.make_chain(size, srgb)?
        {
            return Ok(false);
        }
        for _ in 0..2 {
            // SAFETY: the caller promises what the blit needs of the frame.
            match unsafe { self.blit(frame) } {
                Ok(suboptimal) => {
                    // shown; a better chain is for the next frame
                    self.rebuild |= suboptimal;
                    return Ok(true);
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    if !self.make_chain(size, srgb)? {
                        return Ok(false);
                    }
                }
                Err(err) => return Err(VulkanError(format!("presenting failed: {err:?}"))),
            }
        }
        Ok(false)
    }

    /// Wait for the last blit, which reads its frame until it is done.
    fn finish_last(&mut self) -> Result<()> {
        if let Some(why) = &self.failed {
            // The fence may have been reset with nothing to signal it: wait for the device.
            let why = why.clone();
            let _ = self.gpu.wait_idle();
            return Err(VulkanError(format!(
                "presenting failed before, and the presenter could not recover: {why}"
            )));
        }
        // SAFETY: the fence is this device's, and signalled or to be signalled by a submission.
        let waited = unsafe {
            self.gpu
                .device()
                .wait_for_fences(&[self.fence], true, u64::MAX)
        };
        if let Err(err) = waited {
            let _ = self.gpu.wait_idle();
            return Err(VulkanError(format!(
                "waiting for the last present failed: {err:?}"
            )));
        }
        Ok(())
    }

    /// Blit the frame to the chain's next image and present that. Ok(true) when the chain is
    /// suboptimal for the window. When the present fails, the chain goes.
    ///
    /// # Safety
    /// As for present().
    unsafe fn blit(&mut self, frame: &Frame) -> std::result::Result<bool, vk::Result> {
        let chain = self.chain.as_ref().expect("made by present");
        let d = self.gpu.device();
        // SAFETY: the fence is signalled when nothing that uses the command buffer or the
        // semaphore is in flight: it was made signalled, and each reset of it is followed by a
        // submission that signals it.
        let (index, acquire_suboptimal) = unsafe {
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.swapchain_loader.acquire_next_image(
                chain.swapchain,
                u64::MAX,
                self.acquired,
                vk::Fence::null(),
            )?
        };
        let i = index as usize;
        // The image is ours and the semaphore is to be signalled: on a failure, give both back.
        // The image's last present is done with its semaphore before the blit signals it again.
        let chain = self.chain.as_mut().expect("made by present");
        let reused = match chain.presented.get(i) {
            Some(&f) if chain.pending[i] => {
                // SAFETY: a fence of this device, which an enqueued present signals.
                let r = unsafe {
                    d.wait_for_fences(&[f], true, u64::MAX)
                        .and_then(|()| d.reset_fences(&[f]))
                };
                chain.pending[i] = r.is_err();
                r
            }
            _ => Ok(()),
        };
        // SAFETY: as above, and the caller promises what the blit needs of the frame.
        if let Err(err) = reused.and_then(|()| unsafe { self.submit_blit(index, frame) }) {
            self.recover();
            return Err(err);
        }
        let chain = self.chain.as_mut().expect("made by present");
        let swapchains = [chain.swapchain];
        let indices = [index];
        let waits = [chain.done[i]];
        let fences: Vec<vk::Fence> = chain.presented.get(i).copied().into_iter().collect();
        let mut fence_info = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if !fences.is_empty() {
            info = info.push_next(&mut fence_info);
        }
        // SAFETY: the image was acquired, and its blit signals the semaphore waited on.
        let presented = self
            .gpu
            .with_queue(|queue| unsafe { self.swapchain_loader.queue_present(queue, &info) });
        // These errors still enqueue the present, which then signals its fence.
        let enqueued = matches!(
            presented,
            Ok(_)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR
                    | vk::Result::ERROR_SURFACE_LOST_KHR
                    | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT)
        );
        if let Some(p) = chain.pending.get_mut(i) {
            *p = enqueued;
        }
        match presented {
            Ok(suboptimal) => Ok(suboptimal || acquire_suboptimal),
            Err(err) => {
                // An image not presented stays acquired: retire the chain, which gives it back,
                // rather than acquire more from it.
                self.drop_chain();
                Err(err)
            }
        }
    }

    /// Record the blit of `frame` to image `index` of the chain, and submit it.
    ///
    /// # Safety
    /// As for blit(), with the image acquired and the fence signalled.
    unsafe fn submit_blit(&self, index: u32, frame: &Frame) -> std::result::Result<(), vk::Result> {
        let chain = self.chain.as_ref().expect("made by present");
        let d = self.gpu.device();
        let cb = self.cb;
        // SAFETY: the fence says the GPU is done with the command buffer; present() has the
        // presenter, and so its command pool, to itself; the caller promises the rest.
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record_blit(
                d,
                cb,
                frame,
                chain.images[index as usize],
                chain.extent,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
            d.end_command_buffer(cb)?;
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.acquired)
                .stage_mask(vk::PipelineStageFlags2::BLIT)];
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(chain.done[index as usize])
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let submit = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait)
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signal)];
            // Only the submission can fail after this: a fence reset with nothing submitted would
            // never be signalled.
            d.reset_fences(&[self.fence])?;
            self.gpu
                .with_queue(|queue| d.queue_submit2(queue, &submit, self.fence))
        }
    }

    /// After a failure between acquiring an image and submitting its blit: an empty batch waits on
    /// the acquire's semaphore and signals the fence, so that the next present neither reuses a
    /// semaphore still to be signalled nor waits on a fence nothing would signal, and the chain
    /// goes, which gives the image back. When even that batch fails, the presenter fails.
    fn recover(&mut self) {
        let d = self.gpu.device();
        let waits = [self.acquired];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let batch = [vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)];
        // SAFETY: no submission that signals the fence is pending, since the blit's wasn't made,
        // and the semaphore's signal by the acquire is pending, for this batch to wait on.
        let result = unsafe {
            d.reset_fences(&[self.fence]).and_then(|()| {
                self.gpu
                    .with_queue(|queue| d.queue_submit(queue, &batch, self.fence))
            })
        };
        if let Err(err) = result {
            self.failed = Some(format!("{err:?}"));
        }
        self.drop_chain();
    }

    /// The format of the swapchain's images, once one is made.
    pub fn format(&self) -> Option<vk::Format> {
        self.chain.as_ref().map(|c| c.format)
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        self.drop_chain();
        let _ = self.gpu.wait_idle();
        let d = self.gpu.device();
        // SAFETY: the device is idle; the handles are this device's, or null for what a failed
        // new() didn't make, which the destroy calls ignore.
        unsafe {
            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_semaphore(self.acquired, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{GpuOptions, Memory};

    fn formats(list: &[vk::Format]) -> Vec<vk::SurfaceFormatKHR> {
        list.iter()
            .map(|&format| vk::SurfaceFormatKHR {
                format,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            })
            .collect()
    }

    #[test]
    fn the_swapchain_format_keeps_the_frames_values() {
        use vk::Format as F;
        let both = formats(&[F::B8G8R8A8_SRGB, F::B8G8R8A8_UNORM]);
        let pick = |list: &[vk::SurfaceFormatKHR], srgb| {
            choose_format(list, srgb, |_| true).map(|f| f.format)
        };
        assert_eq!(pick(&both, false), Some(F::B8G8R8A8_UNORM));
        assert_eq!(pick(&both, true), Some(F::B8G8R8A8_SRGB));
        // not the first format offered, which would convert
        assert_eq!(pick(&formats(&[F::B8G8R8A8_SRGB]), false), None);
        assert_eq!(pick(&formats(&[F::B8G8R8A8_UNORM]), true), None);
        let other = formats(&[F::B8G8R8A8_SRGB, F::A2B10G10R10_UNORM_PACK32]);
        assert_eq!(pick(&other, false), Some(F::A2B10G10R10_UNORM_PACK32));
        assert_eq!(
            pick(&formats(&[F::UNDEFINED]), true),
            Some(F::B8G8R8A8_SRGB)
        );
        let mut hdr = formats(&[F::B8G8R8A8_UNORM]);
        hdr[0].color_space = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        assert_eq!(pick(&hdr, false), None);
        assert!(is_srgb(F::R8G8B8A8_SRGB) && !is_srgb(F::R8G8B8A8_UNORM));
        // an integer format, which a blit from a UNORM frame can't write
        assert_eq!(pick(&formats(&[F::A2B10G10R10_UINT_PACK32]), false), None);
        // nor one the device can't blit to
        let no_blit = |f| f != F::B8G8R8A8_UNORM;
        let pick_blit =
            |list: &[vk::SurfaceFormatKHR]| choose_format(list, false, no_blit).map(|f| f.format);
        let fallback = formats(&[F::B8G8R8A8_UNORM, F::A2B10G10R10_UNORM_PACK32]);
        assert_eq!(pick_blit(&fallback), Some(F::A2B10G10R10_UNORM_PACK32));
        assert_eq!(pick_blit(&formats(&[F::B8G8R8A8_UNORM])), None);
        assert_eq!(
            pick_blit(&formats(&[F::UNDEFINED])),
            Some(F::R8G8B8A8_UNORM)
        );
    }

    #[test]
    fn the_swapchain_is_shown_opaque() {
        use vk::CompositeAlphaFlagsKHR as A;
        assert_eq!(choose_alpha(A::OPAQUE | A::INHERIT), Some(A::OPAQUE));
        assert_eq!(
            choose_alpha(A::INHERIT | A::PRE_MULTIPLIED),
            Some(A::INHERIT)
        );
        assert_eq!(choose_alpha(A::PRE_MULTIPLIED | A::POST_MULTIPLIED), None);
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn a_missing_library_is_found_before_winit_needs_it() {
        assert!(!loadable(&[c"libsiicl-missing.so.0"]));
        assert!(loadable(&[c"libsiicl-missing.so.0", c"libc.so.6"]));
    }

    #[test]
    fn a_frame_shows_no_texels_outside_its_rectangle() {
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
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let format = vk::Format::R8G8B8A8_UNORM;
        let source = gpu.image_2d(format, 4, 2, 1, usage).unwrap();
        let target = gpu.image_2d(format, 7, 5, 1, usage).unwrap();
        // red on the left half, which is the frame, and green on the right
        let mut texels = gpu.buffer(4 * 2 * 4, Memory::Upload).unwrap();
        for (i, texel) in texels.bytes_mut().chunks_mut(4).enumerate() {
            texel.copy_from_slice(if i % 4 < 2 {
                &[255, 0, 0, 255]
            } else {
                &[0, 255, 0, 255]
            });
        }
        let shown = gpu.buffer(7 * 5 * 4, Memory::Readback).unwrap();
        let general = vk::ImageLayout::GENERAL;
        let frame = Frame {
            image: source.handle(),
            layout: general,
            width: 2,
            height: 2,
            format,
        };
        let d = gpu.device();
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let copy = |width, height| {
            [vk::BufferImageCopy::default()
                .image_subresource(layers)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })]
        };
        gpu.submit(|cb| {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let to_general = [vk::ImageMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(general)
                .image(source.handle())
                .subresource_range(range)];
            let to_host = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            // SAFETY: cb is recording; the images and buffers are this device's and outlive the
            // submit, which waits for the GPU.
            unsafe {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
                d.cmd_copy_buffer_to_image(
                    cb,
                    texels.handle(),
                    source.handle(),
                    general,
                    &copy(4, 2),
                );
                let extent = vk::Extent2D {
                    width: 7,
                    height: 5,
                };
                let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                record_blit(d, cb, &frame, target.handle(), extent, layout);
                d.cmd_copy_image_to_buffer(
                    cb,
                    target.handle(),
                    layout,
                    shown.handle(),
                    &copy(7, 5),
                );
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &to_host,
                    &[],
                    &[],
                );
            }
        })
        .unwrap();
        let bytes = shown.bytes();
        assert!(bytes.chunks(4).all(|t| t == [255, 0, 0, 255]), "{bytes:?}");
        assert_eq!(crate::validation_errors(), 0);
    }

    #[test]
    fn an_image_is_presented_to_a_window() {
        let mut window = match Window::open("siicl test", 320, 180) {
            Ok(w) => w,
            Err(err) => {
                eprintln!("skipped: no window: {err}");
                return;
            }
        };
        let validation = std::env::var_os("SIICL_VALIDATION").is_some();
        let options = GpuOptions {
            validation,
            window: true,
        };
        let gpu = match Gpu::for_window(options, &window) {
            Ok(gpu) => gpu,
            Err(err) => {
                eprintln!("skipped: no Vulkan device: {err}");
                return;
            }
        };
        let mut presenter = Presenter::new(&gpu, &window).unwrap();
        let frame = |image: &crate::Image| Frame {
            image: image.handle(),
            layout: vk::ImageLayout::GENERAL,
            width: 64,
            height: 36,
            format: image.format(),
        };
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let general = vk::ImageLayout::GENERAL;
        let images = [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]
            .map(|format| gpu.image_2d(format, 64, 36, 1, usage).unwrap());
        gpu.submit(|cb| {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            for image in &images {
                let barrier = [vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(general)
                    .image(image.handle())
                    .subresource_range(range)];
                // SAFETY: cb is recording.
                unsafe {
                    gpu.device().cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &barrier,
                    );
                    let color = vk::ClearColorValue {
                        float32: [0.2, 0.5, 0.8, 1.0],
                    };
                    gpu.device().cmd_clear_color_image(
                        cb,
                        image.handle(),
                        general,
                        &color,
                        &[range],
                    );
                }
            }
        })
        .unwrap();
        for i in [0, 0, 1] {
            let image = &images[i];
            // SAFETY: the image is this device's, cleared and in the general layout, and outlives
            // the presenter.
            assert!(unsafe { presenter.present(&mut window, &frame(image)) }.unwrap());
            let shown = presenter.format().unwrap();
            assert_eq!(is_srgb(shown), is_srgb(image.format()), "{shown:?}");
            window.poll();
        }
        // a frame in a format the window doesn't show
        let mut other = frame(&images[0]);
        other.format = vk::Format::R8G8B8A8_UINT;
        // SAFETY: as above; nothing is blitted.
        assert!(unsafe { presenter.present(&mut window, &other) }.is_err());
        drop(presenter);
        drop(window);
        // winit's one event loop serves a window opened after the first is closed
        let mut window = Window::open("siicl test", 160, 90).unwrap();
        let mut presenter = Presenter::new(&gpu, &window).unwrap();
        // SAFETY: as above.
        assert!(unsafe { presenter.present(&mut window, &frame(&images[0])) }.unwrap());
        drop(presenter);
        drop(images);
        assert_eq!(crate::validation_errors(), 0);
    }
}
