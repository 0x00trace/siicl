//! The window siicl shows the game in, and its swapchain.
//!
//! The window is a winit window whose events are pumped by whoever owns it (the boot, between
//! guest time slices), so it needs no thread of its own. A present blits the game's image to the
//! swapchain on the GPU: no frame is read back to the CPU to be shown.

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

/// What happened to the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Close,
    Key { code: KeyCode, down: bool },
}

struct App {
    title: String,
    size: (u32, u32),
    window: Option<WinitWindow>,
    events: Vec<Event>,
    error: Option<String>,
    resized: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attributes = WinitWindow::default_attributes()
            .with_title(self.title.clone())
            .with_inner_size(LogicalSize::new(self.size.0, self.size.1));
        match event_loop.create_window(attributes) {
            Ok(window) => self.window = Some(window),
            Err(err) => self.error = Some(err.to_string()),
        }
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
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
    event_loop: EventLoop<()>,
    app: App,
}

impl Window {
    /// Open a window whose inner area is `width` by `height` logical pixels. Fails without a
    /// display (no DISPLAY or WAYLAND_DISPLAY on Linux).
    pub fn open(title: &str, width: u32, height: u32) -> std::result::Result<Window, String> {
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
        let event_loop = builder.build().map_err(|err| err.to_string())?;
        let mut window = Window {
            event_loop,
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

    fn pump(&mut self, timeout: Duration) {
        let _ = self
            .event_loop
            .pump_app_events(Some(timeout), &mut self.app);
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

/// Make a Vulkan surface for the window.
fn create_surface(gpu: &Gpu, window: &Window) -> Result<vk::SurfaceKHR> {
    let (display, handle) = window.handles().map_err(VulkanError)?;
    let (entry, instance) = (&gpu.entry, &gpu.instance);
    let failed =
        |err: vk::Result| VulkanError(format!("creating the window's surface failed: {err:?}"));
    // SAFETY: the handles are live for as long as the window, which outlives the surface.
    unsafe {
        match (display, handle) {
            (_, RawWindowHandle::Win32(h)) => {
                let info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hinstance(h.hinstance.map_or(0, |i| i.get()))
                    .hwnd(h.hwnd.get());
                ash::khr::win32_surface::Instance::new(entry, instance)
                    .create_win32_surface(&info, None)
                    .map_err(failed)
            }
            (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) => {
                let dpy = d.display.map_or(std::ptr::null_mut(), |p| p.as_ptr());
                let info = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(dpy.cast())
                    .window(w.window);
                ash::khr::xlib_surface::Instance::new(entry, instance)
                    .create_xlib_surface(&info, None)
                    .map_err(failed)
            }
            (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) => {
                let connection = d.connection.map_or(std::ptr::null_mut(), |p| p.as_ptr());
                let info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(connection)
                    .window(w.window.get());
                ash::khr::xcb_surface::Instance::new(entry, instance)
                    .create_xcb_surface(&info, None)
                    .map_err(failed)
            }
            (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) => {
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

struct Chain {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    format: vk::Format,
    srgb: bool,
    /// One semaphore per image, signalled when its blit is done and waited on by its present.
    done: Vec<vk::Semaphore>,
}

/// What to show: `width` by `height` pixels from the top left of layer 0 of `image`, which is in
/// `layout` and goes back to it; `srgb` says whether its bytes are sRGB-encoded.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub image: vk::Image,
    pub layout: vk::ImageLayout,
    pub width: u32,
    pub height: u32,
    pub srgb: bool,
}

/// Shows images in a window through a swapchain.
pub struct Presenter {
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    chain: Option<Chain>,
    acquired: vk::Semaphore,
    fence: vk::Fence,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    device: ash::Device,
}

impl Presenter {
    /// A presenter for `window`; `gpu` must have been opened with `GpuOptions::window`.
    pub fn new(gpu: &Gpu, window: &Window) -> Result<Presenter> {
        if !gpu.swapchain {
            return Err(VulkanError(
                "the Vulkan device can't present to a window".into(),
            ));
        }
        let surface = create_surface(gpu, window)?;
        let surface_loader = ash::khr::surface::Instance::new(&gpu.entry, &gpu.instance);
        // SAFETY: the surface was made for this device's instance.
        let supported = unsafe {
            surface_loader.get_physical_device_surface_support(gpu.physical, gpu.family, surface)
        };
        if supported != Ok(true) {
            // SAFETY: nothing uses the surface.
            unsafe { surface_loader.destroy_surface(surface, None) };
            return Err(VulkanError(
                "the Vulkan queue can't present to the window".into(),
            ));
        }
        let d = &gpu.device;
        // SAFETY: a live device; the objects are destroyed in Drop.
        unsafe {
            let check = |what: &'static str| {
                move |err: vk::Result| VulkanError(format!("{what} failed: {err:?}"))
            };
            let acquired = d
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .map_err(check("vkCreateSemaphore"))?;
            let fence = d
                .create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
                .map_err(check("vkCreateFence"))?;
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(check("vkCreateCommandPool"))?;
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .map_err(check("vkAllocateCommandBuffers"))?[0];
            Ok(Presenter {
                surface_loader,
                swapchain_loader: ash::khr::swapchain::Device::new(&gpu.instance, d),
                surface,
                chain: None,
                acquired,
                fence,
                pool,
                cb,
                device: d.clone(),
            })
        }
    }

    fn drop_chain(&mut self) {
        if let Some(chain) = self.chain.take() {
            // SAFETY: the fence wait in present() leaves nothing of the chain in flight but its
            // presents, which the device wait covers.
            unsafe {
                let _ = self.device.device_wait_idle();
                for s in chain.done {
                    self.device.destroy_semaphore(s, None);
                }
                self.swapchain_loader
                    .destroy_swapchain(chain.swapchain, None);
            }
        }
    }

    fn make_chain(&mut self, gpu: &Gpu, size: (u32, u32), srgb: bool) -> Result<()> {
        let old = self
            .chain
            .as_ref()
            .map_or(vk::SwapchainKHR::null(), |c| c.swapchain);
        let failed = |what: &'static str| {
            move |err: vk::Result| VulkanError(format!("{what} failed: {err:?}"))
        };
        // SAFETY: queries and creation on live objects; the old chain is retired after the new
        // one is made from it.
        unsafe {
            let caps = self
                .surface_loader
                .get_physical_device_surface_capabilities(gpu.physical, self.surface)
                .map_err(failed("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))?;
            let formats = self
                .surface_loader
                .get_physical_device_surface_formats(gpu.physical, self.surface)
                .map_err(failed("vkGetPhysicalDeviceSurfaceFormatsKHR"))?;
            let modes = self
                .surface_loader
                .get_physical_device_surface_present_modes(gpu.physical, self.surface)
                .map_err(failed("vkGetPhysicalDeviceSurfacePresentModesKHR"))?;
            // The game's bytes go to the screen as they are: an sRGB image to an sRGB swapchain,
            // anything else to a UNORM one, so the blit converts nothing.
            let wanted = if srgb {
                [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB]
            } else {
                [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
            };
            let format = formats
                .iter()
                .find(|f| wanted.contains(&f.format))
                .or(formats.first())
                .copied()
                .ok_or_else(|| VulkanError("the window has no surface format".into()))?;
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
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count > 0 {
                count = count.min(caps.max_image_count);
            }
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(
                    vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            let swapchain = self
                .swapchain_loader
                .create_swapchain(&info, None)
                .map_err(failed("vkCreateSwapchainKHR"))?;
            self.drop_chain();
            let images = self
                .swapchain_loader
                .get_swapchain_images(swapchain)
                .map_err(failed("vkGetSwapchainImagesKHR"))?;
            let mut done = Vec::with_capacity(images.len());
            for _ in &images {
                done.push(
                    self.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .map_err(failed("vkCreateSemaphore"))?,
                );
            }
            self.chain = Some(Chain {
                swapchain,
                images,
                extent,
                format: format.format,
                srgb,
                done,
            });
        }
        Ok(())
    }

    /// Show `frame` in the window. Returns false when nothing was shown (the window has no area,
    /// as when it is minimised).
    pub fn present(&mut self, gpu: &Gpu, window: &mut Window, frame: &Frame) -> Result<bool> {
        let size = window.size();
        if size.0 == 0 || size.1 == 0 {
            return Ok(false);
        }
        let stale = window.app.resized || self.chain.as_ref().is_none_or(|c| c.srgb != frame.srgb);
        if stale {
            window.app.resized = false;
            self.make_chain(gpu, size, frame.srgb)?;
        }
        for _ in 0..2 {
            match self.blit(gpu, frame) {
                Ok(()) => return Ok(true),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR) => {
                    self.make_chain(gpu, size, frame.srgb)?
                }
                Err(err) => return Err(VulkanError(format!("presenting failed: {err:?}"))),
            }
        }
        Ok(false)
    }

    fn blit(&mut self, gpu: &Gpu, frame: &Frame) -> std::result::Result<(), vk::Result> {
        let Frame {
            image,
            layout,
            width,
            height,
            ..
        } = *frame;
        let d = &self.device;
        let chain = self.chain.as_ref().expect("made by present");
        // SAFETY: one frame is in flight at most: the fence wait below ends the previous one
        // before its command buffer is recorded again.
        unsafe {
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            let (index, _) = self.swapchain_loader.acquire_next_image(
                chain.swapchain,
                u64::MAX,
                self.acquired,
                vk::Fence::null(),
            )?;
            d.reset_fences(&[self.fence])?;
            let target = chain.images[index as usize];
            let cb = self.cb;
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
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
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&to_blit),
            );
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
                .dst_offsets([
                    vk::Offset3D::default(),
                    corner(chain.extent.width, chain.extent.height),
                ])];
            d.cmd_blit_image(
                cb,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
                vk::Filter::LINEAR,
            );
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
                    .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .image(target)
                    .subresource_range(color),
            ];
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&after),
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
            d.queue_submit2(gpu.queue, &submit, self.fence)?;
            let swapchains = [chain.swapchain];
            let indices = [index];
            let waits = [chain.done[index as usize]];
            let info = vk::PresentInfoKHR::default()
                .wait_semaphores(&waits)
                .swapchains(&swapchains)
                .image_indices(&indices);
            match self.swapchain_loader.queue_present(gpu.queue, &info) {
                Ok(false) => Ok(()),
                Ok(true) => Err(vk::Result::SUBOPTIMAL_KHR),
                Err(err) => Err(err),
            }
        }
    }

    /// The format of the swapchain's images, once one is made.
    pub fn format(&self) -> Option<vk::Format> {
        self.chain.as_ref().map(|c| c.format)
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        self.drop_chain();
        // SAFETY: drop_chain waited for the device to be idle.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_semaphore(self.acquired, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::GpuOptions;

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
        let gpu = match Gpu::new(GpuOptions {
            validation,
            window: true,
        }) {
            Ok(gpu) => gpu,
            Err(err) => {
                eprintln!("skipped: no Vulkan device: {err}");
                return;
            }
        };
        let mut presenter = Presenter::new(&gpu, &window).unwrap();
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let image = gpu
            .image_2d(vk::Format::R8G8B8A8_UNORM, 64, 36, 1, usage)
            .unwrap();
        let general = vk::ImageLayout::GENERAL;
        gpu.submit(|cb| {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let barrier = [vk::ImageMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(general)
                .image(image.handle)
                .subresource_range(range)];
            // SAFETY: cb is recording.
            unsafe {
                gpu.device.cmd_pipeline_barrier(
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
                gpu.device
                    .cmd_clear_color_image(cb, image.handle, general, &color, &[range]);
            }
        })
        .unwrap();
        for srgb in [false, false, true] {
            assert!(
                presenter
                    .present(
                        &gpu,
                        &mut window,
                        &Frame {
                            image: image.handle,
                            layout: general,
                            width: 64,
                            height: 36,
                            srgb
                        }
                    )
                    .unwrap()
            );
            window.poll();
        }
        drop(presenter);
        gpu.destroy_image(image);
        assert_eq!(crate::validation_errors(), 0);
    }
}
