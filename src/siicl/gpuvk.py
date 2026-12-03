"""The executor's Vulkan backend: it carries out the 3D engine's clears on images of a Vulkan device
(vkdraw), keeps the surfaces it has written by the CPU address of their memory, and writes the frames
the display presents as PNG files. Draws and dispatches are counted, not yet carried out."""

from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from siicl import gpu, png, surfaces, vk, vkdraw
from siicl.surfaces import SurfaceDesc

# The layout siicl assumes for a window image it reads from memory, when the GPU has not written it.
WINDOW_FORMAT = surfaces.COLOR_TARGET_FORMATS[0xD5]  # A8B8G8R8
WINDOW_BLOCK_HEIGHT_LOG2 = 4

# Colour formats whose texels a PNG shows: the byte order of red, green, blue and alpha.
_PNG_ORDER = {
    surfaces.VK_R8G8B8A8_UNORM: (0, 1, 2, 3),
    surfaces.VK_R8G8B8A8_SRGB: (0, 1, 2, 3),
    surfaces.VK_B8G8R8A8_UNORM: (2, 1, 0, 3),
    surfaces.VK_B8G8R8A8_SRGB: (2, 1, 0, 3),
}


class SurfaceCache:
    """The surfaces the backend has written, by the CPU address of their memory, with the order of
    the writes, so a present can find which of the window images was rendered last."""

    def __init__(self) -> None:
        self.surfaces: dict[int, tuple[int, SurfaceDesc]] = {}
        self.writes = 0

    def wrote(self, desc: SurfaceDesc) -> None:
        self.writes += 1
        self.surfaces[desc.address] = (self.writes, desc)

    def find(self, address: int) -> tuple[int, SurfaceDesc] | None:
        """(write number, surface) of the last surface written at a CPU address, or None."""
        return self.surfaces.get(address)


class VulkanBackend:
    """An executor backend on a Vulkan device. `resolve` turns a GPU address into the CPU address of
    its memory (None when unmapped), and `read` reads guest memory at a CPU address."""

    def __init__(
        self,
        renderer: vkdraw.Renderer | None = None,
        *,
        resolve: Callable[[int], int | None] = lambda address: address,
        read: Callable[[int, int], bytes | None] | None = None,
        frames_dir: Path | None = None,
        max_frames: int = 10,
        frame_step: int = 150,
    ) -> None:
        self.renderer = renderer if renderer is not None else vkdraw.Renderer()
        self.cache = SurfaceCache()
        self.resolve, self.read = resolve, read
        self.frames_dir, self.max_frames, self.frame_step = frames_dir, max_frames, max(1, frame_step)
        self.frames: list[Path] = []
        self.counts: Counter[str] = Counter()  # what the backend did or skipped

    def close(self) -> None:
        self.renderer.close()

    # -- executor events

    def clear(self, event: gpu.Clear) -> None:
        layer = event.flags >> 10 & 0xFFFF
        if event.flags & 0x3C and event.color_surface is not None:
            if event.flags & 0x3C != 0x3C:
                self.counts["clears with a partial colour mask (cleared whole)"] += 1
            words = event.color
            if event.color_surface.format.vk not in vkdraw._INTEGER_FORMATS:
                words = struct.unpack("<4f", struct.pack("<4I", *words))
            self._clear(
                event.color_surface, event.rect, layer, lambda d, r, n: self.renderer.clear_color(d, words, r, layer=n)
            )
        if event.flags & 3 and event.depth_surface is not None:
            (depth,) = struct.unpack("<f", struct.pack("<I", event.depth))
            stencil = event.stencil & 0xFF
            renderer = self.renderer
            self._clear(
                event.depth_surface,
                event.rect,
                layer,
                lambda d, r, n: renderer.clear_depth_stencil(d, depth, stencil, r, layer=n),
            )

    def draw(self, event: gpu.Draw) -> None:
        self.counts["draws not carried out"] += 1

    def dispatch(self, event: gpu.Dispatch) -> None:
        self.counts["dispatches not carried out"] += 1

    def _clear(self, desc: SurfaceDesc, rect, layer: int, clear: Callable) -> None:
        cpu = self.resolve(desc.address)
        if cpu is None:
            self.counts["clears of unmapped targets"] += 1
            return
        desc = desc.with_address(cpu)
        if rect is not None:
            x, y = min(rect[0], desc.width), min(rect[1], desc.height)
            rect = (x, y, min(rect[2], desc.width - x), min(rect[3], desc.height - y))
            if rect[2] <= 0 or rect[3] <= 0:
                self.counts["clears of an empty rectangle"] += 1
                return
        if layer >= desc.layers:
            self.counts["clears of a layer outside the target"] += 1
            return
        try:
            clear(desc, rect, layer)
        except (ValueError, vk.VulkanError) as err:
            self.counts[f"clears that failed: {err}"] += 1
            return
        self.counts["clears"] += 1
        self.cache.wrote(desc)

    # -- presents

    def due(self, number: int) -> bool:
        """Whether present `number` (from 1) is written as a PNG."""
        return (
            self.frames_dir is not None and len(self.frames) < self.max_frames and (number - 1) % self.frame_step == 0
        )

    def present(self, number: int, width: int, height: int, images: list[SurfaceDesc], hint: int = 0) -> str:
        """Write the top-left width x height of the presented image as frame-NNNN.png, when due, and
        say what was written. The image is the window image the GPU wrote last, or, when it has written
        none, image `hint` (from 1) read from memory."""
        if not self.due(number):
            return ""
        written = [found for d in images if (found := self.cache.find(d.address)) is not None]
        if written:
            desc = max(written, key=lambda f: f[0])[1]
            data, source = self.renderer.read_back(desc), "rendered"
        elif images and self.read is not None:
            desc = images[(hint - 1) % len(images)] if hint else images[0]
            raw = self.read(desc.address, surfaces.surface_size(desc))
            if raw is None:
                return "no image: window image not mapped"
            data, source = surfaces.deswizzle(raw, desc), "from memory"
        else:
            return "no image"
        pixels = frame_pixels(data, desc, width, height)
        if pixels is None:
            return f"no image: format {desc.format.name} not shown"
        width, height = min(width, desc.width), min(height, desc.height)
        path = png.write(self.frames_dir / f"frame-{number:04d}.png", width, height, pixels)
        self.frames.append(path)
        return f"{path.name} ({source} {desc.format.name} at {desc.address:#x})"

    def summary(self) -> str:
        parts = [f"{n} {what}" for what, n in sorted(self.counts.items())]
        return f"vulkan: {', '.join(parts) or 'nothing'}, {len(self.frames)} frames written"


def frame_pixels(data: bytes, desc: SurfaceDesc, width: int, height: int) -> bytes | None:
    """The top-left width x height of a surface's linear texels as RGBA bytes, or None when its
    format is not one a PNG shows."""
    order = _PNG_ORDER.get(desc.format.vk)
    if order is None:
        return None
    width, height = min(width, desc.width), min(height, desc.height)
    row = desc.width * 4
    out = b"".join(data[y * row : y * row + width * 4] for y in range(height))
    if order != (0, 1, 2, 3):
        b = bytearray(out)
        b[0::4], b[2::4] = out[2::4], out[0::4]
        out = bytes(b)
    return out


def window_image(address: int, width: int, height: int) -> SurfaceDesc:
    """A window image at a CPU address, in the layout siicl assumes for it."""
    return SurfaceDesc(address, width, height, WINDOW_FORMAT, block_height_log2=WINDOW_BLOCK_HEIGHT_LOG2)


def process_backend(process) -> VulkanBackend | None:
    """The process's Vulkan backend, made at first use, or None when it runs another GPU backend."""
    if getattr(process, "gpu", "null") != "vulkan":
        return None
    backend = process.services.get("gpu backend")
    if backend is None:
        from siicl.services.gfx import gpu_memory

        memory = gpu_memory(process)

        def resolve(address: int) -> int | None:
            for space in sorted(memory.mappings):
                if (cpu := memory.cpu_address(space, address)) is not None:
                    return cpu
            return None

        backend = VulkanBackend(
            resolve=resolve,
            read=lambda address, size: process.cpu.read(address, size),
            frames_dir=getattr(process, "frames_dir", None),
            max_frames=getattr(process, "max_frames", 10),
            frame_step=getattr(process, "frame_step", 150),
        )
        process.services["gpu backend"] = backend
    return backend
