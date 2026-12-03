"""Render targets on a Vulkan device that live across calls.

A Renderer keeps one device image per surface (siicl.surfaces.SurfaceDesc): it creates it the
first time a call names the surface and reuses it after. It clears colour and depth-stencil
images, whole or in a rectangle, uploads linear bytes into them and reads them back as linear
bytes. Each operation is one command buffer that the call waits for.

Linear bytes are rows of texels (or of compressed blocks) with no padding, in the Vulkan
format's own layout. A combined depth-stencil texel is packed into the format's bytes per texel:
D24_UNORM_S8_UINT holds depth in the low 24 bits and stencil in the high 8 of a little-endian
word; D32_SFLOAT_S8_UINT holds the float depth in bytes 0-3, stencil in byte 4 and zeros in 5-7.
Which guest depth layout matches which of these is for the caller to decide."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from ctypes import byref, c_uint32

from siicl import surfaces, vk
from siicl.surfaces import SurfaceDesc

# Vulkan formats whose clear colour is given as integers rather than floats.
_INTEGER_FORMATS = {
    value
    for name, value in vars(surfaces).items()
    if name.startswith("VK_") and name.endswith(("_UINT", "_SINT", "_UINT_PACK32", "_SINT_PACK32"))
    and not name.startswith(("VK_D", "VK_S8"))
}  # fmt: skip

# Depth and stencil formats: the aspects, as (aspect bit, bytes per texel in a buffer copy).
_DEPTH_PARTS = {
    surfaces.VK_D16_UNORM: ((vk.ASPECT_DEPTH, 2),),
    surfaces.VK_X8_D24_UNORM_PACK32: ((vk.ASPECT_DEPTH, 4),),
    surfaces.VK_D32_SFLOAT: ((vk.ASPECT_DEPTH, 4),),
    surfaces.VK_S8_UINT: ((vk.ASPECT_STENCIL, 1),),
    surfaces.VK_D24_UNORM_S8_UINT: ((vk.ASPECT_DEPTH, 4), (vk.ASPECT_STENCIL, 1)),
    surfaces.VK_D32_SFLOAT_S8_UINT: ((vk.ASPECT_DEPTH, 4), (vk.ASPECT_STENCIL, 1)),
}

Rect = tuple[int, int, int, int]  # x, y, width, height in texels


def _aspect(vk_format: int) -> int:
    parts = _DEPTH_PARTS.get(vk_format)
    if parts is None:
        return vk.ASPECT_COLOR
    mask = 0
    for bit, _ in parts:
        mask |= bit
    return mask


def level_extent(desc: SurfaceDesc, level: int) -> tuple[int, int, int]:
    """Width, height and depth in texels of a mip level."""
    return max(1, desc.width >> level), max(1, desc.height >> level), max(1, desc.depth >> level)


def linear_size(desc: SurfaceDesc, level: int = 0) -> int:
    """Bytes of one layer of a mip level, tightly packed."""
    w, h, d = level_extent(desc, level)
    f = desc.format
    return -(-w // f.block_w) * -(-h // f.block_h) * d * f.bytes


def _pack_depth(vk_format: int, depth: bytes, stencil: bytes) -> bytes:
    """Interleave the per-aspect copies of a combined depth-stencil image into texels."""
    if vk_format == surfaces.VK_D24_UNORM_S8_UINT:
        out = bytearray(depth)
        out[3::4] = stencil
        return bytes(out)
    out = bytearray(8 * len(stencil))
    for i in range(4):
        out[i::8] = depth[i::4]
    out[4::8] = stencil
    return bytes(out)


def _unpack_depth(vk_format: int, data: bytes) -> tuple[bytes, bytes]:
    """Split combined depth-stencil texels into the depth and the stencil aspect copies."""
    if vk_format == surfaces.VK_D24_UNORM_S8_UINT:
        depth = bytearray(data)
        depth[3::4] = bytes(len(data) // 4)
        return bytes(depth), data[3::4]
    depth = bytearray(len(data) // 2)
    for i in range(4):
        depth[i::4] = data[i::8]
    return bytes(depth), data[4::8]


class Renderer:
    """Persistent images for render targets and depth buffers on a vk.Gpu, keyed by SurfaceDesc.

    Pass a Gpu to share it (the Renderer then doesn't close it), or none to open its own."""

    def __init__(self, gpu: vk.Gpu | None = None, *, validation: bool = False) -> None:
        self._own_gpu = gpu is None
        self.gpu = gpu if gpu is not None else vk.Gpu(validation=validation)
        self.images: dict[tuple, vk.Image] = {}
        self._staging: vk.HostBuffer | None = None

    def close(self) -> None:
        if self.gpu.device:
            self.gpu.vk.DeviceWaitIdle(self.gpu.device)
            for image in self.images.values():
                image.destroy()
            if self._staging is not None:
                self._staging.destroy()
        self.images.clear()
        self._staging = None
        if self._own_gpu:
            self.gpu.close()

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- images

    @staticmethod
    def key(desc: SurfaceDesc) -> tuple:
        return desc.key + (desc.depth, desc.layers, desc.levels)

    def image(self, desc: SurfaceDesc) -> vk.Image:
        """The device image of a surface, created on first use."""
        key = self.key(desc)
        image = self.images.get(key)
        if image is None:
            image = self.images[key] = self._create(desc)
        return image

    def _create(self, desc: SurfaceDesc) -> vk.Image:
        fmt = desc.format
        features = self.gpu.format_features(fmt.vk)
        if not features:
            raise vk.VulkanError(f"{self.gpu.name} does not support {fmt.name} (VkFormat {fmt.vk}) images")
        usage = vk.USAGE_TRANSFER_SRC | vk.USAGE_TRANSFER_DST | vk.USAGE_SAMPLED
        if fmt.vk in _DEPTH_PARTS:
            if features & vk.FEATURE_DEPTH_STENCIL_ATTACHMENT:
                usage |= vk.USAGE_DEPTH_STENCIL_ATTACHMENT
        elif features & vk.FEATURE_COLOR_ATTACHMENT:
            usage |= vk.USAGE_COLOR_ATTACHMENT
        extent = (desc.width, desc.height, desc.depth)
        return self.gpu.create_image(fmt.vk, extent, levels=desc.levels, layers=desc.layers, usage=usage)

    def _staging_buffer(self, size: int) -> vk.HostBuffer:
        if self._staging is None or self._staging.size < size:
            if self._staging is not None:
                self._staging.destroy()
                self._staging = None
            self._staging = self.gpu.host_buffer(max(size, 1 << 20))
        return self._staging

    @staticmethod
    def _check_rect(desc: SurfaceDesc, level: int, layer: int, rect: Rect | None) -> Rect:
        if not 0 <= level < desc.levels or not 0 <= layer < desc.layers:
            raise ValueError(f"level {level} or layer {layer} outside the surface")
        w, h, _ = level_extent(desc, level)
        if rect is None:
            return 0, 0, w, h
        x, y, rw, rh = rect
        if x < 0 or y < 0 or rw <= 0 or rh <= 0 or x + rw > w or y + rh > h:
            raise ValueError(f"rectangle {rect} outside the {w}x{h} level")
        return rect

    # -- clears

    def clear_color(
        self, desc: SurfaceDesc, rgba: Sequence[float], rect: Rect | None = None, *, level: int = 0, layer: int = 0
    ) -> None:
        """Clear a colour surface (one level and layer), or a rectangle of it, to rgba: floats, or
        integers for UINT and SINT formats."""
        if desc.format.vk in _DEPTH_PARTS:
            raise ValueError(f"{desc.format.name} is a depth format")
        if desc.format.vk in _INTEGER_FORMATS:
            value = struct.pack("<4I", *(int(c) & 0xFFFFFFFF for c in rgba))
        else:
            value = struct.pack("<4f", *rgba)
        self._clear(desc, value, rect, level, layer, depth=False)

    def clear_depth_stencil(
        self, desc: SurfaceDesc, depth: float, stencil: int, rect: Rect | None = None, *, level: int = 0, layer: int = 0
    ) -> None:
        """Clear a depth, stencil or depth-stencil surface (one level and layer), or a rectangle of it.
        A format without one of the aspects ignores its value."""
        if desc.format.vk not in _DEPTH_PARTS:
            raise ValueError(f"{desc.format.name} is not a depth format")
        self._clear(desc, struct.pack("<fI", depth, stencil & 0xFF), rect, level, layer, depth=True)

    def _clear(self, desc: SurfaceDesc, value: bytes, rect: Rect | None, level: int, layer: int, depth: bool) -> None:
        gpu = self.gpu
        image = self.image(desc)
        aspect = _aspect(desc.format.vk)
        x, y, w, h = self._check_rect(desc, level, layer, rect)
        whole = (x, y, w, h) == (0, 0, *level_extent(desc, level)[:2]) and desc.depth == 1
        clear = gpu.vk.CmdClearDepthStencilImage if depth else gpu.vk.CmdClearColorImage
        buf = (c_uint32 * 4).from_buffer_copy(value.ljust(16, b"\0"))
        if whole:
            rng = vk.SubresourceRange(aspect, level, 1, layer, 1)

            def record(cb):
                gpu.barrier(cb, image, vk.LAYOUT_TRANSFER_DST, aspect)
                clear(cb, image.handle, vk.LAYOUT_TRANSFER_DST, byref(buf), 1, byref(rng))

            gpu.submit(record)
            return
        # Vulkan clears whole subresources outside a render pass: clear a scratch image of the
        # rectangle's size and copy it in. This works for every format the device can copy.
        scratch = gpu.create_image(desc.format.vk, (w, h, 1), usage=vk.USAGE_TRANSFER_SRC | vk.USAGE_TRANSFER_DST)
        try:
            rng = vk.SubresourceRange(aspect, 0, 1, 0, 1)
            copy = vk.ImageCopy(
                vk.SubresourceLayers(aspect, 0, 0, 1), vk.Offset3D(0, 0, 0),
                vk.SubresourceLayers(aspect, level, layer, 1), vk.Offset3D(x, y, 0),
                vk.Extent3D(w, h, 1),
            )  # fmt: skip

            def record(cb):
                gpu.barrier(cb, scratch, vk.LAYOUT_TRANSFER_DST, aspect)
                clear(cb, scratch.handle, vk.LAYOUT_TRANSFER_DST, byref(buf), 1, byref(rng))
                gpu.barrier(cb, scratch, vk.LAYOUT_TRANSFER_SRC, aspect)
                gpu.barrier(cb, image, vk.LAYOUT_TRANSFER_DST, aspect)
                gpu.vk.CmdCopyImage(
                    cb, scratch.handle, vk.LAYOUT_TRANSFER_SRC, image.handle, vk.LAYOUT_TRANSFER_DST, 1, byref(copy)
                )

            gpu.submit(record)
        finally:
            scratch.destroy()

    # -- transfers

    def _regions(self, desc: SurfaceDesc, level: int, layer: int) -> list[tuple[vk.BufferImageCopy, int]]:
        """Buffer copies of each aspect of one level and layer, at aligned offsets, with their sizes."""
        w, h, d = level_extent(desc, level)
        parts = _DEPTH_PARTS.get(desc.format.vk)
        if parts is None:
            parts = ((vk.ASPECT_COLOR, None),)
        regions, offset = [], 0
        for aspect, texel in parts:
            size = linear_size(desc, level) if texel is None else w * h * d * texel
            sub = vk.SubresourceLayers(aspect, level, layer, 1)
            region = vk.BufferImageCopy(offset, 0, 0, sub, vk.Offset3D(0, 0, 0), vk.Extent3D(w, h, d))
            regions.append((region, size))
            offset += -(-size // 16) * 16
        return regions

    def read_back(self, desc: SurfaceDesc, *, level: int = 0, layer: int = 0) -> bytes:
        """The linear bytes of one level and layer of a surface."""
        self._check_rect(desc, level, layer, None)
        gpu, image = self.gpu, self.image(desc)
        regions = self._regions(desc, level, layer)
        staging = self._staging_buffer(regions[-1][0].bufferOffset + regions[-1][1])

        def record(cb):
            gpu.barrier(cb, image, vk.LAYOUT_TRANSFER_SRC, _aspect(desc.format.vk))
            for region, _ in regions:
                gpu.vk.CmdCopyImageToBuffer(cb, image.handle, vk.LAYOUT_TRANSFER_SRC, staging.handle, 1, byref(region))
            host = vk.MemoryBarrier(vk.ST_MEMORY_BARRIER, None, vk.ACCESS_TRANSFER_WRITE, vk.ACCESS_HOST_READ)
            gpu.vk.CmdPipelineBarrier(cb, vk.PIPE_TRANSFER, vk.PIPE_HOST, 0, 1, byref(host), 0, None, 0, None)

        gpu.submit(record)
        parts = [staging.read(size, region.bufferOffset) for region, size in regions]
        if len(parts) == 2:
            return _pack_depth(desc.format.vk, *parts)
        if desc.format.vk == surfaces.VK_X8_D24_UNORM_PACK32:
            data = bytearray(parts[0])
            data[3::4] = bytes(len(data) // 4)  # the X8 bits are undefined
            return bytes(data)
        return parts[0]

    def upload(self, desc: SurfaceDesc, data: bytes, *, level: int = 0, layer: int = 0) -> None:
        """Replace one level and layer of a surface with linear bytes."""
        self._check_rect(desc, level, layer, None)
        size = linear_size(desc, level)
        if len(data) != size:
            raise ValueError(f"{len(data)} bytes for a level of {size}")
        gpu, image = self.gpu, self.image(desc)
        regions = self._regions(desc, level, layer)
        parts = _unpack_depth(desc.format.vk, bytes(data)) if len(regions) == 2 else (bytes(data),)
        staging = self._staging_buffer(regions[-1][0].bufferOffset + regions[-1][1])
        for (region, _), part in zip(regions, parts, strict=True):
            staging.write(part, region.bufferOffset)

        def record(cb):
            gpu.barrier(cb, image, vk.LAYOUT_TRANSFER_DST, _aspect(desc.format.vk))
            for region, _ in regions:
                gpu.vk.CmdCopyBufferToImage(cb, staging.handle, image.handle, vk.LAYOUT_TRANSFER_DST, 1, byref(region))

        gpu.submit(record)
