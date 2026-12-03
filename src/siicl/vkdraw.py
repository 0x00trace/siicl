"""Render targets on a Vulkan device that live across calls.

A Renderer keeps one device image per surface (siicl.surfaces.SurfaceDesc): it creates it the
first time a call names the surface and reuses it after. It clears colour and depth-stencil
images, whole or in a rectangle, uploads linear bytes into them and reads them back as linear
bytes. Each operation is one command buffer that the call waits for.

Linear bytes are rows of texels (or of compressed blocks) with no padding, in the Vulkan
format's own layout. A combined depth-stencil texel is packed into the format's bytes per texel:
D24_UNORM_S8_UINT holds depth in the low 24 bits and stencil in the high 8 of a little-endian
word; D32_SFLOAT_S8_UINT holds the float depth in bytes 0-3, stencil in byte 4 and zeros in 5-7.
Which guest depth layout matches which of these is for the caller to decide.

A draw (Renderer.draw) runs a graphics pipeline, described by a PipelineKey and built once per
key, into colour and depth surfaces with Vulkan 1.3 dynamic rendering. Vertex, index and uniform
data come from host bytes, copied into one host-visible buffer per draw; textures are combined
image samplers over surfaces. The draw keeps what the attachments held (load and store), so
clears are separate calls."""

from __future__ import annotations

import ctypes as C
import struct
from array import array
from collections import Counter
from collections.abc import Mapping, Sequence
from ctypes import addressof, byref, c_float, c_int32, c_uint32, c_uint64
from dataclasses import dataclass, field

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
# The UNORM format with the same bytes as an sRGB colour format (VkFormat numbers).
_UNORM_OF_SRGB = {43: 37, 50: 44, 57: 51}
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


# -- draw state: Vulkan's enum values

TOPOLOGY_POINT_LIST, TOPOLOGY_LINE_LIST, TOPOLOGY_LINE_STRIP = 0, 1, 2
TOPOLOGY_TRIANGLE_LIST, TOPOLOGY_TRIANGLE_STRIP, TOPOLOGY_TRIANGLE_FAN = 3, 4, 5
TOPOLOGY_LINE_LIST_ADJACENCY, TOPOLOGY_LINE_STRIP_ADJACENCY = 6, 7
TOPOLOGY_TRIANGLE_LIST_ADJACENCY, TOPOLOGY_TRIANGLE_STRIP_ADJACENCY, TOPOLOGY_PATCH_LIST = 8, 9, 10
POLYGON_FILL, POLYGON_LINE, POLYGON_POINT = 0, 1, 2
CULL_NONE, CULL_FRONT, CULL_BACK, CULL_FRONT_AND_BACK = 0, 1, 2, 3
FRONT_CCW, FRONT_CW = 0, 1
COMPARE_NEVER, COMPARE_LESS, COMPARE_EQUAL, COMPARE_LESS_OR_EQUAL = 0, 1, 2, 3
COMPARE_GREATER, COMPARE_NOT_EQUAL, COMPARE_GREATER_OR_EQUAL, COMPARE_ALWAYS = 4, 5, 6, 7
STENCIL_KEEP, STENCIL_ZERO, STENCIL_REPLACE, STENCIL_INCREMENT_CLAMP = 0, 1, 2, 3
STENCIL_DECREMENT_CLAMP, STENCIL_INVERT, STENCIL_INCREMENT_WRAP, STENCIL_DECREMENT_WRAP = 4, 5, 6, 7
BLEND_ZERO, BLEND_ONE, BLEND_SRC_COLOR, BLEND_ONE_MINUS_SRC_COLOR = 0, 1, 2, 3
BLEND_DST_COLOR, BLEND_ONE_MINUS_DST_COLOR, BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA = 4, 5, 6, 7
BLEND_DST_ALPHA, BLEND_ONE_MINUS_DST_ALPHA, BLEND_CONSTANT_COLOR, BLEND_ONE_MINUS_CONSTANT_COLOR = 8, 9, 10, 11
BLEND_CONSTANT_ALPHA, BLEND_ONE_MINUS_CONSTANT_ALPHA, BLEND_SRC_ALPHA_SATURATE = 12, 13, 14
BLEND_SRC1_COLOR, BLEND_ONE_MINUS_SRC1_COLOR, BLEND_SRC1_ALPHA, BLEND_ONE_MINUS_SRC1_ALPHA = 15, 16, 17, 18
BLEND_OP_ADD, BLEND_OP_SUBTRACT, BLEND_OP_REVERSE_SUBTRACT, BLEND_OP_MIN, BLEND_OP_MAX = 0, 1, 2, 3, 4
WRITE_R, WRITE_G, WRITE_B, WRITE_A = 0x1, 0x2, 0x4, 0x8
FILTER_NEAREST, FILTER_LINEAR = 0, 1
MIPMAP_NEAREST, MIPMAP_LINEAR = 0, 1
ADDRESS_REPEAT, ADDRESS_MIRRORED_REPEAT, ADDRESS_CLAMP_TO_EDGE, ADDRESS_CLAMP_TO_BORDER = 0, 1, 2, 3
ADDRESS_MIRROR_CLAMP_TO_EDGE = 4
BORDER_FLOAT_TRANSPARENT_BLACK, BORDER_INT_TRANSPARENT_BLACK, BORDER_FLOAT_OPAQUE_BLACK = 0, 1, 2
BORDER_INT_OPAQUE_BLACK, BORDER_FLOAT_OPAQUE_WHITE, BORDER_INT_OPAQUE_WHITE = 3, 4, 5
LOD_CLAMP_NONE = 1000.0
ALIGN = 256  # offset of each block of host data in the per-draw buffer; at least any device's UBO alignment

Viewport = tuple[float, float, float, float, float, float]  # x, y, width, height, min depth, max depth


@dataclass(frozen=True)
class VertexBinding:
    """A vertex buffer binding: bytes per vertex (or per instance)."""

    binding: int
    stride: int
    per_instance: bool = False


@dataclass(frozen=True)
class VertexAttribute:
    """A vertex shader input location read from a binding, as a VkFormat at a byte offset."""

    location: int
    binding: int
    format: int
    offset: int = 0


@dataclass(frozen=True)
class Blend:
    """Blending and write mask of one colour target. The default writes the colour unblended."""

    enable: bool = False
    src_color: int = BLEND_ONE
    dst_color: int = BLEND_ZERO
    color_op: int = BLEND_OP_ADD
    src_alpha: int = BLEND_ONE
    dst_alpha: int = BLEND_ZERO
    alpha_op: int = BLEND_OP_ADD
    write_mask: int = WRITE_R | WRITE_G | WRITE_B | WRITE_A


@dataclass(frozen=True)
class Stencil:
    """The stencil test and operations of one face."""

    fail: int = STENCIL_KEEP
    pass_: int = STENCIL_KEEP
    depth_fail: int = STENCIL_KEEP
    compare: int = COMPARE_ALWAYS
    compare_mask: int = 0xFF
    write_mask: int = 0xFF
    reference: int = 0


@dataclass(frozen=True)
class Descriptor:
    """A resource the shaders read: kind "uniform" (a uniform buffer), "storage" (a storage buffer,
    whose writes are dropped) or "texture" (a combined image sampler), at a descriptor set and binding."""

    set: int
    binding: int
    kind: str
    stages: int = vk.STAGE_VERTEX_BIT | vk.STAGE_FRAGMENT_BIT


DESCRIPTOR_TYPES = {
    "uniform": vk.DESCRIPTOR_UNIFORM_BUFFER,
    "storage": vk.DESCRIPTOR_STORAGE_BUFFER,
    "texture": vk.DESCRIPTOR_COMBINED_IMAGE_SAMPLER,
}


@dataclass(frozen=True)
class Sampler:
    """How a texture is sampled; compare is a COMPARE_* for depth comparison, or None."""

    mag_filter: int = FILTER_LINEAR
    min_filter: int = FILTER_LINEAR
    mipmap: int = MIPMAP_NEAREST
    address: tuple[int, int, int] = (ADDRESS_CLAMP_TO_EDGE,) * 3
    lod_bias: float = 0.0
    min_lod: float = 0.0
    max_lod: float = LOD_CLAMP_NONE
    compare: int | None = None
    border: int = BORDER_FLOAT_TRANSPARENT_BLACK
    unnormalized: bool = False


@dataclass(frozen=True)
class PipelineKey:
    """Everything a graphics pipeline is built from; equal keys share one pipeline.

    vertex and fragment are SPIR-V modules with entry point "main" (no fragment shader: depth and
    stencil only). color_formats are the VkFormats of the colour targets, 0 for a target the draw
    leaves out; depth_format is the depth/stencil target's VkFormat or 0. blend holds one Blend per
    colour target; missing ones are Blend(). viewports is how many viewports and scissors the
    shaders use; the draw sets them."""

    vertex: bytes
    fragment: bytes | None = None
    color_formats: tuple[int, ...] = ()
    depth_format: int = 0
    bindings: tuple[VertexBinding, ...] = ()
    attributes: tuple[VertexAttribute, ...] = ()
    descriptors: tuple[Descriptor, ...] = ()
    topology: int = TOPOLOGY_TRIANGLE_LIST
    primitive_restart: bool = False
    polygon_mode: int = POLYGON_FILL
    cull_mode: int = CULL_NONE
    front_face: int = FRONT_CCW
    depth_clamp: bool = False
    line_width: float = 1.0
    depth_test: bool = False
    depth_write: bool = False
    depth_compare: int = COMPARE_LESS
    stencil_test: bool = False
    stencil_front: Stencil = field(default_factory=Stencil)
    stencil_back: Stencil = field(default_factory=Stencil)
    blend: tuple[Blend, ...] = ()
    blend_constants: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    viewports: int = 1


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


class Renderer:
    """Persistent images for render targets and depth buffers on a vk.Gpu, keyed by SurfaceDesc.

    Pass a Gpu to share it (the Renderer then doesn't close it), or none to open its own."""

    def __init__(self, gpu: vk.Gpu | None = None, *, validation: bool = False) -> None:
        self._own_gpu = gpu is None
        self.gpu = gpu if gpu is not None else vk.Gpu(validation=validation)
        self.images: dict[tuple, vk.Image] = {}
        self._staging: vk.HostBuffer | None = None
        self.pipelines: dict[PipelineKey, int] = {}
        self._modules: dict[bytes, int] = {}
        self._set_layouts: dict[tuple, int] = {}
        self._layouts: dict[tuple, tuple[int, list[int]]] = {}
        self._views: dict[tuple, int] = {}
        self._samplers: dict[Sampler, int] = {}
        self._stream: vk.HostBuffer | None = None
        self._scratch: dict[tuple, vk.Image] = {}  # by VkFormat and size: scaled_copy's UNORM images

    def close(self) -> None:
        if self.gpu.device:
            v, dev = self.gpu.vk, self.gpu.device
            v.DeviceWaitIdle(dev)
            for pipeline in self.pipelines.values():
                v.DestroyPipeline(dev, pipeline, None)
            for layout, _ in self._layouts.values():
                v.DestroyPipelineLayout(dev, layout, None)
            for set_layout in self._set_layouts.values():
                v.DestroyDescriptorSetLayout(dev, set_layout, None)
            for module in self._modules.values():
                v.DestroyShaderModule(dev, module, None)
            for view in self._views.values():
                v.DestroyImageView(dev, view, None)
            for sampler in self._samplers.values():
                v.DestroySampler(dev, sampler, None)
            if self._stream is not None:
                self._stream.destroy()
            for image in [*self.images.values(), *self._scratch.values()]:
                image.destroy()
            if self._staging is not None:
                self._staging.destroy()
        for cache in (
            self.images,
            self._scratch,
            self.pipelines,
            self._layouts,
            self._set_layouts,
            self._modules,
            self._views,
        ):
            cache.clear()
        self._samplers.clear()
        self._staging = self._stream = None
        if self._own_gpu:
            self.gpu.close()

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- images

    @staticmethod
    def key(desc: SurfaceDesc) -> tuple:
        return desc.key + (desc.depth, desc.layers, desc.levels, desc.is_3d)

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
        cube = not desc.is_3d and desc.width == desc.height and desc.layers >= 6 and desc.layers % 6 == 0
        flags = vk.IMAGE_CREATE_CUBE_COMPATIBLE if cube else 0
        return self.gpu.create_image(
            fmt.vk, extent, levels=desc.levels, layers=desc.layers, usage=usage, flags=flags, volume=desc.is_3d
        )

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
        self,
        desc: SurfaceDesc,
        depth: float,
        stencil: int,
        rect: Rect | None = None,
        *,
        level: int = 0,
        layer: int = 0,
        aspects: int = vk.ASPECT_DEPTH | vk.ASPECT_STENCIL,
    ) -> None:
        """Clear the depth, the stencil or both (`aspects`) of a depth, stencil or depth-stencil surface
        (one level and layer), or of a rectangle of it; the other aspect keeps its values. A format
        without one of the aspects ignores its value."""
        if desc.format.vk not in _DEPTH_PARTS:
            raise ValueError(f"{desc.format.name} is not a depth format")
        aspects &= _aspect(desc.format.vk)
        if aspects:
            value = struct.pack("<fI", depth, stencil & 0xFF)
            self._clear(desc, value, rect, level, layer, depth=True, aspects=aspects)

    def _clear(
        self,
        desc: SurfaceDesc,
        value: bytes,
        rect: Rect | None,
        level: int,
        layer: int,
        depth: bool,
        aspects: int | None = None,
    ) -> None:
        """Clear `aspects` (by default every aspect of the format) of one level and layer, or of a
        rectangle of it. Layout barriers cover every aspect of the image."""
        gpu = self.gpu
        image = self.image(desc)
        aspect = _aspect(desc.format.vk)
        cleared = aspect if aspects is None else aspects
        x, y, w, h = self._check_rect(desc, level, layer, rect)
        whole = (x, y, w, h) == (0, 0, *level_extent(desc, level)[:2]) and desc.depth == 1
        clear = gpu.vk.CmdClearDepthStencilImage if depth else gpu.vk.CmdClearColorImage
        buf = (c_uint32 * 4).from_buffer_copy(value.ljust(16, b"\0"))
        if whole:
            rng = vk.SubresourceRange(cleared, level, 1, layer, 1)

            def record(cb):
                gpu.barrier(cb, image, vk.LAYOUT_TRANSFER_DST, aspect)
                clear(cb, image.handle, vk.LAYOUT_TRANSFER_DST, byref(buf), 1, byref(rng))

            gpu.submit(record)
            return
        # Vulkan clears whole subresources outside a render pass: clear a scratch image of the
        # rectangle's size and copy it in. This works for every format the device can copy. To clear
        # one aspect of a depth-stencil image, the scratch image first gets the rectangle's texels, as
        # some drivers (lavapipe) copy whole texels even when a copy names one aspect.
        scratch = gpu.create_image(desc.format.vk, (w, h, 1), usage=vk.USAGE_TRANSFER_SRC | vk.USAGE_TRANSFER_DST)
        try:
            rng = vk.SubresourceRange(cleared, 0, 1, 0, 1)
            copy = vk.ImageCopy(
                vk.SubresourceLayers(aspect, 0, 0, 1), vk.Offset3D(0, 0, 0),
                vk.SubresourceLayers(aspect, level, layer, 1), vk.Offset3D(x, y, 0),
                vk.Extent3D(w, h, 1),
            )  # fmt: skip
            fill = vk.ImageCopy(copy.dstSubresource, copy.dstOffset, copy.srcSubresource, copy.srcOffset, copy.extent)

            def record(cb):
                gpu.barrier(cb, scratch, vk.LAYOUT_TRANSFER_DST, aspect)
                if cleared != aspect:
                    gpu.barrier(cb, image, vk.LAYOUT_TRANSFER_SRC, aspect)
                    gpu.vk.CmdCopyImage(
                        cb, image.handle, vk.LAYOUT_TRANSFER_SRC, scratch.handle, vk.LAYOUT_TRANSFER_DST, 1, byref(fill)
                    )
                    gpu.barrier(cb, scratch, vk.LAYOUT_TRANSFER_DST, aspect)  # the clear writes after the copy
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

    def scaled_copy(self, src: SurfaceDesc, dst: SurfaceDesc) -> None:
        """Fill level 0, layer 0 of a colour surface with level 0, layer 0 of another scaled to its
        size with linear filtering, as a compute program that samples `src` at each texel centre of
        `dst` and stores the result there writes it. A store into an sRGB image writes the values as
        they are, without encoding them: the copy goes through an image of the matching UNORM format."""
        for desc in (src, dst):
            self._check_rect(desc, 0, 0, None)
            if desc.is_3d or desc.format.vk in _DEPTH_PARTS or desc.format.vk in _INTEGER_FORMATS:
                raise ValueError(f"a scaled copy of a {desc.format.name} surface")
        gpu, source, target = self.gpu, self.image(src), self.image(dst)
        needed = vk.FEATURE_BLIT_SRC | vk.FEATURE_FILTER_LINEAR
        if gpu.format_features(src.format.vk) & needed != needed:
            raise vk.VulkanError(f"{gpu.name} can't blit {src.format.name} with linear filtering")
        unorm = _UNORM_OF_SRGB.get(dst.format.vk)
        blit_to = target
        if unorm is not None:
            key = (unorm, dst.width, dst.height)
            blit_to = self._scratch.get(key)
            if blit_to is None:
                usage = vk.USAGE_TRANSFER_SRC | vk.USAGE_TRANSFER_DST
                blit_to = self._scratch[key] = gpu.create_image(unorm, (dst.width, dst.height, 1), usage=usage)
        layers = vk.SubresourceLayers(vk.ASPECT_COLOR, 0, 0, 1)
        origin = vk.Offset3D(0, 0, 0)
        blit = vk.ImageBlit(
            layers, (vk.Offset3D * 2)(origin, vk.Offset3D(src.width, src.height, 1)),
            layers, (vk.Offset3D * 2)(origin, vk.Offset3D(dst.width, dst.height, 1)),
        )  # fmt: skip
        copy = vk.ImageCopy(layers, origin, layers, origin, vk.Extent3D(dst.width, dst.height, 1))

        def record(cb):
            gpu.barrier(cb, source, vk.LAYOUT_TRANSFER_SRC, vk.ASPECT_COLOR)
            gpu.barrier(cb, blit_to, vk.LAYOUT_TRANSFER_DST, vk.ASPECT_COLOR)
            gpu.vk.CmdBlitImage(
                cb, source.handle, vk.LAYOUT_TRANSFER_SRC, blit_to.handle, vk.LAYOUT_TRANSFER_DST, 1, byref(blit),
                FILTER_LINEAR,
            )  # fmt: skip
            if blit_to is not target:
                gpu.barrier(cb, blit_to, vk.LAYOUT_TRANSFER_SRC, vk.ASPECT_COLOR)
                gpu.barrier(cb, target, vk.LAYOUT_TRANSFER_DST, vk.ASPECT_COLOR)
                gpu.vk.CmdCopyImage(
                    cb, blit_to.handle, vk.LAYOUT_TRANSFER_SRC, target.handle, vk.LAYOUT_TRANSFER_DST, 1, byref(copy)
                )

        gpu.submit(record)

    # -- pipelines

    def _handle(self, create, info, what: str) -> int:
        handle = vk.Handle()
        vk._check(create(self.gpu.device, byref(info), None, byref(handle)), what)
        return handle.value

    def _module(self, spirv: bytes) -> int:
        module = self._modules.get(spirv)
        if module is None:
            code = C.create_string_buffer(spirv, len(spirv))
            info = vk.ShaderModuleCreateInfo(vk.ST_SHADER_MODULE, None, 0, len(spirv), C.cast(code, C.c_void_p))
            module = self._modules[spirv] = self._handle(self.gpu.vk.CreateShaderModule, info, "vkCreateShaderModule")
        return module

    def _set_layout(self, bindings: tuple[Descriptor, ...]) -> int:
        set_layout = self._set_layouts.get(bindings)
        if set_layout is None:
            arr = (vk.SetLayoutBinding * max(1, len(bindings)))()
            for i, d in enumerate(bindings):
                arr[i] = vk.SetLayoutBinding(d.binding, DESCRIPTOR_TYPES[d.kind], 1, d.stages, None)
            info = vk.SetLayoutCreateInfo(vk.ST_SET_LAYOUT, None, 0, len(bindings), arr)
            set_layout = self._handle(self.gpu.vk.CreateDescriptorSetLayout, info, "vkCreateDescriptorSetLayout")
            self._set_layouts[bindings] = set_layout
        return set_layout

    def _layout(self, descriptors: tuple[Descriptor, ...]) -> tuple[int, list[int]]:
        """The pipeline layout for a set of descriptors, and its descriptor set layouts (sets 0 to
        the highest one used; sets in between have empty layouts)."""
        found = self._layouts.get(descriptors)
        if found is None:
            for d in descriptors:
                if d.kind not in DESCRIPTOR_TYPES:
                    raise ValueError(f"descriptor kind {d.kind!r} is not 'uniform', 'storage' or 'texture'")
            count = max((d.set + 1 for d in descriptors), default=0)
            sets = [
                tuple(sorted((d for d in descriptors if d.set == s), key=lambda d: d.binding)) for s in range(count)
            ]
            set_layouts = [self._set_layout(b) for b in sets]
            arr = (vk.Handle * max(1, count))(*set_layouts)
            info = vk.PipelineLayoutCreateInfo(vk.ST_PIPELINE_LAYOUT, None, 0, count, arr, 0, None)
            layout = self._handle(self.gpu.vk.CreatePipelineLayout, info, "vkCreatePipelineLayout")
            found = self._layouts[descriptors] = (layout, set_layouts)
        return found

    def pipeline(self, key: PipelineKey) -> int:
        """The graphics pipeline of a key, built on first use."""
        pipeline = self.pipelines.get(key)
        if pipeline is None:
            pipeline = self.pipelines[key] = self._create_pipeline(key)
        return pipeline

    def _create_pipeline(self, key: PipelineKey) -> int:
        stages = [(vk.STAGE_VERTEX_BIT, key.vertex)] + ([(vk.STAGE_FRAGMENT_BIT, key.fragment)] if key.fragment else [])
        stage_arr = (vk.ShaderStageCreateInfo * len(stages))(
            *(vk.ShaderStageCreateInfo(vk.ST_SHADER_STAGE, None, 0, bit, self._module(code), b"main", None)
              for bit, code in stages)
        )  # fmt: skip
        nb, na = len(key.bindings), len(key.attributes)
        bindings = (vk.VertexBindingDescription * max(1, nb))(
            *(vk.VertexBindingDescription(b.binding, b.stride, int(b.per_instance)) for b in key.bindings)
        )
        attributes = (vk.VertexAttributeDescription * max(1, na))(
            *(vk.VertexAttributeDescription(a.location, a.binding, a.format, a.offset) for a in key.attributes)
        )
        vertex_input = vk.VertexInputStateCreateInfo(vk.ST_VERTEX_INPUT, None, 0, nb, bindings, na, attributes)
        assembly = vk.InputAssemblyStateCreateInfo(
            vk.ST_INPUT_ASSEMBLY, None, 0, key.topology, int(key.primitive_restart)
        )
        viewport = vk.ViewportStateCreateInfo(vk.ST_VIEWPORT_STATE, None, 0, key.viewports, None, key.viewports, None)
        raster = vk.RasterizationStateCreateInfo(
            vk.ST_RASTERIZATION, None, 0, int(key.depth_clamp), 0, key.polygon_mode, key.cull_mode, key.front_face,
            0, 0.0, 0.0, 0.0, key.line_width,
        )  # fmt: skip
        multisample = vk.MultisampleStateCreateInfo(vk.ST_MULTISAMPLE, None, 0, 1, 0, 0.0, None, 0, 0)

        def face(s: Stencil) -> vk.StencilOpState:
            return vk.StencilOpState(
                s.fail, s.pass_, s.depth_fail, s.compare, s.compare_mask, s.write_mask, s.reference
            )

        depth_stencil = vk.DepthStencilStateCreateInfo(
            vk.ST_DEPTH_STENCIL, None, 0, int(key.depth_test), int(key.depth_write), key.depth_compare, 0,
            int(key.stencil_test), face(key.stencil_front), face(key.stencil_back), 0.0, 1.0,
        )  # fmt: skip
        nc = len(key.color_formats)
        blends = list(key.blend[:nc]) + [Blend()] * (nc - len(key.blend))
        attachments = (vk.ColorBlendAttachmentState * max(1, nc))(
            *(vk.ColorBlendAttachmentState(int(b.enable), b.src_color, b.dst_color, b.color_op, b.src_alpha,
                                           b.dst_alpha, b.alpha_op, b.write_mask)
              for b in blends)
        )  # fmt: skip
        blend = vk.ColorBlendStateCreateInfo(
            vk.ST_COLOR_BLEND, None, 0, 0, 0, nc, attachments, (c_float * 4)(*key.blend_constants)
        )
        dynamic = (c_int32 * 2)(vk.DYNAMIC_VIEWPORT, vk.DYNAMIC_SCISSOR)
        dynamic_info = vk.DynamicStateCreateInfo(vk.ST_DYNAMIC_STATE, None, 0, 2, dynamic)
        formats = (c_int32 * max(1, nc))(*key.color_formats)
        aspects = _aspect(key.depth_format) if key.depth_format else 0
        depth_format = key.depth_format if aspects & vk.ASPECT_DEPTH else 0
        stencil_format = key.depth_format if aspects & vk.ASPECT_STENCIL else 0
        rendering = vk.PipelineRenderingCreateInfo(
            vk.ST_PIPELINE_RENDERING, None, 0, nc, formats, depth_format, stencil_format
        )
        layout, _ = self._layout(key.descriptors)
        info = vk.GraphicsPipelineCreateInfo(
            vk.ST_GRAPHICS_PIPELINE, addressof(rendering), 0, len(stages), stage_arr, addressof(vertex_input),
            addressof(assembly), None, addressof(viewport), addressof(raster), addressof(multisample),
            addressof(depth_stencil), addressof(blend), addressof(dynamic_info), layout, 0, 0, 0, -1,
        )  # fmt: skip
        pipeline = vk.Handle()
        create = self.gpu.vk.CreateGraphicsPipelines
        vk._check(create(self.gpu.device, 0, 1, byref(info), None, byref(pipeline)), "vkCreateGraphicsPipelines")
        return pipeline.value

    # -- views and samplers

    def _view(
        self, desc: SurfaceDesc, aspect: int, level: int, levels: int, layer: int, layers: int, kind: int,
        components: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> int:  # fmt: skip
        key = (self.key(desc), aspect, level, levels, layer, layers, kind, components)
        view = self._views.get(key)
        if view is None:
            image = self.image(desc)
            rng = vk.SubresourceRange(aspect, level, levels, layer, layers)
            info = vk.ImageViewCreateInfo(
                vk.ST_IMAGE_VIEW, None, 0, image.handle, kind, image.format, (c_int32 * 4)(*components), rng
            )
            view = self._views[key] = self._handle(self.gpu.vk.CreateImageView, info, "vkCreateImageView")
        return view

    def _sampler(self, sampler: Sampler) -> int:
        handle = self._samplers.get(sampler)
        if handle is None:
            s = sampler
            info = vk.SamplerCreateInfo(
                vk.ST_SAMPLER, None, 0, s.mag_filter, s.min_filter, s.mipmap, *s.address, s.lod_bias, 0, 1.0,
                int(s.compare is not None), s.compare or 0, s.min_lod, s.max_lod, s.border, int(s.unnormalized),
            )  # fmt: skip
            handle = self._samplers[sampler] = self._handle(self.gpu.vk.CreateSampler, info, "vkCreateSampler")
        return handle

    def _texture_view(
        self,
        desc: SurfaceDesc,
        components: tuple[int, int, int, int] = (0, 0, 0, 0),
        kind: int | None = None,
        stencil: bool = False,
    ) -> int:
        """A view of every level of a surface for sampling (depth only for depth-stencil, or stencil only
        when `stencil` is set, whose texels are unsigned integers in R): of every layer by default, of layer
        0 for a 2D view, and of the first six layers for a cube view. `components` are the view's
        VkComponentSwizzle values, identity by default."""
        aspect = _aspect(desc.format.vk)
        if stencil:
            if not aspect & vk.ASPECT_STENCIL:
                raise ValueError(f"a stencil view of format {desc.format.vk}, which has no stencil")
            aspect = vk.ASPECT_STENCIL
        elif aspect & vk.ASPECT_DEPTH:
            aspect = vk.ASPECT_DEPTH
        if kind is None:
            if desc.is_3d:
                kind = vk.VIEW_TYPE_3D
            else:
                kind = vk.VIEW_TYPE_2D_ARRAY if desc.layers > 1 else vk.VIEW_TYPE_2D
        layers = {vk.VIEW_TYPE_2D: 1, vk.VIEW_TYPE_3D: 1, vk.VIEW_TYPE_CUBE: 6}.get(kind, desc.layers)
        if layers > desc.layers:
            raise ValueError(f"a view of type {kind} needs {layers} layers, the surface has {desc.layers}")
        return self._view(desc, aspect, 0, desc.levels, 0, layers, kind, tuple(components))

    def _stream_buffer(self, size: int) -> vk.HostBuffer:
        if self._stream is None or self._stream.size < size:
            if self._stream is not None:
                self._stream.destroy()
                self._stream = None
            usage = vk.BUFFER_USAGE | vk.BUFFER_UNIFORM | vk.BUFFER_INDEX | vk.BUFFER_VERTEX
            self._stream = self.gpu.host_buffer(max(_align(size), 1 << 20), usage=usage)
        return self._stream

    # -- draws

    def draw(
        self,
        key: PipelineKey,
        *,
        count: int,
        colors: Sequence[SurfaceDesc | None] = (),
        depth: SurfaceDesc | None = None,
        first: int = 0,
        instances: int = 1,
        first_instance: int = 0,
        vertices: Mapping[int, bytes] | None = None,
        indices: bytes | None = None,
        index_size: int = 2,
        base_vertex: int = 0,
        uniforms: Mapping[tuple[int, int], bytes] | None = None,
        textures: Mapping[tuple[int, int], tuple] | None = None,
        viewports: Sequence[Viewport] | None = None,
        scissors: Sequence[Rect] | None = None,
        level: int = 0,
        layer: int = 0,
    ) -> None:
        """Draw count vertices (or indices, with indices given) of key's pipeline into colors and
        depth, at one mip level and layer of each, and wait for it.

        colors line up with key.color_formats (None where the format is 0). vertices maps a
        binding of key.bindings to its bytes; indices are index_size-byte (1, 2 or 4) integers.
        uniforms and textures map (set, binding) of key.descriptors to the uniform block's bytes
        and to (surface, Sampler) or (surface, Sampler, components, view type): how to sample it,
        with the view's VkComponentSwizzle values and VkImageViewType (by default identity and the
        surface's own type). viewports and scissors default to the whole render
        area, the smallest extent of the targets, with depth 0 to 1."""
        gpu = self.gpu
        if not gpu.dynamic_rendering:
            raise vk.VulkanError(f"{gpu.name} has no graphics queue with dynamic rendering (Vulkan 1.3)")
        vertices, uniforms, textures = vertices or {}, uniforms or {}, textures or {}
        if len(colors) != len(key.color_formats):
            raise ValueError(f"{len(colors)} colour targets for a pipeline with {len(key.color_formats)}")
        for i, (desc, fmt) in enumerate(zip(colors, key.color_formats, strict=True)):
            if (desc.format.vk if desc is not None else 0) != fmt or fmt in _DEPTH_PARTS:
                raise ValueError(f"colour target {i} does not match the pipeline's VkFormat {fmt}")
        if (depth.format.vk if depth is not None else 0) != key.depth_format:
            raise ValueError(f"depth target does not match the pipeline's VkFormat {key.depth_format}")
        if key.depth_format and key.depth_format not in _DEPTH_PARTS:
            raise ValueError(f"VkFormat {key.depth_format} is not a depth or stencil format")
        targets = [d for d in colors if d is not None] + ([depth] if depth is not None else [])
        if not targets:
            raise ValueError("a draw needs a colour or depth target")
        for d in targets:
            self._check_rect(d, level, layer, None)
            if d.is_3d:
                raise ValueError("3D surfaces can't be draw targets")
        width = min(level_extent(d, level)[0] for d in targets)
        height = min(level_extent(d, level)[1] for d in targets)
        if index_size not in (1, 2, 4):
            raise ValueError(f"index size {index_size} is not 1, 2 or 4")
        viewports = list(viewports) if viewports is not None else [(0.0, 0.0, width, height, 0.0, 1.0)] * key.viewports
        scissors = list(scissors) if scissors is not None else [(0, 0, width, height)] * key.viewports
        if len(viewports) != key.viewports or len(scissors) != key.viewports:
            raise ValueError(f"the pipeline uses {key.viewports} viewports and scissors")

        # host data: vertex buffers, indices and uniform blocks, each at an aligned offset
        blob = bytearray()

        def put(data: bytes) -> int:
            offset = _align(len(blob))
            blob.extend(bytes(offset - len(blob)) + data)
            return offset

        vertex_offsets = []
        for b in key.bindings:
            if b.binding not in vertices:
                raise ValueError(f"no data for vertex binding {b.binding}")
            vertex_offsets.append((b.binding, put(vertices[b.binding])))
        index_offset = index_type = None
        if indices is not None:
            if index_size == 1:
                restart = 0xFF if key.primitive_restart else None
                wide = array("H", (0xFFFF if i == restart else i for i in indices))  # one index per byte
                indices, index_size = wide.tobytes(), 2
            index_type = vk.INDEX_TYPE_UINT16 if index_size == 2 else vk.INDEX_TYPE_UINT32
            index_offset = put(indices)

        # descriptors, and the layout each sampled surface must be in
        layout, set_layouts = self._layout(key.descriptors)
        writes, infos, sampled = [], [], []
        target_keys = {self.key(d) for d in targets}
        for d in key.descriptors:
            if d.kind != "texture":
                data = uniforms.get((d.set, d.binding))
                if data is None:
                    raise ValueError(f"no {d.kind} data for set {d.set} binding {d.binding}")
                infos.append(vk.DescriptorBufferInfo(0, put(data), max(1, len(data))))
            else:
                found = textures.get((d.set, d.binding))
                if found is None:
                    raise ValueError(f"no texture for set {d.set} binding {d.binding}")
                tex, sampler, *view = found
                if self.key(tex) in target_keys:
                    raise ValueError("a surface can't be sampled and drawn to in one draw")
                sampled.append(tex)
                infos.append(vk.DescriptorImageInfo(self._sampler(sampler), self._texture_view(tex, *view),
                                                    vk.LAYOUT_SHADER_READ_ONLY))  # fmt: skip
            writes.append(d)
        stream = self._stream_buffer(max(1, len(blob)))
        stream.write(bytes(blob))
        buffer = getattr(stream.handle, "value", stream.handle)
        for info in infos:
            if isinstance(info, vk.DescriptorBufferInfo):
                info.buffer = buffer

        v, dev = gpu.vk, gpu.device
        pool = vk.Handle()
        try:
            descriptor_sets = (vk.Handle * max(1, len(set_layouts)))()
            if set_layouts:
                counts = Counter(d.kind for d in key.descriptors)
                sizes = (vk.PoolSize * len(DESCRIPTOR_TYPES))(
                    *(vk.PoolSize(t, max(1, counts[kind])) for kind, t in DESCRIPTOR_TYPES.items())
                )
                pool_info = vk.PoolCreateInfo(vk.ST_POOL, None, 0, len(set_layouts), len(sizes), sizes)
                vk._check(v.CreateDescriptorPool(dev, byref(pool_info), None, byref(pool)), "vkCreateDescriptorPool")
                arr = (vk.Handle * len(set_layouts))(*set_layouts)
                alloc = vk.SetAllocateInfo(vk.ST_SET_ALLOCATE, None, pool, len(set_layouts), arr)
                vk._check(v.AllocateDescriptorSets(dev, byref(alloc), descriptor_sets), "vkAllocateDescriptorSets")
            if writes:
                warr = (vk.WriteDescriptorSet * len(writes))()
                for i, (d, info) in enumerate(zip(writes, infos, strict=True)):
                    image = d.kind == "texture"
                    warr[i] = vk.WriteDescriptorSet(
                        vk.ST_WRITE_SET, None, descriptor_sets[d.set], d.binding, 0, 1, DESCRIPTOR_TYPES[d.kind],
                        C.pointer(info) if image else None, None if image else C.pointer(info), None,
                    )  # fmt: skip
                v.UpdateDescriptorSets(dev, len(writes), warr, 0, None)
            pipeline = self.pipeline(key)

            def attachment(view: int, image_layout: int) -> vk.RenderingAttachmentInfo:
                return vk.RenderingAttachmentInfo(
                    vk.ST_RENDERING_ATTACHMENT, None, view, image_layout, 0, 0, 0, vk.LOAD_OP_LOAD, vk.STORE_OP_STORE,
                    (c_uint32 * 4)(),
                )  # fmt: skip

            color_arr = (vk.RenderingAttachmentInfo * max(1, len(colors)))(
                *(attachment(self._view(d, vk.ASPECT_COLOR, level, 1, layer, 1, vk.VIEW_TYPE_2D) if d else 0,
                             vk.LAYOUT_COLOR_ATTACHMENT)
                  for d in colors)
            )  # fmt: skip
            aspects = _aspect(depth.format.vk) if depth is not None else 0
            depth_info = (
                attachment(
                    self._view(depth, aspects, level, 1, layer, 1, vk.VIEW_TYPE_2D), vk.LAYOUT_DEPTH_STENCIL_ATTACHMENT
                )
                if depth is not None
                else None
            )
            area = vk.Rect2D(vk.Offset2D(0, 0), vk.Extent2D(width, height))
            rendering = vk.RenderingInfo(
                vk.ST_RENDERING_INFO, None, 0, area, 1, 0, len(colors), color_arr,
                addressof(depth_info) if aspects & vk.ASPECT_DEPTH else None,
                addressof(depth_info) if aspects & vk.ASPECT_STENCIL else None,
            )  # fmt: skip
            vp_arr = (vk.Viewport * len(viewports))(*(vk.Viewport(*map(float, vp)) for vp in viewports))
            sc_arr = (vk.Rect2D * len(scissors))(
                *(vk.Rect2D(vk.Offset2D(x, y), vk.Extent2D(w, h)) for x, y, w, h in scissors)
            )

            def record(cb):
                for d in colors:
                    if d is not None:
                        gpu.barrier(cb, self.image(d), vk.LAYOUT_COLOR_ATTACHMENT, vk.ASPECT_COLOR)
                if depth is not None:
                    gpu.barrier(cb, self.image(depth), vk.LAYOUT_DEPTH_STENCIL_ATTACHMENT, aspects)
                for tex in sampled:
                    gpu.barrier(cb, self.image(tex), vk.LAYOUT_SHADER_READ_ONLY, _aspect(tex.format.vk))
                v.CmdBeginRendering(cb, byref(rendering))
                v.CmdBindPipeline(cb, vk.BIND_POINT_GRAPHICS, pipeline)
                v.CmdSetViewport(cb, 0, len(viewports), vp_arr)
                v.CmdSetScissor(cb, 0, len(scissors), sc_arr)
                if set_layouts:
                    v.CmdBindDescriptorSets(
                        cb, vk.BIND_POINT_GRAPHICS, layout, 0, len(set_layouts), descriptor_sets, 0, None
                    )
                for binding, offset in vertex_offsets:
                    v.CmdBindVertexBuffers(cb, binding, 1, byref(vk.Handle(buffer)), byref(c_uint64(offset)))
                if index_offset is not None:
                    v.CmdBindIndexBuffer(cb, buffer, index_offset, index_type)
                    v.CmdDrawIndexed(cb, count, instances, first, base_vertex, first_instance)
                else:
                    v.CmdDraw(cb, count, instances, first, first_instance)
                v.CmdEndRendering(cb)

            gpu.submit(record)
        finally:
            if pool.value:
                v.DestroyDescriptorPool(dev, pool, None)
