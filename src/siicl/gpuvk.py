"""The executor's Vulkan backend: it carries out the 3D engine's clears and draws on images of a
Vulkan device (vkdraw), keeps the surfaces it has written by the CPU address of their memory, and writes
the frames the display presents as PNG files and in a window.

A draw is decoded from the engine's registers (drawstate), its vertex and pixel programs are translated
to SPIR-V (translate) once per program address and code, and their constant buffers, vertex streams and
indices are read from guest memory for each draw. The textures they sample are read from the texture
header and sampler pools (texture_bindings) and uploaded when guest memory changes, or taken from the
surface the backend rendered there. Draws whose programs use surfaces (storage images) are skipped.
A compute dispatch launched by an inline QMD runs its translated program (vk.Gpu.run) on the storage
surfaces its parameters name, read from guest memory, and writes them back there in their own format and
layout, where the draws that sample them read them again; other dispatches are counted, not carried out."""

from __future__ import annotations

import functools
import hashlib
import math
import operator
import struct
import time
import zlib
from array import array
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import astuple, dataclass, replace
from pathlib import Path

from siicl import drawstate, gpu, gputrace, interp, nvshader, png, sass, spirv, surfaces, translate, vk, vkdraw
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

# 3D class registers (byte offsets) of the texture header (TIC) and sampler (TSC) pools: the address's
# upper and lower words and the highest index, then the sampler binding and the user clip enables.
TIC_POOL, TSC_POOL = 0x1574, 0x155C
SAMPLER_BINDING = 0x1234  # bit 0 set: a handle's sampler index is its texture index ("via header")
USER_CLIP_ENABLE = 0x1510
# A texture header's component sources (0 zero, 2-5 R-A, 6 and 7 one) as VkComponentSwizzle values.
# Depth-stencil formats, whose stencil a texture can sample as unsigned integers.
_STENCIL_FORMATS = {surfaces.VK_D24_UNORM_S8_UINT, surfaces.VK_D32_SFLOAT_S8_UINT}
_Z24S8 = 0x29  # the texture format of the stencil in the low byte of each word and the depth above it
_STORED = "\0"  # in a dispatch's trace, where a count of the memory it stored to goes (_describe_tic)
_SWIZZLE = {0: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 2, 7: 2}
# A sampler's address modes as VkSamplerAddressMode; the mirror-once modes (5-7) are approximated.
_ADDRESS = {
    0: vkdraw.ADDRESS_REPEAT, 1: vkdraw.ADDRESS_MIRRORED_REPEAT, 2: vkdraw.ADDRESS_CLAMP_TO_EDGE,
    3: vkdraw.ADDRESS_CLAMP_TO_BORDER, 4: vkdraw.ADDRESS_CLAMP_TO_EDGE,
}  # fmt: skip
_VIEW = {"2D": vk.VIEW_TYPE_2D, "3D": vk.VIEW_TYPE_3D, "CUBE": vk.VIEW_TYPE_CUBE, "ARRAY_2D": vk.VIEW_TYPE_2D_ARRAY}
# Textures larger than this are not read: the limit keeps a header that is not a texture's from
# reading gigabytes at every present. An array of a few dozen compressed layers with their
# mipmaps is tens of megabytes.
MAX_TEXTURE_BYTES = 256 << 20

# Program kind: the translator's stage, the descriptor set of its buffers and its Vulkan stage bit.
STAGES = {"vertex": ("vertex", 0, vk.STAGE_VERTEX_BIT), "pixel": ("fragment", 1, vk.STAGE_FRAGMENT_BIT)}
MAX_PROGRAM = 0x40000  # bytes of code read before a program without an end is given up
MAX_VERTEX_BYTES = 64 << 20  # vertex data read for one stream of one draw
MAX_NOTES = 40  # notes the summary lists
_PAGE = 0x1000
MAX_SURFACE_WORDS = 1 << 22  # storage surfaces with more 32-bit words than this are not run on
MAX_SURFACE_BYTES = 64 << 20  # nor those with more guest bytes than this to read and write back
# The formats a compute program's storage surfaces are carried out in, by Vulkan format: channels, and
# the struct code of one: a formatted store converts float32 registers to half floats ("e"), floats
# ("f") or unsigned normalized bytes ("B"), and keeps the bits of integer ones ("I").
_STORE_FORMATS = {
    surfaces.VK_R16_SFLOAT: (1, "e"),
    surfaces.VK_R16G16_SFLOAT: (2, "e"),
    surfaces.VK_R16G16B16A16_SFLOAT: (4, "e"),
    surfaces.VK_R32_SFLOAT: (1, "f"),
    surfaces.VK_R32G32_SFLOAT: (2, "f"),
    surfaces.VK_R32G32B32A32_SFLOAT: (4, "f"),
    surfaces.VK_R32_UINT: (1, "I"),
    surfaces.VK_R32G32_UINT: (2, "I"),
    surfaces.VK_R32G32B32A32_UINT: (4, "I"),
    surfaces.VK_R8G8B8A8_UNORM: (4, "B"),
}
HALF_MAX = 65504.0
_DEFAULT_ATTRIBUTE = struct.pack("<4f", 0.0, 0.0, 0.0, 1.0)  # what a vertex program reads from an unset attribute
_FLOAT4 = 109  # VK_FORMAT_R32G32B32A32_SFLOAT
_OP_CAPABILITY, _OP_DECORATE, _DESCRIPTOR_SET = 17, 71, 34  # SPIR-V
_RESTART = 0xFFFFFFFF


@dataclass(frozen=True)
class Shader:
    """A graphics program translated for draws, or why it is not. The SPIR-V's buffers are in the
    descriptor set of its stage (STAGES), at the bindings `bindings` lists."""

    kind: str  # "vertex" or "pixel"
    spirv: bytes = b""
    bindings: tuple[translate.Binding, ...] = ()
    inputs: tuple[int, ...] = ()  # vertex programs: the attribute locations they read
    targets: tuple[int, ...] = ()  # pixel programs: the component mask of each colour target they write
    textures: bool = False  # it samples textures
    clips: bool = False  # it writes clip distances, which need the device's shaderClipDistance
    error: str = ""


@dataclass
class Texture:
    """A texture uploaded from guest memory: its surface (CPU address) and the CRC of the bytes."""

    desc: SurfaceDesc
    crc: int
    epoch: int  # the present count when the bytes were last compared
    repacked: bool = False  # Z24S8 bytes, uploaded in the other byte order (_stencil_above)


_INDEX_TYPES = {1: "B", 2: "H", 4: "I"}


def _index_range(raw: bytes, size: int, restart: int | None) -> tuple[int, int, bytes, int] | None:
    """The lowest and highest of the indices in `raw`, `size` bytes each, but the restart index;
    the indices as 32-bit words, with Vulkan's restart index for it; and their number. None when
    every index is the restart index. Remembered for each buffer's bytes: a game draws the same
    meshes in each frame, with thousands of indices."""
    indices = array(_INDEX_TYPES[size], raw)
    if restart is not None and restart in indices:
        used = [i for i in indices if i != restart]
        if not used:
            return None
        packed = array("I", (_RESTART if i == restart else i for i in indices))
        return min(used), max(used), packed.tobytes(), len(indices)
    if not indices:
        return None
    return min(indices), max(indices), indices.tobytes() if size == 4 else array("I", indices).tobytes(), len(indices)


class _IndexRanges:
    """The _index_range results of the index buffers drawn last, kept while their bytes and the packed
    indices fit in a budget, and their number in a limit (each entry costs Python objects besides its
    bytes). A buffer that doesn't fit alone is answered but not kept."""

    def __init__(self, budget: int, max_entries: int = 4096) -> None:
        self.budget, self.max_entries, self.used = budget, max_entries, 0
        self.entries: OrderedDict[tuple[bytes, int, int | None], tuple[int, int, bytes, int] | None] = OrderedDict()

    @staticmethod
    def _cost(raw: bytes, found: tuple[int, int, bytes, int] | None) -> int:
        return len(raw) + (len(found[2]) if found is not None else 0)

    def get(self, raw: bytes, size: int, restart: int | None) -> tuple[int, int, bytes, int] | None:
        key = (raw, size, restart)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        found = _index_range(raw, size, restart)
        cost = self._cost(raw, found)
        if cost <= self.budget:
            self.entries[key] = found
            self.used += cost
            while self.used > self.budget or len(self.entries) > self.max_entries:
                (old, _, _), dropped = self.entries.popitem(last=False)
                self.used -= self._cost(old, dropped)
        return found


_INDEX_RANGES = _IndexRanges(budget=64 << 20)


@functools.lru_cache(maxsize=4096)
def _has_brx(data: bytes) -> bool:
    """Whether a program, its header followed by its code, has a BRX (opcode 0x949)."""
    start, size = nvshader.SPH_SIZE, nvshader.INSTRUCTION_SIZE
    return any(struct.unpack_from("<H", data, i)[0] & 0xFFF == 0x949 for i in range(start, len(data) - size + 1, size))


def translate_program(
    data: bytes, kind: str, clip_enable: int = 0xFF, constants: bytes = b"", unsigned: frozenset[int] = frozenset()
) -> Shader:
    """Translate a vertex or pixel program, its header followed by its code, for draws, with the user
    clip distances `clip_enable` enables. `constants` is its constant buffer 1, where the compiler puts
    the program's own constant data, such as BRX's jump tables. The texture bindings numbered in
    `unsigned` sample views of unsigned integers, such as the stencil of a depth-stencil surface."""
    stage, number, _ = STAGES[kind]
    try:
        header = nvshader.GraphicsHeader.parse(data[: nvshader.SPH_SIZE])
        code = data[nvshader.SPH_SIZE :]
        size = nvshader.INSTRUCTION_SIZE
        instructions = [sass.decode(*struct.unpack_from("<QQ", code, i), i) for i in range(0, len(code), size)]
        tr = translate.translate_graphics(
            instructions, header, stage, clip_enable=clip_enable, constants=constants, unsigned_textures=unsigned
        )
    except Exception as err:  # a program the translator fails on is skipped, not fatal
        return Shader(kind, error=f"{type(err).__name__}: {err}")
    return Shader(
        kind,
        spirv=with_descriptor_set(tr.spirv, number),
        bindings=tuple(tr.bindings),
        inputs=tuple(i for i, mask in enumerate(header.inputs) if mask),
        targets=tuple(header.targets),
        textures=any(b.kind == "texture" for b in tr.bindings),
        clips=spirv.CAPABILITY["ClipDistance"] in capabilities(tr.spirv),
    )


def translate_compute(code: bytes, qmd: gpu.Qmd) -> translate.Translation | str:
    """Translate a compute program, its code without a header, for a QMD's launch shape, or say
    why it is not run."""
    size = nvshader.INSTRUCTION_SIZE
    try:
        instructions = [sass.decode(*struct.unpack_from("<QQ", code, i), i) for i in range(0, len(code), size)]
    except Exception as err:  # a program siicl cannot read is skipped, not fatal
        return f"instruction not decoded: {type(err).__name__}: {err}"
    try:
        info = nvshader.ComputeInfo(qmd.block, qmd.shared_size, qmd.registers, b"")
        tr = translate.translate(instructions, info)
    except Exception as err:
        return f"program not translated: {type(err).__name__}: {err}"
    if any(b.kind == "texture" for b in tr.bindings):
        return "program samples textures: not bound for dispatches yet"
    return tr


# A STOPGAP until siicl translates every compute program: one it can't translate whose only
# resources are one 2D colour texture it samples and one 2D image it stores, larger than the texture
# by the same whole factor on both axes, is taken for an image upscale (such as one written with
# tensor instructions) and carried out as a filtered scaled copy of the texture into the image.
_GLOBAL_WRITES = {"ST", "STG", "ATOM", "ATOMG", "RED", "SURED", "SUATOM"}


@dataclass(frozen=True)
class ScaledCopy:
    """A compute program carried out as a scaled copy: where its texture and image handles are."""

    texture: tuple[int, int, int]  # constant buffer bank, byte offset and offset2 of the texture handle
    surface: tuple[int, int]  # the image's handle: constant buffer bank and word


def scaled_copy_shape(code: bytes) -> ScaledCopy | None:
    """The handles of a compute program, its code without a header, that has the bindings of an
    image upscale: one 2D texture without a compare, one 2D image with plain stores, and no other
    writes to memory. Instructions siicl can't decode are passed over."""
    size = nvshader.INSTRUCTION_SIZE
    instructions = []
    for i in range(0, len(code) - size + 1, size):
        try:
            instructions.append(sass.decode(*struct.unpack_from("<QQ", code, i), i))
        except Exception:  # noqa: S112 - an instruction siicl cannot read is passed over
            continue
    if any(ins.name in _GLOBAL_WRITES for ins in instructions):
        return None
    try:
        textures, stores = translate.textures(instructions), translate.surfaces(instructions)
    except Exception:
        return None
    if len(textures) != 1 or len(stores) != 1:
        return None
    (bank, offset, offset2, dim, shadow), ((handle, (surface_dim, _)),) = textures[0], stores.items()
    if dim != "2D" or shadow or surface_dim != "2D":
        return None
    return ScaledCopy((bank, offset, offset2), handle)


def scale_factor(source: tuple[int, int], target: tuple[int, int]) -> int | None:
    """The whole factor, 2 or more, a target (width, height) is larger than a source by on both
    axes, or None."""
    (sw, sh), (tw, th) = source, target
    if not sw or not sh or tw % sw or th % sh or tw // sw != th // sh or tw // sw < 2:
        return None
    return tw // sw


def _rechannel(values: array, have: int, want: int) -> array:
    """Texels of `have` values each as texels of `want` values: the first ones kept, the rest 0."""
    out = array(values.typecode, bytes(values.itemsize * (len(values) // have) * want))
    for c in range(min(have, want)):
        out[c::want] = values[c::have]
    return out


def surface_bytes(words, vk_format: int, channels: int) -> bytes:
    """The texels a program stored, `channels` 32-bit words each, in a format of _STORE_FORMATS."""
    n, code = _STORE_FORMATS[vk_format]
    values = array("I", words) if code == "I" else array("f", array("I", words).tobytes())
    if channels != n:
        values = _rechannel(values, channels, n)
    if code == "e":
        try:
            return struct.pack(f"<{len(values)}e", *values)
        except OverflowError:  # a finite value beyond the largest half: it saturates
            values = [
                x if -HALF_MAX <= x <= HALF_MAX or x != x or abs(x) == math.inf else math.copysign(HALF_MAX, x)
                for x in values
            ]
            return struct.pack(f"<{len(values)}e", *values)
    if code == "B":
        return bytes(0 if x != x else round(min(max(x, 0.0), 1.0) * 255) for x in values)
    return array(code, values).tobytes()


def surface_words(data: bytes, vk_format: int, channels: int) -> list[int]:
    """Texels in a format of _STORE_FORMATS as a program's surface loads see them: `channels`
    32-bit words each, floats as float32 bits."""
    n, code = _STORE_FORMATS[vk_format]
    if code == "e":
        values = array("f", struct.unpack(f"<{len(data) // 2}e", data))
    elif code == "B":
        values = array("f", map(_UNORM8.__getitem__, data))
    else:
        values = array(code, data)
    words = array("I", values.tobytes()) if code != "I" else values
    if channels != n:
        words = _rechannel(words, n, channels)
    return words.tolist()


_UNORM8 = array("f", (b / 255 for b in range(256)))  # each 8-bit unorm value as a float


def capabilities(module: bytes) -> set[int]:
    """The capabilities a SPIR-V module declares (its OpCapability instructions, which come first)."""
    words, found, i = array("I", module), set(), 5
    while i < len(words) and words[i] & 0xFFFF == _OP_CAPABILITY:
        found.add(words[i + 1])
        i += max(words[i] >> 16, 1)
    return found


def with_descriptor_set(spirv: bytes, number: int) -> bytes:
    """A SPIR-V module with every DescriptorSet decoration changed to `number`."""
    words = array("I", spirv)
    i = 5
    while i < len(words):
        count, op = words[i] >> 16, words[i] & 0xFFFF
        if op == _OP_DECORATE and count == 4 and words[i + 2] == _DESCRIPTOR_SET:
            words[i + 3] = number
        i += max(count, 1)
    return words.tobytes()


def sampler(desc: surfaces.SamplerDesc, note: Callable[[str], None] = lambda text: None) -> vkdraw.Sampler:
    """The Vulkan sampler closest to a sampler pool entry; `note` hears what is approximated."""
    if any(mode > 4 for mode in (desc.address_u, desc.address_v, desc.address_p)):
        note("mirror-once address modes are sampled as mirrored repeat")
    address = tuple(_ADDRESS.get(m, vkdraw.ADDRESS_MIRRORED_REPEAT) for m in (desc.address_u, desc.address_v,
                                                                             desc.address_p))  # fmt: skip
    border = vkdraw.BORDER_FLOAT_TRANSPARENT_BLACK
    if vkdraw.ADDRESS_CLAMP_TO_BORDER in address:
        r, g, b, a = desc.border_color
        if a >= 0.5:
            border = vkdraw.BORDER_FLOAT_OPAQUE_WHITE if r + g + b >= 1.5 else vkdraw.BORDER_FLOAT_OPAQUE_BLACK
        if desc.border_color not in ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)):
            note("a custom border colour is sampled as the nearest of black, transparent and white")
    linear = lambda f: vkdraw.FILTER_NEAREST if f <= 1 else vkdraw.FILTER_LINEAR  # noqa: E731
    max_lod = desc.max_lod
    if desc.mip_filter <= 1:  # no mipmaps: level 0 only
        max_lod = min(max_lod, 0.25)
    return vkdraw.Sampler(
        mag_filter=linear(desc.mag_filter),
        min_filter=linear(desc.min_filter),
        mipmap=vkdraw.MIPMAP_LINEAR if desc.mip_filter == 3 else vkdraw.MIPMAP_NEAREST,
        address=address,
        lod_bias=desc.lod_bias,
        min_lod=min(desc.min_lod, max_lod),
        max_lod=max_lod,
        compare=desc.compare_func if desc.depth_compare else None,
        border=border,
    )


def _integer_border(raw_tsc: bytes) -> int:
    """The Vulkan border colour of a sampler pool entry for a view of integers, such as a stencil:
    the entry's border words are integers then, and the nearest of transparent black, opaque black
    and opaque white is taken."""
    r, g, b, a = struct.unpack_from("<4I", raw_tsc, 16)
    if r or g or b:
        return vkdraw.BORDER_INT_OPAQUE_WHITE
    return vkdraw.BORDER_INT_OPAQUE_BLACK if a else vkdraw.BORDER_INT_TRANSPARENT_BLACK


def _stencil_above(data: bytes) -> bytes:
    """Z24S8 texels, the stencil in the low byte of each little-endian word and the depth in the 24
    bits above it, as D24_UNORM_S8_UINT's linear texels (siicl.vkdraw), the depth below the stencil."""
    out = bytearray(len(data))
    out[0::4], out[1::4], out[2::4], out[3::4] = data[1::4], data[2::4], data[3::4], data[0::4]
    return bytes(out)


def _describe(desc: SurfaceDesc) -> str:
    return f"{desc.address:#x} {desc.format.name} {desc.width}x{desc.height}"


def _nonzero(data: bytes) -> str:
    return f"{len(data) - data.count(0)}/{len(data)} bytes not zero"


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
    its memory (None when unmapped), and `read` reads guest memory at a CPU address. `extent` gives
    the CPU address of a GPU address and how many bytes from there its mapping keeps contiguous in CPU
    memory (None when unmapped); without it, every page is resolved on its own."""

    def __init__(
        self,
        renderer: vkdraw.Renderer | None = None,
        *,
        resolve: Callable[[int], int | None] = lambda address: address,
        extent: Callable[[int], tuple[int, int] | None] | None = None,
        read: Callable[[int, int], bytes | None] | None = None,
        write: Callable[[int, bytes], None] | None = None,
        frames_dir: Path | None = None,
        max_frames: int = 10,
        frame_step: int = 150,
        window=None,
        window_interval: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.renderer = renderer if renderer is not None else vkdraw.Renderer()
        self.cache = SurfaceCache()
        self.resolve, self.read, self.write = resolve, read, write
        self.extent = extent if extent is not None else self._page_extent
        self.frames_dir, self.max_frames, self.frame_step = frames_dir, max_frames, max(1, frame_step)
        self.frames: list[Path] = []
        # A siicl.window.Window that shows the presented frames, at most one in `window_interval`
        # seconds of wall time, and with three times the time the last one took between them, since
        # reading a frame back costs more than the game's frame time.
        self.window, self.window_interval, self.clock = window, window_interval, clock
        self.window_shown = 0
        self._window_time: float | None = None
        self._window_cost = 0.0
        self.counts: Counter[str] = Counter()  # what the backend did or skipped
        # by GPU address, code hash, kind, clips, and constant buffer 1's hash for programs with BRX
        self.shaders: dict[tuple[int, bytes, str, int, bytes], Shader] = {}
        self.shader_counts: Counter[str] = Counter()
        self._lengths: dict[int, int] = {}  # bytes of the program last read at a GPU address
        # Programs whose end was not found, by address and kind: the bytes looked at (their length and hash)
        # and the Shader that says why, kept until those bytes or the mapping after them change.
        self._missing: dict[tuple[int, str], tuple[int, bytes, Shader]] = {}
        # Compute programs' translations, or why there is none, by GPU address, code hash and the
        # block size, shared memory size and registers the QMD gives them.
        self.computes: dict[tuple, translate.Translation | str] = {}
        self._compute_lengths: dict[int, int] = {}
        self.notes: dict[str, int] = {}  # what was approximated or left out, logged once, with a count
        self.textures: dict[tuple[int, bytes], Texture] = {}  # by GPU address and texture header
        self.texture_counts: Counter[str] = Counter()  # formats of the textures uploaded, and failures
        self.epoch = 0  # presents so far: textures are compared with guest memory once in each
        self.trace = gputrace.Trace.from_environment(self.renderer, self.note)  # a debugging trace, when asked for
        # For the trace: the textures, the state and the constant buffers of the draw being prepared,
        # what the dispatch being carried out substituted, the guest memory of each texture when it
        # was last read, and a summary of each compute program by its hash.
        self._sampled: list[str] = []
        self._draw_state = ""
        self._cbuf_notes: list[str] = []
        self._dispatch_note = ""
        self._dispatch_dumps: list[tuple[SurfaceDesc, str]] = []
        self._memory_notes: dict[tuple[int, bytes], str] = {}
        self._programs_seen: dict[bytes, tuple[str, list, dict]] = {}

    def close(self) -> None:
        if self.trace is not None:
            self.trace.close()
        self.renderer.close()
        if self.window is not None:
            self.window.close()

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
            # bit 0 clears the depth and bit 1 the stencil: the other keeps its values
            aspects = (vk.ASPECT_DEPTH if event.flags & 1 else 0) | (vk.ASPECT_STENCIL if event.flags & 2 else 0)
            renderer = self.renderer
            self._clear(
                event.depth_surface,
                event.rect,
                layer,
                lambda d, r, n: renderer.clear_depth_stencil(d, depth, stencil, r, layer=n, aspects=aspects),
            )

    # -- the debugging trace (siicl.gputrace)

    def _in_rendered(self, cpu: int) -> str:
        """For the trace: the rendered surface whose memory holds a CPU address, if any. Its guest
        memory doesn't hold what the GPU drew."""
        for _, desc in self.cache.surfaces.values():
            if desc.address <= cpu < desc.address + surfaces.surface_size(desc):
                return f" in rendered {_describe(desc)}"
        return ""

    def copy_launched(self, source: int, target: int, count: int, lines: int, launch: int) -> None:
        """The copy engine launched a copy (siicl.gpucopy.copy): the trace names its GPU addresses,
        the memory they map to and the rendered surfaces that memory is in."""
        if self.trace is None:
            return
        if not self.trace.active:
            self.trace.skip()
            return
        ends = []
        for end, address in (("from", source), ("to", target)):
            cpu = self.resolve(address)
            ends.append(f"{end} " + ("unmapped memory" if cpu is None else f"{cpu:#x}{self._in_rendered(cpu)}"))
        self.trace.line(
            f"copy {source:#x} -> {target:#x} length {count} lines {lines} launch {launch:#x}: {', '.join(ends)}"
        )

    def _describe_tic(self, pool: int, limit: int, tic: int, stored: list[SurfaceDesc] | None = None) -> str:
        """For the trace: entry tic of a texture header pool, the surface it describes, and whether
        the backend rendered that surface or, in the presents with images, how much of its memory is
        not zero. For an image a dispatch stores to, that is read after the dispatch: its surface is
        added to `stored`, and the text ends in _STORED in place of the count."""
        if not pool or tic > limit:
            return f"tic {tic} outside its pool"
        raw = self._read_gpu(pool + 32 * tic, 32)
        if raw is None:
            return f"tic {tic} not mapped"
        header = surfaces.TextureHeader.parse(raw)
        try:
            desc = header.desc()
        except ValueError as err:
            return f"tic {tic}: {err}"
        text = (
            f"tic {tic} {_describe(desc)} depth {desc.depth} layers {desc.layers} levels {desc.levels} "
            f"type {header.texture_type}" + ("" if header.plausible else " (not plausible)")
        )
        cpu = self.resolve(desc.address)
        if cpu is None:
            return text + ", not mapped"
        rendered = self.cache.find(cpu)
        if rendered is not None:
            return text + f", rendered as {_describe(rendered[1])} (write {rendered[0]})"
        text += self._in_rendered(cpu)
        if self.trace.images:  # reading the memory costs: only in the presents with images
            if stored is not None:
                stored.append(desc)
                return text + _STORED
            text += self._nonzero_memory(desc)
        return text

    def _nonzero_memory(self, desc: SurfaceDesc) -> str:
        data = self._read_gpu(desc.address, min(surfaces.surface_size(desc), 1 << 22))
        return ", memory not mapped" if data is None else f", {_nonzero(data)}"

    def _program_summary(self, code: bytes) -> tuple[str, list, dict]:
        """For the trace: a compute program's instruction count and memory instructions, with the
        textures (translate.textures) and images (translate.surfaces) it reads; kept by its hash."""
        key = hashlib.sha1(code).digest()
        if (found := self._programs_seen.get(key)) is not None:
            return found
        size, instructions, undecoded = nvshader.INSTRUCTION_SIZE, [], 0
        for i in range(0, len(code) - size + 1, size):
            try:
                instructions.append(sass.decode(*struct.unpack_from("<QQ", code, i), i))
            except Exception:  # noqa: BLE001 - counted: the trace reads what it can
                undecoded += 1
        text = f"{len(code) // size} instructions, {undecoded} not decoded"
        try:
            textures = translate.textures(instructions)
        except Exception as err:  # noqa: BLE001 - the trace says why
            textures, text = [], f"{text}; textures not found: {type(err).__name__}: {err}"
        try:
            images = translate.surfaces(instructions)
        except Exception as err:  # noqa: BLE001 - the trace says why
            images, text = {}, f"{text}; images not found: {type(err).__name__}: {err}"
        memory = Counter(i.name for i in instructions if i.name in _GLOBAL_WRITES or i.name in ("LDG", "SULD", "SUST"))
        if memory:
            text += f"; memory instructions {dict(sorted(memory.items()))}"
        found = self._programs_seen[key] = (text, textures, images)
        return found

    def _describe_dispatch(self, event: gpu.Dispatch) -> tuple[str, list[SurfaceDesc]] | None:
        """For the trace: what a dispatch launches, read before it runs, as what it stores can change
        its constant buffers and texture headers, and the images it stores to (_describe_tic); None
        in a present without lines. A failure to read it is noted, and changes nothing the dispatch
        does."""
        if self.trace is None or not self.trace.active:
            return None
        stored: list[SurfaceDesc] = []
        try:
            return self._dispatch_text(event, stored), stored
        except (ValueError, vk.VulkanError) as err:
            self.note(f"the trace of a dispatch failed: {err}")
            return f", not described: {err}", []

    def _trace_dispatch(self, outcome: str, described: tuple[str, list[SurfaceDesc]] | None) -> None:
        """For the trace: a dispatch's outcome, what it launched (_describe_dispatch) with how much
        of each image it stored to is not zero, then the images of a scaled copy."""
        note, self._dispatch_note = self._dispatch_note, ""
        dumps, self._dispatch_dumps = self._dispatch_dumps, []
        if described is None:
            self.trace.skip()
            return
        text, stored = described
        try:
            for desc in stored:
                text = text.replace(_STORED, self._nonzero_memory(desc), 1)
        except (ValueError, vk.VulkanError) as err:
            self.note(f"the trace of a dispatch failed: {err}")
            text = text.replace(_STORED, "")
        self.trace.line(f"dispatch: {outcome}{text}{note}")
        try:
            for desc, what in dumps:
                self.trace.dump(desc, what)
        except (ValueError, vk.VulkanError) as err:
            self.note(f"the trace of a dispatch failed: {err}")

    def _dispatch_text(self, event: gpu.Dispatch, stored: list[SurfaceDesc]) -> str:
        """The QMD of a dispatch, its program and launch shape, and the texture headers of the
        textures and images the program reads; the images' surfaces are added to `stored`."""
        text = f", QMD at {event.qmd_address:#x}" + (" inline" if event.inline else "")
        if event.inline:
            words = event.qmd
        else:
            raw = self._read_gpu(event.qmd_address, 0x100)
            words = struct.unpack("<64I", raw) if raw is not None else ()
        if len(words) < 64:
            return f"{text}, QMD not mapped"
        qmd = gpu.Qmd.parse(tuple(words))
        cbufs = {bank: f"{size} bytes at {address:#x}" for bank, (address, size) in sorted(qmd.cbufs.items())}
        text += f", program {qmd.program:#x} grid {qmd.grid} block {qmd.block} constant buffers {cbufs}"
        code = self._compute_code(qmd.program, keep=False)
        if isinstance(code, str):
            return f"{text}\n       program {code}"
        summary, textures, images = self._program_summary(code)
        text += f"\n       {summary}"
        regs = event.regs or {}
        pool, limit = (regs.get(TIC_POOL, 0) & 0xFF) << 32 | regs.get(TIC_POOL + 4, 0), regs.get(TIC_POOL + 8, 0)
        banks: dict[int, bytes | None] = {}

        def word(bank: int, offset: int) -> int | str:
            """A word of a constant buffer the QMD binds, or why it is not read."""
            if bank not in qmd.cbufs:
                return f"constant buffer {bank} not bound"
            if bank not in banks:
                banks[bank] = self._read_gpu(*qmd.cbufs[bank])
            data = banks[bank]
            if data is None:
                return f"constant buffer {bank} not mapped"
            if offset + 4 > len(data):
                return f"constant buffer {bank} has no word at {offset:#x}"
            return int.from_bytes(data[offset : offset + 4], "little")

        def describe(*words: int | str, stored: list[SurfaceDesc] | None = None) -> str:
            unread = [w for w in words if isinstance(w, str)]
            if unread:
                return f"handle not read: {unread[0]}"
            return self._describe_tic(pool, limit, functools.reduce(operator.or_, words) & 0xFFFFF, stored)

        for bank, offset, offset2, dim, shadow in textures:
            handle = f"c[{bank}][{offset:#x}]" + (f" | c[{bank}][{offset2:#x}]" if offset2 >= 0 else "")
            words = (word(bank, offset),) + ((word(bank, offset2),) if offset2 >= 0 else ())
            compare = " compare" if shadow else ""
            text += f"\n       texture {handle} {dim}{compare}: {describe(*words)}"
        for (bank, index), (dim, channels) in images.items():
            text += f"\n       image c[{bank}][{4 * index:#x}] {dim} channels {channels}: "
            text += describe(word(bank, 4 * index), stored=stored)
        return text

    def _describe_state(self, state: drawstate.DrawState) -> str:
        """For the trace: the targets of a draw with the memory they map to, its first viewport and
        scissor, and its programs."""

        def target(desc: SurfaceDesc | None) -> str | None:
            if desc is None:
                return None
            cpu = self.resolve(desc.address)
            return f"{_describe(desc)} at " + ("unmapped memory" if cpu is None else f"{cpu:#x}")

        return (
            f"\n       colors {[target(d) for d in state.colors]} depth {target(state.depth)} "
            f"viewport {state.viewports[0]} scissor {state.scissors[0]} "
            f"programs {[(p.kind, hex(p.address)) for p in state.programs]}"
        )

    def _note_cbuf(
        self, program: drawstate.Program, bank: int, bound: tuple[int, int] | None, data: bytes | None
    ) -> None:
        """For the trace, in the presents with images: a constant buffer a draw's program reads."""
        if self.trace is None or not self.trace.images:
            return
        where = f"{bound[1]} bytes at {bound[0]:#x}" if bound is not None and bound[1] else "not bound"
        what = "not mapped" if data is None else _nonzero(data)
        self._cbuf_notes.append(f"{program.kind} program {program.address:#x} reads c[{bank}]: {where}, {what}")

    def draw(self, event: gpu.Draw) -> None:
        self._sampled, self._draw_state, self._cbuf_notes = [], "", []
        try:
            outcome = self._draw(event)
        except (ValueError, vk.VulkanError) as err:
            self.note(f"a draw failed: {err}")
            outcome = f"draws that failed: {err}" if self.trace is not None else "draws that failed"
        if self.trace is not None and outcome != "draws":
            self.trace.line(
                outcome + f" count {event.count} x{event.instances}" + self._draw_state
                + "".join(f"\n       texture: {text}" for text in self._sampled)
            )  # fmt: skip
            outcome = outcome.partition(": ")[0] if outcome.startswith("draws that failed") else outcome
        self.counts[outcome] += 1

    def note(self, text: str) -> None:
        self.notes[text] = self.notes.get(text, 0) + 1

    def texture_bindings(
        self, regs: dict[int, int], state: drawstate.DrawState, shaders: dict[str, Shader]
    ) -> dict[tuple[int, int], tuple] | str:
        """The textures a draw's programs sample, as Renderer.draw's textures, or why the draw is skipped.

        Each texture binding's handle is read from the program's constant buffer: its low 20 bits index
        the texture header pool and its high 12 bits the sampler pool (or the header pool's index again,
        when the sampler binding is "via header"). A texture the backend rendered is sampled from its
        image; any other is read from guest memory, deswizzled and uploaded, again when its bytes change."""

        def pool(base: int) -> tuple[int, int]:
            return (regs.get(base, 0) & 0xFF) << 32 | regs.get(base + 4, 0), regs.get(base + 8, 0)

        (tic_address, tic_max), (tsc_address, tsc_max) = pool(TIC_POOL), pool(TSC_POOL)
        via_header = regs.get(SAMPLER_BINDING, 0) & 1
        programs = {p.kind: p for p in state.programs}
        textures = {}
        for kind, shader in shaders.items():
            _, number, _ = STAGES[kind]
            for b in shader.bindings:
                if b.kind == "surface":
                    return "draws skipped: storage surfaces"
                if b.kind != "texture":
                    continue
                words = self._constant_buffer(state, programs[kind], b.bank)
                handle = int.from_bytes(words[b.offset : b.offset + 4], "little")
                if b.offset2 != -1:
                    handle |= int.from_bytes(words[b.offset2 : b.offset2 + 4], "little")
                tic, tsc = handle & 0xFFFFF, handle >> 20
                if via_header:
                    tsc = tic
                if not tic_address or not tsc_address or tic > tic_max or tsc > tsc_max:
                    self.note("a texture handle outside its pool, or no pool")
                    return "draws skipped: texture outside its pool"
                raw_tic = self._read_gpu(tic_address + 32 * tic, 32)
                raw_tsc = self._read_gpu(tsc_address + 32 * tsc, 32)
                if raw_tic is None or raw_tsc is None:
                    return "draws skipped: texture pool not mapped"
                found = self._texture(raw_tic, b)
                if isinstance(found, str):
                    return found
                desc, components, stencil = found
                how = sampler(surfaces.SamplerDesc.parse(raw_tsc), self.note)
                if stencil:  # integers are not filtered or compared, and their border colours are integers
                    nearest = vkdraw.FILTER_NEAREST
                    how = replace(how, mag_filter=nearest, min_filter=nearest, mipmap=vkdraw.MIPMAP_NEAREST,
                                  border=_integer_border(raw_tsc), compare=None)  # fmt: skip
                textures[number, b.binding] = (desc, how, components, _VIEW[b.dim], stencil)

        return textures

    def _texture(self, raw: bytes, binding: translate.Binding) -> tuple[SurfaceDesc, tuple, bool] | str:
        """The surface a texture header names, its view's swizzle and whether the view is of its stencil,
        uploaded when guest memory has changed, or why a draw that samples it is skipped.

        A depth-stencil format's depth and stencil are its components R and G, the stencil the one of
        type UINT. A header whose swizzle names the stencil and not the depth samples the stencil; one
        that names the depth samples the depth (siicl doesn't know which lanes a program reads). The
        view of either aspect holds it in R: the sources naming that aspect's component read R, and
        the ones naming the other's read zero."""
        header = surfaces.TextureHeader.parse(raw)
        if header.format is None:
            self.texture_counts[f"unknown format {header.components:#x}/{header.data_types[0]}"] += 1
            return "draws skipped: texture format unknown"
        if not header.plausible:
            self.texture_counts["implausible headers"] += 1
            return "draws skipped: texture header not valid"
        if binding.dim not in _VIEW:
            self.note(f"{binding.dim} textures are not bound")
            return "draws skipped: 1D texture"
        components = tuple(_SWIZZLE.get(source, 1) for source in header.swizzle)
        stencil = False
        if header.format.vk in _STENCIL_FORMATS:
            unsigned = {source: header.data_types[source - 2] == surfaces.UINT for source in (2, 3)}  # R, G
            stencil = {unsigned[source] for source in header.swizzle if source in unsigned} == {True}
            if stencil and binding.shadow:
                self.note("a depth comparison with a stencil texture")
                return "draws skipped: depth comparison of a stencil texture"
            components = tuple(
                (3 if unsigned[source] == stencil else 1) if source in unsigned else _SWIZZLE.get(source, 1)
                for source in header.swizzle
            )
        desc = header.desc()
        if desc.volume and desc.depth == 1 and binding.dim != "3D":
            desc = replace(desc, volume=False)  # one slice of a 3D texture sampled as 2D
        if binding.dim == "ARRAY_2D":  # any 2D texture: the view has every layer
            mismatch = desc.is_3d
        else:
            mismatch = (binding.dim == "3D") != desc.is_3d or (binding.dim == "CUBE") != (
                desc.layers % 6 == 0 and desc.width == desc.height
            )
        if mismatch:
            self.note(f"a {binding.dim} texture use of a texture of type {header.texture_type}")
            return "draws skipped: texture dimension mismatch"  # fmt: skip
        cpu = self.resolve(desc.address)
        if cpu is None:
            return "draws skipped: texture not mapped"
        rendered = self.cache.find(cpu)
        if rendered is not None and binding.dim == "3D":
            self.note("a rendered surface sampled as a 3D texture")
            return "draws skipped: rendered surface sampled as 3D"
        if rendered is not None:
            target = rendered[1]
            # The same format has one name as a render target and another as a texture.
            if (target.width, target.height, target.format.vk) != (desc.width, desc.height, desc.format.vk):
                self.note("a rendered surface sampled with another size or format: its image is used as it is")
            if stencil and target.format.vk not in _STENCIL_FORMATS:
                self.note("the stencil of a rendered surface without one")
                return "draws skipped: stencil of a surface without one"
            self.texture_counts["rendered surfaces sampled"] += 1
            if self.trace is not None:
                self._sampled.append(f"rendered {_describe(target)} header {_describe(desc)} {header.swizzle}")
            return target, components, stencil
        key = (desc.address, raw)
        texture = self.textures.get(key)
        if self.trace is not None:
            self._sampled.append(f"memory {_describe(desc)} levels {desc.levels} {header.swizzle}")
        if texture is not None and texture.epoch == self.epoch:
            if self.trace is not None:
                self._sampled[-1] += self._memory_notes.get(key, "")
            return texture.desc, components, stencil
        size = surfaces.surface_size(desc)
        if size > MAX_TEXTURE_BYTES:
            shape = f"{_describe(desc)}x{desc.depth} layers {desc.layers} levels {desc.levels}"
            self.texture_counts[f"too large: {shape} of {size} bytes"] += 1
            return "draws skipped: texture too large"
        data = self._read_gpu(desc.address, size)
        if data is None:
            return "draws skipped: texture not mapped"
        if self.trace is not None and self.trace.active:
            self._memory_notes[key] = f", {_nonzero(data)}"
            self._sampled[-1] += self._memory_notes[key]
        crc = zlib.crc32(data)
        if texture is not None and texture.crc == crc:
            texture.epoch = self.epoch
            return texture.desc, components, stencil
        repacked = header.components == _Z24S8
        if repacked:
            data = _stencil_above(data)
        cpu_desc = desc.with_address(cpu)
        try:
            for level in range(desc.levels):
                linear = surfaces.deswizzle(data, desc, level)
                n = vkdraw.linear_size(desc, level)
                for layer in range(desc.layers):
                    self.renderer.upload(cpu_desc, linear[layer * n : (layer + 1) * n], level=level, layer=layer)
        except (ValueError, vk.VulkanError) as err:
            self.texture_counts[f"uploads failed: {desc.format.name}: {err}"] += 1
            return "draws skipped: texture upload failed"
        self.texture_counts[f"uploads of {desc.format.name}"] += 1
        image = self.renderer.key(cpu_desc)  # a header of the other byte order no longer has its bytes there
        for other in [
            k for k, t in self.textures.items() if t.repacked != repacked and self.renderer.key(t.desc) == image
        ]:
            del self.textures[other]
        self.textures[key] = Texture(cpu_desc, crc, self.epoch, repacked)
        if self.trace is not None:
            self.trace.dump(cpu_desc, "texture")
        return cpu_desc, components, stencil

    def _draw(self, event: gpu.Draw) -> str:
        """Carry out a draw and say how it went: "draws", or why it was skipped."""
        state = drawstate.decode(event.regs, event.topology, event.cbufs)
        for text in state.notes:
            self.note(text)
        if self.trace is not None and self.trace.active:
            self._draw_state = self._describe_state(state)
        if not state.raster:
            return "draws skipped: rasterizer off"
        if event.count == 0:
            return "draws skipped: no vertices"
        programs = {p.kind: p for p in state.programs}
        if "vertex" not in programs:
            return "draws skipped: no vertex program"
        if set(programs) - set(STAGES):
            return "draws skipped: programs other than vertex and pixel"
        clip_enable = event.regs.get(USER_CLIP_ENABLE, 0)
        shaders = {kind: self.shader(p, clip_enable, self._bank1(state, p)) for kind, p in programs.items()}
        if any(s.error for s in shaders.values()):
            return "draws skipped: untranslated program"
        if any(s.clips for s in shaders.values()) and not self.renderer.gpu.features.get("shaderClipDistance"):
            self.note("a vertex program writes clip distances, and the device has no shaderClipDistance")
            return "draws skipped: clip distances not supported"
        textures = self.texture_bindings(event.regs, state, shaders)
        if isinstance(textures, str):
            return textures
        for kind, p in programs.items():  # a program sampling stencil views reads them as integers
            unsigned = frozenset(b for (n, b), t in textures.items() if n == STAGES[kind][1] and t[4])
            if unsigned:
                shaders[kind] = self.shader(p, clip_enable, self._bank1(state, p), unsigned)
                if shaders[kind].error:
                    return "draws skipped: untranslated program"
        vertex, pixel = shaders["vertex"], shaders.get("pixel")

        colors: list[SurfaceDesc | None] = []
        for i, desc in enumerate(state.colors):
            written = desc is not None and pixel is not None and i < len(pixel.targets) and pixel.targets[i]
            if written and (desc := self._target(desc)) is None:
                return "draws skipped: target not mapped"
            colors.append(desc if written else None)
        while colors and colors[-1] is None:
            colors.pop()
        depth = None
        if state.depth is not None and (state.depth_test or state.stencil_test):
            if (depth := self._target(state.depth)) is None:
                return "draws skipped: target not mapped"
        if not colors and depth is None:
            return "draws skipped: no target"
        viewport, scissor = state.viewports[0], state.scissors[0]
        if not viewport[2] or not viewport[3] or not scissor[2] or not scissor[3]:
            return "draws skipped: empty viewport or scissor"
        viewport = (*viewport[:4], min(max(viewport[4], 0.0), 1.0), min(max(viewport[5], 0.0), 1.0))

        # The vertices the draw reads: its indices (read, converted or made for a conversion), or a range.
        first, count, raw, size = event.first, event.count, None, 4
        base = state.base_vertex if event.indexed else 0
        restart = state.restart_index if state.primitive_restart and event.indexed else None
        if event.indexed:
            if event.inline:
                raw = array("I", event.inline[first : first + count]).tobytes()
            else:
                size = event.index_size
                raw = self._read_gpu(event.index_address + first * size, count * size)
                if raw is None:
                    return "draws skipped: index buffer not mapped"
        if state.conversion is not None:
            values = array(_INDEX_TYPES[size], raw) if raw is not None else range(first, first + count)
            raw, size = array("I", drawstate.convert_indices(list(values), state.conversion)).tobytes(), 4
        if raw is not None:
            if (found := _INDEX_RANGES.get(raw, size, restart)) is None:
                return "draws skipped: no vertices"
            low, high, packed, count = found
            low, high = low + base, high + base
        else:
            low, high = first, first + count - 1

        # Vertex streams, from the first vertex the draw reads, and a constant for unset attributes.
        streams: dict[int, list[drawstate.Attribute]] = {}
        unset = []
        for location in vertex.inputs:
            attr = state.attributes.get(location)
            if attr is None or attr.format is None or attr.stream not in state.streams:
                unset.append(location)
            else:
                streams.setdefault(attr.stream, []).append(attr)
            if attr is not None and attr.note:
                self.note(f"vertex attribute: {attr.note}")
        shift = low if any(not state.streams[s].per_instance for s in streams) else 0
        bindings, attributes, vertices = [], [], {}
        for index, attrs in sorted(streams.items()):
            stream = state.streams[index]
            if stream.per_instance:
                start, end = 0, state.base_instance + event.instances - 1
                if stream.divisor > 1:
                    self.note("instance divisors are not applied")
            else:
                start, end = low, high
            offset = start * stream.stride
            length = (end - start) * stream.stride + max(stream.stride, max(a.offset for a in attrs) + 16)
            if length > MAX_VERTEX_BYTES:
                return "draws skipped: vertex range too large"
            available = min(length, stream.size - offset) if stream.size else length
            data = self._read_gpu(stream.address + offset, available) if available > 0 else b""
            if data is None:
                return "draws skipped: vertex stream not mapped"
            vertices[index] = data + bytes(length - len(data))
            bindings.append(vkdraw.VertexBinding(index, stream.stride, stream.per_instance))
            attributes += [vkdraw.VertexAttribute(a.location, index, a.format, a.offset) for a in attrs]
        if unset:
            index = next(b for b in range(32) if b not in vertices)
            vertices[index] = _DEFAULT_ATTRIBUTE
            bindings.append(vkdraw.VertexBinding(index, 0))
            attributes += [vkdraw.VertexAttribute(location, index, _FLOAT4) for location in unset]

        # The programs' status and constant buffers.
        descriptors, buffers = [], {}
        for kind, shader in shaders.items():
            _, number, stage = STAGES[kind]
            for b in shader.bindings:
                descriptors.append(vkdraw.Descriptor(number, b.binding, "texture" if b.kind == "texture" else "storage",
                                                     stage))  # fmt: skip
                if b.kind == "texture":
                    continue
                if b.kind == "status":
                    buffers[number, b.binding] = bytes(4 * translate.STATUS_WORDS)
                else:
                    buffers[number, b.binding] = self._constant_buffer(state, programs[kind], b.bank)

        key = vkdraw.PipelineKey(
            vertex=vertex.spirv,
            fragment=pixel.spirv if pixel is not None else None,
            color_formats=tuple(d.format.vk if d is not None else 0 for d in colors),
            depth_format=depth.format.vk if depth is not None else 0,
            bindings=tuple(bindings),
            attributes=tuple(attributes),
            descriptors=tuple(descriptors),
            topology=state.topology,
            primitive_restart=restart is not None,
            polygon_mode=state.polygon_mode,
            cull_mode=state.cull_mode,
            front_face=state.front_face,
            depth_test=state.depth_test and depth is not None,
            depth_write=state.depth_write and depth is not None,
            depth_compare=state.depth_compare,
            stencil_test=state.stencil_test and depth is not None,
            stencil_front=state.stencil_front,
            stencil_back=state.stencil_back,
            blend=tuple(state.blend[: len(colors)]),
            blend_constants=state.blend_constants,
        )
        targets = {self.renderer.key(d) for d in (*colors, depth) if d is not None}
        if any(self.renderer.key(t[0]) in targets for t in textures.values()):
            return "draws skipped: a target is sampled"
        draw = dict(
            colors=colors,
            depth=depth,
            instances=event.instances,
            first_instance=state.base_instance,
            vertices=vertices,
            uniforms=buffers,
            textures=textures,
            viewports=[viewport],
            scissors=[scissor],
        )
        if self.trace is not None:
            self.trace.targets([d for d in (*colors, depth) if d is not None])
            self.trace.line(
                f"draw count {count} x{event.instances} "
                f"topology {state.topology} viewport {viewport} scissor {scissor}\n"
                f"       colors {[d and _describe(d) for d in colors]} depth {depth and _describe(depth)} "
                f"test {state.depth_test} write {state.depth_write} compare {state.depth_compare} "
                f"stencil {state.stencil_test} cull {state.cull_mode} front {state.front_face}\n"
                f"       blend {[astuple(b) for b in key.blend]} "
                f"programs {[(p.kind, hex(p.address)) for p in state.programs]}"
                + "".join(f"\n       texture {k}: {text}" for k, text in zip(textures, self._sampled, strict=False))
                + "".join(f"\n       {text}" for text in self._cbuf_notes)
            )
        if raw is not None:
            self.renderer.draw(key, count=count, indices=packed, index_size=4, base_vertex=base - shift, **draw)
        else:
            self.renderer.draw(key, count=count, first=first - shift, **draw)
        for desc in (*colors, depth):
            if desc is not None:
                self.cache.wrote(desc)
        return "draws"

    def shader(
        self,
        program: drawstate.Program,
        clip_enable: int = 0xFF,
        constants: bytes = b"",
        unsigned: frozenset[int] = frozenset(),
    ) -> Shader:
        """The translation of a program, made once for each GPU address and code (and, for vertex
        programs, user clip enables, for programs with BRX, the jump tables in its constant buffer
        1, `constants`, and the texture bindings it samples as unsigned integers, `unsigned`). A
        program whose end is not found is looked for again at a later draw once the memory it was
        looked for in changes, as the game may upload it there later."""
        address, kind = program.address, program.kind
        clips = clip_enable & 0xFF if kind == "vertex" else 0xFF
        length = self._lengths.get(address)
        if length is not None and (data := self._read_gpu(address, length)) is not None:
            if (found := self.shaders.get(self._key(address, data, kind, clips, constants, unsigned))) is not None:
                return found
        if (missing := self._missing.get((address, kind))) is not None and self._unchanged(address, *missing[:2]):
            return missing[2]
        data, error = self._scan(address)
        if error is not None:
            if (address, kind) not in self._missing:  # noted once, and looked up again at each draw
                self.note(f"{kind} program at {address:#x}: {error}")
                self.shader_counts[f"{kind} programs not found"] += 1
            self._missing[address, kind] = (len(data), hashlib.sha1(data).digest(), Shader(kind, error=error))
            return self._missing[address, kind][2]
        self._missing.pop((address, kind), None)
        self._lengths[address] = len(data)
        key = self._key(address, data, kind, clips, constants, unsigned)
        if (found := self.shaders.get(key)) is None:
            tables = constants if _has_brx(data) else b""
            found = self.shaders[key] = translate_program(data, kind, clips, tables, unsigned)
            what = "translated, sampling textures" if found.textures else "translated"
            what += ", integer texture variant" if unsigned else ""
            what = "not translated" if found.error else what
            self.shader_counts[f"{kind} programs {what}"] += 1
            if found.error:
                self.note(f"{kind} program at {address:#x}: {found.error}")
        return found

    @staticmethod
    def _key(
        address: int, data: bytes, kind: str, clips: int, constants: bytes, unsigned: frozenset[int] = frozenset()
    ) -> tuple[int, bytes, str, int, bytes, frozenset[int]]:
        tables = hashlib.sha1(constants).digest() if _has_brx(data) else b""
        return address, hashlib.sha1(data).digest(), kind, clips, tables, unsigned

    def _bank1(self, state: drawstate.DrawState, program: drawstate.Program) -> bytes:
        """The bytes of a program's constant buffer 1, empty when it is not bound or not mapped."""
        bound = state.cbufs.get(program.group, {}).get(1)
        data = self._read_gpu(*bound) if bound is not None and bound[1] else None
        self._note_cbuf(program, 1, bound, data)
        return data or b""

    def _program(self, address: int, header: int = nvshader.SPH_SIZE) -> bytes | str:
        """The header (of `header` bytes) and code of the program at a GPU address, up to the BRA to
        itself after an EXIT that ends it, or why there is none."""
        data, error = self._scan(address, header)
        return data if error is None else error

    def _scan(self, address: int, header: int = nvshader.SPH_SIZE) -> tuple[bytes, str | None]:
        """The program at a GPU address (see _program) and None, or the bytes looked at for it and
        why it has no end: the page after them is not mapped, or they reach MAX_PROGRAM bytes."""
        data, at, seen_exit = bytearray(), header, False
        while len(data) < header + MAX_PROGRAM:
            here = address + len(data)
            chunk = self._read_gpu(here, _PAGE - here % _PAGE)
            if chunk is None:
                return bytes(data), "not mapped"
            data += chunk
            while at + nvshader.INSTRUCTION_SIZE <= len(data):
                (lo,) = struct.unpack_from("<Q", data, at)
                at += nvshader.INSTRUCTION_SIZE
                if nvshader.opcode(lo) == nvshader.OP_EXIT:
                    seen_exit = True
                elif seen_exit and nvshader.is_branch_to_self(lo):
                    return bytes(data[:at]), None
        return bytes(data), f"no end in {MAX_PROGRAM:#x} bytes"

    def _unchanged(self, address: int, size: int, digest: bytes) -> bool:
        """Whether _scan at a GPU address would look at the same size bytes again and stop where it
        stopped: they hash to digest, and the page after them is still unmapped when it was."""
        data = self._read_gpu(address, size)
        if data is None or hashlib.sha1(data).digest() != digest:
            return False
        here = address + size
        return size >= nvshader.SPH_SIZE + MAX_PROGRAM or self._read_gpu(here, _PAGE - here % _PAGE) is None

    def _constant_buffer(self, state: drawstate.DrawState, program: drawstate.Program, bank: int) -> bytes:
        """The bytes of a constant buffer a program reads, zeros when it is not bound or not mapped."""
        bound = state.cbufs.get(program.group, {}).get(bank)
        data = self._read_gpu(*bound) if bound is not None and bound[1] else None
        self._note_cbuf(program, bank, bound, data)
        if data is None:
            self.note(f"{program.kind} programs read constant buffer {bank}, not bound or not mapped")
            return bytes(16)
        return data + bytes(-len(data) % 4)

    def _target(self, desc: SurfaceDesc) -> SurfaceDesc | None:
        cpu = self.resolve(desc.address)
        return desc.with_address(cpu) if cpu is not None else None

    def _page_extent(self, address: int) -> tuple[int, int] | None:
        """The CPU address of a GPU address and the bytes to the end of its page, or None."""
        cpu = self.resolve(address)
        return None if cpu is None else (cpu, _PAGE - address % _PAGE)

    def _runs(self, address: int, size: int) -> list[tuple[int, int]] | None:
        """The CPU address and size of each piece of size bytes at a GPU address that is contiguous in
        CPU memory, in order, or None when some of it is not mapped. Every mapping on the way is looked
        at: the CPU addresses of the two ends say nothing of a page remapped or unmapped between them."""
        runs: list[tuple[int, int]] = []
        done = 0
        while done < size:
            found = self.extent(address + done)
            if found is None or found[1] <= 0:
                return None
            cpu, n = found[0], min(found[1], size - done)
            if runs and runs[-1][0] + runs[-1][1] == cpu:
                runs[-1] = (runs[-1][0], runs[-1][1] + n)
            else:
                runs.append((cpu, n))
            done += n
        return runs

    def _read_gpu(self, address: int, size: int) -> bytes | None:
        """size bytes of guest memory at a GPU address, or None when some of it is not mapped."""
        if self.read is None:
            return None
        if size <= 0:
            return b""
        if (runs := self._runs(address, size)) is None:
            return None
        parts = []
        for cpu, n in runs:
            if (data := self.read(cpu, n)) is None:
                return None
            parts.append(data)
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def _write_gpu(self, address: int, data: bytes) -> bool:
        """Write guest memory at a GPU address; False when some of it is not mapped (nothing is written)."""
        if self.write is None:
            return False
        if (runs := self._runs(address, len(data))) is None:
            return False
        if len(runs) == 1:
            self.write(runs[0][0], data)
            return True
        view, at = memoryview(data), 0
        for cpu, n in runs:
            self.write(cpu, view[at : at + n])
            at += n
        return True

    def dispatch(self, event: gpu.Dispatch) -> None:
        described = self._describe_dispatch(event)  # before the dispatch writes to guest memory
        try:
            outcome = self._dispatch(event)
        except (ValueError, vk.VulkanError) as err:
            self.note(f"a dispatch failed: {err}")
            outcome = "dispatches that failed"
        if self.trace is not None:
            self._trace_dispatch(outcome, described)
        self.counts[outcome] += 1

    def _compute_code(self, address: int, *, keep: bool = True) -> bytes | str:
        """The code of the compute program at a GPU address, or why there is none. With `keep` its
        length is kept, so that the next read of it is one transfer; the trace doesn't keep it, as a
        launch it reads but doesn't carry out mustn't change what a later one runs."""
        length = self._compute_lengths.get(address)
        code = self._read_gpu(address, length) if length is not None else None
        if code is None:
            code = self._program(address, header=0)
            if isinstance(code, str):
                return code
            if keep:
                self._compute_lengths[address] = len(code)
        return code

    def compute(self, qmd: gpu.Qmd) -> translate.Translation | ScaledCopy | str:
        """The translation of a compute program, made once for each GPU address, code and QMD
        shape, or why it is not run."""
        code = self._compute_code(qmd.program)
        if isinstance(code, str):
            return f"program {code}"
        key = (qmd.program, hashlib.sha1(code).digest(), qmd.block, qmd.shared_size, qmd.registers)
        if (found := self.computes.get(key)) is None:
            found = self.computes[key] = translate_compute(code, qmd)
            if isinstance(found, str):
                if (copy := scaled_copy_shape(code)) is not None:
                    self.computes[key] = copy
                    found = f"{found}; substituted: scaled copy (a stopgap)"
                self.note(f"compute program at {qmd.program:#x}: {found}")
            found = self.computes[key]
            self.shader_counts[
                "compute programs not run"
                if isinstance(found, str)
                else "compute programs substituted by a scaled copy"
                if isinstance(found, ScaledCopy)
                else "compute programs translated"
            ] += 1
        return found

    def _dispatch(self, event: gpu.Dispatch) -> str:
        if not event.inline:
            return "dispatches not carried out: QMD in memory"
        if self.write is None:
            return "dispatches not carried out: guest memory not writable"
        qmd = gpu.Qmd.parse(event.qmd)
        tr = self.compute(qmd)
        if isinstance(tr, str):
            return f"dispatches not carried out: {tr.partition(': ')[0]}"
        if isinstance(tr, ScaledCopy):
            return self._scaled_copy(event, qmd, tr)
        cbufs: dict[int, bytes] = {}
        for bank in {b.bank for b in tr.bindings if b.kind == "cbuf"} | {
            b.handle[0] for b in tr.bindings if b.kind == "surface"
        }:
            if bank not in qmd.cbufs:
                return f"dispatches not carried out: constant buffer {bank} not bound"
            data = self._read_gpu(*qmd.cbufs[bank])
            if data is None:
                return "dispatches not carried out: constant buffer not mapped"
            cbufs[bank] = data + bytes(-len(data) % 16 or (16 if not data else 0))
        regs = event.regs or {}
        tic_address = (regs.get(TIC_POOL, 0) & 0xFF) << 32 | regs.get(TIC_POOL + 4, 0)
        stores = {}
        for b in tr.bindings:
            if b.kind != "surface":
                continue
            bank, word = b.handle
            tic = int.from_bytes(cbufs[bank][4 * word : 4 * word + 4], "little") & 0xFFFFF
            if not tic_address or tic > regs.get(TIC_POOL + 8, 0):
                return "dispatches not carried out: surface outside its pool"
            found = self._storage(tic_address + 32 * tic, b)
            if isinstance(found, str):
                return f"dispatches not carried out: {found}"
            stores[b.handle] = found
        launch = interp.Launch(qmd.grid, cbufs, {handle: found[-1] for handle, found in stores.items()})
        result = self.renderer.gpu.run(tr, launch)
        if result.status & translate.STATUS_STEP_LIMIT:
            self.note("a dispatch stopped at the step limit")
        for desc, data, linear, surface in stores.values():
            stored = surface_bytes(surface.data, desc.format.vk, surface.channels)
            out = surfaces.swizzle(stored + linear[len(stored) :], desc, 0, out=bytearray(data))
            if not self._write_gpu(desc.address, out):
                return "dispatches that failed"
            for key in [key for key in self.textures if key[0] == desc.address]:
                del self.textures[key]  # read again at the next draw that samples it
        return "dispatches carried out"

    def _scaled_copy(self, event: gpu.Dispatch, qmd: gpu.Qmd, copy: ScaledCopy) -> str:
        """Carry out a dispatch of a program taken for an image upscale as a filtered scaled copy
        (a stopgap, see ScaledCopy), or say why it is not carried out."""
        cbufs = {}
        for bank in {copy.texture[0], copy.surface[0]}:
            data = self._read_gpu(*qmd.cbufs[bank]) if bank in qmd.cbufs else None
            if data is None:
                return f"dispatches not carried out: constant buffer {bank} not bound"
            cbufs[bank] = data

        def word(bank: int, offset: int) -> int:
            return int.from_bytes(cbufs[bank][offset : offset + 4], "little") if offset >= 0 else 0

        regs = event.regs or {}
        tic_address = (regs.get(TIC_POOL, 0) & 0xFF) << 32 | regs.get(TIC_POOL + 4, 0)
        bank, offset, offset2 = copy.texture
        tics = (
            (word(bank, offset) | word(bank, offset2)) & 0xFFFFF,
            word(copy.surface[0], 4 * copy.surface[1]) & 0xFFFFF,
        )
        if not tic_address or max(tics) > regs.get(TIC_POOL + 8, 0):
            return "dispatches not carried out: surface outside its pool"
        raws = [self._read_gpu(tic_address + 32 * tic, 32) for tic in tics]
        if None in raws:
            return "dispatches not carried out: surface pool not mapped"
        found = self._texture(raws[0], translate.Binding(0, "texture", dim="2D"))
        if isinstance(found, str):
            return found.replace("draws skipped", "dispatches not carried out")
        source, components, stencil = found
        if stencil:
            return "dispatches not carried out: scaled copy of a stencil"
        header = surfaces.TextureHeader.parse(raws[1])
        if header.format is None or not header.plausible:
            return "dispatches not carried out: surface header not valid"
        target = header.desc()
        cpu = self.resolve(target.address)
        if target.is_3d or target.layers != 1 or cpu is None:
            return "dispatches not carried out: surface not a mapped 2D image"
        rendered = self.cache.find(cpu)
        if rendered is not None and (rendered[1].width, rendered[1].height) == (target.width, target.height):
            target = rendered[1]
        else:
            target = target.with_address(cpu)
        if scale_factor((source.width, source.height), (target.width, target.height)) is None:
            self.note("a program taken for an upscale whose sizes are not a whole factor apart")
            return "dispatches not carried out: sizes not a whole factor apart"
        if components != (3, 4, 5, 6):
            self.note("a scaled copy of a texture with a swizzle: it is copied without it")
        try:
            self.renderer.scaled_copy(source, target)
        except (ValueError, vk.VulkanError) as err:
            self.note(f"a scaled copy failed: {err}")
            return "dispatches that failed"
        self.cache.wrote(target)
        for key in [key for key in self.textures if key[0] == target.address]:
            del self.textures[key]
        if self.trace is not None:  # the images follow the dispatch's line
            self._dispatch_note = f"\n       scaled copy {_describe(source)} -> {_describe(target)}"
            self._dispatch_dumps = [(source, "copy-source"), (target, "copy-target")]
        return "dispatches substituted: scaled copy"

    def _storage(self, tic_address: int, binding: translate.Binding) -> tuple | str:
        """A storage surface's description, guest bytes, linear bytes of level 0 and the interp.Surface
        that holds them as a program sees them, or why the dispatch is not carried out."""
        raw = self._read_gpu(tic_address, 32)
        if raw is None:
            return "surface pool not mapped"
        header = surfaces.TextureHeader.parse(raw)
        if header.format is None or not header.plausible:
            return "surface header not valid"
        desc = header.desc()
        if desc.format.vk not in _STORE_FORMATS:
            self.note(f"a storage surface of format {desc.format.name}")
            return "surface format not handled"
        cpu = self.resolve(desc.address)
        if cpu is None:
            return "surface not mapped"
        if self.cache.find(cpu) is not None:
            return "surface is a rendered image"
        arrayed = binding.dim.endswith("ARRAY")
        depth = desc.layers if arrayed else desc.depth
        if desc.width * desc.height * depth * binding.channels > MAX_SURFACE_WORDS:
            return "surface too large"  # before its bytes are read
        # The program sees level 0 of the first layer, or of every layer when it is bound as an array:
        # only those bytes are read and written back, from the address to the end of the last of them.
        desc = replace(desc, layers=desc.layers if arrayed else 1)
        size = surfaces.layer_stride(desc) * (desc.layers - 1) + surfaces.layer_size(desc, 0)
        if size > MAX_SURFACE_BYTES:
            return "surface too large"  # pitch padding, or the levels between layers
        data = self._read_gpu(desc.address, size)
        if data is None:
            return "surface not mapped"
        linear = surfaces.deswizzle(data, desc, 0)
        words = surface_words(linear, desc.format.vk, binding.channels)
        surface = interp.Surface(desc.width, desc.height, depth, binding.channels, words)
        return desc, data, linear, surface

    def _clear(self, desc: SurfaceDesc, rect, layer: int, clear: Callable) -> None:
        cpu = self.resolve(desc.address)
        if cpu is None:
            self.counts["clears of unmapped targets"] += 1
            return
        desc = desc.with_address(cpu)
        if self.trace is not None:
            self.trace.targets([desc])
            self.trace.line(f"clear {_describe(desc)} rect {rect} layer {layer}")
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

    def window_due(self) -> bool:
        """Whether the window shows this present: it is open, and the last frame it showed is
        `window_interval` seconds old, and three times older than it took to show."""
        if self.window is None:
            return False
        self.window.poll()
        if self.window.closed:
            self.window = None
            return False
        now = self.clock()
        wait = max(self.window_interval, 3 * self._window_cost)
        if self._window_time is not None and now - self._window_time < wait:
            return False
        self._window_time = now
        return True

    def present(self, number: int, width: int, height: int, images: list[SurfaceDesc], hint: int = 0) -> str:
        """Write the top-left width x height of the presented image as frame-NNNN.png, when due, show
        it in the window, when due, and say what was written. The image is the window image the GPU
        wrote last, or, when it has written none, image `hint` (from 1) read from memory."""
        self.epoch += 1
        if self.trace is not None:
            written = [found for d in images if (found := self.cache.find(d.address)) is not None]
            self.trace.presented(
                f"{number} images {[hex(d.address) for d in images]} hint {hint} "
                f"last written {_describe(max(written, key=lambda f: f[0])[1]) if written else None}"
            )
        to_png, to_window = self.due(number), self.window_due()
        if not to_png and not to_window:
            return ""
        written = [found for d in images if (found := self.cache.find(d.address)) is not None]
        if written:
            desc = max(written, key=lambda f: f[0])[1]
            data, source = self.renderer.read_back(desc), "rendered"
        elif images and self.read is not None:
            desc = images[(hint - 1) % len(images)] if hint else images[0]
            raw = self.read(desc.address, surfaces.surface_size(desc))
            if raw is None:
                return "no image: window image not mapped" if to_png else ""
            data, source = surfaces.deswizzle(raw, desc), "from memory"
        else:
            return "no image" if to_png else ""
        pixels = frame_pixels(data, desc, width, height)
        if pixels is None:
            return f"no image: format {desc.format.name} not shown" if to_png else ""
        width, height = min(width, desc.width), min(height, desc.height)
        if to_window and self.window.show(width, height, pixels):
            self.window_shown += 1
        if to_window:
            self._window_cost = self.clock() - self._window_time
        if not to_png:
            return ""
        path = png.write(self.frames_dir / f"frame-{number:04d}.png", width, height, pixels)
        self.frames.append(path)
        return f"{path.name} ({source} {desc.format.name} at {desc.address:#x})"

    def summary(self) -> str:
        if self.trace is not None:  # a write that fails says so here
            self.trace.sync()
        parts = [f"{n} {what}" for what, n in sorted(self.counts.items())]
        shown = f", {self.window_shown} shown in the window" if self.window_shown else ""
        lines = [f"vulkan: {', '.join(parts) or 'nothing'}, {len(self.frames)} frames written{shown}"]
        gpu = getattr(self.renderer, "gpu", None)
        if isinstance(gpu, vk.Gpu):
            lines.insert(0, f"vulkan device: {gpu.description()}")
        if self.shader_counts:
            lines.append("vulkan programs: " + ", ".join(f"{n} {w}" for w, n in sorted(self.shader_counts.items())))
        if self.texture_counts:
            counts = sorted(self.texture_counts.items(), key=lambda item: -item[1])
            lines.append("vulkan textures: " + ", ".join(f"{n} {w}" for w, n in counts))
        notes = sorted(self.notes.items(), key=lambda item: -item[1])
        lines += [f"vulkan note ({n}x): {text}" for text, n in notes[:MAX_NOTES]]
        if len(notes) > MAX_NOTES:
            lines.append(f"vulkan: {len(notes) - MAX_NOTES} more notes")
        return "\n".join(lines)


def frame_pixels(data: bytes, desc: SurfaceDesc, width: int, height: int) -> bytes | None:
    """The top-left width x height of a surface's linear texels as opaque RGBA bytes, or None when
    its format is not one a PNG shows. The display shows a window image without its alpha, and a game
    may leave that at 0, which would make the PNG transparent."""
    order = _PNG_ORDER.get(desc.format.vk)
    if order is None:
        return None
    width, height = min(width, desc.width), min(height, desc.height)
    row = desc.width * 4
    out = b"".join(data[y * row : y * row + width * 4] for y in range(height))
    b = bytearray(out)
    if order != (0, 1, 2, 3):
        b[0::4], b[2::4] = out[2::4], out[0::4]
    b[3::4] = b"\xff" * (len(out) // 4)
    return bytes(b)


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

        def extent(address: int) -> tuple[int, int] | None:
            for space in sorted(memory.mappings):
                if (found := memory.extent(space, address)) is not None:
                    return found
            return None

        backend = VulkanBackend(
            resolve=resolve,
            extent=extent,
            read=lambda address, size: process.cpu.read(address, size),
            write=lambda address, data: process.cpu.write(address, data),
            frames_dir=getattr(process, "frames_dir", None),
            max_frames=getattr(process, "max_frames", 10),
            frame_step=getattr(process, "frame_step", 150),
            window=getattr(process, "window", None),
        )
        process.services["gpu backend"] = backend
    return backend
