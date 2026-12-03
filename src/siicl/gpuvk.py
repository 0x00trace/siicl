"""The executor's Vulkan backend: it carries out the 3D engine's clears and draws on images of a
Vulkan device (vkdraw), keeps the surfaces it has written by the CPU address of their memory, and writes
the frames the display presents as PNG files and in a window.

A draw is decoded from the engine's registers (drawstate), its vertex and pixel programs are translated
to SPIR-V (translate) once per program address and code, and their constant buffers, vertex streams and
indices are read from guest memory for each draw. Draws whose programs sample textures or use surfaces
are skipped until texture_bindings provides them; dispatches are counted, not yet carried out."""

from __future__ import annotations

import hashlib
import struct
import time
from array import array
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from siicl import drawstate, gpu, nvshader, png, sass, surfaces, translate, vk, vkdraw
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

# Instructions that sample or query textures, which draws do not bind yet.
TEXTURE_INSTRUCTIONS = frozenset({"TEX", "TEXS", "TLD", "TLDS", "TLD4", "TLD4S", "TXD", "TXQ", "TMML"})
# Program kind: the translator's stage, the descriptor set of its buffers and its Vulkan stage bit.
STAGES = {"vertex": ("vertex", 0, vk.STAGE_VERTEX_BIT), "pixel": ("fragment", 1, vk.STAGE_FRAGMENT_BIT)}
MAX_PROGRAM = 0x40000  # bytes of code read before a program without an end is given up
MAX_VERTEX_BYTES = 64 << 20  # vertex data read for one stream of one draw
MAX_NOTES = 40  # notes the summary lists
_PAGE = 0x1000
_DEFAULT_ATTRIBUTE = struct.pack("<4f", 0.0, 0.0, 0.0, 1.0)  # what a vertex program reads from an unset attribute
_FLOAT4 = 109  # VK_FORMAT_R32G32B32A32_SFLOAT
_OP_DECORATE, _DESCRIPTOR_SET = 71, 34  # SPIR-V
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
    error: str = ""


def translate_program(data: bytes, kind: str) -> Shader:
    """Translate a vertex or pixel program, its header followed by its code, for draws."""
    stage, number, _ = STAGES[kind]
    try:
        header = nvshader.GraphicsHeader.parse(data[: nvshader.SPH_SIZE])
        code = data[nvshader.SPH_SIZE :]
        size = nvshader.INSTRUCTION_SIZE
        instructions = [sass.decode(*struct.unpack_from("<QQ", code, i), i) for i in range(0, len(code), size)]
        if any(ins.name in TEXTURE_INSTRUCTIONS for ins in instructions):
            return Shader(kind, textures=True, error="samples textures")
        tr = translate.translate_graphics(instructions, header, stage)
    except Exception as err:  # a program the translator fails on is skipped, not fatal
        return Shader(kind, error=f"{type(err).__name__}: {err}")
    return Shader(
        kind,
        spirv=with_descriptor_set(tr.spirv, number),
        bindings=tuple(tr.bindings),
        inputs=tuple(i for i, mask in enumerate(header.inputs) if mask),
        targets=tuple(header.targets),
    )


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
        window=None,
        window_interval: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.renderer = renderer if renderer is not None else vkdraw.Renderer()
        self.cache = SurfaceCache()
        self.resolve, self.read = resolve, read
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
        self.shaders: dict[tuple[int, bytes, str], Shader] = {}  # by GPU address, code hash and kind
        self.shader_counts: Counter[str] = Counter()
        self._lengths: dict[int, int] = {}  # bytes of the program last read at a GPU address
        self._missing: dict[tuple[int, str], Shader] = {}  # programs whose end was not found, by address
        self.notes: dict[str, int] = {}  # what was approximated or left out, logged once, with a count

    def close(self) -> None:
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
            renderer = self.renderer
            self._clear(
                event.depth_surface,
                event.rect,
                layer,
                lambda d, r, n: renderer.clear_depth_stencil(d, depth, stencil, r, layer=n),
            )

    def draw(self, event: gpu.Draw) -> None:
        try:
            outcome = self._draw(event)
        except (ValueError, vk.VulkanError) as err:
            self.note(f"a draw failed: {err}")
            outcome = "draws that failed"
        self.counts[outcome] += 1

    def note(self, text: str) -> None:
        self.notes[text] = self.notes.get(text, 0) + 1

    def texture_bindings(self, state: drawstate.DrawState, shaders: dict[str, Shader]) -> dict | None:
        """The textures and surfaces a draw's programs use, as Renderer.draw's textures, or None when
        they cannot be bound. The hook for texture support: none can be yet."""
        return None

    def _draw(self, event: gpu.Draw) -> str:
        """Carry out a draw and say how it went: "draws", or why it was skipped."""
        state = drawstate.decode(event.regs, event.topology, event.cbufs)
        for text in state.notes:
            self.note(text)
        if not state.raster:
            return "draws skipped: rasterizer off"
        if event.count == 0:
            return "draws skipped: no vertices"
        programs = {p.kind: p for p in state.programs}
        if "vertex" not in programs:
            return "draws skipped: no vertex program"
        if set(programs) - set(STAGES):
            return "draws skipped: programs other than vertex and pixel"
        shaders = {kind: self.shader(p) for kind, p in programs.items()}
        if any(s.textures or any(b.kind == "surface" for b in s.bindings) for s in shaders.values()):
            if self.texture_bindings(state, shaders) is None:
                return "draws skipped: textures or surfaces"
        if any(s.error for s in shaders.values()):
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
        first, count, indices = event.first, event.count, None
        base = state.base_vertex if event.indexed else 0
        restart = state.restart_index if state.primitive_restart and event.indexed else None
        if event.indexed:
            if event.inline:
                indices = list(event.inline[first : first + count])
            else:
                size = event.index_size
                raw = self._read_gpu(event.index_address + first * size, count * size)
                if raw is None:
                    return "draws skipped: index buffer not mapped"
                indices = list(array({1: "B", 2: "H", 4: "I"}[size], raw))
        if state.conversion is not None:
            indices = drawstate.convert_indices(indices or list(range(first, first + count)), state.conversion)
        if indices is not None:
            used = [i for i in indices if i != restart]
            if not used:
                return "draws skipped: no vertices"
            low, high = min(used) + base, max(used) + base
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
                descriptors.append(vkdraw.Descriptor(number, b.binding, "storage", stage))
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
        draw = dict(
            colors=colors,
            depth=depth,
            instances=event.instances,
            first_instance=state.base_instance,
            vertices=vertices,
            uniforms=buffers,
            viewports=[viewport],
            scissors=[scissor],
        )
        if indices is not None:
            packed = array("I", (_RESTART if i == restart else i for i in indices)).tobytes()
            self.renderer.draw(key, count=len(indices), indices=packed, index_size=4, base_vertex=base - shift, **draw)
        else:
            self.renderer.draw(key, count=count, first=first - shift, **draw)
        for desc in (*colors, depth):
            if desc is not None:
                self.cache.wrote(desc)
        return "draws"

    def shader(self, program: drawstate.Program) -> Shader:
        """The translation of a program, made once for each GPU address and code."""
        address, kind = program.address, program.kind
        length = self._lengths.get(address)
        if length is not None and (data := self._read_gpu(address, length)) is not None:
            if (found := self.shaders.get((address, hashlib.sha1(data).digest(), kind))) is not None:
                return found
        if length is None and (found := self._missing.get((address, kind))) is not None:
            return found
        data = self._program(address)
        if isinstance(data, str):
            self.note(f"{kind} program at {address:#x}: {data}")
            self.shader_counts[f"{kind} programs not found"] += 1
            found = self._missing[address, kind] = Shader(kind, error=data)
            return found
        self._lengths[address] = len(data)
        key = (address, hashlib.sha1(data).digest(), kind)
        if (found := self.shaders.get(key)) is None:
            found = self.shaders[key] = translate_program(data, kind)
            what = "sample textures" if found.textures else "not translated" if found.error else "translated"
            self.shader_counts[f"{kind} programs {what}"] += 1
            if found.error and not found.textures:
                self.note(f"{kind} program at {address:#x}: {found.error}")
        return found

    def _program(self, address: int) -> bytes | str:
        """The header and code of the program at a GPU address, up to the BRA to itself after an EXIT
        that ends it, or why there is none."""
        data, at, seen_exit = bytearray(), nvshader.SPH_SIZE, False
        while len(data) < nvshader.SPH_SIZE + MAX_PROGRAM:
            here = address + len(data)
            chunk = self._read_gpu(here, _PAGE - here % _PAGE)
            if chunk is None:
                return "not mapped"
            data += chunk
            while at + nvshader.INSTRUCTION_SIZE <= len(data):
                (lo,) = struct.unpack_from("<Q", data, at)
                at += nvshader.INSTRUCTION_SIZE
                if nvshader.opcode(lo) == nvshader.OP_EXIT:
                    seen_exit = True
                elif seen_exit and nvshader.is_branch_to_self(lo):
                    return bytes(data[:at])
        return f"no end in {MAX_PROGRAM:#x} bytes"

    def _constant_buffer(self, state: drawstate.DrawState, program: drawstate.Program, bank: int) -> bytes:
        """The bytes of a constant buffer a program reads, zeros when it is not bound or not mapped."""
        bound = state.cbufs.get(program.group, {}).get(bank)
        data = self._read_gpu(*bound) if bound is not None and bound[1] else None
        if data is None:
            self.note(f"{program.kind} programs read constant buffer {bank}, not bound or not mapped")
            return bytes(16)
        return data + bytes(-len(data) % 4)

    def _target(self, desc: SurfaceDesc) -> SurfaceDesc | None:
        cpu = self.resolve(desc.address)
        return desc.with_address(cpu) if cpu is not None else None

    def _read_gpu(self, address: int, size: int) -> bytes | None:
        """size bytes of guest memory at a GPU address, or None when some of it is not mapped."""
        if self.read is None:
            return None
        if size <= 0:
            return b""
        cpu = self.resolve(address)
        if cpu is not None and (size <= _PAGE - address % _PAGE or self.resolve(address + size - 1) == cpu + size - 1):
            return self.read(cpu, size)
        parts, end = [], address + size
        while address < end:
            n = min(end - address, _PAGE - address % _PAGE)
            cpu = self.resolve(address)
            if cpu is None or (data := self.read(cpu, n)) is None:
                return None
            parts.append(data)
            address += n
        return b"".join(parts)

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
        parts = [f"{n} {what}" for what, n in sorted(self.counts.items())]
        shown = f", {self.window_shown} shown in the window" if self.window_shown else ""
        lines = [f"vulkan: {', '.join(parts) or 'nothing'}, {len(self.frames)} frames written{shown}"]
        if self.shader_counts:
            lines.append("vulkan programs: " + ", ".join(f"{n} {w}" for w, n in sorted(self.shader_counts.items())))
        notes = sorted(self.notes.items(), key=lambda item: -item[1])
        lines += [f"vulkan note ({n}x): {text}" for text, n in notes[:MAX_NOTES]]
        if len(notes) > MAX_NOTES:
            lines.append(f"vulkan: {len(notes) - MAX_NOTES} more notes")
        return "\n".join(lines)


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
            window=getattr(process, "window", None),
        )
        process.services["gpu backend"] = backend
    return backend
