"""A debugging trace of the Vulkan backend, off unless SIICL_GPU_TRACE names a folder.

trace.log gets a line for each clear, draw, dispatch, copy engine copy and present, from the present
SIICL_GPU_TRACE_FROM names on (counted from 1; all of them when not set). For the presents
SIICL_GPU_TRACE_PRESENTS names (windows of "first-last" or one number, separated by commas, such as
"1,30-32"; the first present when not set), each render target is also written as a PNG when a pass
stops writing it, and each uploaded texture when it is uploaded, with the minimum, mean and maximum of
each channel in the log, over the whole image and over its centre (the middle half of each side).
Those presents are drawn after SIICL_GPU_TRACE_FROM's, or they have no images either.

The folder holds images of a game, so a folder inside the repository is refused
(siicl.paths.OutputPathError), and so is a trace.log that is a link, which the trace would write
through as it goes. A PNG replaces a link of its name rather than following it.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Callable
from pathlib import Path

from siicl import paths, png, surfaces
from siicl.surfaces import SurfaceDesc

MAX_SIDE = 960  # larger images are written with every nth pixel
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)  # POSIX: opening a link fails; Windows has no such flag

# Vulkan format -> (struct code of a channel, channels, value of 1.0, order of the channels as RGBA)
_CHANNELS = {
    surfaces.VK_R8_UNORM: ("B", 1, 255, (0,)),
    surfaces.VK_R8G8_UNORM: ("B", 2, 255, (0, 1)),
    surfaces.VK_R8G8B8A8_UNORM: ("B", 4, 255, (0, 1, 2, 3)),
    surfaces.VK_R8G8B8A8_SRGB: ("B", 4, 255, (0, 1, 2, 3)),
    surfaces.VK_B8G8R8A8_UNORM: ("B", 4, 255, (2, 1, 0, 3)),
    surfaces.VK_B8G8R8A8_SRGB: ("B", 4, 255, (2, 1, 0, 3)),
    surfaces.VK_R16_UNORM: ("H", 1, 65535, (0,)),
    surfaces.VK_R16_SFLOAT: ("e", 1, 1, (0,)),
    surfaces.VK_R16G16_SFLOAT: ("e", 2, 1, (0, 1)),
    surfaces.VK_R16G16_SNORM: ("h", 2, 32767, (0, 1)),
    surfaces.VK_R16G16_UNORM: ("H", 2, 65535, (0, 1)),
    surfaces.VK_R16G16B16A16_UNORM: ("H", 4, 65535, (0, 1, 2, 3)),
    surfaces.VK_R16G16B16A16_SFLOAT: ("e", 4, 1, (0, 1, 2, 3)),
    surfaces.VK_R32_SFLOAT: ("f", 1, 1, (0,)),
    surfaces.VK_R32G32_SFLOAT: ("f", 2, 1, (0, 1)),
    surfaces.VK_R32G32B32A32_SFLOAT: ("f", 4, 1, (0, 1, 2, 3)),
    surfaces.VK_D32_SFLOAT: ("f", 1, 1, (0,)),
    surfaces.VK_D16_UNORM: ("H", 1, 65535, (0,)),
}
_PACKED = {  # Vulkan format -> bits of each channel of a 32-bit texel, from the low bit, as RGBA
    surfaces.VK_A2B10G10R10_UNORM_PACK32: (10, 10, 10, 2),
    surfaces.VK_X8_D24_UNORM_PACK32: (24,),
    surfaces.VK_D24_UNORM_S8_UINT: (24, 8),
}


def _ufloat(bits: int, mantissa: int) -> float:
    """The value of an unsigned float of a 5-bit exponent and `mantissa` mantissa bits."""
    exponent, fraction = bits >> mantissa, bits & (1 << mantissa) - 1
    if exponent == 0:
        return fraction / (1 << mantissa) * 2.0**-14
    return (1 + fraction / (1 << mantissa)) * 2.0 ** (exponent - 15) if exponent < 31 else 65504.0


def texels(data: bytes, desc: SurfaceDesc, width: int, height: int, step: int) -> list[tuple[float, ...]] | None:
    """Every `step`th texel of every `step`th row of linear texels, as channel values in RGBA order
    where 1.0 is full, or None for a format that is not decoded."""
    vk_format, size, out = desc.format.vk, desc.format.bytes, []
    if desc.format.compressed or size * width * height > len(data):
        return None
    for y in range(0, height, step):
        row = data[y * width * size : (y + 1) * width * size]
        if vk_format in _CHANNELS:
            code, channels, one, order = _CHANNELS[vk_format]
            values = struct.unpack(f"<{width * channels}{code}", row)
            if code == "h":  # signed normalized: the lowest two values are both -1
                values = tuple(max(v, -one) for v in values)
            out += [tuple(values[x * channels + c] / one for c in order) for x in range(0, width, step)]
        elif vk_format in _PACKED:
            for x in range(0, width, step):
                (word,) = struct.unpack_from("<I", row, x * 4)
                texel = []
                for bits in _PACKED[vk_format]:
                    texel.append((word & (1 << bits) - 1) / ((1 << bits) - 1))
                    word >>= bits
                out.append(tuple(texel))
        elif vk_format == surfaces.VK_D32_SFLOAT_S8_UINT:
            for x in range(0, width, step):
                depth, stencil = struct.unpack_from("<fI", row, x * 8)
                out.append((depth, (stencil & 0xFF) / 255))
        elif vk_format == surfaces.VK_B10G11R11_UFLOAT_PACK32:
            for x in range(0, width, step):
                (word,) = struct.unpack_from("<I", row, x * 4)
                out.append((_ufloat(word & 0x7FF, 6), _ufloat(word >> 11 & 0x7FF, 6), _ufloat(word >> 22, 5)))
        else:
            return None
    return out


def _byte(value: float) -> int:
    return 0 if value != value or value <= 0 else 255 if value >= 1 else int(value * 255 + 0.5)


def parse_presents(text: str) -> tuple[tuple[int, int], ...]:
    """The windows of presents that SIICL_GPU_TRACE_PRESENTS names: "first-last" or one number each,
    separated by commas."""
    windows = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        windows.append((int(first), int(last or first)))
    return tuple(windows)


def _stats(values: list[tuple[float, ...]]) -> str:
    """Minimum, mean and maximum of each channel."""
    stats = []
    for c in range(len(values[0])):
        channel = [v[c] for v in values]
        stats.append(f"{min(channel):.4g}/{sum(channel) / len(channel):.4g}/{max(channel):.4g}")
    return " ".join(stats)


class Trace:
    """`presents` are the windows of presents whose images are written, and `start` the first present
    with lines in the log."""

    def __init__(
        self,
        folder: Path,
        renderer,
        presents: tuple[tuple[int, int], ...] = ((1, 1),),
        start: int = 1,
        note: Callable[[str], None] | None = None,
    ) -> None:
        self.folder, self.renderer = paths.ensure_outside_repo(Path(folder)), renderer
        self.presents, self.start, self.note = presents, start, note
        self.error: OSError | None = None  # a write that failed, such as on a full disk: the trace stops
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = open(
            self.log_path(self.folder),
            "w",
            encoding="utf-8",
            newline="\n",
            opener=lambda path, flags: os.open(path, flags | _NOFOLLOW, 0o666),
        )
        self.index, self.present = 0, 1
        self.pending: dict[tuple, SurfaceDesc] = {}  # the targets of the pass being drawn

    @staticmethod
    def log_path(folder: Path) -> Path:
        """The trace.log of folder; refused when it is a link. The trace writes it line by line, so it
        can't write a new file and replace the link with it, as it does the PNGs."""
        log = folder / "trace.log"
        if paths.is_link(log):
            raise paths.OutputPathError(f"{log} is a link; siicl writes only to a file of its own")
        return log

    @staticmethod
    def folder_from_environment() -> Path | None:
        """The folder SIICL_GPU_TRACE names, or None; refused inside the repository, or when its
        trace.log is a link."""
        folder = os.environ.get("SIICL_GPU_TRACE")
        if not folder:
            return None
        folder = paths.ensure_outside_repo(Path(folder))
        Trace.log_path(folder)
        return folder

    @classmethod
    def from_environment(cls, renderer, note: Callable[[str], None] | None = None) -> Trace | None:
        folder = cls.folder_from_environment()
        if folder is None:
            return None
        presents = parse_presents(os.environ.get("SIICL_GPU_TRACE_PRESENTS", "1"))
        return cls(folder, renderer, presents, int(os.environ.get("SIICL_GPU_TRACE_FROM", "1")), note)

    @property
    def active(self) -> bool:
        """Whether the present being drawn has lines in the log."""
        return self.error is None and self.present >= self.start

    @property
    def images(self) -> bool:
        """Whether the present being drawn has its images written."""
        return self.active and any(first <= self.present <= last for first, last in self.presents)

    def line(self, text: str) -> None:
        """A line of the log; it is numbered even before the first present with lines, so the numbers
        stay the same whichever present that is."""
        self.index += 1
        if self.active:
            self._write(lambda: self.log.write(f"{self.index:06d} f{self.present} {text}\n"))

    def _write(self, write: Callable[[], object]) -> None:
        """Write to the folder; a write that fails stops the trace, which says why once, and the GPU
        goes on without it."""
        try:
            write()
        except OSError as err:
            self.error = err
            if self.note is not None:
                self.note(f"the GPU trace stopped: {err}")

    def skip(self) -> None:
        """Number a line that is not written, before the first present with lines, as line() does
        without building its text."""
        self.index += 1

    def targets(self, descs: list[SurfaceDesc]) -> None:
        """Say which surfaces the next clear or draw writes: the ones a pass has stopped writing are dumped."""
        now = {self.renderer.key(d): d for d in descs}
        if set(now) != set(self.pending):
            self.flush()
        self.pending = now

    def flush(self) -> None:
        for desc in self.pending.values():
            self.dump(desc, "target")
        self.pending = {}

    def dump(self, desc: SurfaceDesc, what: str) -> None:
        """Write a surface's first level and layer as a PNG, and its channel statistics in the log."""
        if not self.images:
            return
        name = f"{self.index:06d}-f{self.present}-{what}-{desc.address:x}-{desc.format.name}-{desc.width}x{desc.height}"
        step = -(-max(desc.width, desc.height) // MAX_SIDE)
        values = texels(self.renderer.read_back(desc), desc, desc.width, desc.height, step)
        if not values:
            self._write(lambda: self.log.write(f"       {name}: not decoded\n"))
            return
        n, w, h = len(values[0]), -(-desc.width // step), -(-desc.height // step)
        centre = [values[y * w + x] for y in range(h // 4, h - h // 4) for x in range(w // 4, w - w // 4)]
        self._write(
            lambda: self.log.write(f"       {name}.png min/mean/max {_stats(values)} centre {_stats(centre)}\n")
        )
        rgb = b"".join(bytes(_byte(v[c if c < n else 0]) for c in range(3)) for v in values)
        if self.error is None:
            self._write(lambda: png.write(self.folder / f"{name}.png", w, h, rgb, channels=3))

    def presented(self, text: str) -> None:
        self.flush()
        self.line(f"present {text}")
        self.sync()
        self.present += 1

    def sync(self) -> None:
        """Write out the lines the log holds, so that a failure to write them is noted."""
        if self.error is None:
            self._write(self.log.flush)

    def close(self) -> None:
        try:
            self.log.close()
        except OSError:  # what is left can't be written: the trace said so if it stopped before
            pass
