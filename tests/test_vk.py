"""Tests that run translated programs on a Vulkan GPU and compare them with the interpreter.

They skip when no Vulkan GPU is present. The programs are the synthetic ones
of tests/test_translate.py, with inputs chosen to hit edge cases.
"""

import copy
import struct
from types import SimpleNamespace

import pytest

from siicl import interp, translate, vk
from tests.sassasm import bra_self, exit_, program, s2r, store
from tests.test_translate import BRX_CASES, BRX_INFO, BRX_PROGRAM, BRX_TABLE, INFO, PROGRAMS, fbits, launch_for


class FakeVulkan:
    """Records the Vulkan calls made to it; each returns VK_SUCCESS but those in `results`."""

    def __init__(self, results=None):
        self.calls, self.results = [], results or {}

    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            if name == "CreateFence":
                args[-1]._obj.value = 7  # the fence handle, through byref()
            return self.results.get(name, 0)

        return call


def test_a_submit_that_times_out_lets_the_work_finish_before_freeing_it():
    g = vk.Gpu.__new__(vk.Gpu)
    g.vk, g.device, g.pool, g.queue = FakeVulkan({"WaitForFences": vk.TIMEOUT}), 1, 2, 3
    with pytest.raises(vk.VulkanError, match="did not finish"):
        g.submit(lambda cb: None, timeout=1)
    calls = g.vk.calls
    assert calls.index("WaitForFences") < calls.index("DeviceWaitIdle") < calls.index("DestroyFence")
    assert calls.index("DeviceWaitIdle") < calls.index("FreeCommandBuffers")

    g.vk = FakeVulkan()  # work that finishes in time is not waited for twice
    g.submit(lambda cb: None)
    assert "DeviceWaitIdle" not in g.vk.calls and g.vk.calls[-2:] == ["DestroyFence", "FreeCommandBuffers"]


def test_a_vulkan_1_2_loader_opens_without_the_entry_points_of_draws(monkeypatch):
    class Loader:  # a libvulkan without Vulkan 1.3's functions
        def __getattr__(self, name):
            if name in ("vkCmdBeginRendering", "vkCmdEndRendering"):
                raise AttributeError(name)
            return lambda *args: 0

    monkeypatch.setattr(vk.C, "CDLL", lambda name: Loader())
    functions = vk._Vk()
    assert functions.CreateInstance() == 0 and functions.has("vkCreateInstance")
    assert not functions.has("vkCmdBeginRendering")
    with pytest.raises(vk.VulkanError, match="vkCmdBeginRendering"):
        functions.CmdBeginRendering(None, None)
    with pytest.raises(AttributeError):
        functions.NoSuchFunction  # noqa: B018


@pytest.mark.parametrize(("windows", "name"), [(False, "libvulkan.so.1"), (True, "vulkan-1.dll")])
def test_the_vulkan_loader_has_the_platforms_file_name(monkeypatch, windows, name):
    monkeypatch.setattr(vk.paths, "WINDOWS", windows)
    assert vk.loader_name() == name
    monkeypatch.setattr(vk.C, "CDLL", lambda name: (_ for _ in ()).throw(OSError("missing")))
    with pytest.raises(vk.VulkanError, match=rf"{name} not found"):
        vk._Vk()


def test_a_device_describes_itself_with_its_vulkan_and_driver_versions():
    gpu = object.__new__(vk.Gpu)
    gpu.name, gpu.api_version = "GPU", (1 << 22) | (4 << 12) | 303
    gpu.vendor, gpu.driver_version = 0x10DE, (621 << 22) | (47 << 14)  # NVIDIA's encoding
    assert gpu.description() == "GPU, Vulkan 1.4.303, driver 621.47"
    gpu.vendor, gpu.driver_version = 0x10005, (25 << 22) | (3 << 12) | 1  # Mesa's: Vulkan's encoding
    assert gpu.description() == "GPU, Vulkan 1.4.303, driver 25.3.1"


def test_host_buffers_prefer_cached_memory():
    gpu = object.__new__(vk.Gpu)
    gpu.memory = vk.MemoryProperties()
    flags = [vk.MEMORY_DEVICE_LOCAL, 0x2 | 0x4, 0x2 | 0x4 | 0x8]  # NVIDIA lists write-combined memory first
    gpu.memory.memoryTypeCount = len(flags)
    for i, f in enumerate(flags):
        gpu.memory.memoryTypes[i].propertyFlags = f
    visible = vk.MEMORY_HOST_VISIBLE | vk.MEMORY_HOST_COHERENT
    assert gpu._memory_type(0b111, visible) == 1
    assert gpu._memory_type(0b111, visible, prefer=vk.MEMORY_HOST_CACHED) == 2
    assert gpu._memory_type(0b011, visible, prefer=vk.MEMORY_HOST_CACHED) == 1  # none cached: any will do
    with pytest.raises(vk.VulkanError):
        gpu._memory_type(0b001, visible)


def test_shader_clip_distance_is_enabled_when_the_device_has_it():
    assert vk.OPTIONAL_FEATURES["shaderClipDistance"] == 37  # its index in VkPhysicalDeviceFeatures


@pytest.fixture(scope="module")
def gpu():
    try:
        g = vk.Gpu()
    except vk.VulkanError as err:
        pytest.skip(f"no Vulkan GPU: {err}")
    yield g
    g.close()


# FMUL and FFMA without .FTZ: some GPUs flush 32-bit subnormal numbers in shaders and Vulkan can't ask them
# not to (shaderDenormPreserveFloat32 is false on the RTX 5080). There the result may be the flushed one.
FLUSHING_GPUS_MAY_FLUSH = {
    12: lambda a, b: interp.mul32(a, b, flush=True),  # FMUL R15, R2, R3
    13: lambda a, b: interp.fma32(a, b, b ^ 0x80000000, flush=True),  # FFMA R16, R2, R3, -R3
}


NVIDIA = 0x10DE


def is_nan(bits):
    return bits & 0x7F800000 == 0x7F800000 and bits & 0x7FFFFF != 0


def test_a_run_frees_its_command_buffer(gpu, monkeypatch):
    lines, cbufs, info = PROGRAMS["int"]
    prog = interp.Program(program(*lines), info)
    tr = translate.translate(prog.instructions, info)
    calls = []
    for name in ("AllocateCommandBuffers", "FreeCommandBuffers"):
        real = getattr(gpu.vk, name)
        monkeypatch.setattr(gpu.vk, name, lambda *args, name=name, real=real: calls.append(name) or real(*args))
    for _ in range(2):
        assert gpu.run(tr, launch_for(prog, cbufs)).status == 0
    assert calls == ["AllocateCommandBuffers", "FreeCommandBuffers"] * 2


@pytest.mark.parametrize("name", ["float", "int", "shared"])
def test_gpu_matches_the_interpreter(name, gpu):
    lines, cbufs, info = PROGRAMS[name]
    prog = interp.Program(program(*lines), info)
    tr = translate.translate(prog.instructions, info)
    cpu = launch_for(prog, cbufs)
    on_gpu = copy.deepcopy(cpu)
    interp.run(prog, cpu)
    assert gpu.run(tr, on_gpu).status == 0
    inputs = struct.unpack("<64I", cbufs[3]) if cbufs else ()
    threads = info.local_size[0]
    # Only NVIDIA's NaN results must match the console bit for bit; other GPUs may answer any NaN.
    any_nan = gpu.vendor != NVIDIA

    def same(want, have):
        return want == have or (any_nan and is_nan(want) and is_nan(have))

    for handle, surf in cpu.surfaces.items():
        got = on_gpu.surfaces[handle].data
        flushed = FLUSHING_GPUS_MAY_FLUSH.get(handle[1]) if name == "float" else None
        bad = []
        for t in range(threads):
            want, have = surf.data[4 * t], got[4 * t]
            if not (same(want, have) or (flushed and same(flushed(inputs[2 * t], inputs[2 * t + 1]), have))):
                bad.append((t, f"{want:#010x}", f"{have:#010x}"))
        text = next(ln[0] for ln in lines if ln[0].startswith("SUST") and ln[2][40] == handle[1])
        assert not bad, f"{text}: thread, cpu, gpu = {bad[:6]}"


def test_gpu_stops_at_the_step_limit(gpu):
    prog = interp.Program(program(bra_self(0)), INFO)
    tr = translate.translate(prog.instructions, INFO, step_limit=1000)
    assert gpu.run(tr, launch_for(prog, {})).status == translate.STATUS_STEP_LIMIT


def test_gpu_records_mufu_results(gpu):
    lines = [
        s2r(0, "SR_TID.X"),
        ("I2FP.F32.U32 R1, R0", 0x245, {16: 1, 32: 0, 75: 2, 84: 2}),
        ("MUFU.EX2 R2, R1", 0x308, {16: 2, 32: 1, 74: 2}),
        store(0, 2),
        exit_(),
        bra_self(5),
    ]
    prog = interp.Program(program(*lines), INFO)
    tr = translate.translate(prog.instructions, INFO, mufu_log=True)
    launch = launch_for(prog, {})
    res = gpu.run(tr, launch, log_capacity=64)
    assert sorted(res.mufu) == [(0x20, fbits(float(t)), launch.surfaces[(0, 1)].data[4 * t]) for t in range(32)]
    assert res.mufu_dropped == 0
    assert all(abs(fbits(2.0**t) - r) <= 2 for t, (_, _, r) in enumerate(sorted(res.mufu)))


def test_brx_cases_match_the_interpreter(gpu):
    prog = interp.Program(program(*BRX_PROGRAM), BRX_INFO)
    tr = translate.translate(prog.instructions, BRX_INFO)
    cpu = launch_for(prog, {1: BRX_TABLE})
    on_gpu = copy.deepcopy(cpu)
    interp.run(prog, cpu)
    assert gpu.run(tr, on_gpu).status == 0
    assert on_gpu.surfaces[0, 1].data[: 4 * 32] == cpu.surfaces[0, 1].data[: 4 * 32]
    assert [on_gpu.surfaces[0, 1].data[4 * t] for t in range(32)] == [BRX_CASES[t % 4] for t in range(32)]


def test_brx_to_an_address_outside_its_table_stops(gpu):
    prog = interp.Program(program(*BRX_PROGRAM), BRX_INFO)
    tr = translate.translate(prog.instructions, BRX_INFO)
    # The bound buffer's last case is the BRA at 0x60, which no word of the program's constant data names.
    launch = launch_for(prog, {1: struct.pack("<4I", 0x50, 0x70, 0x90, 0x60)})
    assert gpu.run(tr, launch).status == translate.STATUS_BRX
    assert [launch.surfaces[0, 1].data[4 * t] for t in range(4)] == [0x11, 0x22, 0x33, 0]


def test_the_driver_version_is_read_as_its_vendor_packs_it(monkeypatch):
    gpu = SimpleNamespace(
        name="GPU", api_version=1 << 22 | 3 << 12 | 280, vendor=0x8086, driver_version=101 << 14 | 5333
    )
    monkeypatch.setattr(vk.paths, "WINDOWS", True)  # Intel's Windows driver: 18 bits major, 14 minor
    assert vk.Gpu.description(gpu) == "GPU, Vulkan 1.3.280, driver 101.5333"
    monkeypatch.setattr(vk.paths, "WINDOWS", False)  # Mesa's: Vulkan's own packing
    assert vk.Gpu.description(gpu) == "GPU, Vulkan 1.3.280, driver 0.405.1237"
