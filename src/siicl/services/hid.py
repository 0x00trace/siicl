"""The input service, "hid".

The game reads controller state from a shared memory that `hid` hands out (through IAppletResource),
and sends commands to choose which controllers and features it supports. The memory takes the size
the game maps it with, since the Switch 2's layout is not documented. siicl writes into it the npad
(controller) part, which `Npads` describes: the console looks like it has one controller attached,
a Pro Controller as player 1 with no button pressed. The rest of the memory stays zeroed.

The npad layout is measured from the SDK's npad reader. Each npad entry has the Switch 1 layout,
at a new place in the memory, and a new block after the entries holds the npad condition:

- Ten npad entries of 0x5000 bytes start at offset 0x9a00: players 1 to 8 (ids 0 to 7), then
  Handheld (id 0x20), then Other (id 0x10). An entry starts with the npad's style set (u32), and
  holds a ring of states per controller layout: the full-key ring at +0x28, the handheld ring at
  +0x378.
- A ring has a header of 0x20 bytes, of which the reader uses the index of the newest state (i64 at
  +0x10) and the number of states (i64 at +0x18), then 17 entries of 0x30 bytes. An entry is a
  sequence word (u64; odd while the state is written, and the reader retries until it reads the
  same even value before and after the state) and the state: sampling number (u64), buttons (u64),
  left and right stick (two i32 each) and attributes (u32, bit 0 = connected). The reader reads
  states newest first, and wants sampling numbers that go down by one from each to the next.
- The npad condition at offset 0x3e200: the last active npad id (u32) and its valid flag (byte at
  +4), the NpadJoyHoldType (u32 at +8) and its valid flag (byte at +12). The SDK fails
  GetNpadJoyHoldType unless that flag is 1, and the controller-support applet's client aborts then.

siicl writes a new state of each controller every 1/60 s of guest time, as the console samples its
controllers, so the sampling numbers advance from the start. With an `InputScript` (`siicl boot
--input`) player 1's states carry the buttons and sticks the script holds at that time.

Commands 213, 3110, 3112 and 3150 are new on the Switch 2 and not documented. siicl knows them from what the
SDK's client sends and reads: all return only a result.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from siicl.kernel import Event, SharedMemory
from siicl.services.base import Call, Service, command, service, stub

NPADS = 0x9A00  # the first npad entry in the shared memory
NPAD_SIZE = 0x5000
HANDHELD, OTHER = 0x20, 0x10  # npad ids that follow players 1 to 8
CONDITION = 0x3E200  # the npad condition block, 0x10 bytes

STYLE_FULL_KEY = 1 << 0  # a Pro Controller, or two Joy-Con held as one
STYLE_HANDHELD = 1 << 1  # Joy-Con attached to the console
RINGS = {STYLE_FULL_KEY: 0x28, STYLE_HANDHELD: 0x378}  # the ring of states for each layout
RING_HEADER = 0x20
RING_LENGTH = 17
RING_ENTRY = 0x30
ATTRIBUTE_CONNECTED = 1 << 0

HOLD_VERTICAL = 0  # NpadJoyHoldType until the game sets one
SAMPLING_PERIOD = 1 / 60  # seconds of guest time between two states of a controller

# The bits of the buttons word, as on the Switch 1. The d-pad bits are confirmed by the SDK's reader,
# which clears Down when Up is held and Right when Left is held.
BUTTONS = {
    "A": 0,
    "B": 1,
    "X": 2,
    "Y": 3,
    "LSTICK": 4,  # the left stick pressed in
    "RSTICK": 5,
    "L": 6,
    "R": 7,
    "ZL": 8,
    "ZR": 9,
    "PLUS": 10,
    "MINUS": 11,
    "LEFT": 12,  # the d-pad
    "UP": 13,
    "RIGHT": 14,
    "DOWN": 15,
    "LLEFT": 16,  # the left stick tilted past half way, which the console reports as buttons too
    "LUP": 17,
    "LRIGHT": 18,
    "LDOWN": 19,
    "RLEFT": 20,  # the right stick tilted
    "RUP": 21,
    "RRIGHT": 22,
    "RDOWN": 23,
}
BUTTONS |= {"START": BUTTONS["PLUS"], "SELECT": BUTTONS["MINUS"]}
STICKS = ("LX", "LY", "RX", "RY")  # the axes, in the order of a state's stick values
STICK_MAX = 0x7FFF  # a stick value at full tilt; y is positive up
STICK_BUTTONS = 0.5  # the tilt past which a stick also reports its direction as a button
STICK_DIRECTIONS = (("LLEFT", "LRIGHT"), ("LDOWN", "LUP"), ("RLEFT", "RRIGHT"), ("RDOWN", "RUP"))  # per axis
DEFAULT_DURATION = 0.1  # seconds a scripted button stays pressed when the script gives no duration


def npad_offset(npad: int) -> int:
    """The offset of an npad id's entry in the shared memory."""
    index = {HANDHELD: 8, OTHER: 9}.get(npad, npad)
    if not 0 <= index < 10:
        raise ValueError(f"no npad id {npad:#x}")
    return NPADS + index * NPAD_SIZE


@dataclass(frozen=True)
class Pad:
    """What a controller reports at one time: the buttons held and the stick values."""

    buttons: int = 0
    sticks: tuple[int, int, int, int] = (0, 0, 0, 0)  # left x, left y, right x, right y


@dataclass(frozen=True)
class Press:
    """One item of an input script: a button held, or a stick axis tilted, for a span of guest time."""

    name: str  # a button name of BUTTONS, or an axis of STICKS
    start: float  # seconds of guest time since the boot started
    duration: float
    value: float = 1.0  # an axis' tilt, from -1 to 1

    def holds(self, seconds: float) -> bool:
        return self.start <= seconds < self.start + self.duration


class InputScript:
    """Controller input for player 1 over guest time, parsed from a spec such as "A@8+0.2,START@12".

    The spec is a list of items separated by commas or spaces. `NAME@START+DURATION` holds a button
    from START seconds of guest time for DURATION seconds (DEFAULT_DURATION if left out); the names
    are those of BUTTONS, in any case. `AXIS=VALUE@START+DURATION` tilts a stick axis (LX, LY, RX,
    RY) to VALUE, from -1 to 1 (y is positive up), and a tilt past half way also holds the stick's
    direction button. Buttons of items that overlap add up; for an axis, the last item wins.
    """

    def __init__(self, presses: list[Press]) -> None:
        self.presses = presses

    @classmethod
    def parse(cls, spec: str) -> InputScript:
        presses = []
        for item in spec.replace(",", " ").split():
            name, at, when = item.partition("@")
            name, value = name.upper(), 1.0
            if not at:
                raise ValueError(f"bad input item {item!r}: no @START time")
            try:
                if "=" in name:
                    name, _, number = name.partition("=")
                    value = float(number)
                start, _, duration = when.partition("+")
                start = float(start)
                duration = float(duration) if duration else DEFAULT_DURATION
            except ValueError:
                raise ValueError(f"bad input item {item!r}: a number does not parse") from None
            if name not in BUTTONS and name not in STICKS:
                raise ValueError(f"bad input item {item!r}: no button or stick axis {name!r}")
            if (name in BUTTONS and value != 1.0) or not -1.0 <= value <= 1.0:
                raise ValueError(f"bad input item {item!r}: a value is for a stick axis, from -1 to 1")
            if start < 0 or duration <= 0:
                raise ValueError(f"bad input item {item!r}: the start must be 0 or later and the duration above 0")
            presses.append(Press(name, start, duration, value))
        return cls(presses)

    def pad_at(self, seconds: float) -> Pad:
        """The buttons and sticks the script holds at a guest time."""
        buttons, sticks = 0, [0, 0, 0, 0]
        for press in self.presses:
            if press.holds(seconds):
                if press.name in STICKS:
                    sticks[STICKS.index(press.name)] = round(press.value * STICK_MAX)
                else:
                    buttons |= 1 << BUTTONS[press.name]
        for i, (minus, plus) in enumerate(STICK_DIRECTIONS):
            if abs(sticks[i]) > STICK_BUTTONS * STICK_MAX:
                buttons |= 1 << BUTTONS[plus if sticks[i] > 0 else minus]
        return Pad(buttons, tuple(sticks))


@dataclass
class Controller:
    """A controller attached as one npad, with what it reports now."""

    style: int
    buttons: int = 0
    sticks: tuple[int, int, int, int] = (0, 0, 0, 0)  # left x, left y, right x, right y
    sampling: int = 0  # the sampling number of the newest state written


class Npads:
    """The npad part of the hid shared memory: which controllers are attached and their states.

    A state written with `update` goes into every ring of the controller's npad entry, marked
    connected in the ring of its own layout, as the console writes each layout's ring.
    """

    def __init__(self) -> None:
        self.view: memoryview | None = None
        self.supported_styles = 0
        self.hold_type = HOLD_VERTICAL
        self.controllers = {0: Controller(STYLE_FULL_KEY)}  # a Pro Controller as player 1
        self.last_active = 0

    def attach(self, view: memoryview) -> None:
        """Start writing into the shared memory, once the game maps it."""
        if len(view) < CONDITION + 0x10:
            return
        self.view = view
        self.write_condition()
        for npad in self.controllers:
            self.update(npad)

    def tick(self, seconds: float, script: InputScript | None = None) -> None:
        """Write the next state of each controller, player 1's from the script at this guest time."""
        if self.view is None:
            return
        for npad in self.controllers:
            pad = script.pad_at(seconds) if script is not None and npad == 0 else Pad()
            self.update(npad, buttons=pad.buttons, sticks=pad.sticks)

    def write_condition(self) -> None:
        if self.view is not None:
            struct.pack_into("<IBxxxIB", self.view, CONDITION, self.last_active, 1, self.hold_type, 1)

    def update(self, npad: int, buttons: int | None = None, sticks: tuple | None = None) -> None:
        """Write a new state of the controller at npad, with new buttons or sticks if given."""
        controller = self.controllers[npad]
        if buttons is not None:
            controller.buttons = buttons
        if sticks is not None:
            controller.sticks = tuple(sticks)
        if self.view is None:
            return
        controller.sampling += 1
        entry = npad_offset(npad)
        struct.pack_into("<I", self.view, entry, controller.style)
        for style, ring in RINGS.items():
            ring += entry
            newest, count = struct.unpack_from("<qq", self.view, ring + 0x10)
            index = (newest + 1) % RING_LENGTH if count else 0
            slot = ring + RING_HEADER + index * RING_ENTRY
            attributes = ATTRIBUTE_CONNECTED if style == controller.style else 0
            struct.pack_into("<Q", self.view, slot, controller.sampling * 2 - 1)
            struct.pack_into(
                "<QQ4iI4x", self.view, slot + 8, controller.sampling, controller.buttons, *controller.sticks, attributes
            )
            struct.pack_into("<Q", self.view, slot, controller.sampling * 2)
            struct.pack_into("<qq", self.view, ring + 0x10, index, min(count + 1, RING_LENGTH))


class HidSharedMemory(SharedMemory):
    """The hid shared memory, which gets the npad states once the game maps it."""

    def __init__(self, npads: Npads) -> None:
        self.npads = npads
        super().__init__("hid", None)

    def allocate(self, size: int) -> None:
        super().allocate(size)
        self.npads.attach(self.view)


def state(process) -> dict:
    st = process.services.setdefault("hid", {})
    if not st:
        st["npads"] = Npads()
        st["shared"] = HidSharedMemory(st["npads"])
        st["events"] = {}
        npads = st["npads"]
        process.every(SAMPLING_PERIOD, lambda: npads.tick(process.seconds, process.input_script))
    return st


def npads(process) -> Npads:
    return state(process)["npads"]


def event(process, name: str) -> Event:
    events = state(process)["events"]
    return events.setdefault(name, Event(f"hid {name}"))


class AppletResource(Service):
    name = "hid IAppletResource"

    @command(0)
    def GetSharedMemoryHandle(self, call: Call) -> int:
        call.copy(state(self.process)["shared"])
        return 0


class ActiveVibrationDeviceList(Service):
    name = "hid IActiveVibrationDeviceList"

    ActivateVibrationDevice = stub(0, "ActivateVibrationDevice", "I")


@service("hid")
class Hid(Service):
    name = "hid"

    @command(0)
    def CreateAppletResource(self, call: Call) -> int:
        call.push_object(AppletResource(self.process))
        return 0

    ActivateDebugPad = stub(1, "ActivateDebugPad")
    ActivateTouchScreen = stub(11, "ActivateTouchScreen")
    ActivateMouse = stub(21, "ActivateMouse")
    ActivateKeyboard = stub(31, "ActivateKeyboard")
    SendKeyboardLockKeyEvent = stub(32, "SendKeyboardLockKeyEvent")

    @command(40)
    def AcquireXpadIdEventHandle(self, call: Call) -> int:
        call.copy(event(self.process, "xpad id").readable)
        return 0

    ActivateXpad = stub(41, "ActivateXpad")
    StartSixAxisSensor = stub(66, "StartSixAxisSensor")
    StopSixAxisSensor = stub(67, "StopSixAxisSensor")
    # The SixAxisSensorHandle, the mode and the applet resource user id; the client reads only the result.
    SetGyroscopeZeroDriftMode = stub(79, "SetGyroscopeZeroDriftMode", "II")

    @command(100)
    def SetSupportedNpadStyleSet(self, call: Call) -> int:
        npads(self.process).supported_styles = styles = call.arg("I")
        call.note(f"{styles:#x}")
        return 0

    @command(101)
    def GetSupportedNpadStyleSet(self, call: Call) -> int:
        call.push("I", npads(self.process).supported_styles)
        return 0

    SetSupportedNpadIdType = stub(102, "SetSupportedNpadIdType")
    ActivateNpad = stub(103, "ActivateNpad")
    DeactivateNpad = stub(104, "DeactivateNpad")

    @command(106)
    def AcquireNpadStyleSetUpdateEventHandle(self, call: Call) -> int:
        npad = call.arg("I")
        call.note(f"npad {npad:#x}")
        call.copy(event(self.process, f"npad {npad:#x} style set").readable)
        return 0

    DisconnectNpad = stub(107, "DisconnectNpad")
    GetPlayerLedPattern = stub(108, "GetPlayerLedPattern", None, "Q", 0)
    ActivateNpadWithRevision = stub(109, "ActivateNpadWithRevision")

    @command(120)
    def SetNpadJoyHoldType(self, call: Call) -> int:
        # The applet resource user id, then the hold type.
        state = npads(self.process)
        state.hold_type = call.arg("Q", 8)
        state.write_condition()
        call.note(f"{state.hold_type:#x}")
        return 0

    @command(121)
    def GetNpadJoyHoldType(self, call: Call) -> int:
        call.push("Q", npads(self.process).hold_type)
        return 0

    SetNpadJoyAssignmentModeSingleByDefault = stub(122, "SetNpadJoyAssignmentModeSingleByDefault")
    SetNpadJoyAssignmentModeSingle = stub(123, "SetNpadJoyAssignmentModeSingle")
    SetNpadJoyAssignmentModeDual = stub(124, "SetNpadJoyAssignmentModeDual")
    MergeSingleJoyAsDualJoy = stub(125, "MergeSingleJoyAsDualJoy")
    SetNpadHandheldActivationMode = stub(128, "SetNpadHandheldActivationMode")
    GetNpadHandheldActivationMode = stub(129, "GetNpadHandheldActivationMode", None, "Q", 0)
    SetNpadAnalogStickUseCenterClamp = stub(134, "SetNpadAnalogStickUseCenterClamp")
    GetVibrationDeviceInfo = stub(200, "GetVibrationDeviceInfo", None, "II", 0, 0)
    SendVibrationValue = stub(201, "SendVibrationValue")

    @command(203)
    def CreateActiveVibrationDeviceList(self, call: Call) -> int:
        call.push_object(ActiveVibrationDeviceList(self.process))
        return 0

    PermitVibration = stub(204, "PermitVibration")
    IsVibrationPermitted = stub(205, "IsVibrationPermitted", None, "B", 1)
    SendVibrationValues = stub(206, "SendVibrationValues")
    IsVibrationDeviceMounted = stub(211, "IsVibrationDeviceMounted", None, "B", 0)
    # What the SDK's SendVibrationValue sends on the Switch 2, instead of command 201: the
    # VibrationDeviceHandle, the vibration value (four floats) and the applet resource user id. The
    # client reads only the result.
    SendVibrationValue2 = stub(213, "command 213 (SendVibrationValue)")
    # What SendVibrationValues sends on the Switch 2, instead of command 206: the count, the applet
    # resource user id, and the handles and values in two X buffers. The client reads only the result.
    SendVibrationValues2 = stub(214, "command 214 (SendVibrationValues)", "I")
    ActivateConsoleSixAxisSensor = stub(300, "ActivateConsoleSixAxisSensor")
    StartConsoleSixAxisSensor = stub(301, "StartConsoleSixAxisSensor")
    SetNpadCommunicationMode = stub(1000, "SetNpadCommunicationMode")
    GetNpadCommunicationMode = stub(1001, "GetNpadCommunicationMode", None, "Q", 0)
    SetTouchScreenConfiguration = stub(1002, "SetTouchScreenConfiguration")
    SetTouchScreenResolution = stub(1004, "SetTouchScreenResolution", "II")

    @command(3110, "command 3110 (work memory)")
    def Command3110(self, call: Call) -> int:
        # The SDK makes a transfer memory of a work buffer that the game supplies, and sends its
        # handle and size. The client reads only the result.
        call.note(f"transfer memory of {call.arg('Q', 8):#x} bytes")
        return 0

    # StartJcms (Jcms: the mouse sensor of a Joy-Con 2) sends the JcmsHandle (u32: npad id and
    # sensor type) and the applet resource user id. The client reads only the result.
    StartJcms = stub(3112, "command 3112 (StartJcms)", "I")

    # Sent while the SDK sets the mouse up, after ActivateMouse, with the value 1. The client reads
    # only the result.
    Command3150 = stub(3150, "command 3150 (mouse)", "I")
